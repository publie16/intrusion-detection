"""
04_open_set_detection.py  (Phase 3a, part 2)

Novelty score for attacks the classifier has never seen.
Per known class: log1p on heavy-tailed features, robust scaling, Ledoit-Wolf
covariance. A flow's Mahalanobis distance to each class is divided by that
class's own 99th-percentile distance on validation data (so classes are
comparable); the novelty score is the minimum over classes. IsolationForest is
the comparison. All thresholds come from validation data of KNOWN classes.

Needs 03_train_lightgbm.py to have run first.
Outputs: models/novelty_detector.joblib, results/metrics/open_set_*.csv,
         data/processed/flagged_flows.parquet (input for the scheduler)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import RobustScaler

BENIGN = "Benign"


def threshold_for(benign_scores: np.ndarray, alarms_per_million: float) -> float:
    """Smallest threshold t where 'score > t' raises at most the allowed alarms on these benign flows."""
    ordered = np.sort(benign_scores)
    allowed = int(len(ordered) * alarms_per_million / 1e6)
    return float(ordered[len(ordered) - 1 - allowed])


class NoveltyDetector:
    def __init__(self, features: list):
        self.features = features
        self.classes: dict = {}  # name -> (scaler, mean, whitening matrix, reference distance)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        x = df[self.features].to_numpy(dtype=np.float64, copy=True)
        h = self.heavy
        x[:, h] = np.sign(x[:, h]) * np.log1p(np.abs(x[:, h]))  # signed: one feature can be negative
        return x

    def fit(self, train: pd.DataFrame) -> "NoveltyDetector":
        skew = train[self.features].astype(np.float64).skew().abs().to_numpy()
        self.heavy = np.flatnonzero(skew > 2)
        for name, rows in train.groupby("Attack"):
            x = self.transform(rows)
            scaler = RobustScaler().fit(x)
            cov = LedoitWolf().fit(scaler.transform(x))
            # distance^2 = ||(x - mean) @ W||^2 with W @ W.T = inverse covariance
            values, vectors = np.linalg.eigh(cov.covariance_)
            whiten = vectors / np.sqrt(np.maximum(values, 1e-9))
            self.classes[name] = (scaler, cov.location_, whiten, 1.0)
        return self

    def distance(self, x: np.ndarray, name: str) -> np.ndarray:
        scaler, mean, whiten, reference = self.classes[name]
        return np.linalg.norm((scaler.transform(x) - mean) @ whiten, axis=1) / reference

    def calibrate(self, val: pd.DataFrame) -> None:
        for name, rows in val.groupby("Attack"):
            reference = np.quantile(self.distance(self.transform(rows), name), 0.99)
            self.classes[name] = (*self.classes[name][:3], max(float(reference), 1e-9))

    def score(self, df: pd.DataFrame) -> np.ndarray:
        x = self.transform(df)
        return np.min([self.distance(x, name) for name in self.classes], axis=0)


def score_file(path: Path, detector: NoveltyDetector, forest: IsolationForest, batch_rows: int = 250_000):
    novelty, isolation = [], []
    for batch in pq.ParquetFile(path).iter_batches(batch_rows, columns=detector.features):
        df = batch.to_pandas()
        novelty.append(detector.score(df))
        isolation.append(-forest.score_samples(detector.transform(df)))  # higher = more unusual
        print(f"  scored {sum(map(len, novelty)):,} flows", end="\r", flush=True)
    print()
    return np.concatenate(novelty), np.concatenate(isolation)


def main() -> None:
    parser = argparse.ArgumentParser(description="Open-set (unseen attack) detection.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment_config.yaml"))
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    paths, det, seed = cfg["paths"], cfg["detection"], cfg["random_seed"]
    splits, processed, metrics = (Path(paths[k]) for k in ("splits_dir", "processed_data", "metrics_dir"))
    schema = json.loads((processed / "feature_schema.json").read_text(encoding="utf-8"))
    features, held_out = schema["feature_columns"], str(cfg["data"]["held_out_attack_family"])
    started = time.time()

    print("Fitting on known classes...", flush=True)
    train = pd.read_parquet(splits / "holdout_train.parquet", columns=features + ["Attack"])
    train = (train.sample(frac=1, random_state=seed).groupby("Attack")
             .head(det["novelty_rows_per_class"]).reset_index(drop=True))
    assert held_out not in set(train["Attack"]), "held-out family in training data"
    detector = NoveltyDetector(features).fit(train)
    forest = IsolationForest(n_estimators=100, max_samples=4096, random_state=seed, n_jobs=-1)
    forest.fit(detector.transform(train))
    del train

    print("Calibrating on validation data...", flush=True)
    val = pd.read_parquet(splits / "holdout_val.parquet", columns=features + ["Attack"])
    assert held_out not in set(val["Attack"]), "held-out family in validation data"
    val = val.sample(frac=1, random_state=seed).groupby("Attack").head(det["novelty_rows_per_class"])
    detector.calibrate(val)
    del val
    joblib.dump({"classes": detector.classes, "heavy": detector.heavy, "features": features, "forest": forest},
                Path(paths["models_dir"]) / "novelty_detector.joblib")

    scores = {}
    for name in ("val", "test"):
        print(f"Scoring {name}...", flush=True)
        df = pd.read_parquet(processed / f"{name}_scores.parquet")  # from 03, same row order
        df["novelty_score"], df["isolation_score"] = score_file(splits / f"holdout_{name}.parquet", detector, forest)
        scores[name] = df
    val, test = scores["val"], scores["test"]

    # Each detector gets the same false-alarm budget. Combined: half the budget each.
    budget = det["target_false_alarms_per_million"]
    val_benign = val[val["Attack"] == BENIGN]

    def flag(df: pd.DataFrame, column: str, alarms: float) -> pd.Series:
        return df[column] > threshold_for(val_benign[column].to_numpy(), alarms)

    flags = {
        "lightgbm": flag(test, "p_attack", budget),
        "mahalanobis": flag(test, "novelty_score", budget),
        "isolation_forest": flag(test, "isolation_score", budget),
        "lightgbm_or_mahalanobis": flag(test, "p_attack", budget / 2) | flag(test, "novelty_score", budget / 2),
    }
    benign, unseen = test["Attack"] == BENIGN, test["Attack"] == held_out
    column = {"lightgbm": "p_attack", "mahalanobis": "novelty_score", "isolation_forest": "isolation_score"}
    rows, per_family = [], {}
    for name, flagged in flags.items():
        auc = roc_auc_score(unseen[benign | unseen], test.loc[benign | unseen, column[name]]) if name in column else None
        rows.append({"detector": name, "unseen_attack_recall": flagged[unseen].mean(),
                     "known_attack_recall": flagged[~benign & ~unseen].mean(),
                     "false_alarms_per_million_benign": 1e6 * flagged[benign].mean(),
                     "auroc_unseen_vs_benign": auc})
        per_family[name] = flagged.groupby(test["Attack"]).mean()
    summary = pd.DataFrame(rows).set_index("detector")
    print(f"\nHeld-out family: {held_out} ({int(unseen.sum()):,} test flows); "
          f"false-alarm target {budget:,} per million")
    print(summary.round(4).to_string())
    print("\nShare of test flows flagged, per family:")
    print(pd.DataFrame(per_family).round(4).to_string())
    summary.to_csv(metrics / "open_set_summary.csv")
    pd.DataFrame(per_family).to_csv(metrics / "open_set_per_family.csv")

    # Flagged flows for the scheduler. Labels are kept for evaluation only.
    keep = flags["lightgbm_or_mahalanobis"].to_numpy()
    wanted = schema["metadata_columns"] + [f for f in features if f.startswith("w") and "s_" in f]
    flagged_flows = pq.read_table(splits / "holdout_test.parquet", columns=wanted).filter(keep).to_pandas()
    for col in ("p_attack", "predicted", "novelty_score"):
        flagged_flows[col] = test.loc[keep, col].to_numpy()
    flagged_flows.to_parquet(processed / "flagged_flows.parquet", index=False)
    print(f"\nSaved {len(flagged_flows):,} flagged flows. Done in {(time.time() - started) / 60:.1f} min.")


if __name__ == "__main__":
    main()
