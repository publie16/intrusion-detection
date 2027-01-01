"""
03_train_lightgbm.py  (Phase 3a, part 1)

Multiclass LightGBM on the KNOWN families, calibrated on the validation split.
P_attack = 1 - calibrated P(Benign). The alarm threshold is chosen on validation
benign flows only, so the test set and the held-out family never influence it.

Outputs: models/lightgbm_calibrated.joblib
         data/processed/{val,test}_scores.parquet   (row order = split files)
         results/metrics/lightgbm_*.csv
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
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import classification_report, confusion_matrix

BENIGN = "Benign"


def threshold_for(benign_scores: np.ndarray, alarms_per_million: float) -> float:
    """Smallest threshold t where 'score > t' raises at most the allowed alarms on these benign flows."""
    ordered = np.sort(benign_scores)
    allowed = int(len(ordered) * alarms_per_million / 1e6)
    return float(ordered[len(ordered) - 1 - allowed])


def score_file(model, path: Path, features: list, batch_rows: int = 250_000) -> pd.DataFrame:
    """Score a split in batches: P_attack, the most likely class, and the true label."""
    benign_col = list(model.classes_).index(BENIGN)
    parts = []
    for batch in pq.ParquetFile(path).iter_batches(batch_rows, columns=features + ["Attack"]):
        df = batch.to_pandas()
        proba = model.predict_proba(df[features])
        parts.append(pd.DataFrame({"Attack": df["Attack"].astype(str),
                                   "predicted": model.classes_[proba.argmax(axis=1)],
                                   "p_attack": (1 - proba[:, benign_col]).astype(np.float32)}))
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and calibrate LightGBM.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment_config.yaml"))
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    paths, det, seed = cfg["paths"], cfg["detection"], cfg["random_seed"]
    splits, processed = Path(paths["splits_dir"]), Path(paths["processed_data"])
    metrics, models = Path(paths["metrics_dir"]), Path(paths["models_dir"])
    models.mkdir(parents=True, exist_ok=True)
    metrics.mkdir(parents=True, exist_ok=True)
    features = json.loads((processed / "feature_schema.json").read_text(encoding="utf-8"))["feature_columns"]
    held_out = str(cfg["data"]["held_out_attack_family"])
    started = time.time()

    train = pd.read_parquet(splits / "holdout_train.parquet", columns=features + ["Attack"])
    assert held_out not in set(train["Attack"]), "held-out family in training data"
    print(f"Training on {len(train):,} flows, {len(features)} features...", flush=True)
    model = LGBMClassifier(
        objective="multiclass", n_estimators=det["lgbm_trees"], learning_rate=det["lgbm_learning_rate"],
        num_leaves=63, min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        class_weight="balanced", random_state=seed, n_jobs=-1, verbose=-1)
    model.fit(train[features], train["Attack"].astype(str))
    importance = pd.Series(model.booster_.feature_importance("gain"), index=features).sort_values(ascending=False)
    del train

    print("Calibrating on the validation split...", flush=True)
    val = pd.read_parquet(splits / "holdout_val.parquet", columns=features + ["Attack"])
    assert held_out not in set(val["Attack"]), "held-out family in validation data"
    # FrozenEstimator: keep the trained model as it is, fit only the calibration
    calibrated = CalibratedClassifierCV(FrozenEstimator(model), method="isotonic")
    calibrated.fit(val[features], val["Attack"].astype(str))
    del val
    joblib.dump({"model": calibrated, "features": features}, models / "lightgbm_calibrated.joblib")

    print("Scoring val and test...", flush=True)
    val_scores = score_file(calibrated, splits / "holdout_val.parquet", features)
    test_scores = score_file(calibrated, splits / "holdout_test.parquet", features)
    val_scores.to_parquet(processed / "val_scores.parquet", index=False)
    test_scores.to_parquet(processed / "test_scores.parquet", index=False)

    # Known classes only: the model cannot name a family it has never seen
    known = test_scores[test_scores["Attack"] != held_out]
    report = pd.DataFrame(classification_report(known["Attack"], known["predicted"],
                                                output_dict=True, zero_division=0)).T
    print("\nTest set, known classes:")
    print(report.round(4).to_string())
    report.to_csv(metrics / "lightgbm_per_class.csv")
    labels = list(calibrated.classes_)
    pd.DataFrame(confusion_matrix(known["Attack"], known["predicted"], labels=labels),
                 index=labels, columns=labels).to_csv(metrics / "lightgbm_confusion.csv")
    importance.to_csv(metrics / "lightgbm_feature_importance.csv", header=["gain"])

    threshold = threshold_for(val_scores.loc[val_scores["Attack"] == BENIGN, "p_attack"].to_numpy(),
                              det["target_false_alarms_per_million"])
    flagged = test_scores["p_attack"] > threshold
    benign = test_scores["Attack"] == BENIGN
    unseen = test_scores["Attack"] == held_out
    print(f"\nP_attack threshold (from val benign): {threshold:.6f}")
    print(f"Known attacks flagged : {flagged[~benign & ~unseen].mean():.2%}")
    print(f"Unseen '{held_out}' flagged by LightGBM alone: {flagged[unseen].mean():.2%}")
    print(f"False alarms per million benign: {1e6 * flagged[benign].mean():,.0f}")
    print("\nTop 10 features (one dominating feature can be a shortcut or leak):")
    print((importance / importance.sum()).head(10).map("{:.1%}".format).to_string())
    print(f"\nDone in {(time.time() - started) / 60:.1f} min.")


if __name__ == "__main__":
    main()
