"""
05_leave_one_family_out.py

Main zero-day evaluation: every attack family takes one turn as the unseen attack.
For each family, its whole episode is removed from train and val (attack AND
benign, because benign window features there are shaped by the attack). Methods
are trained on the rest, thresholds come from validation benign flows, and the
family is then searched for among TEST benign flows.

All methods and settings are fixed in advance and all are reported, so nothing
is picked by looking at test results. Ambiguous flows (see 02_preprocessing.py)
are left out of the false-alarm rate and shown in their own column.

Needs: python scripts/02_preprocessing.py --all-families
Outputs: results/metrics/lofo_results.csv, results/metrics/lofo_summary.csv
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml
from lightgbm import LGBMClassifier
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import QuantileTransformer

spec = importlib.util.spec_from_file_location("openset", Path(__file__).with_name("04_open_set_detection.py"))
openset = importlib.util.module_from_spec(spec)
spec.loader.exec_module(openset)
BENIGN = openset.BENIGN


def load_sample(path: Path, features: list, rng, per_attack: int, per_benign_episode: int) -> pd.DataFrame:
    """Random rows per (class, episode, ambiguous) group, read without loading the whole file."""
    keys = pd.read_parquet(path, columns=["Attack", "episode", "ambiguous"])
    chosen = np.zeros(len(keys), dtype=bool)
    for (attack, _, _), idx in keys.groupby(["Attack", "episode", "ambiguous"]).indices.items():
        limit = per_benign_episode if attack == BENIGN else per_attack
        chosen[idx if len(idx) <= limit else rng.choice(idx, limit, replace=False)] = True
    # How many real flows each sampled flow stands for
    size = keys.groupby(["Attack", "episode", "ambiguous"])["ambiguous"].transform("size")
    parts, offset = [], 0
    for batch in pq.ParquetFile(path).iter_batches(250_000, columns=features):
        mask = chosen[offset:offset + len(batch)]
        parts.append(batch.to_pandas()[mask])
        offset += len(batch)
    df = pd.concat([keys[chosen].reset_index(drop=True), pd.concat(parts, ignore_index=True)], axis=1)
    taken = df.groupby(["Attack", "episode", "ambiguous"])["ambiguous"].transform("size")
    df["weight"] = size[chosen].to_numpy() / taken.to_numpy()
    return df


def weighted_threshold(scores: np.ndarray, weights: np.ndarray, alarms_per_million: float) -> float:
    """Lowest threshold t where 'score > t' stays within the allowed share of (weighted) benign flows."""
    order = np.argsort(-scores)
    ranked, share = scores[order], np.cumsum(weights[order]) / weights.sum()
    first_over = min(int(np.searchsorted(share, alarms_per_million / 1e6, side="right")), len(ranked) - 1)
    return float(ranked[first_over])


def score_all(train: pd.DataFrame, frames: list, features: list, seed: int) -> list:
    """Fit every method on train; return one {method: scores} dict per frame."""
    benign = train[train["Attack"] == BENIGN]
    quantile = QuantileTransformer(output_distribution="uniform", random_state=seed).fit(benign[features])

    def scaled(df):
        return quantile.transform(df[features]).astype(np.float32)

    knn = NearestNeighbors(n_neighbors=5, algorithm="brute", n_jobs=-1)
    knn.fit(scaled(benign.sample(min(20_000, len(benign)), random_state=seed)))
    forest = IsolationForest(n_estimators=100, max_samples=4096, random_state=seed, n_jobs=-1).fit(scaled(benign))
    mahalanobis = openset.NoveltyDetector(features).fit(benign)
    booster = LGBMClassifier(n_estimators=150, learning_rate=0.05, min_child_samples=100, class_weight="balanced",
                             random_state=seed, n_jobs=-1, verbose=-1)
    booster.fit(train[features], train["Attack"] != BENIGN)
    return [{"lightgbm_binary": booster.predict_proba(df[features])[:, 1],
             "knn_benign": knn.kneighbors(scaled(df))[0][:, -1],
             "iforest_benign": -forest.score_samples(scaled(df)),
             "mahalanobis_benign": mahalanobis.score(df)} for df in frames]


def main() -> None:
    parser = argparse.ArgumentParser(description="Leave-one-attack-family-out evaluation.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment_config.yaml"))
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    paths, seed = cfg["paths"], cfg["random_seed"]
    splits, metrics = Path(paths["splits_dir"]), Path(paths["metrics_dir"])
    schema_path = Path(paths["processed_data"]) / "feature_schema_all.json"
    if not schema_path.exists():
        raise SystemExit("Run first: python scripts/02_preprocessing.py --all-families")
    features = json.loads(schema_path.read_text(encoding="utf-8"))["feature_columns"]
    target = cfg["detection"]["target_false_alarms_per_million"]
    budgets = sorted({target, 10 * target})  # a strict and a relaxed alarm budget
    rng, started = np.random.default_rng(seed), time.time()

    print("Loading samples...", flush=True)
    train = load_sample(splits / "all_train.parquet", features, rng, 50_000, 30_000)
    val = load_sample(splits / "all_val.parquet", features, rng, 1, 40_000)
    val = val[val["Attack"] == BENIGN]  # validation only sets thresholds
    test = load_sample(splits / "all_test.parquet", features, rng, 20_000, 40_000)
    if train["ambiguous"].any() or val["ambiguous"].any():
        raise SystemExit("Ambiguous flows in train or val; rerun 02_preprocessing.py --all-families")
    print(f"train {len(train):,}, val benign {len(val):,}, test {len(test):,} flows")

    rows = []
    for family in sorted(set(train["Attack"]) - {BENIGN}):
        print(f"  unseen: {family}", flush=True)
        fit, limit = train[train["episode"] != family], val[val["episode"] != family]
        assert family not in set(fit["Attack"]), "unseen family in training data"
        val_scores, test_scores = score_all(fit, [limit, test], features, seed)

        unseen = (test["Attack"] == family).to_numpy()
        ambiguous = (test["ambiguous"] == 1).to_numpy()
        benign = (test["Attack"] == BENIGN).to_numpy() & ~ambiguous
        known = ~unseen & (test["Attack"] != BENIGN).to_numpy()
        weight = test["weight"].to_numpy()

        def share(flag, mask):
            return np.average(flag[mask], weights=weight[mask]) if mask.any() else np.nan

        for budget in budgets:
            def flagged(name, alarms):
                return test_scores[name] > weighted_threshold(val_scores[name], limit["weight"].to_numpy(), alarms)

            flags = {name: flagged(name, budget) for name in test_scores}
            flags["lightgbm_or_knn"] = flagged("lightgbm_binary", budget / 2) | flagged("knn_benign", budget / 2)
            for name, flag in flags.items():
                both = benign | unseen
                rows.append({
                    "method": name, "unseen_family": family, "alarm_budget_per_million": budget,
                    "auroc": roc_auc_score(unseen[both], test_scores[name][both], sample_weight=weight[both])
                    if name in test_scores else np.nan,
                    "unseen_recall": share(flag, unseen), "known_recall": share(flag, known),
                    "false_alarms_per_million": 1e6 * share(flag, benign),
                    "ambiguous_flagged": share(flag, ambiguous)})

    result = pd.DataFrame(rows)
    result.to_csv(metrics / "lofo_results.csv", index=False)
    summary = result.groupby(["alarm_budget_per_million", "method"]).mean(numeric_only=True)
    summary.to_csv(metrics / "lofo_summary.csv")

    strict = result[result["alarm_budget_per_million"] == budgets[0]]
    print("\nAUROC on TEST, per unseen family (0.5 = guessing):")
    print(strict.pivot(index="method", columns="unseen_family", values="auroc").dropna().round(3).to_string())
    for budget in budgets:
        part = result[result["alarm_budget_per_million"] == budget]
        print(f"\nUnseen recall on TEST, threshold aimed at {budget:,} false alarms per million:")
        print(part.pivot(index="method", columns="unseen_family", values="unseen_recall").round(3).to_string())
    print("\nAverage over families:")
    print(summary.round(3).to_string())
    print(f"\nDone in {(time.time() - started) / 60:.1f} min.")


if __name__ == "__main__":
    main()
