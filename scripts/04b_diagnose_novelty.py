"""
04b_diagnose_novelty.py

Why does open-set detection miss the held-out family, and which method is better?

Part A (error analysis, nothing is tuned here): typical feature values of the
held-out family next to benign flows, to see whether it looks different at all.

Part B (method choice): each KNOWN attack family takes a turn as the "unseen"
one. It is removed from training, then every method must find it among
validation benign flows. Only train and val are used. Choosing a method on the
real held-out family or on the test set would invalidate the final result.

Output: results/metrics/novelty_method_comparison.csv
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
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


def sample_per_class(path: Path, columns: list, n_attack: int, n_benign: int, seed: int) -> pd.DataFrame:
    df = pd.read_parquet(path, columns=columns).sample(frac=1, random_state=seed)
    rank = df.groupby("Attack").cumcount()
    return df[rank < np.where(df["Attack"] == BENIGN, n_benign, n_attack)].reset_index(drop=True)


def part_a(splits: Path, processed: Path, features: list, held_out: str) -> None:
    shown = [f for f in features if f.startswith("w") and "s_" in f] + [
        "IN_PKTS", "OUT_PKTS", "IN_BYTES", "OUT_BYTES", "FLOW_DURATION_MILLISECONDS"]
    df = pd.read_parquet(splits / "holdout_test.parquet",
                         columns=["IPV4_SRC_ADDR", "FLOW_END_MILLISECONDS", "Attack"] + shown)
    unseen = (df["Attack"] == held_out).to_numpy()
    times, ts = df.loc[unseen, "FLOW_END_MILLISECONDS"], df["FLOW_END_MILLISECONDS"]
    period = ts.between(times.min(), times.max()).to_numpy()
    attacker = df["IPV4_SRC_ADDR"].isin(set(df.loc[unseen, "IPV4_SRC_ADDR"])).to_numpy()
    benign = (df["Attack"] == BENIGN).to_numpy()
    groups = {held_out: unseen,
              "benign_same_sources": benign & period & attacker,
              "benign_other_sources": benign & period & ~attacker,
              "benign_other_days": benign & ~period}
    print("A. Medians in the test set:")
    print(pd.DataFrame({k: df.loc[m, shown].median() for k, m in groups.items()}).round(2).to_string())
    print("flows:", {k: int(m.sum()) for k, m in groups.items()})
    predicted = pd.read_parquet(processed / "test_scores.parquet", columns=["predicted"])["predicted"]
    print(f"LightGBM calls '{held_out}':", predicted[unseen].value_counts(normalize=True).head(4).round(4).to_dict())


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose and compare novelty methods.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment_config.yaml"))
    parser.add_argument("--rows", type=int, default=50_000, help="Training rows per class")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    paths, seed = cfg["paths"], cfg["random_seed"]
    budget = cfg["detection"]["target_false_alarms_per_million"]
    splits, processed = Path(paths["splits_dir"]), Path(paths["processed_data"])
    features = json.loads((processed / "feature_schema.json").read_text(encoding="utf-8"))["feature_columns"]
    held_out = str(cfg["data"]["held_out_attack_family"])
    started = time.time()

    part_a(splits, processed, features, held_out)

    print("\nB. Known families taking turns as the unseen one (a few minutes)...", flush=True)
    train = sample_per_class(splits / "holdout_train.parquet", features + ["Attack"], args.rows, 2 * args.rows, seed)
    val = sample_per_class(splits / "holdout_val.parquet", features + ["Attack"], 20_000, 200_000, seed)
    assert held_out not in set(train["Attack"]) | set(val["Attack"]), "held-out family leaked"
    windows = [f for f in features if f.startswith("w") and "s_" in f]

    # Methods that only learn "normal" do not depend on which family is left out
    normal = train[train["Attack"] == BENIGN]
    quantile = QuantileTransformer(output_distribution="uniform", random_state=seed).fit(normal[features])
    forest = IsolationForest(n_estimators=100, max_samples=4096, random_state=seed, n_jobs=-1)
    forest.fit(quantile.transform(normal[features]))
    knn = NearestNeighbors(n_neighbors=5, algorithm="brute", n_jobs=-1)
    knn.fit(quantile.transform(normal[features].head(20_000)).astype(np.float32))
    val_q = quantile.transform(val[features]).astype(np.float32)
    benign_only = openset.NoveltyDetector(features).fit(normal)
    fixed = {
        "mahalanobis_benign_only": benign_only.score(val),
        "iforest_benign_only": -forest.score_samples(val_q),
        "knn_benign_only": knn.kneighbors(val_q)[0][:, -1],
    }

    rows = []
    is_benign = (val["Attack"] == BENIGN).to_numpy()
    for family in [f for f in sorted(train["Attack"].unique()) if f != BENIGN]:
        print(f"  {family}", flush=True)
        rest, rest_val = train[train["Attack"] != family], val[val["Attack"] != family]
        current = openset.NoveltyDetector(features).fit(rest)
        current.calibrate(rest_val)
        scores = {"mahalanobis_all_classes (now)": current.score(val), **fixed}
        for name, columns in (("lightgbm_binary", features), ("lightgbm_binary_windows", windows)):
            model = LGBMClassifier(n_estimators=100, learning_rate=0.05, min_child_samples=100,
                                   class_weight="balanced", random_state=seed, n_jobs=-1, verbose=-1)
            model.fit(rest[columns], rest["Attack"] != BENIGN)
            scores[name] = model.predict_proba(val[columns])[:, 1]
        target = (val["Attack"] == family).to_numpy()
        for name, score in scores.items():
            threshold = openset.threshold_for(score[is_benign], budget)
            rows.append({"method": name, "unseen_family": family,
                         "auroc": roc_auc_score(target[target | is_benign], score[target | is_benign]),
                         "recall": (score[target] > threshold).mean()})

    result = pd.DataFrame(rows)
    result.to_csv(Path(paths["metrics_dir"]) / "novelty_method_comparison.csv", index=False)
    for metric, title in (("auroc", "AUROC (0.5 = guessing, 1 = perfect)"),
                          ("recall", f"Recall at {budget:,} false alarms per million (threshold set on the same benign)")):
        table = result.pivot(index="unseen_family", columns="method", values=metric).T
        table.insert(0, "MEAN", table.mean(axis=1))
        print(f"\n{title}:\n{table.sort_values('MEAN', ascending=False).round(3).to_string()}")
    print(f"\nDone in {(time.time() - started) / 60:.1f} min.")


if __name__ == "__main__":
    main()
