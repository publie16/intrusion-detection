"""
test_no_future_leakage.py

Unit tests verifying:
1. Past-only window features at time <= t are completely unaffected by future rows (> t).
2. The held-out attack family is absent from holdout_train.parquet and holdout_val.parquet,
   and really present in holdout_test.parquet (so a misspelt name cannot pass).
3. No train/val flow is within 2 windows after a flow of another split.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

# Import compute_past_window_features from 02_preprocessing.py
spec = importlib.util.spec_from_file_location("prep", Path("scripts/02_preprocessing.py"))
prep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prep)


def test_no_future_window_leakage() -> None:
    """Inject synthetic future rows (> t) and verify features at <= t are identical."""
    base = pd.DataFrame(
        {
            "FLOW_END_MILLISECONDS": [1000, 10_000, 20_000, 30_000],
            "IPV4_SRC_ADDR": ["192.168.1.10"] * 4,
            "IPV4_DST_ADDR": ["10.0.0.1", "10.0.0.2", "10.0.0.1", "10.0.0.3"],
            "L4_DST_PORT": [80, 443, 80, 22],
            "OUT_BYTES": [100, 0, 200, 0],
            "TCP_FLAGS": [16, 4, 16, 4],
            "FLOW_DURATION_MILLISECONDS": [100, 50, 200, 10],
            "IN_PKTS": [5, 1, 10, 2],
            "OUT_PKTS": [5, 0, 10, 0],
        }
    )

    future = pd.DataFrame(
        {
            "FLOW_END_MILLISECONDS": [35_000, 40_000, 50_000],
            "IPV4_SRC_ADDR": ["192.168.1.10"] * 3,
            "IPV4_DST_ADDR": ["10.0.0.99", "10.0.0.98", "10.0.0.97"],
            "L4_DST_PORT": [9999, 8888, 7777],
            "OUT_BYTES": [0, 0, 0],
            "TCP_FLAGS": [4, 4, 4],
            "FLOW_DURATION_MILLISECONDS": [1, 1, 1],
            "IN_PKTS": [1000, 1000, 1000],
            "OUT_PKTS": [0, 0, 0],
        }
    )

    res_base = prep.compute_past_window_features(base.copy(), [60])
    res_with_future = prep.compute_past_window_features(pd.concat([base, future], ignore_index=True), [60])

    win_cols = [c for c in res_base.columns if c.startswith("w60s_")]
    pd.testing.assert_frame_equal(
        res_base[win_cols].reset_index(drop=True),
        res_with_future.iloc[: len(base)][win_cols].reset_index(drop=True),
    )
    print("PASS: No future leakage in window features.")


def test_holdout_isolation() -> None:
    """Verify held-out attack family is absent from holdout_train and holdout_val."""
    with Path("configs/experiment_config.yaml").open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    held_out = str(cfg["data"]["held_out_attack_family"])
    splits_dir = Path(cfg["paths"]["splits_dir"])

    for split_name in ["holdout_train.parquet", "holdout_val.parquet"]:
        df_split = pd.read_parquet(splits_dir / split_name, columns=["Attack"])
        assert held_out not in set(df_split["Attack"].astype(str).unique()), (
            f"LEAKAGE: Held-out family '{held_out}' found in {split_name}!"
        )
    df_test = pd.read_parquet(splits_dir / "holdout_test.parquet", columns=["Attack"])
    assert held_out in set(df_test["Attack"].astype(str).unique()), f"'{held_out}' is missing from the test split!"
    print(f"PASS: Held-out family '{held_out}' is only in holdout_test.")


def test_gap_between_splits() -> None:
    """After every change of split there must be a gap of at least 2 windows."""
    with Path("configs/experiment_config.yaml").open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    gap_ms = 2 * max(cfg["features"]["window_sizes_seconds"]) * 1000
    splits_dir = Path(cfg["paths"]["splits_dir"])
    parts = [
        pd.read_parquet(splits_dir / f"holdout_{name}.parquet", columns=["FLOW_END_MILLISECONDS"]).assign(split=i)
        for i, name in enumerate(["train", "val", "test"])
    ]
    df = pd.concat(parts).sort_values("FLOW_END_MILLISECONDS", kind="mergesort")
    changed = df["split"].to_numpy()[1:] != df["split"].to_numpy()[:-1]
    gaps = np.diff(df["FLOW_END_MILLISECONDS"].to_numpy())[changed]
    assert gaps.min() >= gap_ms, f"Only {gaps.min()} ms between two splits, need {gap_ms}"
    print(f"PASS: Smallest gap between splits is {gaps.min() / 1000:.0f} s.")


if __name__ == "__main__":
    test_no_future_window_leakage()
    test_holdout_isolation()
    test_gap_between_splits()
