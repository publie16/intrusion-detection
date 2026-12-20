"""
02_preprocessing.py

Preprocesses NF-ToN-IoT-v3.csv using the audited schema:
1. Cleans NaN/inf, drops exact duplicates, sorts strictly chronologically.
2. Excludes leakage-prone columns (IPs, ports, timestamps, labels) from model features.
3. Computes strictly past-only per-source-IP window features (<= t, never > t).
4. Saves chronological splits and whole-family holdout splits to data/splits/*.parquet.
5. Saves feature_schema.json to data/processed/feature_schema.json.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import yaml

TS_COL = "FLOW_START_MILLISECONDS"
SRC_IP_COL = "IPV4_SRC_ADDR"
DST_IP_COL = "IPV4_DST_ADDR"
DST_PORT_COL = "L4_DST_PORT"
LABEL_COL = "Label"
ATTACK_COL = "Attack"

LEAKAGE_COLS = {
    "FLOW_START_MILLISECONDS",
    "FLOW_END_MILLISECONDS",
    "IPV4_SRC_ADDR",
    "L4_SRC_PORT",
    "IPV4_DST_ADDR",
    "L4_DST_PORT",
    "Label",
    "Attack",
}

METADATA_COLS = [TS_COL, SRC_IP_COL, LABEL_COL, ATTACK_COL]


def load_config(config_path: Path) -> dict:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def compute_past_window_features(df: pd.DataFrame, window_seconds_list: List[int]) -> pd.DataFrame:
    """
    Compute strictly past-only window features per source IP.
    For each row at timestamp t, only rows in (t - W_ms, t] for the same IPV4_SRC_ADDR
    are included. Rows with timestamp > t are never accessed.
    """
    df = df.sort_values(TS_COL, kind="mergesort").reset_index(drop=True)
    n = len(df)

    # Failed connection: zero response bytes OR TCP RST flag (0x04)
    is_failed = ((df["OUT_BYTES"].to_numpy() == 0) | ((df["TCP_FLAGS"].to_numpy() & 4) != 0)).astype(np.float64)
    dur_sec = np.maximum(df["FLOW_DURATION_MILLISECONDS"].to_numpy(dtype=np.float64) / 1000.0, 1e-3)
    pkt_rate = (df["IN_PKTS"].to_numpy(dtype=np.float64) + df["OUT_PKTS"].to_numpy(dtype=np.float64)) / dur_sec

    ts_arr = df[TS_COL].to_numpy(dtype=np.int64)
    dst_ip_arr = df[DST_IP_COL].to_numpy()
    dst_port_arr = df[DST_PORT_COL].to_numpy()

    # Group row indices by source IP (preserving chronological order within each group)
    ip_groups: Dict[str, np.ndarray] = {}
    for ip, idx in df.groupby(SRC_IP_COL, sort=False).indices.items():
        ip_groups[str(ip)] = np.asarray(idx, dtype=np.int64)

    new_cols: Dict[str, np.ndarray] = {}
    for w_sec in window_seconds_list:
        w_ms = int(w_sec) * 1000
        prefix = f"w{w_sec}s"

        distinct_dst_ips = np.zeros(n, dtype=np.int32)
        distinct_dst_ports = np.zeros(n, dtype=np.int32)
        flow_count = np.zeros(n, dtype=np.int32)
        failed_ratio = np.zeros(n, dtype=np.float32)
        mean_pkt_rate = np.zeros(n, dtype=np.float32)
        delta_prev = np.zeros(n, dtype=np.int32)

        for indices in ip_groups.values():
            m = len(indices)
            ip_counts: Counter = Counter()
            port_counts: Counter = Counter()
            left = 0
            prev_left = 0
            prev_right = 0
            fail_sum = 0.0
            rate_sum = 0.0

            for r_pos in range(m):
                idx_r = indices[r_pos]
                t_now = ts_arr[idx_r]
                t_win_start = t_now - w_ms
                t_prev_start = t_now - 2 * w_ms

                # Add current row idx_r (timestamp == t_now <= t_now)
                ip_counts[dst_ip_arr[idx_r]] += 1
                port_counts[dst_port_arr[idx_r]] += 1
                fail_sum += is_failed[idx_r]
                rate_sum += pkt_rate[idx_r]

                # Evict rows older than (t_now - w_ms)
                while left <= r_pos and ts_arr[indices[left]] <= t_win_start:
                    idx_l = indices[left]
                    d_ip = dst_ip_arr[idx_l]
                    ip_counts[d_ip] -= 1
                    if ip_counts[d_ip] == 0:
                        del ip_counts[d_ip]

                    d_port = dst_port_arr[idx_l]
                    port_counts[d_port] -= 1
                    if port_counts[d_port] == 0:
                        del port_counts[d_port]

                    fail_sum -= is_failed[idx_l]
                    rate_sum -= pkt_rate[idx_l]
                    left += 1

                cnt = r_pos - left + 1
                distinct_dst_ips[idx_r] = len(ip_counts)
                distinct_dst_ports[idx_r] = len(port_counts)
                flow_count[idx_r] = cnt
                failed_ratio[idx_r] = fail_sum / cnt if cnt > 0 else 0.0
                mean_pkt_rate[idx_r] = rate_sum / cnt if cnt > 0 else 0.0

                # Previous window (t_now - 2*w_ms, t_now - w_ms]
                while prev_right <= r_pos and ts_arr[indices[prev_right]] <= t_win_start:
                    prev_right += 1
                while prev_left < prev_right and ts_arr[indices[prev_left]] <= t_prev_start:
                    prev_left += 1
                prev_cnt = prev_right - prev_left
                delta_prev[idx_r] = cnt - prev_cnt

        new_cols[f"{prefix}_distinct_dst_ips"] = distinct_dst_ips
        new_cols[f"{prefix}_distinct_dst_ports"] = distinct_dst_ports
        new_cols[f"{prefix}_flow_count"] = flow_count
        new_cols[f"{prefix}_failed_connection_ratio"] = failed_ratio
        new_cols[f"{prefix}_mean_packet_rate"] = mean_pkt_rate
        new_cols[f"{prefix}_delta_vs_prev_window"] = delta_prev

    for col_name, arr in new_cols.items():
        df[col_name] = arr
    return df


def make_chronological_splits(
    df: pd.DataFrame, train_ratio: float, val_ratio: float
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split strictly by time order without shuffling."""
    n = len(df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    return df.iloc[:train_end].copy(), df.iloc[train_end:val_end].copy(), df.iloc[val_end:].copy()


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess NF-ToN-IoT-v3 and build splits.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment_config.yaml"))
    parser.add_argument("--sample-rows", type=int, default=None, help="Optional row limit for fast testing")
    args = parser.parse_args()

    cfg = load_config(args.config)
    raw_path = Path(cfg["paths"]["raw_data"])
    processed_dir = Path(cfg["paths"]["processed_data"])
    splits_dir = Path(cfg["paths"]["splits_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    window_sizes = cfg["features"]["window_sizes_seconds"]
    held_out_family = str(cfg["data"]["held_out_attack_family"])
    train_ratio = float(cfg["data"]["train_ratio"])
    val_ratio = float(cfg["data"]["val_ratio"])

    print(f"Reading {raw_path} (sample_rows={args.sample_rows})...")
    df = pd.read_csv(raw_path, nrows=args.sample_rows, low_memory=False)
    print(f"Loaded {len(df):,} rows, {len(df.columns)} columns.")

    # 1. Clean: inf -> NaN, drop NaN, drop exact duplicates, sort chronologically
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    before_dedup = len(df)
    df = df.drop_duplicates()
    print(f"Dropped {before_dedup - len(df):,} exact duplicate rows; {len(df):,} remaining.")

    df = df.sort_values(TS_COL, kind="mergesort").reset_index(drop=True)

    # 2. Compute strictly past-only window features
    print(f"Computing past-only window features for {window_sizes}s...")
    df = compute_past_window_features(df, window_sizes)

    # 3. Define model feature columns vs metadata columns
    feature_cols = [c for c in df.columns if c not in LEAKAGE_COLS]
    keep_cols = METADATA_COLS + feature_cols
    df = df[keep_cols]

    # 4a. Chronological split
    c_train, c_val, c_test = make_chronological_splits(df, train_ratio, val_ratio)
    c_train.to_parquet(splits_dir / "chrono_train.parquet", index=False)
    c_val.to_parquet(splits_dir / "chrono_val.parquet", index=False)
    c_test.to_parquet(splits_dir / "chrono_test.parquet", index=False)
    print(f"Chrono splits -> train: {len(c_train):,}, val: {len(c_val):,}, test: {len(c_test):,}")

    # 4b. Whole-family holdout split
    is_held_out = df[ATTACK_COL].astype(str) == held_out_family
    df_non_holdout = df[~is_held_out].reset_index(drop=True)
    df_holdout_only = df[is_held_out].copy()

    h_train, h_val, h_test_rest = make_chronological_splits(df_non_holdout, train_ratio, val_ratio)
    h_test = pd.concat([h_test_rest, df_holdout_only], ignore_index=True).sort_values(TS_COL, kind="mergesort")

    h_train.to_parquet(splits_dir / "holdout_train.parquet", index=False)
    h_val.to_parquet(splits_dir / "holdout_val.parquet", index=False)
    h_test.to_parquet(splits_dir / "holdout_test.parquet", index=False)
    print(
        f"Holdout splits (held_out='{held_out_family}') -> "
        f"train: {len(h_train):,}, val: {len(h_val):,}, test: {len(h_test):,} "
        f"(held_out in test: {len(df_holdout_only):,})"
    )

    # 5. Save feature_schema.json
    schema = {
        "metadata_columns": METADATA_COLS,
        "excluded_leakage_columns": sorted(LEAKAGE_COLS),
        "feature_columns": feature_cols,
        "feature_dtypes": {c: str(df[c].dtype) for c in feature_cols},
        "window_parameters": {
            "window_sizes_seconds": window_sizes,
            "failed_connection_definition": "(OUT_BYTES == 0) | ((TCP_FLAGS & 4) != 0)",
        },
        "held_out_attack_family": held_out_family,
    }
    schema_path = processed_dir / "feature_schema.json"
    schema_path.write_text(json.dumps(schema, indent=2), encoding="utf-8")
    print(f"Saved feature schema ({len(feature_cols)} features) to {schema_path}")


if __name__ == "__main__":
    main()
