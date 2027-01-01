"""
02_preprocessing.py

Builds past-only window features and the train / val / test splits.
Works in chunks, so the full 27.5M-row dataset fits on a 16 GB laptop.

Why not one plain chronological 70/15/15 cut?
The audit shows that every attack family runs in its own, non-overlapping time
block (scanning first, mitm last). One global cut would leave late families out
of training and early families out of the test set. So we split per EPISODE
(= one family's time block plus the benign traffic around it):
  - known families: inside each episode, first part train, then val, then test,
    always in time order; benign flows are cut at the same moments;
  - held-out family: its WHOLE episode (attack and benign) goes to test;
  - purge: flows within 2 windows after a cut are dropped, so that no window
    feature can look back into a different split.
Limitation to report in the paper: training data from a late episode is newer
than test data from an early episode.

Window features use FLOW_END time: a flow's bytes, flags and duration are only
known once it has ended, so ordering by start time would leak up to 120 s.

Ambiguous flows: 01b_label_audit.py showed millions of port-scan probes labelled
Benign (same source, destination and packet as flows labelled scanning). A flow
labelled Benign counts as ambiguous if it is TCP, its sender never completed the
handshake, and the sender contacted >= probe_min_ports ports in the window. They
are never relabelled: train and val drop them, test keeps them with ambiguous=1
so that results can be reported with and without them.

Two modes:
  (default)        config's held-out family only in test -> holdout_*.parquet
  --all-families   every family in all splits, for 05_leave_one_family_out.py,
                   which leaves out one family (and its episode) at a time
                   -> all_*.parquet, feature_schema_all.json
Also written: results/metrics/<mode>_split_counts.csv
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

START_COL = "FLOW_START_MILLISECONDS"
TS_COL = "FLOW_END_MILLISECONDS"
SRC_IP_COL = "IPV4_SRC_ADDR"
DST_IP_COL = "IPV4_DST_ADDR"
DST_PORT_COL = "L4_DST_PORT"
LABEL_COL = "Label"
ATTACK_COL = "Attack"
BENIGN = "Benign"

METADATA_COLS = [START_COL, TS_COL, SRC_IP_COL, LABEL_COL, ATTACK_COL]
EXTRA_COLS = ["episode", "ambiguous"]  # added by this script, never model features
# Never model features. DNS_QUERY_ID is a random id, so it can only be memorised.
LEAKAGE_COLS = METADATA_COLS + ["L4_SRC_PORT", DST_IP_COL, DST_PORT_COL, "DNS_QUERY_ID"]
# Needed to compute the window features
WINDOW_INPUTS = ["OUT_BYTES", "TCP_FLAGS", "FLOW_DURATION_MILLISECONDS", "IN_PKTS", "OUT_PKTS"]
PROBE_INPUTS = ["PROTOCOL", "CLIENT_TCP_FLAGS"]  # needed to recognise port probes

SPLITS = ["train", "val", "test"]
DROPPED = -1


def count_distinct_in_window(values: np.ndarray, left: np.ndarray) -> np.ndarray:
    """Distinct values in rows left[i]..i, for every i (left never decreases)."""
    vals, lefts = values.tolist(), left.tolist()
    counts: Dict[int, int] = {}
    out = np.empty(len(vals), dtype=np.int32)
    start = 0
    for i, v in enumerate(vals):
        counts[v] = counts.get(v, 0) + 1
        while start < lefts[i]:
            old = vals[start]
            if counts[old] == 1:
                del counts[old]
            else:
                counts[old] -= 1
            start += 1
        out[i] = len(counts)
    return out


def compute_past_window_features(df: pd.DataFrame, window_seconds_list: List[int]) -> pd.DataFrame:
    """
    Per source IP, for a flow that ended at t: use only flows that ended in (t - W, t].
    Returns df sorted by end time with the new columns added.
    """
    if not df[TS_COL].is_monotonic_increasing:  # already sorted: avoid a second copy in RAM
        df = df.sort_values(TS_COL, kind="mergesort").reset_index(drop=True)
    n = len(df)

    # Failed connection: no response bytes, or a TCP reset (0x04)
    failed = (df["OUT_BYTES"].to_numpy() == 0) | ((df["TCP_FLAGS"].to_numpy().astype(np.int64) & 4) != 0)
    seconds = np.maximum(df["FLOW_DURATION_MILLISECONDS"].to_numpy(dtype=np.float64) / 1000.0, 1e-3)
    rate = (df["IN_PKTS"].to_numpy(dtype=np.float64) + df["OUT_PKTS"].to_numpy(dtype=np.float64)) / seconds
    ts = df[TS_COL].to_numpy(dtype=np.int64)
    dst_ip = pd.factorize(df[DST_IP_COL])[0]
    dst_port = df[DST_PORT_COL].to_numpy()
    groups = [np.sort(idx) for idx in df.groupby(SRC_IP_COL, sort=False).indices.values()]

    for w_sec in window_seconds_list:
        w = int(w_sec) * 1000
        ips, ports, count, delta = (np.zeros(n, dtype=np.int32) for _ in range(4))
        fail_ratio, mean_rate = (np.zeros(n, dtype=np.float32) for _ in range(2))

        for idx in groups:
            t = ts[idx]
            pos = np.arange(len(idx))
            left = np.searchsorted(t, t - w, side="right")           # first row inside the window
            prev_left = np.searchsorted(t, t - 2 * w, side="right")  # first row of the window before it
            cnt = pos - left + 1
            fail_cum = np.concatenate([[0.0], np.cumsum(failed[idx], dtype=np.float64)])
            rate_cum = np.concatenate([[0.0], np.cumsum(rate[idx])])

            count[idx] = cnt
            delta[idx] = cnt - (left - prev_left)
            fail_ratio[idx] = (fail_cum[pos + 1] - fail_cum[left]) / cnt
            mean_rate[idx] = (rate_cum[pos + 1] - rate_cum[left]) / cnt
            ips[idx] = count_distinct_in_window(dst_ip[idx], left)
            ports[idx] = count_distinct_in_window(dst_port[idx], left)

        prefix = f"w{w_sec}s"
        df[f"{prefix}_distinct_dst_ips"] = ips
        df[f"{prefix}_distinct_dst_ports"] = ports
        df[f"{prefix}_flow_count"] = count
        df[f"{prefix}_failed_connection_ratio"] = fail_ratio
        df[f"{prefix}_mean_packet_rate"] = mean_rate
        df[f"{prefix}_delta_vs_prev_window"] = delta
    return df


def plan_segments(ts: np.ndarray, attack: np.ndarray, names: List[str], held_out: str,
                  train_ratio: float, val_ratio: float) -> List[Tuple[int, int, str, int]]:
    """
    Return consecutive segments (start, end, episode family, split number) covering all time.
    With held_out="" no family is held out. attack holds a small integer per flow: its position in names.
    """
    families = [f for f in names if f != BENIGN]
    if held_out and held_out not in families:
        raise SystemExit(f"held_out_attack_family '{held_out}' is not in the data. Families: {families}")

    times = {f: ts[attack == names.index(f)] for f in families}  # ts is sorted, so these are too
    spans = sorted((int(t[0]), int(t[-1]), f) for f, t in times.items())
    for (_, end_a, a), (start_b, _, b) in zip(spans, spans[1:]):
        if start_b <= end_a:
            raise SystemExit(f"Families '{a}' and '{b}' overlap in time; per-episode splitting is not valid here.")

    # Episode borders: halfway between one family's last flow and the next one's first
    borders = [int(ts.min())] + [(a[1] + b[0]) // 2 for a, b in zip(spans, spans[1:])] + [int(ts.max()) + 1]
    segments = []
    for (_, _, family), start, end in zip(spans, borders, borders[1:]):
        if family == held_out:
            segments.append((start, end, family, 2))
            continue
        family_ts = times[family]
        cut1 = int(family_ts[int(len(family_ts) * train_ratio)])
        cut2 = int(family_ts[int(len(family_ts) * (train_ratio + val_ratio))])
        segments += [(start, cut1, family, 0), (cut1, cut2, family, 1), (cut2, end, family, 2)]
    return segments


def assign_splits(ts: np.ndarray, segments: List[Tuple[int, int, str, int]], purge_ms: int) -> np.ndarray:
    """Split number per flow; DROPPED for flows too close after a change of split."""
    split = np.full(len(ts), DROPPED, dtype=np.int8)
    previous = None
    for start, end, _, number in segments:
        first = start if previous in (None, number) else start + purge_ms
        split[(ts >= first) & (ts < end)] = number
        previous = number
    return split


def read_raw(raw_path: Path, store_path: Path, chunk_rows: int):
    """Read the CSV in chunks. Model features go to a float32 file on disk, the rest stays in RAM."""
    columns = list(pd.read_csv(raw_path, nrows=0).columns)
    flow_features = [c for c in columns if c not in LEAKAGE_COLS]
    light_parts, hash_parts = [], []
    codes: Dict[str, Dict[str, int]] = {SRC_IP_COL: {}, DST_IP_COL: {}}
    total = 0

    with store_path.open("wb") as store:
        for chunk in pd.read_csv(raw_path, chunksize=chunk_rows):
            numeric = chunk[flow_features].to_numpy(dtype=np.float32)
            bad = ~np.isfinite(numeric).all(axis=1) | chunk[LEAKAGE_COLS].isna().any(axis=1).to_numpy()
            if bad.any():
                chunk, numeric = chunk[~bad], numeric[~bad]
            numeric.tofile(store)
            hash_parts.append(pd.util.hash_pandas_object(chunk, index=False).to_numpy())

            light = pd.DataFrame({START_COL: chunk[START_COL].to_numpy(np.int64),
                                  TS_COL: chunk[TS_COL].to_numpy(np.int64)})
            for col, mapping in codes.items():  # IP strings -> small integers
                local, uniques = pd.factorize(chunk[col])
                light[col] = np.array([mapping.setdefault(u, len(mapping)) for u in uniques], dtype=np.int32)[local]
            for col in [DST_PORT_COL, LABEL_COL] + WINDOW_INPUTS + PROBE_INPUTS:
                light[col] = chunk[col].to_numpy(np.int32)
            light[ATTACK_COL] = chunk[ATTACK_COL].astype(str).to_numpy(dtype=object)
            light[ATTACK_COL] = light[ATTACK_COL].astype("category")
            light_parts.append(light)
            total += len(chunk)
            print(f"  read {total:,} rows", flush=True)

    attack = pd.api.types.union_categoricals([p[ATTACK_COL] for p in light_parts])
    light = pd.concat([p.drop(columns=ATTACK_COL) for p in light_parts], ignore_index=True)
    light[ATTACK_COL] = attack
    light["row"] = np.arange(total, dtype=np.int32)  # position in the on-disk store
    duplicated = pd.Series(np.concatenate(hash_parts)).duplicated().to_numpy()
    return light, duplicated, flow_features, np.array(list(codes[SRC_IP_COL]), dtype=object)


def write_split(path: Path, part: pd.DataFrame, store: np.ndarray, flow_features: List[str],
                window_features: List[str], source_ips: np.ndarray, rows_per_group: int = 250_000) -> None:
    """Write one split, in time order, a few rows at a time."""
    writer = None
    for start in range(0, len(part), rows_per_group):
        p = part.iloc[start:start + rows_per_group]
        out = pd.DataFrame({
            START_COL: p[START_COL].to_numpy(), TS_COL: p[TS_COL].to_numpy(),
            SRC_IP_COL: source_ips[p[SRC_IP_COL].to_numpy()],
            LABEL_COL: p[LABEL_COL].to_numpy(), ATTACK_COL: p[ATTACK_COL].astype(str).to_numpy(dtype=object),
            "episode": p["episode"].astype(str).to_numpy(dtype=object), "ambiguous": p["ambiguous"].to_numpy(),
        })
        flows = pd.DataFrame(store[p["row"].to_numpy()], columns=flow_features)
        windows = p[window_features].astype(np.float32).reset_index(drop=True)
        table = pa.Table.from_pandas(pd.concat([out, flows, windows], axis=1), preserve_index=False)
        writer = writer or pq.ParquetWriter(path, table.schema)
        writer.write_table(table.cast(writer.schema))
    writer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess NF-ToN-IoT-v3 and build splits.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment_config.yaml"))
    parser.add_argument("--chunk-rows", type=int, default=1_000_000)
    parser.add_argument("--all-families", action="store_true", help="No held-out family; writes all_*.parquet")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    data_cfg, paths = cfg["data"], cfg["paths"]
    processed, splits_dir, metrics = (Path(paths[k]) for k in ("processed_data", "splits_dir", "metrics_dir"))
    for folder in (processed, splits_dir, metrics):
        folder.mkdir(parents=True, exist_ok=True)
    windows = cfg["features"]["window_sizes_seconds"]
    held_out = "" if args.all_families else str(data_cfg["held_out_attack_family"])
    prefix = "all" if args.all_families else "holdout"
    started = time.time()

    print("[1/4] Reading the CSV in chunks...")
    store_path = processed / "flow_features.tmp"
    light, duplicated, flow_features, source_ips = read_raw(Path(paths["raw_data"]), store_path, args.chunk_rows)
    store = np.memmap(store_path, dtype=np.float32, mode="r", shape=(len(light), len(flow_features)))
    light.drop(index=np.flatnonzero(duplicated), inplace=True)
    light.sort_values(TS_COL, kind="mergesort", inplace=True, ignore_index=True)
    print(f"Dropped {int(duplicated.sum()):,} exact duplicates; {len(light):,} flows left.")

    print(f"[2/4] Window features for {windows} s (several minutes on the full data)...", flush=True)
    light = compute_past_window_features(light, windows)
    client_flags = light["CLIENT_TCP_FLAGS"]
    no_handshake = (light["PROTOCOL"] == 6) & (client_flags & 2 != 0) & (client_flags & 16 == 0)  # SYN, never ACK
    many_ports = light[f"w{min(windows)}s_distinct_dst_ports"] >= data_cfg["probe_min_ports"]
    light["ambiguous"] = ((light[LABEL_COL] == 0) & no_handshake & many_ports).astype(np.int8)
    light.drop(columns=WINDOW_INPUTS + PROBE_INPUTS + [DST_IP_COL, DST_PORT_COL], inplace=True)
    window_features = [c for c in light.columns if c.startswith("w") and "s_" in c]

    print("[3/4] Splitting per episode...")
    ts, attack = light[TS_COL].to_numpy(), light[ATTACK_COL].cat.codes.to_numpy()
    families = list(light[ATTACK_COL].cat.categories)
    segments = plan_segments(ts, attack, families, held_out, data_cfg["train_ratio"], data_cfg["val_ratio"])
    light["split"] = assign_splits(ts, segments, purge_ms=2 * max(windows) * 1000)
    episodes = sorted({f for _, _, f, _ in segments})
    codes = np.zeros(len(light), dtype=np.int8)
    for start, end, family, _ in segments:
        codes[(ts >= start) & (ts < end)] = episodes.index(family)
    light["episode"] = pd.Categorical.from_codes(codes, episodes)
    ambiguous = light["ambiguous"] == 1
    by_episode = pd.DataFrame({"benign": (light[LABEL_COL] == 0).groupby(light["episode"], observed=True).sum(),
                               "ambiguous": ambiguous.groupby(light["episode"], observed=True).sum()})
    print(f"Ambiguous 'Benign' flows per episode:\n{by_episode.to_string()}")
    by_episode.to_csv(metrics / "ambiguous_flows.csv")
    print(f"Purged {int((light['split'] == DROPPED).sum()):,} flows next to split borders.")

    light.loc[ambiguous & light["split"].isin([0, 1]), "split"] = DROPPED

    # Training only: cap the huge classes. Val and test keep their natural class mix.
    rng, cap = np.random.default_rng(cfg["random_seed"]), data_cfg["train_max_rows_per_class"]
    for code in range(len(families)):
        idx = np.flatnonzero((light["split"].to_numpy() == 0) & (attack == code))
        if len(idx) > cap:
            light.iloc[rng.choice(idx, len(idx) - cap, replace=False), light.columns.get_loc("split")] = DROPPED

    split = light["split"].to_numpy()
    counts = pd.DataFrame({name: np.bincount(attack[split == number], minlength=len(families))
                           for number, name in enumerate(SPLITS)}, index=pd.Index(families, name="Attack"))
    print(counts.to_string())
    counts.to_csv(metrics / f"{prefix}_split_counts.csv")
    if held_out and counts.loc[held_out, ["train", "val"]].sum() != 0:
        raise SystemExit("LEAKAGE: held-out family found in train or val.")
    if (counts.drop(index=held_out, errors="ignore") == 0).any().any():
        raise SystemExit("A known family is missing from a split; see the table above.")

    print("[4/4] Writing parquet files...", flush=True)
    for number, name in enumerate(SPLITS):
        write_split(splits_dir / f"{prefix}_{name}.parquet", light[light["split"] == number],
                    store, flow_features, window_features, source_ips)

    schema = {
        "metadata_columns": METADATA_COLS + EXTRA_COLS,
        "excluded_columns": LEAKAGE_COLS,
        "feature_columns": flow_features + window_features,
        "window_time_column": TS_COL,
        "window_sizes_seconds": windows,
        "failed_connection_definition": "(OUT_BYTES == 0) | ((TCP_FLAGS & 4) != 0)",
        "held_out_attack_family": held_out,
        "segments": [dict(zip(("start_ms", "end_ms", "episode", "split"), (a, b, f, SPLITS[s])))
                     for a, b, f, s in segments],
    }
    (processed / ("feature_schema_all.json" if args.all_families else "feature_schema.json")).write_text(json.dumps(schema, indent=2), encoding="utf-8")

    store._mmap.close()  # Windows cannot delete a file that is still open
    store_path.unlink()
    print(f"Done in {(time.time() - started) / 60:.1f} min. {len(schema['feature_columns'])} features.")


if __name__ == "__main__":
    main()
