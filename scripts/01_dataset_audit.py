"""
01_dataset_audit.py

Memory-safe audit of NF-ToN-IoT-v3 dataset(s) in data/raw/.
Auto-detects .csv or .parquet files, prints schema and sample rows first,
auto-detects label/timestamp/source-IP columns, and writes a detailed
Markdown report to results/logs/audit_report.md.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml


def load_config(config_path: Path) -> dict:
    """Load experiment configuration from YAML."""
    if not config_path.exists():
        return {}
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def discover_data_files(raw_dir: Path) -> List[Path]:
    """Auto-detect .csv and .parquet files in data/raw/."""
    if not raw_dir.exists():
        return []
    files = sorted(
        [p for p in raw_dir.iterdir() if p.is_file() and p.suffix.lower() in {".csv", ".parquet"}]
    )
    return files


def iter_chunks(file_path: Path, chunk_size: int = 200_000) -> Iterable[pd.DataFrame]:
    """Yield DataFrame chunks from a CSV or Parquet file."""
    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        for chunk in pd.read_csv(file_path, chunksize=chunk_size, low_memory=False):
            yield chunk
    elif suffix == ".parquet":
        pf = pq.ParquetFile(file_path)
        for batch in pf.iter_batches(batch_size=chunk_size):
            yield batch.to_pandas()


def get_schema_and_sample(file_path: Path, n_rows: int = 5) -> Tuple[List[str], pd.DataFrame, int]:
    """Return column names, sample rows, and total row count for a single file."""
    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        sample = pd.read_csv(file_path, nrows=n_rows, low_memory=False)
        row_count = 0
        for chunk in pd.read_csv(file_path, chunksize=200_000, usecols=[sample.columns[0]], low_memory=False):
            row_count += len(chunk)
        return list(sample.columns), sample, row_count
    else:
        pf = pq.ParquetFile(file_path)
        row_count = pf.metadata.num_rows
        first_batch = next(pf.iter_batches(batch_size=n_rows), None)
        sample = first_batch.to_pandas() if first_batch is not None else pd.DataFrame()
        return list(sample.columns), sample, row_count


def detect_candidate_columns(columns: List[str]) -> Dict[str, List[str]]:
    """Auto-detect candidate columns for label/attack, timestamp, and source IP."""
    label_candidates = []
    ts_candidates = []
    src_ip_candidates = []

    for col in columns:
        cl = col.lower().strip()
        if any(k in cl for k in ["attack", "label", "class", "category", "type"]):
            label_candidates.append(col)
        if any(k in cl for k in ["timestamp", "time", "stime", "ltime"]) or cl in {"ts", "flow_start"}:
            ts_candidates.append(col)
        if any(k in cl for k in ["src_ip", "srcip", "ipv4_src_addr", "src_addr", "source_ip"]):
            src_ip_candidates.append(col)

    return {
        "label": label_candidates,
        "timestamp": ts_candidates,
        "src_ip": src_ip_candidates,
    }


def infer_timestamp_unit(min_val: float, max_val: float) -> str:
    """Infer epoch unit from numeric timestamp magnitude."""
    if np.isnan(min_val) or np.isnan(max_val):
        return "unknown (all NaN)"
    mag = max(abs(min_val), abs(max_val))
    if mag > 1e17:
        return "epoch nanoseconds (ns)"
    if mag > 1e14:
        return "epoch microseconds (us)"
    if mag > 1e11:
        return "epoch milliseconds (ms)"
    if mag > 1e8:
        return "epoch seconds (s)"
    return "relative / non-epoch numeric"


def is_benign_label(val: object) -> bool:
    """Heuristic check for benign class values."""
    s = str(val).strip().lower()
    return s in {"0", "benign", "normal", "0.0"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit NF-ToN-IoT-v3 dataset(s) in data/raw/.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment_config.yaml"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--file", type=Path, default=None, help="Optional specific file to audit")
    parser.add_argument("--chunk-size", type=int, default=500_000)
    parser.add_argument("--label-col", type=str, default=None, help="Override auto-detected label column")
    parser.add_argument("--ts-col", type=str, default=None, help="Override auto-detected timestamp column")
    parser.add_argument("--src-ip-col", type=str, default=None, help="Override auto-detected source IP column")
    args = parser.parse_args()

    cfg = load_config(args.config)
    logs_dir = Path(cfg.get("paths", {}).get("logs_dir", "results/logs"))
    logs_dir.mkdir(parents=True, exist_ok=True)
    report_path = logs_dir / "audit_report.md"

    files = [args.file] if args.file else discover_data_files(args.raw_dir)
    if not files or (args.file and not args.file.exists()):
        print(f"No .csv or .parquet files found in {args.raw_dir.resolve()}.")
        print("Place the NF-ToN-IoT-v3 dataset file(s) in data/raw/ and re-run.")
        sys.exit(0)

    print(f"Found {len(files)} file(s) in {args.raw_dir}:")
    for f in files:
        print(f"  - {f.name} ({f.stat().st_size / (1024**2):.2f} MB)")

    # 1. Inspect schemas and print columns, row counts, and sample rows first
    schemas: Dict[str, List[str]] = {}
    total_rows = 0
    first_sample = None

    for f in files:
        cols, sample, rcount = get_schema_and_sample(f)
        schemas[f.name] = cols
        total_rows += rcount
        if first_sample is None:
            first_sample = sample
        print(f"\nFile: {f.name} | Rows: {rcount:,} | Columns ({len(cols)}):")
        print(cols)

    schema_sets = [tuple(c) for c in schemas.values()]
    same_schema = len(set(schema_sets)) == 1
    if len(files) > 1:
        print(f"\nMultiple files share identical schema: {same_schema}")
        if not same_schema:
            print("WARNING: Schemas differ across files. Exiting so you can inspect.")
            sys.exit(1)

    print("\nSample rows (first 5):")
    print(first_sample.to_string())

    columns = list(schemas.values())[0]
    candidates = detect_candidate_columns(columns)
    print("\nAuto-detected candidate columns:")
    print(f"  Label/Attack candidates : {candidates['label']}")
    print(f"  Timestamp candidates    : {candidates['timestamp']}")
    print(f"  Source IP candidates    : {candidates['src_ip']}")

    label_col = args.label_col or (candidates["label"][0] if len(candidates["label"]) == 1 else None)
    ts_col = args.ts_col or (candidates["timestamp"][0] if len(candidates["timestamp"]) == 1 else None)
    src_ip_col = args.src_ip_col or (candidates["src_ip"][0] if len(candidates["src_ip"]) == 1 else None)

    if not label_col or not ts_col or not src_ip_col:
        print("\nAmbiguous or missing required columns. Please re-run with explicit flags:")
        if not label_col:
            print(f"  --label-col <one of {candidates['label'] or columns}>")
        if not ts_col:
            print(f"  --ts-col <one of {candidates['timestamp'] or columns}>")
        if not src_ip_col:
            print(f"  --src-ip-col <one of {candidates['src_ip'] or columns}>")
        sys.exit(1)

    print(f"\nUsing columns -> label: '{label_col}', timestamp: '{ts_col}', src_ip: '{src_ip_col}'")

    # 2. Chunked pass for statistics
    class_counts: Dict[str, int] = {}
    class_ts_min: Dict[str, float] = {}
    class_ts_max: Dict[str, float] = {}
    class_ips: Dict[str, Set[str]] = {}

    nan_counts: Dict[str, int] = {c: 0 for c in columns}
    inf_counts: Dict[str, int] = {c: 0 for c in columns}
    col_dtypes: Dict[str, str] = {}
    col_min: Dict[str, float] = {}
    col_max: Dict[str, float] = {}

    seen_hashes: Set[int] = set()
    duplicate_rows = 0
    processed_rows = 0

    for f in files:
        for chunk in iter_chunks(f, chunk_size=args.chunk_size):
            processed_rows += len(chunk)

            # Exact duplicate check via 64-bit row hash
            row_hashes = pd.util.hash_pandas_object(chunk, index=False).to_numpy()
            for h in row_hashes:
                h_int = int(h)
                if h_int in seen_hashes:
                    duplicate_rows += 1
                else:
                    seen_hashes.add(h_int)

            # Per-column stats
            for col in columns:
                if col not in col_dtypes:
                    col_dtypes[col] = str(chunk[col].dtype)
                nan_counts[col] += int(chunk[col].isna().sum())
                if pd.api.types.is_numeric_dtype(chunk[col]):
                    vals = chunk[col].to_numpy(dtype=np.float64, copy=False)
                    inf_mask = np.isinf(vals)
                    inf_counts[col] += int(inf_mask.sum())
                    finite_vals = vals[np.isfinite(vals)]
                    if len(finite_vals) > 0:
                        cmin = float(np.min(finite_vals))
                        cmax = float(np.max(finite_vals))
                        col_min[col] = min(col_min[col], cmin) if col in col_min else cmin
                        col_max[col] = max(col_max[col], cmax) if col in col_max else cmax

            # Per-class stats
            ts_numeric = pd.to_numeric(chunk[ts_col], errors="coerce")
            labels = chunk[label_col].astype(str)
            ips = chunk[src_ip_col].astype(str)

            grouped = pd.DataFrame({"label": labels, "ts": ts_numeric, "ip": ips}).groupby("label", sort=False)
            for lbl, grp in grouped:
                class_counts[lbl] = class_counts.get(lbl, 0) + len(grp)
                g_ts = grp["ts"].dropna()
                if len(g_ts) > 0:
                    tmin, tmax = float(g_ts.min()), float(g_ts.max())
                    class_ts_min[lbl] = min(class_ts_min[lbl], tmin) if lbl in class_ts_min else tmin
                    class_ts_max[lbl] = max(class_ts_max[lbl], tmax) if lbl in class_ts_max else tmax
                if lbl not in class_ips:
                    class_ips[lbl] = set()
                class_ips[lbl].update(grp["ip"].unique())

    # 3. Derived metrics
    benign_classes = [c for c in class_counts if is_benign_label(c)]
    attack_classes = [c for c in class_counts if not is_benign_label(c)]

    benign_ips: Set[str] = set()
    for c in benign_classes:
        benign_ips.update(class_ips.get(c, set()))

    attack_ips: Set[str] = set()
    for c in attack_classes:
        attack_ips.update(class_ips.get(c, set()))

    attack_only_ips = attack_ips - benign_ips

    benign_min_ts = min((class_ts_min[c] for c in benign_classes if c in class_ts_min), default=np.nan)
    benign_max_ts = max((class_ts_max[c] for c in benign_classes if c in class_ts_max), default=np.nan)
    attack_min_ts = min((class_ts_min[c] for c in attack_classes if c in class_ts_min), default=np.nan)
    attack_max_ts = max((class_ts_max[c] for c in attack_classes if c in class_ts_max), default=np.nan)

    overlap_start = max(benign_min_ts, attack_min_ts)
    overlap_end = min(benign_max_ts, attack_max_ts)
    has_overlap = (not np.isnan(overlap_start)) and (not np.isnan(overlap_end)) and (overlap_start <= overlap_end)
    ts_unit = infer_timestamp_unit(min(benign_min_ts, attack_min_ts), max(benign_max_ts, attack_max_ts))

    # 4. Write Markdown report
    lines: List[str] = []
    lines.append("# NF-ToN-IoT-v3 Dataset Audit Report\n")
    lines.append(f"- **Files audited:** {', '.join(f.name for f in files)}")
    if len(files) > 1:
        lines.append(f"- **Shared schema across files:** {same_schema}")
    lines.append(f"- **Total rows:** {processed_rows:,}")
    lines.append(f"- **Total columns:** {len(columns)}")
    lines.append(f"- **Label column:** `{label_col}`")
    lines.append(f"- **Timestamp column:** `{ts_col}` ({ts_unit})")
    lines.append(f"- **Source IP column:** `{src_ip_col}`")
    lines.append(f"- **Exact duplicate rows:** {duplicate_rows:,} ({(duplicate_rows / max(processed_rows, 1)) * 100:.2f}%)\n")

    lines.append("## 1. Per-Class Counts, Time Ranges & Unique Source IPs\n")
    lines.append("| Class | Count | Percentage | Min Timestamp | Max Timestamp | Unique Source IPs |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for lbl, cnt in sorted(class_counts.items(), key=lambda x: x[1], reverse=True):
        pct = (cnt / max(processed_rows, 1)) * 100
        tmin = class_ts_min.get(lbl, np.nan)
        tmax = class_ts_max.get(lbl, np.nan)
        uips = len(class_ips.get(lbl, set()))
        lines.append(f"| {lbl} | {cnt:,} | {pct:.2f}% | {tmin} | {tmax} | {uips:,} |")
    lines.append("")

    lines.append("## 2. Benign vs. Attack Time Range Overlap\n")
    lines.append(f"- **Benign time range:** `{benign_min_ts}` to `{benign_max_ts}`")
    lines.append(f"- **Attack time range:** `{attack_min_ts}` to `{attack_max_ts}`")
    if has_overlap:
        lines.append(f"- **Overlap:** Yes (`{overlap_start}` to `{overlap_end}`)\n")
    else:
        lines.append("- **Overlap:** No overlap detected.\n")

    lines.append("## 3. Source IP Leakage Check\n")
    lines.append(f"- **Unique benign source IPs:** {len(benign_ips):,}")
    lines.append(f"- **Unique attack source IPs:** {len(attack_ips):,}")
    lines.append(f"- **Attack-only source IPs (never in benign):** {len(attack_only_ips):,}")
    usable = len(attack_only_ips) < len(attack_ips) if len(attack_ips) > 0 else False
    lines.append(
        f"- **Usable as device key?** {'Partially/Yes (some overlap with benign IPs)' if usable else 'No (attack IPs are disjoint from benign IPs; using IP directly risks shortcut learning)'}\n"
    )

    lines.append("## 4. Column Dtypes, NaN/Inf Counts & Value Ranges\n")
    lines.append("| Column | Dtype | NaN/Null | Inf | Min | Max |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for col in columns:
        cmin = col_min.get(col, "N/A")
        cmax = col_max.get(col, "N/A")
        lines.append(f"| `{col}` | {col_dtypes.get(col, 'unknown')} | {nan_counts[col]:,} | {inf_counts[col]:,} | {cmin} | {cmax} |")
    lines.append("")

    lines.append("## 5. Zero-Day Holdout Recommendations\n")
    viable = [
        (lbl, class_counts[lbl], len(class_ips.get(lbl, set())))
        for lbl in attack_classes
        if class_counts[lbl] >= 1000
    ]
    if viable:
        lines.append("Attack families with at least 1,000 samples (candidates for zero-day holdout):")
        for lbl, cnt, uips in sorted(viable, key=lambda x: x[1], reverse=True):
            lines.append(f"- **{lbl}**: {cnt:,} flows across {uips:,} unique source IPs (time `{class_ts_min.get(lbl)}` to `{class_ts_max.get(lbl)}`).")
    else:
        lines.append("No attack families met the 1,000-flow threshold; review per-class counts above.")

    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nAudit report written to {report_path}")


if __name__ == "__main__":
    main()
