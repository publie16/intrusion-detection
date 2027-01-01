"""
00_setup_dataset.py

Puts NF-ToN-IoT-v3 where the pipeline expects it (paths.raw_data in the config,
i.e. data/raw/NF-ToN-IoT-v3.csv) and checks that it is the right, complete file.

1. Download the dataset in a browser (open access, no sign-in):
   https://rdm.uq.edu.au/files/343e2e8c-6e6e-4a0c-813d-a46acea1b7f4
2. python scripts/00_setup_dataset.py --source "C:/Users/me/Downloads/<file>"
   (.zip, .csv and .parquet all work; the original download is left untouched)

Run it without --source to only re-check the file already in data/raw/.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import zipfile
from collections import Counter
from pathlib import Path

import pandas as pd
import yaml

# Columns that 01_dataset_audit.py / 02_preprocessing.py depend on.
REQUIRED_COLS = [
    "FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS",
    "IPV4_SRC_ADDR", "L4_SRC_PORT", "IPV4_DST_ADDR", "L4_DST_PORT",
    "IN_PKTS", "OUT_PKTS", "OUT_BYTES", "TCP_FLAGS",
    "FLOW_DURATION_MILLISECONDS", "Label", "Attack",
]
EXPECTED_N_COLS = 55

# Class counts published at https://staff.itee.uq.edu.au/marius/NIDS_datasets/
# (compared case-insensitively, because the page and the file may differ in case).
PUBLISHED_COUNTS = {
    "benign": 16_792_214, "ddos": 4_141_256, "xss": 2_834_435,
    "password": 1_594_777, "scanning": 1_358_977, "injection": 381_777,
    "dos": 203_456, "backdoor": 203_384, "mitm": 6_013, "ransomware": 3_971,
}


def require_free_space(folder: Path, needed_bytes: int) -> None:
    free = shutil.disk_usage(folder).free
    if free < needed_bytes * 1.05:
        sys.exit(f"Not enough disk space: need ~{needed_bytes / 1e9:.1f} GB, have {free / 1e9:.1f} GB free.")


def pick_csv_in_zip(zf: zipfile.ZipFile) -> zipfile.ZipInfo:
    """Return the dataset CSV: prefer names containing 'ton', then the largest."""
    csvs = [i for i in zf.infolist() if i.filename.lower().endswith(".csv") and "__MACOSX" not in i.filename]
    if not csvs:
        sys.exit(f"No .csv inside the zip. It contains: {[i.filename for i in zf.infolist()]}")
    named = [i for i in csvs if "ton" in Path(i.filename).name.lower()]
    return max(named or csvs, key=lambda i: i.file_size)


def install(source: Path, target: Path) -> None:
    """Copy / extract / convert source to target. Uses a .part file so a crash never leaves half a CSV."""
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    suffix = source.suffix.lower()
    print(f"Installing {source.name} -> {target} (this can take several minutes)...")

    try:
        if suffix == ".zip":
            with zipfile.ZipFile(source) as zf:
                member = pick_csv_in_zip(zf)
                print(f"  using '{member.filename}' ({member.file_size / 1e9:.2f} GB uncompressed)")
                require_free_space(target.parent, member.file_size)
                with zf.open(member) as src, part.open("wb") as dst:
                    shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)
        elif suffix == ".csv":
            require_free_space(target.parent, source.stat().st_size)
            shutil.copyfile(source, part)
        elif suffix == ".parquet":
            import pyarrow.csv as pacsv
            import pyarrow.parquet as pq

            pf = pq.ParquetFile(source)
            with pacsv.CSVWriter(part, pf.schema_arrow) as writer:
                for batch in pf.iter_batches(batch_size=200_000):
                    writer.write_batch(batch)
        else:
            sys.exit(f"Unsupported file type '{suffix}'. Use the .zip, .csv or .parquet download.")
        os.replace(part, target)
    finally:
        part.unlink(missing_ok=True)


def verify(target: Path, held_out: str) -> bool:
    """Check schema, row/class counts and the held-out label. Returns True if all checks pass."""
    ok = True
    print(f"\nChecking {target} ({target.stat().st_size / 1e9:.2f} GB)")

    columns = list(pd.read_csv(target, nrows=0).columns)
    print(f"Schema ({len(columns)} columns):\n  {columns}")
    missing = [c for c in REQUIRED_COLS if c not in columns]
    if missing:
        print(f"FAIL: missing columns {missing}. This is probably not the v3 dataset (v1/v2 have no timestamps).")
        return False
    if len(columns) != EXPECTED_N_COLS:
        print(f"WARNING: expected {EXPECTED_N_COLS} columns, found {len(columns)}.")

    counts: Counter = Counter()
    ts_min, ts_max = float("inf"), float("-inf")
    for chunk in pd.read_csv(target, usecols=["FLOW_START_MILLISECONDS", "Attack"], chunksize=1_000_000):
        counts.update(chunk["Attack"].astype(str).value_counts().to_dict())
        ts_min = min(ts_min, chunk["FLOW_START_MILLISECONDS"].min())
        ts_max = max(ts_max, chunk["FLOW_START_MILLISECONDS"].max())

    print(f"\n{'Attack label':<14}{'rows':>14}{'published':>14}")
    for label, n in counts.most_common():
        print(f"{label:<14}{n:>14,}{PUBLISHED_COUNTS.get(label.lower(), 0):>14,}")
    print(f"{'TOTAL':<14}{sum(counts.values()):>14,}{sum(PUBLISHED_COUNTS.values()):>14,}")
    print(f"Time range: {pd.to_datetime(ts_min, unit='ms')} to {pd.to_datetime(ts_max, unit='ms')} (UTC)")

    found = Counter()
    for label, n in counts.items():
        found[label.lower()] += n
    if dict(found) != PUBLISHED_COUNTS:
        print("FAIL: counts differ from the published ones (truncated download, a sample, or another version).")
        ok = False

    # 02_preprocessing.py compares this label exactly. A case mismatch would
    # silently give an EMPTY holdout and leak the family into training.
    if held_out not in counts:
        print(f"FAIL: held_out_attack_family '{held_out}' is not an exact label. Labels: {sorted(counts)}")
        ok = False
    else:
        print(f"Held-out family '{held_out}': {counts[held_out]:,} rows, exact label match.")
    return ok


def main() -> None:
    parser = argparse.ArgumentParser(description="Install and verify NF-ToN-IoT-v3 in data/raw/.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment_config.yaml"))
    parser.add_argument("--source", type=Path, default=None, help="Downloaded .zip/.csv/.parquet")
    parser.add_argument("--force", action="store_true", help="Replace an existing file in data/raw/")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    target = Path(cfg["paths"]["raw_data"])

    if args.source:
        if not args.source.is_file():
            sys.exit(f"Source file not found: {args.source}")
        if target.exists() and args.source.resolve() == target.resolve():
            print("Source is already the file in data/raw/; only checking it.")
        elif target.exists() and not args.force:
            sys.exit(f"{target} already exists. Run without --source to check it, or add --force to replace it.")
        else:
            install(args.source, target)
    if not target.exists():
        sys.exit(f"{target} not found.\n{__doc__}")

    ok = verify(target, str(cfg["data"]["held_out_attack_family"]))

    # 01_dataset_audit.py reads EVERY csv/parquet in data/raw/, so copies double-count.
    extra = [p.name for p in target.parent.iterdir()
             if p.suffix.lower() in {".csv", ".parquet"} and p.name != target.name]
    if extra:
        print(f"WARNING: other data files in {target.parent}: {extra}. The audit would count them too; move them out.")

    print("\nRESULT: " + ("dataset ready." if ok else "problems found, see FAIL lines above."))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
