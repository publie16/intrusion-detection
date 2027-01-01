"""
01b_label_audit.py

Are some flows labelled Benign really attack traffic?

For each attack episode, take the flows labelled Benign that come from a source
IP that also attacks. Count how many are identical in kind to a flow labelled as
that attack: same source, destination, protocol, TCP flags, packets and bytes.

Reading the result: for scan- or flood-like traffic (one packet, no answer) a
high match share points to wrong labels. For web attacks (xss, injection,
password) some matches are expected, since normal requests can look the same.

Needs 02_preprocessing.py to have run. Output: results/metrics/label_audit.csv
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

TS, SRC, DST = "FLOW_END_MILLISECONDS", "IPV4_SRC_ADDR", "IPV4_DST_ADDR"
KIND = [SRC, DST, "PROTOCOL", "TCP_FLAGS", "IN_PKTS", "OUT_PKTS", "IN_BYTES", "OUT_BYTES"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Look for attack traffic labelled Benign.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment_config.yaml"))
    args = parser.parse_args()
    paths = yaml.safe_load(args.config.read_text(encoding="utf-8"))["paths"]
    schema = json.loads((Path(paths["processed_data"]) / "feature_schema.json").read_text(encoding="utf-8"))
    started = time.time()

    attackers = set()
    for name in ("train", "val", "test"):
        ips = pd.read_parquet(Path(paths["splits_dir"]) / f"holdout_{name}.parquet", columns=[SRC, "Label"])
        attackers |= set(ips.loc[ips["Label"] == 1, SRC])

    # Episodes as used for the splits: family -> first segment start
    starts = pd.DataFrame(schema["segments"]).groupby("episode")["start_ms"].min().sort_values()

    parts, benign_total = [], np.zeros(len(starts), dtype=np.int64)
    for chunk in pd.read_csv(paths["raw_data"], usecols=KIND + [TS, "Label"], chunksize=1_000_000):
        episode = np.searchsorted(starts.to_numpy(), chunk[TS].to_numpy(), side="right") - 1
        chunk["episode"] = np.maximum(episode, 0)
        benign_total += np.bincount(chunk.loc[chunk["Label"] == 0, "episode"], minlength=len(starts))
        chunk = chunk[chunk[SRC].isin(attackers)]
        parts.append(chunk.groupby(["episode", "Label"] + KIND).size().rename("n").reset_index())
        print(f"  read {len(parts)} million rows", end="\r", flush=True)
    kinds = pd.concat(parts).groupby(["episode", "Label"] + KIND)["n"].sum().reset_index()

    attack = kinds.loc[kinds["Label"] == 1, ["episode"] + KIND].assign(matches=True)
    benign = kinds[kinds["Label"] == 0].merge(attack, on=["episode"] + KIND, how="left")
    benign["matches"] = benign["matches"].notna()
    benign["unanswered"] = benign["OUT_PKTS"] == 0

    rows = []
    for i, family in enumerate(starts.index):
        b = benign[benign["episode"] == i]
        a = kinds[(kinds["episode"] == i) & (kinds["Label"] == 1)]
        total = max(int(b["n"].sum()), 1)
        rows.append({
            "episode": family,
            "attack_flows": int(a["n"].sum()),
            "attack_unanswered": a.loc[a["OUT_PKTS"] == 0, "n"].sum() / max(a["n"].sum(), 1),
            "benign_flows": int(benign_total[i]),
            "benign_from_attackers": int(b["n"].sum()),
            "of_those_matching": b.loc[b["matches"], "n"].sum() / total,
            "matching_and_unanswered": b.loc[b["matches"] & b["unanswered"], "n"].sum() / total,
        })
    result = pd.DataFrame(rows).set_index("episode")
    result.to_csv(Path(paths["metrics_dir"]) / "label_audit.csv")
    print("\n\nCounts include exact duplicates. Shares are between 0 and 1.")
    print(result.round(3).T.to_string(float_format=lambda v: f"{v:,.3f}".rstrip("0").rstrip(".")))

    first = benign[(benign["episode"] == list(starts.index).index(schema["held_out_attack_family"]))]
    print(f"\nMost common 'Benign' kinds from attackers in the {schema['held_out_attack_family']} episode:")
    print(first.nlargest(8, "n")[KIND + ["n", "matches"]].to_string(index=False))
    print(f"\nDone in {(time.time() - started) / 60:.1f} min.")


if __name__ == "__main__":
    main()
