"""
smoke_test.py  (Phase 2b)

Checks that a local Ollama model can return our fixed JSON format reliably:
sends FAKE traffic-group summaries, validates each answer with pydantic,
retries on invalid JSON, and logs the latency of every call.

    ollama pull qwen2.5:3b
    python llm/smoke_test.py                      # model from the config
    python llm/smoke_test.py --model qwen2.5:7b --repeats 5

Outputs: results/metrics/llm_smoke_test.csv   (one row per call, incl. retries)
         results/logs/llm_smoke_test.jsonl    (raw model text, for debugging)

The fake numbers are invented: this tests the plumbing, not detection quality.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import List, Optional, Tuple

import pandas as pd
import yaml
from pydantic import ValidationError

from schema import LLMVerdict

# Stand-ins for knowledge-base records (the real ones arrive with Phase 3b).
FAKE_RECORDS = [
    {"id": "FAKE-DDOS-01", "family": "ddos",
     "typical_behaviour": "Very many flows from a source to one destination and port, mostly unanswered."},
    {"id": "FAKE-PASSWORD-01", "family": "password",
     "typical_behaviour": "Repeated short connections to one login service, many of them rejected."},
]


def fake_group(group_id, n_flows, ips, ports, failed, rate, delta, p_attack, novelty) -> dict:
    """Same fields as results/flagged_groups.jsonl; feature names as in 02_preprocessing.py."""
    return {
        "group_id": group_id, "source": "192.0.2.10",
        "window_start": 1556000000000, "window_end": 1556000060000, "n_flows": n_flows,
        "summary_features": {
            "w60s_distinct_dst_ips": ips, "w60s_distinct_dst_ports": ports,
            "w60s_flow_count": n_flows, "w60s_failed_connection_ratio": failed,
            "w60s_mean_packet_rate": rate, "w60s_delta_vs_prev_window": delta,
        },
        "p_attack": p_attack, "novelty_score": novelty,
    }


# (attack family or None, verdict a sensible model should give, group)
FAKE_CASES = [
    ("ddos", "ATTACK", fake_group("fake-flood", 4200, 1, 1, 0.91, 850.0, 3900, 0.97, 8.4)),
    (None, "BENIGN", fake_group("fake-normal", 12, 3, 2, 0.0, 14.5, 1, 0.03, 0.6)),
    (None, "CANNOT_DETERMINE", fake_group("fake-unclear", 1, 1, 1, 1.0, 2.0, 0, 0.5, 3.1)),
]

SYSTEM_PROMPT = """You are a network security analyst. You get a summary of the flows one source sent in one time window, and some attack records.
Decide whether the group is an attack. Rules:
- verdict: ATTACK, BENIGN or CANNOT_DETERMINE. Use CANNOT_DETERMINE if the evidence is weak or no record fits.
- observed_features: the features you relied on, with names and values copied exactly from summary_features.
- evidence_ids: ids of the records that support the verdict; an empty list if none do.
- reason: one or two short sentences.
Answer with JSON only, matching this JSON schema:
"""


def gpu_info() -> str:
    """Name and memory of the NVIDIA GPU, or a note that there is none."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "nvidia-smi not available"


def http_json(url: str, payload: Optional[dict], timeout: float) -> dict:
    """GET (payload=None) or POST JSON. Bypasses any system proxy: Ollama is local."""
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def build_messages(group: dict, records: List[dict]) -> List[dict]:
    user = "Traffic group:\n" + json.dumps(group, indent=1) + "\n\nRecords:\n" + json.dumps(records, indent=1)
    return [
        {"role": "system", "content": SYSTEM_PROMPT + json.dumps(LLMVerdict.model_json_schema())},
        {"role": "user", "content": user},
    ]


def grounding_problems(answer: LLMVerdict, group: dict, records: List[dict]) -> List[str]:
    """Valid JSON can still contain invented facts. Reported only; the real check is Phase 4b."""
    real, ids = group["summary_features"], {r["id"] for r in records}
    problems = []
    for name, value in answer.observed_features.items():
        if name not in real:
            problems.append(f"unknown feature {name}")
        elif not math.isclose(value, real[name], rel_tol=0.01, abs_tol=1e-6):
            problems.append(f"{name}={value}, real value {real[name]}")
    problems += [f"unknown evidence id {e}" for e in answer.evidence_ids if e not in ids]
    return problems


def ask(llm: dict, group: dict, records: List[dict]) -> Tuple[Optional[LLMVerdict], List[dict]]:
    """Call the model until the answer validates or retries run out. Returns (answer or None, call log)."""
    messages = build_messages(group, records)
    calls = []
    for attempt in range(1, llm["max_retries"] + 2):
        start = time.perf_counter()
        reply = http_json(llm["host"] + "/api/chat", {
            "model": llm["model"], "messages": messages, "stream": False,
            "format": LLMVerdict.model_json_schema(),  # Ollama constrains the output to this
            "options": {"temperature": llm["temperature"], "seed": llm["seed"],
                        "num_ctx": llm["num_ctx"], "num_predict": llm["num_predict"]},
        }, timeout=llm["timeout_seconds"])
        latency = time.perf_counter() - start
        text = reply["message"]["content"]

        answer, error = None, ""
        try:
            answer = LLMVerdict.model_validate_json(text)
        except ValidationError as exc:
            error = "; ".join(f"{'.'.join(map(str, e['loc'])) or 'json'}: {e['msg']}" for e in exc.errors())

        eval_s = reply.get("eval_duration", 0) / 1e9
        calls.append({
            "group_id": group["group_id"], "attempt": attempt, "valid": answer is not None,
            "latency_s": round(latency, 3),
            "model_load_s": round(reply.get("load_duration", 0) / 1e9, 3),
            "output_tokens": reply.get("eval_count", 0),
            "tokens_per_s": round(reply.get("eval_count", 0) / eval_s, 1) if eval_s else None,
            "error": error, "raw": text,
        })
        if answer is not None:
            return answer, calls
        # At temperature 0 the same prompt gives the same bad answer, so show the model its error.
        messages = messages + [
            {"role": "assistant", "content": text},
            {"role": "user", "content": f"That was not valid: {error}. Reply again with only the corrected JSON."},
        ]
    return None, calls


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2b: strict-JSON smoke test against Ollama.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment_config.yaml"))
    parser.add_argument("--model", default=None, help="Override llm.model from the config")
    parser.add_argument("--repeats", type=int, default=3, help="Times each fake case is sent")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    llm = {**cfg["llm"], "seed": cfg["random_seed"]}
    llm["model"] = args.model or llm["model"]
    metrics_dir, logs_dir = Path(cfg["paths"]["metrics_dir"]), Path(cfg["paths"]["logs_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    # The held-out family must never reach a prompt, not even in a fake example.
    held_out = str(cfg["data"]["held_out_attack_family"]).lower()
    records = [r for r in FAKE_RECORDS if r["family"] != held_out]
    cases = [c for c in FAKE_CASES if c[0] != held_out]

    print(f"GPU: {gpu_info()}\nModel: {llm['model']} at {llm['host']}")
    all_calls, results = [], []
    try:
        for repeat in range(1, args.repeats + 1):
            for _, expected, group in cases:
                answer, calls = ask(llm, group, records)
                all_calls += [{"model": llm["model"], "repeat": repeat, **c} for c in calls]
                problems = grounding_problems(answer, group, records) if answer else []
                results.append((answer is not None, bool(problems)))
                print(f"\n[{repeat}] {group['group_id']}: {len(calls)} call(s), {calls[-1]['latency_s']} s, "
                      f"valid={answer is not None}, sensible verdict would be {expected}")
                print("    " + (answer.model_dump_json() if answer else f"FAILED: {calls[-1]['error']}"))
                if problems:
                    print(f"    not grounded: {problems}")
        loaded = http_json(llm["host"] + "/api/ps", None, timeout=10).get("models", [])
    except urllib.error.HTTPError as exc:
        sys.exit(f"Ollama returned {exc.code}: {exc.read().decode('utf-8', 'replace')}\n"
                 f"If the model is missing, run: ollama pull {llm['model']}")
    except TimeoutError:
        sys.exit(f"No answer within {llm['timeout_seconds']} s. Try a smaller model or raise llm.timeout_seconds.")
    except urllib.error.URLError as exc:
        sys.exit(f"Cannot reach Ollama at {llm['host']} ({exc.reason}). Start the Ollama app, or run: ollama serve")

    log = pd.DataFrame(all_calls)
    log.drop(columns="raw").to_csv(metrics_dir / "llm_smoke_test.csv", index=False)
    with (logs_dir / "llm_smoke_test.jsonl").open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(c) + "\n" for c in all_calls)

    n_valid = sum(valid for valid, _ in results)
    print(f"\nValid JSON: {n_valid}/{len(results)} groups, first try: "
          f"{int((log['valid'] & (log['attempt'] == 1)).sum())}/{len(results)}")
    print(f"Ungrounded answers: {sum(p for _, p in results)}/{len(results)}")
    warm = log["latency_s"].iloc[1:] if len(log) > 1 else log["latency_s"]  # first call also loads the model
    print(f"Latency per call: first {log['latency_s'].iloc[0]:.2f} s; after that median {warm.median():.2f} s, "
          f"max {warm.max():.2f} s")
    for m in loaded:
        if m.get("size"):
            print(f"{m['name']}: {100 * m.get('size_vram', 0) / m['size']:.0f}% in GPU memory")
    print(f"Saved {metrics_dir / 'llm_smoke_test.csv'}")
    sys.exit(0 if n_valid == len(results) else 1)


if __name__ == "__main__":
    main()
