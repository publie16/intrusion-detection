"""
test_smoke_test.py

Tests the retry and validation logic without a model, by replaying scripted replies.
Run: python llm/test_smoke_test.py   (or: pytest llm)
"""

from __future__ import annotations

import json

import smoke_test as st

GROUP = st.FAKE_CASES[0][2]
LLM = {"host": "http://unused", "model": "fake", "temperature": 0, "seed": 42,
       "num_ctx": 4096, "num_predict": 512, "max_retries": 2, "timeout_seconds": 5}
GOOD = {"verdict": "ATTACK", "observed_features": {"w60s_flow_count": 4200},
        "evidence_ids": ["FAKE-DDOS-01"], "reason": "Flood of unanswered flows to one port."}


def run(*replies):
    """Run ask() against scripted model replies; return (answer, calls, requests sent)."""
    queue, sent = list(replies), []

    def fake_http(url, payload, timeout):
        sent.append(payload)
        return {"message": {"content": queue.pop(0)}}

    original, st.http_json = st.http_json, fake_http
    try:
        answer, calls = st.ask(LLM, GROUP, st.FAKE_RECORDS)
    finally:
        st.http_json = original
    return answer, calls, sent


def test_valid_first_time():
    answer, calls, sent = run(json.dumps(GOOD))
    assert answer.verdict == "ATTACK" and len(calls) == 1
    assert sent[0]["options"]["temperature"] == 0


def test_retry_feeds_error_back():
    answer, calls, sent = run("Sure! Here is the JSON: {", json.dumps(GOOD))
    assert answer is not None and [c["valid"] for c in calls] == [False, True]
    assert "not valid" in sent[1]["messages"][-1]["content"]


def test_bad_answers_are_rejected_and_never_become_a_verdict():
    bad = [
        {**GOOD, "verdict": "MAYBE"},
        {**GOOD, "observed_features": {"w60s_flow_count": "4200"}},
        {**GOOD, "extra": 1},
    ]
    answer, calls, _ = run(*map(json.dumps, bad))
    assert answer is None and len(calls) == 3 and all(c["error"] for c in calls)


def test_invented_facts_are_reported():
    lie = {**GOOD, "observed_features": {"w60s_flow_count": 9, "made_up": 1}, "evidence_ids": ["NOPE"]}
    answer, _, _ = run(json.dumps(lie))
    assert len(st.grounding_problems(answer, GROUP, st.FAKE_RECORDS)) == 3


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"PASS: {name}")
