"""
schema.py

The fixed JSON format every LLM answer must follow. Shared by smoke_test.py now
and by investigate.py / verifier.py later, so the format is defined only once.
"""

from __future__ import annotations

from typing import Dict, List, Literal

from pydantic import BaseModel, ConfigDict, field_validator


class LLMVerdict(BaseModel):
    # strict: "12" is not accepted as a number; forbid: no extra fields
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)

    verdict: Literal["ATTACK", "BENIGN", "CANNOT_DETERMINE"]
    observed_features: Dict[str, float]  # feature name -> value copied from the summary
    evidence_ids: List[str]              # ids of the knowledge-base records used
    reason: str

    @field_validator("reason")
    @classmethod
    def reason_not_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("reason must not be empty")
        return value
