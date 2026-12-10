"""Closed wire schema for the semantic response-rule judge's reply."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .models import MAX_JUDGE_INPUT_BYTES


class _ClosedJudgeModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, strict=True, hide_input_in_errors=True
    )


class _JudgeReference(_ClosedJudgeModel):
    ref: str = Field(min_length=1, max_length=256)
    excerpt: str = Field(max_length=MAX_JUDGE_INPUT_BYTES)


class _JudgeCheck(_ClosedJudgeModel):
    case_id: str = Field(min_length=1, max_length=256)
    rule_id: str = Field(min_length=1, max_length=256)
    revision: int = Field(gt=0)
    applicability: Literal["applicable", "inapplicable", "unknown"]
    verdict: Literal["pass", "violation", "couldnt_verify"] | None
    basis: Literal["response", "execution_current", "execution_history"]
    reason: str = Field(max_length=512)
    references: list[_JudgeReference] = Field(max_length=16)

    @model_validator(mode="after")
    def coherent_verdict(self):
        if (self.applicability == "applicable") != (self.verdict is not None):
            raise ValueError("incoherent_judge_verdict")
        return self


class _JudgeBatch(_ClosedJudgeModel):
    checks: list[_JudgeCheck] = Field(max_length=64)
