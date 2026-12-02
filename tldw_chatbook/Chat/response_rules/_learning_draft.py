"""Closed wire schema for examples returned by a response-rule learning helper."""

from __future__ import annotations

from dataclasses import replace
from typing import Self
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .models import CASE_TYPES, MAX_FIXTURE_BYTES, RuleCandidate, RuleInput


class LearningDraft(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)
    candidate: RuleCandidate = Field(repr=False)
    synthetic_violation: str = Field(min_length=1, repr=False)
    synthetic_correction: str = Field(min_length=1, repr=False)
    synthetic_acceptable: str = Field(min_length=1, repr=False)

    @model_validator(mode="after")
    def bounded(self) -> Self:
        for name in CASE_TYPES[1:]:
            if len(getattr(self, name).encode("utf-8")) > MAX_FIXTURE_BYTES:
                raise ValueError("fixture_too_large")
        return self

    def cases_for(self, inputs: RuleInput) -> dict[str, RuleInput]:
        """Build ordered examples using the recorded request and evidence."""
        return {
            str(uuid4()): replace(
                inputs,
                response_text=(
                    inputs.response_text
                    if kind == CASE_TYPES[0]
                    else getattr(self, kind)
                ),
            )
            for kind in CASE_TYPES
        }
