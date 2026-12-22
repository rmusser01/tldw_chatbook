"""The search and publication types that `DB/research_radar.py` reads and writes."""

from __future__ import annotations

import re
from typing import Annotated, Literal
from urllib.parse import unquote, urlsplit

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

from ..Utils.input_validation import validate_text_input

Provider = Literal["arxiv", "openalex", "crossref"]
DEFAULT_PROVIDERS: tuple[Provider, ...] = ("arxiv", "openalex")
Term = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=512)
]


class PreviewRequest(BaseModel):
    """Maximum one bounded page per selected provider."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    query: Term
    providers: tuple[Term, ...] = Field(
        default=DEFAULT_PROVIDERS, min_length=1, max_length=10
    )
    limit: int = Field(default=10, ge=1, le=100)

    @field_validator("providers")
    @classmethod
    def distinct(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(values)) != len(values) or not all(v.isidentifier() for v in values):
            raise ValueError("Invalid provider selection")
        return values

    @field_validator("query")
    @classmethod
    def safe_query(cls, value: str) -> str:
        if not validate_text_input(value) or not value.isprintable():
            raise ValueError("Invalid academic query")
        return value


class RadarProfile(PreviewRequest):
    """Persist only validated search fields, never adapter configuration."""

    providers: tuple[Provider, ...] = Field(default=DEFAULT_PROVIDERS, min_length=1)
    author: str = Field(default="", pattern=r"^(?:A[0-9]{1,20})?$")
    journal: str = Field(default="", pattern=r"^(?:S[0-9]{1,20})?$")
    institution: str = Field(default="", pattern=r"^(?:I[0-9]{1,20})?$")
    publication_type: Literal[
        "", "article", "review", "preprint", "book", "dataset"
    ] = ""
    exclusions: tuple[Term, ...] = Field(default=(), max_length=32)
    required: tuple[Term, ...] = Field(default=(), max_length=32)
    lookback_days: int = Field(default=7, ge=1, le=3650)
    overlap_days: int = Field(default=1, ge=0, le=30)

    @field_validator("required", "exclusions")
    @classmethod
    def safe_terms(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(cls.safe_query(value) for value in values)

    def filters(self) -> dict[str, str]:
        return {
            k: v
            for k, v in {
                "author.id": self.author,
                "primary_location.source.id": self.journal,
                "institutions.id": self.institution,
                "type": self.publication_type,
            }.items()
            if v
        }

    def unsupported(self) -> list[str]:
        return [p for p in self.providers if p != "openalex" and self.filters()]


class Publication(BaseModel):
    """A single provider record. Titles alone are never identity evidence."""

    model_config = ConfigDict(
        extra="forbid", frozen=True, strict=True, str_strip_whitespace=True
    )
    provider: Provider
    record_id: str = Field(min_length=1, max_length=1024)
    title: str = Field(max_length=4096)
    doi: str | None = None
    version: str = Field(default="", max_length=128)
    url: str | None = Field(default=None, max_length=2048)

    @field_validator("doi")
    @classmethod
    def normalize_doi(cls, value: str | None) -> str | None:
        """Preserve bare suffix data. Only resolver URLs have a query or fragment."""
        if value is None or value == "":
            return None
        if not isinstance(value, str) or not value.isprintable() or len(value) > 4096:
            raise ValueError("Invalid DOI")
        value = value.strip()
        citation = re.fullmatch(r"<([^<>]+)>[.,;]?", value)
        if citation:
            value = citation[1]
        value = re.sub(r"^doi:\s*", "", value, flags=re.I)
        if re.match(r"^https?://(?:dx\.)?doi\.org/", value, re.I):
            value = urlsplit(value).path[1:]
        if re.search(r"%(?![a-fA-F0-9]{2})", value):
            raise ValueError("Invalid DOI escape")
        # Keep escaped percent signs escaped so repeated validation is idempotent.
        value = unquote(value, errors="strict").lower().replace("%", "%25")
        if not value.isprintable() or not re.fullmatch(
            r"10\.[0-9]{4,9}(?:\.[0-9]+)*/\S{1,1024}", value
        ):
            raise ValueError("Invalid DOI")
        return value


OPENALEX_PREFIX = "https://openalex.org/"


def openalex_key(value: str) -> str | None:
    """Accept the two work identifiers recognized by server monitoring."""
    if isinstance(value, str):
        short = value.removeprefix(OPENALEX_PREFIX)
        if re.fullmatch(r"W[0-9]+", short):
            return OPENALEX_PREFIX + short
    return None
