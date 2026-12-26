"""Evidence cards resolve quotations against bounded, authorized source text."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, ValidationError

ABSTRACT_LIMIT = 5000
Quote = Annotated[str, Field(max_length=480)]
FIELDS = ("question", "method", "sample", "findings", "limitations")


def unfenced(raw: str) -> str:
    """Drop one Markdown fence around the whole reply. Its content is unchanged."""
    match = re.fullmatch(r"```[\w-]*[ \t]*\n(.*?)\s*```", raw, re.DOTALL)
    return match[1].strip() if match else raw


class _Output(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    question: Quote | None = None
    method: Quote | None = None
    sample: Quote | None = None
    findings: Quote | None = None
    limitations: Quote | None = None
    inference: Quote | None = None
    opportunity: Quote | None = None


@dataclass(frozen=True)
class Passage:
    section: str
    start: int
    quote: str

    @property
    def end(self) -> int:
        return self.start + len(self.quote)

    def unique_in(self, text: str) -> bool:
        """The model supplied text only, so even overlapping matches are ambiguous."""
        return self.start >= 0 and text.find(self.quote) == self.start == text.rfind(
            self.quote
        )

    def intact_in(self, text: str, *, truncated: bool = False) -> bool:
        """Require sentence boundaries and a unique occurrence in the authorized input."""
        if not self.unique_in(text):
            return False
        if self.start and (
            not text[self.start - 1].isspace()
            or not text[: self.start].rstrip().endswith((".", "!", "?"))
        ):
            return False
        if self.end == len(text):
            return not truncated
        return text[self.end].isspace() and self.quote.endswith((".", "!", "?"))


@dataclass(frozen=True)
class PaperCard:
    scope: str
    passages: dict[str, Passage]
    inference: str | None = None
    opportunity: str | None = None
    finding_withheld: bool = False

    @staticmethod
    def valid_output(raw: str) -> bool:
        """A valid abstention still conforms to the extraction schema."""
        try:
            _Output.model_validate_json(raw)
        except (ValidationError, TypeError):
            return False
        return True

    @classmethod
    def parse(
        cls,
        raw: str,
        *,
        title: str,
        abstract: str = "",
        abstract_truncated: bool = False,
        full_text: str = "",
        allow_full_text: bool = False,
    ) -> PaperCard:
        """Resolve exact substrings only. Full text requires separate explicit permission."""
        sections = {"title": title}
        if abstract:
            sections["abstract"] = abstract
        if allow_full_text is True and full_text:
            sections["full text"] = full_text
        scope = next(reversed(sections)) if len(sections) > 1 else "title only"
        try:
            output = _Output.model_validate_json(raw)
        except (ValidationError, TypeError):
            return cls(scope, {})
        passages = {}
        for field in FIELDS:
            quote = (getattr(output, field) or "").strip()
            if not quote:
                continue
            for section, text in sections.items():
                start = text.find(quote)
                if start >= 0:
                    passage = Passage(section, start, quote)
                    if field == "findings" and (
                        section == "title"
                        or any(
                            quote in other
                            for name, other in sections.items()
                            if name != section
                        )
                        or not passage.intact_in(
                            text, truncated=section == "abstract" and abstract_truncated
                        )
                    ):
                        break
                    passages[field] = passage
                    break
        return cls(
            scope,
            passages,
            output.inference,
            output.opportunity,
            bool(output.findings) and "findings" not in passages,
        )

    def passage(self, field: str) -> Passage | None:
        return self.passages.get(field)

    def render(self, *, reported_only: bool = False) -> str:
        """A matching passage establishes location only, never entailment."""
        lines = [f"Input · {self.scope} · Exact passages, model-assigned labels"]
        for field in FIELDS:
            p = self.passage(field)
            if p:
                lines.append(
                    f"{field.title()} · {p.section} [{p.start},{p.end}) · “{p.quote}”"
                )
            elif field == "findings" and self.finding_withheld:
                lines.append(
                    "Findings withheld · No unique, complete sentence in the available body text."
                )
            elif not reported_only:
                lines.append(f"{field.title()} · Unknown")
        if not reported_only:
            lines.extend(
                [
                    f"Inference (model) · {self.inference or 'Unknown'}",
                    f"Opportunity (model) · {self.opportunity or 'Unknown'}",
                ]
            )
        return "\n".join(lines)
