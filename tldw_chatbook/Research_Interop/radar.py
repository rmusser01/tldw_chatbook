"""Bounded local metadata discovery. Keep raw observations grouped by provider."""

from __future__ import annotations

import asyncio
from calendar import monthrange
from collections.abc import Mapping
import re
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime
from types import MappingProxyType
from typing import Annotated, Any, Literal
from urllib.parse import unquote, urlsplit

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

from ..Utils.input_validation import validate_text_input, validate_url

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


@dataclass(frozen=True)
class _DatedEvidence:
    """One in-memory validation result, bound to the exact immutable rows and dates."""

    provider: str
    window: tuple[date, date]
    items: tuple[Mapping[str, Any], ...]
    publications: tuple[Publication, ...]


def _freeze(value):
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(part) for key, part in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(_freeze(part) for part in value)
    return value


@dataclass(frozen=True)
class ProviderPage:
    """A provider's own evidence, before any cross-provider merging."""

    provider: str
    effective_query: str
    status: Literal["complete", "truncated", "failed", "unsupported"]
    items: tuple[Mapping[str, Any], ...] = ()
    total: int | None = None
    reason: str | None = None
    retry_after: str | None = None
    skipped: int = 0
    _evidence: _DatedEvidence | None = field(default=None, repr=False, compare=False)

    def publications(self, window: tuple[date, date]) -> tuple[Publication, ...]:
        """Only consume a successful page validated for this exact window."""
        evidence = self._evidence
        if (
            evidence is None
            or evidence.items is not self.items
            or evidence.provider != self.provider
            or evidence.window != window
        ):
            raise ValueError("Unvalidated publication page")
        return evidence.publications

    @property
    def count(self) -> int:
        return len(self.items)


class _Relation(BaseModel):
    id: str | None = None
    kind: str | None = Field(default=None, alias="id-type")


class _Update(BaseModel):
    type: str | None = None
    DOI: str | None = None
    updated: dict[str, Any] | None = None

    @field_validator("updated")
    @classmethod
    def valid_date(cls, value):
        if value is not None and "date-parts" in value:
            parts = value["date-parts"]
            if not isinstance(parts, list) or any(
                not isinstance(row, list) or any(type(n) is not int for n in row)
                for row in parts
            ):
                raise ValueError("Invalid notice date")
        return value


class _Metadata(BaseModel):
    """The normalized fields used by matching, SQLite, and publication history."""

    id: str | None = None
    doi: str | None = None
    journal_doi: str | None = None
    title: str | None = None
    authors: str | None = None
    published_date: str | None = None
    abstract: str | None = None
    url: str | None = None
    author_ids: list[str] = Field(default_factory=list)
    institution_ids: list[str] = Field(default_factory=list)
    affiliations: list[tuple[str, str]] = Field(default_factory=list)
    journal: str | None = None
    publication_type: str | None = None
    radar_references: list[str] = Field(default_factory=list)
    retracted: bool = False
    updated: str | None = None
    issued: list[int | None] = Field(default_factory=list)
    relations: dict[str, list[_Relation]] = Field(default_factory=dict)
    updates: list[_Update] = Field(default_factory=list)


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


def record_key(provider: str, item: dict) -> tuple[str, str]:
    """Use the provider ID before DOI deduplication, including the arXiv version."""
    record = (item.get("id") or item.get("doi") or "").strip()
    if not record:
        raise ValueError("Missing provider identifier")
    if provider == "openalex":
        record = openalex_key(record) or record
    if provider == "arxiv":
        if "?" in record or "#" in record:
            raise ValueError("Decorated arXiv record")
        record = record.split("/abs/")[-1]
        match = re.search(r"[vV]([0-9]+)$", record)
        if match:
            return record[: match.start()], match[1]
    return record, ""


def publication(provider: str, item: dict) -> Publication:
    """Validate identity and the reader link before preview or persistence."""
    record, version = record_key(provider, item)
    if item.get("journal_doi"):
        Publication.normalize_doi(item["journal_doi"])
    link = item.get("url") or item.get("id")
    if not link or not link.isprintable() or not validate_url(link):
        raise ValueError("Missing paper link")
    return Publication(
        provider=provider,
        record_id=record,
        version=version,
        doi=item.get("doi"),
        title=item.get("title") or "Untitled",
        url=link,
    )


def page_key(provider: str, item: dict) -> str:
    """A provider work occupies one result slot even if its revision changes."""
    record, _ = record_key(provider, item)
    return record.lower() if provider == "arxiv" else record


def provider_dates(provider: str, item: dict) -> tuple[date, date] | None:
    """Inclusive possible UTC days. A missing date supplies no independent evidence."""
    value = item.get("updated" if provider == "crossref" else "published_date")
    if value is None:
        return None
    if re.fullmatch(r"[0-9]{4}", value):
        return date(int(value), 1, 1), date(int(value), 12, 31)
    if re.fullmatch(r"[0-9]{4}-[0-9]{2}", value):
        year, month = map(int, value.split("-"))
        return date(year, month, 1), date(year, month, monthrange(year, month)[1])
    if re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
        day = date.fromisoformat(value)
    elif re.fullmatch(
        r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}(?::[0-9]{2}(?:\.[0-9]+)?)?(?:Z|[+-][0-9]{2}:[0-5][0-9])",
        value,
    ):
        day = datetime.fromisoformat(value).astimezone(UTC).date()
    else:
        raise ValueError("Invalid provider date")
    return day, day


def checked_page(
    page: ProviderPage,
    limit: int,
    number: int,
    *,
    date_window: tuple[date, date] | None = None,
    skip_invalid: bool = False,
) -> ProviderPage:
    """Validate provider evidence before filtering, merging, or storing records.

    ``skip_invalid`` drops malformed records but counts their result slots. A page
    of several records with none valid still fails: the format itself changed.
    """

    def failed(reason):
        return ProviderPage(
            page.provider, page.effective_query, "failed", reason=reason
        )

    if page.status in ("failed", "unsupported"):
        return ProviderPage(
            page.provider,
            page.effective_query,
            "failed",
            reason=(
                page.reason
                if page.reason
                in (
                    "short_page",
                    "invalid_record",
                    "outside_window",
                    "inconsistent_page",
                    "provider_error",
                    "rate_limited",
                    "expired",
                    "page_limit",
                    "transient",
                )
                else "failed"
            ),
            retry_after=page.retry_after,
        )
    total = page.total
    offset = (number - 1) * limit
    slots = page.count + page.skipped
    if (
        type(total) is not int
        or total < 0
        or number < 1
        or not isinstance(page.items, tuple)
        or slots > limit
        or total < offset + slots
        or (offset and not slots)
    ):
        return failed("inconsistent_page")
    if slots < min(limit, total - offset):
        return failed("short_page")
    expected = "complete" if offset + slots == total else "truncated"
    if page.status != expected:
        return failed("inconsistent_page")
    if date_window is not None and page._evidence is not None:
        try:
            page.publications(date_window)
        except ValueError:
            return failed("invalid_record")
        return page
    keys = set()
    validated = []
    snapshots = []
    skipped = 0
    for item in page.items:
        try:
            metadata = _Metadata.model_validate(item, strict=True)
            # Reject unencodable strings before any SQLite binding.
            metadata.model_dump_json()
            key = page_key(page.provider, item)
            if date_window is not None:
                paper = publication(page.provider, item)
                days = provider_dates(page.provider, item)
        except (OverflowError, TypeError, ValueError):
            if not skip_invalid:
                return failed("invalid_record")
            skipped += 1
            continue
        if date_window is not None:
            if days and (days[1] < date_window[0] or days[0] > date_window[1]):
                return failed("outside_window")
            validated.append(paper)
            snapshots.append(
                _freeze(metadata.model_dump(by_alias=True, exclude_unset=True))
            )
        keys.add(key)
    if skipped > 1 and skipped == page.count:
        return failed("invalid_record")
    if len(keys) != page.count - skipped:
        return failed("inconsistent_page")
    if date_window is not None:
        rows = tuple(snapshots)
        evidence = _DatedEvidence(page.provider, date_window, rows, tuple(validated))
        return replace(page, items=rows, skipped=skipped, _evidence=evidence)
    return page


async def preview_pages(
    request: PreviewRequest,
    *,
    date_window: tuple[date, date] | None = None,
    page_number: int = 1,
    skip_invalid: bool = False,
) -> tuple[ProviderPage, ...]:
    """Fetch first pages for a policy-authorized local request."""
    from . import academic_providers as api

    async def page(provider: str) -> ProviderPage:
        query = request.query
        filters = request.filters() if isinstance(request, RadarProfile) else {}
        if filters and provider != "openalex":
            return ProviderPage(
                provider, query, "unsupported", reason="unsupported constraints"
            )
        if provider == "arxiv":
            runner = api.search_arxiv
            effective = api.arxiv_query_term(query)
        elif provider == "openalex":
            runner = api.search_openalex
            effective = " · ".join([query, *(f"{k}={v}" for k, v in filters.items())])
        elif provider == "crossref" and date_window:
            runner = api.search_crossref
            effective = query
        else:
            return ProviderPage(provider, query, "unsupported")
        options = {}
        if date_window:
            options = dict(date_window=date_window, page=page_number, max_retries=0)
        if skip_invalid:
            options["skip_invalid"] = True
        if filters:
            options["identity_filters"] = filters
        try:
            raw = await asyncio.to_thread(
                runner,
                query=query,
                results_per_page=request.limit,
                require_total=True,
                **options,
            )
            if not isinstance(raw["items"], (list, tuple)):
                raise ValueError("Invalid provider page")
            items = tuple(raw["items"])
            total = raw["total_results"]
            if (
                type(total) is not int
                or total < 0
                or not all(isinstance(i, dict) for i in items)
            ):
                raise ValueError("Invalid provider page")
        except api.ProviderHTTPError as exc:
            if exc.status == 429:
                reason = "rate_limited"
            elif exc.status in (408, 425) or exc.status >= 500:
                reason = "transient"
            elif page_number > 1 and exc.status in (400, 410, 416, 422):
                reason = "expired"
            else:
                reason = "provider_error"
            return ProviderPage(
                provider,
                effective,
                "failed",
                reason=reason,
                retry_after=exc.retry_after,
            )
        except (TimeoutError, api.httpx.TransportError):
            return ProviderPage(provider, effective, "failed", reason="transient")
        except api.InvalidRecordError:
            return ProviderPage(provider, effective, "failed", reason="invalid_record")
        except api.InconsistentPageError:
            return ProviderPage(
                provider, effective, "failed", reason="inconsistent_page"
            )
        except api.AcademicProviderError as exc:
            reason = (
                "rate_limited" if str(exc).startswith("http 429 ") else "provider_error"
            )
            if isinstance(exc.__cause__, (TimeoutError, api.httpx.TransportError)):
                reason = "transient"
            return ProviderPage(provider, effective, "failed", reason=reason)
        except Exception:  # noqa: BLE001 - isolate provider failures without exposing payloads
            # Transport exceptions can carry URLs and request parameters.
            return ProviderPage(provider, effective, "failed")
        offset = (page_number - 1) * request.limit
        complete = total == offset + len(items)
        return checked_page(
            ProviderPage(
                provider,
                effective,
                "complete" if complete else "truncated",
                items,
                total,
            ),
            request.limit,
            page_number,
            date_window=date_window,
            skip_invalid=skip_invalid,
        )

    return tuple(await asyncio.gather(*(page(name) for name in request.providers)))


DATE_BASIS = {"arxiv": "submission", "openalex": "publication", "crossref": "update"}
PAGE_RECOVERY = {
    "outside_window": "Provider returned dates outside the requested window. Retry this check in Runs.",
    "invalid_record": "Invalid paper details or link. Retry later. After three checks, Radar skips the invalid record.",
    "inconsistent_page": "Repeated works or inconsistent results. Retry from page one.",
}
DATE_LIMITS = {
    "arxiv": "submission only · papers announced after the overlap and older revisions may be missed",
    "openalex": "publication only · papers indexed after the overlap and later updates may be missed",
    "crossref": "update · member deposits and revisions",
}
# Maximum depth of these adapters' offset-based result windows.
PAGE_DEPTH = {"arxiv": 30000, "openalex": 10000, "crossref": 10000}

# None means a dated adapter with a tested continuation and exhaustion signal.
CAPABILITIES = {
    "arxiv": None,
    "openalex": None,
    "crossref": None,
    "semantic_scholar": "Ranked search has year granularity only.",
    "pubmed": "Interactive ID search lacks a resumable dated page.",
    "biorxiv": "The adapter filters a limited recent batch locally.",
    "medrxiv": "The adapter filters a limited recent batch locally.",
    "zenodo": "No publication window in the current adapter.",
    "figshare": "No dated continuation in the current adapter.",
    "osf": "No dated continuation in the current adapter.",
}
ENTITY_TYPES = {
    "author": ("authors", "A"),
    "journal": ("sources", "S"),
    "institution": ("institutions", "I"),
}


async def lookup_entities(kind: str, name: str) -> dict[str, str]:
    """Fetch a bounded list of candidates after the caller's local policy check."""
    from . import academic_providers as api
    import re

    resource, prefix = ENTITY_TYPES[kind]
    if not name.strip() or not name.isprintable() or not validate_text_input(name, 160):
        raise ValueError("Invalid name")
    rows = await asyncio.to_thread(api.openalex_candidates, resource, name.strip())
    choices = {}
    for row in rows[:10]:
        key = str(row.get("id") or "").split("/")[-1]
        if not re.fullmatch(prefix + r"[0-9]+", key):
            continue
        evidence = [
            row.get("orcid"),
            row.get("issn_l"),
            row.get("host_organization_name"),
            row.get("country_code"),
        ]
        evidence.extend(
            i.get("display_name")
            for i in (row.get("last_known_institutions") or [])[:2]
        )
        parts = [key, row.get("display_name"), *evidence]
        choices[key] = " · ".join(" ".join(str(p).split())[:80] for p in parts if p)
    return choices
