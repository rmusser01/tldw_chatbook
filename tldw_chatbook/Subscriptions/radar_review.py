"""Consent-bound local Library review. No provider or shared retrieval index."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass

from ..Backup_Recovery.runtime_producer_lifetime import call_research_local
from ..Research_Workspace import (
    LocalResearchWorkspaceAdapter,
    QualifiedWorkspaceRef,
    WorkspaceDataSource,
)
from .db_offload import run_db_off_loop
from .radar_analysis import cards_with_notices
from .radar_cards import ABSTRACT_LIMIT, PaperCard
from .radar_ranking import STOP

DESTINATION = "Model · TF-IDF on device only. No cloud or chat model. Compare up to 12,000 characters per selected source. Recheck access while open."
MAX_SELECTED = 12
_DISPLAY_CHARS = 420
_WORD = re.compile(r"[^\W_]{3,}")


@dataclass(frozen=True)
class Source:
    kind: str
    item: str
    membership: str
    title: str


@dataclass(frozen=True)
class Paper:
    item: int
    work: int
    title: str
    url: str
    abstract: str
    card: PaperCard | None
    notices: tuple[tuple, ...]
    provider: str = ""
    version: str = ""
    abstract_truncated: bool = False


@dataclass(frozen=True)
class Comparison:
    ref: QualifiedWorkspaceRef
    papers: tuple[Paper, ...]
    sources: tuple[Source, ...]
    fingerprint: str
    text: str


def papers_for(db, source: int, items) -> tuple[Paper, ...]:
    """Require every selected paper to be available for interactive review."""
    papers = paper_batch(db, source, items)
    if len(papers) != len(items):
        raise PermissionError("Paper unavailable")
    return tuple(papers.values())


def paper_batch(db, source: int, items) -> dict[int, Paper]:
    """Resolve available papers in input order, omitting unavailable pair members."""
    if not 1 <= len(items) <= MAX_SELECTED or len(set(items)) != len(items):
        raise ValueError("Choose distinct papers")
    with db.artifact_read_snapshot() as conn:
        from .radar_history import supplier

        cards, warnings = cards_with_notices(db, list(items))
        result = {}
        for item in items:
            row = conn.execute(
                """SELECT i.title,i.url,i.content,a.work_id,i.extracted_data,o.provider,o.version
                FROM radar_observations o JOIN radar_aliases a USING(provider,record_id)
                JOIN radar_works w ON w.id=a.work_id JOIN subscription_items i ON i.id=o.item_id
                WHERE o.source_id=? AND i.subscription_id=o.source_id AND i.id=?
                LIMIT 1""",
                (source, item),
            ).fetchone()
            if row is None:
                continue
            notices = warnings.get(item, ())
            bound = supplier(row["extracted_data"])
            result[item] = Paper(
                item,
                row["work_id"],
                row["title"],
                row["url"] or "",
                (row["content"] or "")[:ABSTRACT_LIMIT],
                cards.get(item),
                notices,
                bound.get("provider", row["provider"]),
                bound.get("version", row["version"]),
                len(row["content"] or "") > ABSTRACT_LIMIT,
            )
        return result


def _terms(text):
    return {word[0].casefold() for word in _WORD.finditer(text)} - STOP


@dataclass(frozen=True)
class _Span:
    source: Source
    start: int
    text: str
    terms: set[str]

    def citation(self, sentence: str, terms: set[str]) -> str:
        """Window the displayed quote around a hit using original Unicode offsets."""
        left = 0
        if len(self.text) > _DISPLAY_CHARS:
            anchor = self.text.find(sentence)
            length = len(sentence)
            if anchor < 0:
                match = next(
                    word
                    for word in _WORD.finditer(self.text)
                    if word[0].casefold() in terms
                )
                anchor, length = match.start(), len(match[0])
            margin = max(0, _DISPLAY_CHARS - length) // 2
            left = max(0, min(anchor - margin, len(self.text) - _DISPLAY_CHARS))
        quote = self.text[left : left + _DISPLAY_CHARS]
        start = self.start + left
        return f"[{self.source.kind} {self.source.item} · {start}–{start + len(quote)}] {quote}"


def retrieve(papers: tuple[Paper, ...], excerpts: list[tuple[Source, str]]) -> str:
    """Rank only exact authorized spans, with document-frequency weighting."""
    from ..RAG_Search.chunking_service import ChunkingService

    chunker = ChunkingService()
    spans = []
    frequency = Counter()
    for source, body in excerpts:
        if not body.strip():
            continue
        for chunk in chunker.chunk_text(body, chunk_size=80, chunk_overlap=10):
            start, end = chunk["start_char"], chunk["end_char"]
            if not 0 <= start < end <= len(body):
                continue
            # The chunker can normalize whitespace. Always cite the original slice.
            quote = body[start:end]
            terms = _terms(quote)
            frequency.update(terms)
            spans.append(_Span(source, start, quote, terms))
    if not spans:
        return "Retrieval unavailable · no readable selected excerpts. Novelty unknown."
    lines = ["Local excerpts only · lexical matches are not agreement."]
    for paper in papers:
        lines.append(f"[item {paper.item}] {paper.title}")
        if paper.notices:
            lines.append(
                "Editorial notice · review history before comparing this paper."
            )
            continue
        sentences = re.split(r"(?<=[.!?])\s+", paper.abstract.strip() or paper.title)
        if paper.abstract_truncated:
            # The authorization boundary can cut off a limiting clause.
            sentences.pop()
            lines.append(
                "Incomplete abstract · final statement withheld. "
                f"Open the original for item {paper.item} in Read."
            )
        overlap = []
        novel = []
        for sentence in sentences:
            terms = _terms(sentence)
            if not terms:
                continue

            def score(span, terms=terms):
                common = terms.intersection(span.terms)
                return sum(
                    1 + math.log((1 + len(spans)) / (1 + frequency[t])) for t in common
                ) / math.sqrt(max(1, len(span.terms)))

            hits = sorted(
                (span for span in spans if not terms.isdisjoint(span.terms)),
                key=score,
                reverse=True,
            )
            if hits:
                overlap.append(
                    f"{sentence} ↔ "
                    + " · ".join(span.citation(sentence, terms) for span in hits[:2])
                )
            elif paper.abstract:
                novel.append(sentence)
        lines.append("Overlap · " + ("\n".join(overlap[:2]) or "No shared terms found"))
        lines.append("Possible novelty · " + (" ".join(novel[:2]) or "Unknown"))
        lines.append(
            "Missing evidence · "
            + ("No abstract. " if not paper.abstract else "")
            + "Unmatched wording in selected excerpts cannot prove novelty."
        )
    return "\n".join(lines)


class ReviewSession:
    """Bind comparisons to the same live profile, source and authority objects."""

    def __init__(self, app, db, source, current):
        self.app = app
        self.db = db
        self.source = source
        self.current = current
        self.registry, self.notes, self.media, self.user, self.policy = self._owners()
        self.port = LocalResearchWorkspaceAdapter(
            self.registry,
            notes_scope_service=self.notes,
            media_scope_service=self.media,
            notes_user_id=self.user,
        )

    def _owners(self):
        return (
            self.app.workspace_registry_service,
            self.app.notes_scope_service,
            self.app.media_reading_scope_service,
            self.app.notes_user_id or "",
            self.app.service_policy_enforcer,
        )

    def check(self) -> None:
        registry, notes, media, user, policy = self._owners()
        if (
            not self.current()
            or registry is not self.registry
            or notes is not self.notes
            or media is not self.media
            or user != self.user
            or policy is not self.policy
        ):
            raise PermissionError("Local context changed")
        policy.require_allowed(action_id="watchlists.items.detail.local")

    async def workspaces(self) -> tuple:
        self.check()
        if self.registry is None:
            return ()
        self.policy.require_allowed(action_id="notes.workspace.list.local")
        return await self.port.list_workspaces()

    async def catalog(self, ref: QualifiedWorkspaceRef) -> tuple[Source, ...]:
        """List eligible membership labels only, honoring explicit workspace scope."""
        if ref.data_source != WorkspaceDataSource.LOCAL or not any(
            w.ref == ref and not w.archived for w in await self.workspaces()
        ):
            raise PermissionError("Workspace unavailable")
        self.policy.require_allowed(action_id="notes.workspace.detail.local")

        permitted = set()
        for kind, owner, resource in (
            ("note", self.notes, "notes"),
            ("media", self.media, "media.reading"),
        ):
            if owner is None:
                continue
            try:
                self.policy.require_allowed(action_id=f"{resource}.list.local")
                self.policy.require_allowed(action_id=f"{resource}.detail.local")
            except Exception:  # noqa: BLE001 - denied owners cannot contribute even labels
                continue
            permitted.add(kind)

        def load():
            scope = self.registry.get_workspace_scope(ref.workspace_id)
            allowed = (
                {(i.source_type, i.source_id) for i in scope.items} if scope else None
            )
            rows = []
            for kind, method in (
                ("note", self.registry.list_workspace_note_memberships),
                ("media", self.registry.list_workspace_source_memberships),
            ):
                if kind not in permitted:
                    continue
                offset = 0
                while offset <= 10000:
                    page, total = method(ref.workspace_id, offset=offset, limit=100)
                    for m in page:
                        if allowed is None or (kind, m.item_id) in allowed:
                            rows.append(
                                Source(kind, m.item_id, m.membership_id, m.title)
                            )
                    offset += len(page)
                    if not page or offset >= total:
                        break
            return tuple(rows)

        # A bare pool thread would keep its WorkspaceDB lease and block backups.
        result = await call_research_local(load)
        self.check()
        return result

    async def _read(self, ref, items, sources):
        if not 1 <= len(sources) <= MAX_SELECTED or not set(sources).issubset(
            await self.catalog(ref)
        ):
            raise PermissionError("Review scope changed")
        papers = await run_db_off_loop(self.db, papers_for, self.db, self.source, items)
        excerpts = []
        digest = hashlib.sha256()
        for source in sources:
            self.check()
            if source.kind == "note":
                self.policy.require_allowed(action_id="notes.detail.local")
                note = await self.port.get_note(ref, source.item)
                if not note or note.ref != ref or note.note_id != source.item:
                    raise PermissionError("Note unavailable")
                text = note.content[:12000]
                digest.update(str(note.version).encode())
            else:
                self.policy.require_allowed(action_id="media.reading.detail.local")
                preview = await self.port.preview_source(
                    ref, source.membership, max_chars=12000
                )
                if preview.ref != ref or preview.catalog_item_id != source.item:
                    raise PermissionError("Media unavailable")
                text = preview.text
            excerpts.append((source, text))
            digest.update(json.dumps([source.kind, source.item, text]).encode())
        self.check()
        return papers, digest.hexdigest(), excerpts

    async def compare(
        self, ref: QualifiedWorkspaceRef, items: list[int], sources, *, consent: bool
    ) -> Comparison:
        """Read only after one affirmative request. Discard stale in-flight results."""
        if consent is not True:
            raise PermissionError("Comparison declined")
        sources = tuple(sources)
        papers, fingerprint, excerpts = await self._read(ref, items, sources)
        try:
            text = await asyncio.to_thread(retrieve, papers, excerpts)
        except Exception:  # noqa: BLE001 - keep retrieval exceptions and private text local
            text = "Retrieval unavailable · check local evidence. Novelty unknown."
        result = Comparison(ref, papers, sources, fingerprint, text)
        await self.validate(result)
        return result

    async def validate(self, result: Comparison) -> dict[int, str]:
        """Require live canonical sources with unchanged text and editorial state."""
        papers, key, excerpts = await self._read(
            result.ref, [p.item for p in result.papers], result.sources
        )
        if papers != result.papers or key != result.fingerprint:
            raise PermissionError("Review evidence changed")
        readable = [terms for _, text in excerpts if (terms := _terms(text))]
        gaps = {}
        for paper in papers:
            finding = paper.card.passage("findings") if paper.card else None
            terms = _terms(finding.quote) if finding else set()
            if (
                not readable
                or not terms
                or result.text.startswith("Retrieval unavailable")
            ):
                gap = "Insufficient evidence to assess a gap."
            elif count := sum(bool(terms & source) for source in readable):
                gap = f"Shared wording in {count}/{len(readable)} readable selections. Does the outcome agree?"
            else:
                gap = f"No shared wording in {len(readable)} readable selections. Is there independent support?"
            gaps[paper.item] = gap
        return gaps
