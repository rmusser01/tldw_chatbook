"""Review an append-only literature update against a versioned workspace note."""

from __future__ import annotations

import hashlib
import html
import re
from dataclasses import dataclass
from urllib.parse import quote

from ..Research_Workspace.quick_notes import ResearchNoteSaveRequest, ResearchQuickNote
from ..Utils.input_validation import validate_url
from .db_offload import run_db_off_loop
from .radar_pairs import current_pairs
from .radar_review import Comparison, Paper, ReviewSession


@dataclass(frozen=True)
class Addition:
    question: str
    content: str
    marker: str


@dataclass(frozen=True)
class Draft:
    comparison: Comparison
    note_id: str
    version: int
    additions: tuple[Addition, ...]

    @property
    def diff(self) -> str:
        """An append-only diff. Never copy the target note into the review."""
        header = f"Note v{self.version} · append only · no removals"
        if not self.additions:
            return header + "\nNo new additions."
        return (
            header
            + "\n"
            + "\n".join("+ " + line for line in _render(self.additions).splitlines())
        )


def _plain(text):
    # Escape Markdown syntax without discarding quantities, units or signs.
    value = html.escape(" ".join(text.split())[:500], quote=False)
    return re.sub(r"([\\`*_\[\]|~])", r"\\\1", value)


def _link(url):
    return (
        "<" + quote(url, safe=":/?&=%#-._~+") + ">"
        if url and validate_url(url)
        else "Original unavailable"
    )


def _addition(paper: Paper, gap: str) -> Addition:
    card = paper.card

    def field(name):
        passage = card.passage(name) if card else None
        return passage.quote if passage else ""

    question = _plain(field("question")) or "Open question · research question unknown"
    citation = f"Item {paper.item} · {_plain(paper.title)} · {_link(paper.url)}"
    if paper.notices:
        body = "Editorial update · verify earlier evidence before reuse. " + " ".join(
            f"{kind} {_link(url)}" for kind, _, _, _, url in paper.notices
        )
    else:
        passage = card.passage("findings") if card else None
        if passage:
            body = f"Reported finding · {_plain(passage.quote)} ({passage.section} {passage.start}–{passage.end})"
        else:
            body = "Finding unknown · no verified passage."
    content = f"{citation}\n  {body}"
    # Preserve the original reference algorithm so notes approved before
    # this upgrade (including targets in the comparison) remain replay-safe.
    identity = question + "\n" + content
    if not paper.notices:
        prefix = "\n  Hypothesis limited to reviewed material · "
        opportunity = _plain(card.opportunity or "") if card else ""
        identity += prefix + (
            opportunity or "Could independent evidence confirm the finding?"
        )
        content += prefix + gap
    digest = hashlib.sha256(identity.encode()).hexdigest()[:20]
    return Addition(question, content, f"Radar reference {digest}")


async def _changes(session, result, note):
    gaps = await session.validate(result)
    pairs = await run_db_off_loop(
        session.db, current_pairs, session.db, [p.item for p in result.papers]
    )
    session.check()
    changes = [_addition(p, gaps[p.item]) for p in result.papers]
    for pair in pairs:
        if pair.status == "confirmed" and pair.source == session.source:
            changes.append(
                Addition(
                    "Human annotations",
                    f"Human-confirmed {pair.kind} · Item {pair.first} and Item {pair.second} (review judgment only)",
                    f"Radar pair {pair.fingerprint}",
                )
            )
    return tuple(a for a in changes if a.marker not in note.content)


def _render(changes):
    groups = {}
    for change in changes:
        groups.setdefault(change.question, []).append(
            f"- {change.content}\n  {change.marker}"
        )
    return "\n\n".join(
        f"### {question}\n" + "\n".join(lines) for question, lines in groups.items()
    )


async def _target(session, result, note_id):
    if not any(
        s.kind == "note" and s.item == note_id
        for s in await session.catalog(result.ref)
    ):
        raise PermissionError("Target note unavailable")
    session.policy.require_allowed(action_id="notes.detail.local")
    note = await session.port.get_note(result.ref, note_id)
    if not note or note.ref != result.ref or note.note_id != note_id:
        raise PermissionError("Target note unavailable")
    session.check()
    return note


async def propose(session: ReviewSession, result: Comparison, note_id: str) -> Draft:
    """Compare cited paper additions against the selected target without saving."""
    note = await _target(session, result, note_id)
    changes = await _changes(session, result, note)
    return Draft(result, note_id, note.version, changes)


async def accept(
    session: ReviewSession, draft: Draft, selected: list[int]
) -> ResearchQuickNote:
    """Rebuild selected entries from live sources and perform one optimistic write."""
    if not selected or any(
        type(i) is not int or not 0 <= i < len(draft.additions) for i in selected
    ):
        raise ValueError("Select additions")
    note = await _target(session, draft.comparison, draft.note_id)
    if note.version != draft.version:
        raise ValueError("Note changed. Review a fresh draft.")
    current = await _changes(session, draft.comparison, note)
    if current != draft.additions:
        raise ValueError("Evidence changed")
    addition = _render([current[i] for i in sorted(set(selected))])
    session.check()
    session.policy.require_allowed(action_id="notes.update.local")
    return await session.port.save_note(
        note.ref,
        ResearchNoteSaveRequest(
            title=note.title,
            content=note.content + "\n\n" + addition,
            note_id=note.note_id,
            expected_version=note.version,
            tags=note.tags,
            message_ids=note.message_ids,
            source_ids=note.source_ids,
        ),
    )
