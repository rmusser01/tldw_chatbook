"""Pure projection of a conversation's outputs into Inspector rows (TASK-38935).

Owner records (messages, Canvases, change snapshots, notes, Chatbook
artifacts) become ``OutputEntry`` values, and those become one
``ConsoleInspectorSectionState``. No Textual, no storage access and no writes:
the caller reads the owners and passes plain records in (ADR-436).
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import PurePath
from typing import TYPE_CHECKING, Any

from tldw_chatbook.Chat.console_inspector_state import (
    ConsoleInspectorSectionState,
    InspectorSectionRow,
)
from tldw_chatbook.Chat.console_save_targets import _collapse_whitespace
from tldw_chatbook.Utils.timestamps import as_utc

if TYPE_CHECKING:
    from tldw_chatbook.Canvas.models import CanvasListItem

OUTPUTS_SECTION_ID = "outputs"
MAX_OUTPUT_ROWS = 50

#: Where every title starts, and every status under it: "Chatbook" and one space.
#: ``_console_goals_tools.tcss`` repeats this number for the status.
TITLE_COLUMN = 9

_MAX_TITLE_CHARS = 80
#: Textual paints ESC and C1 bytes as they are, so a saved title could drive
#: the terminal; bidirectional controls would reorder the rest of the line, and
#: a lone surrogate cannot be encoded at all.
_UNPAINTABLE = re.compile(
    r"[\x00-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069\ud800-\udfff]"
)
#: ``CHANGE_KIND_SUBAGENT_POST_TURN`` and ``CHANGE_KIND_TURN_CONCURRENT_SUBAGENT``
#: in the (heavy) ``console_agent_bridge``.
_SUBAGENT_POST_TURN = "subagent_post_turn"
_CONCURRENT_SUBAGENT = "turn_concurrent_subagent"
_RUN_SUPERSEDED = "superseded"
_EARLIEST = datetime.min.replace(tzinfo=timezone.utc)
_LATEST = datetime.max.replace(tzinfo=timezone.utc)


@dataclass(frozen=True, slots=True)
class ReplyRef:
    """The message an output came from: nearly always an assistant reply.

    Attributes:
        on_branch: Whether the message is on the active branch.
        created_at: When it was first saved, in UTC; ``None`` in a temporary chat.
        ordinal: Its 1-based number among the active branch's assistant replies,
            or among its other messages if it is not a reply.
        is_reply: Whether it is an assistant reply. A note can come from the
            user's own message. Known only for messages on the branch.
    """

    on_branch: bool
    created_at: datetime | None
    ordinal: int | None
    is_reply: bool = True


#: Keyed by the saved message ID, or the native one if the message is unsaved.
Replies = Mapping[str, ReplyRef]


@dataclass(frozen=True, slots=True)
class MediaFact:
    """What one image or video reply says about its media, without the bytes.

    Attributes:
        reply_id: The reply's key in ``Replies``.
        prompt: The generation prompt, shown as the title.
        versions: How many versions the reply holds.
        versions_with_data: How many of them still have their data.
        video_name: The stored video's name.
        video_extension: The stored video's extension.
    """

    reply_id: str
    prompt: str
    versions: int = 1
    versions_with_data: int = 1
    video_name: str = ""
    video_extension: str = ""


@dataclass(frozen=True, slots=True)
class OutputEntry:
    """One listed output.

    Attributes:
        key: Stable identity, e.g. ``canvas:<id>`` or ``files:<run_id>:<root>``.
        kind: Image, Video, Canvas, Files, Note or Chatbook.
        title: Plain one-line text.
        status: What is known about the item now, e.g. ``saved``.
        tone: Row status class: ``""``, ``blocked`` or ``error``.
        reply: The source reply, or ``None`` when it cannot be found.
        created_at: The item's own time, if it has one. It orders items of one
            reply, and stands in for the reply's time when ``reply`` is ``None``.
    """

    key: str
    kind: str
    title: str
    status: str
    tone: str
    reply: ReplyRef | None
    created_at: datetime | None


@dataclass(frozen=True, slots=True)
class OutputsSnapshot:
    """One finished read of every owner.

    Attributes:
        entries: Everything found, in any order.
        failed: Sources that could not be read, e.g. ``Notes``.
        tracking_off: Whether Change Review is off for the workspace.
    """

    entries: tuple[OutputEntry, ...]
    failed: tuple[str, ...] = ()
    tracking_off: bool = False


def _title(value: Any) -> str:
    text = _collapse_whitespace(_UNPAINTABLE.sub(" ", str(value or "")))
    if len(text) > _MAX_TITLE_CHARS:
        text = text[: _MAX_TITLE_CHARS - 1].rstrip() + "…"
    return text or "Untitled"


def _find_reply(replies: Replies, message_id: Any) -> ReplyRef | None:
    return replies.get(str(message_id or ""))


def _on_branch(entries: Iterable[OutputEntry]) -> list[OutputEntry]:
    """Drop entries whose reply is known to be on another branch."""
    return [e for e in entries if e.reply is None or e.reply.on_branch]


def image_entries(
    facts: Iterable[MediaFact], replies: Replies, *, temporary: bool
) -> list[OutputEntry]:
    """Project generated images, one entry per reply.

    Args:
        facts: One fact per image reply.
        replies: Known replies by ID.
        temporary: Whether the chat is temporary.

    Returns:
        Entries whose reply is on the active branch or unknown.
    """

    def entry(fact: MediaFact) -> OutputEntry:
        title = _title(fact.prompt)
        if fact.versions > 1:
            title = f"{title}, {fact.versions} versions"
        lost = fact.versions - fact.versions_with_data
        if fact.versions_with_data <= 0:
            status, tone = "missing", "blocked"
        elif lost > 0:
            status, tone = f"{lost} of {fact.versions} versions missing", "blocked"
        else:
            status, tone = "temporary" if temporary else "saved", ""
        return OutputEntry(
            key=f"image:{fact.reply_id}",
            kind="Image",
            title=title,
            status=status,
            tone=tone,
            reply=_find_reply(replies, fact.reply_id),
            created_at=None,
        )

    return _on_branch(map(entry, facts))


def video_entries(
    facts: Iterable[MediaFact], replies: Replies, statuses: Mapping[str, str]
) -> list[OutputEntry]:
    """Project generated videos, one entry per reply.

    Args:
        facts: One fact per video reply.
        replies: Known replies by ID.
        statuses: ``temporary``, ``saved`` or ``missing`` by ``reply_id``; a
            reply with no status counts as ``missing``.

    Returns:
        Entries whose reply is on the active branch or unknown.
    """

    def entry(fact: MediaFact) -> OutputEntry:
        status = statuses.get(fact.reply_id, "missing")
        return OutputEntry(
            key=f"video:{fact.reply_id}",
            kind="Video",
            title=_title(fact.prompt),
            status=status,
            tone="blocked" if status == "missing" else "",
            reply=_find_reply(replies, fact.reply_id),
            created_at=None,
        )

    return _on_branch(map(entry, facts))


def canvas_entries(
    items: Iterable[CanvasListItem], replies: Replies, *, temporary: bool
) -> list[OutputEntry]:
    """Project Canvases, one entry each at the active branch's revision.

    Args:
        items: Canvases reachable from the active branch.
        replies: Known replies by ID.
        temporary: Whether the chat is temporary.

    Returns:
        Entries whose reply is on the active branch or unknown.
    """
    return _on_branch(
        OutputEntry(
            key=f"canvas:{item.canvas_id}",
            kind="Canvas",
            title=f"{_title(item.title)}, rev {item.sequence}",
            status="temporary" if temporary else "saved",
            tone="",
            reply=_find_reply(replies, item.origin.message_id),
            created_at=None,
        )
        for item in items
    )


def _changed(rows: Iterable[Mapping[str, Any]]) -> int:
    return sum(int(row.get("files_changed") or 0) for row in rows)


def _undone(row: Mapping[str, Any]) -> int:
    """Count a window's reverted paths; a malformed value counts as none."""
    try:
        paths = json.loads(row.get("reverted") or "[]")
    except (TypeError, ValueError):
        return 0
    return len(paths) if isinstance(paths, list) else 0


def _file_status(
    windows: list[Mapping[str, Any]], root: str, folder_state: Callable[[str], str]
) -> tuple[str, str]:
    """Return the status and tone of one run and folder.

    Undone counts are never added across windows, as the same file may be in both.
    """
    if any(row.get("tracking_error") for row in windows):
        return "tracking failed", "error"
    folder = folder_state(root)
    if folder == "unlinked":
        return "folder no longer linked", "blocked"
    if folder == "held":
        return "folder held for review", "blocked"
    if folder == "missing":
        return "folder missing", "blocked"
    counts = [(_undone(row), _changed([row])) for row in windows]
    if not any(undone for undone, _ in counts):
        return "on disk", ""
    if all(undone >= total for undone, total in counts):
        return "undone", ""
    worded = ", then ".join(f"{undone} of {total}" for undone, total in counts)
    return f"{worded} undone", ""


def file_entries(
    rows: Iterable[Mapping[str, Any]],
    replies: Replies,
    folder_state: Callable[[str], str],
) -> list[OutputEntry]:
    """Project changed files, one entry per run and folder.

    A turn's own record and the one for its sub-agents' later work share an
    entry. Their counts are worded apart, as the same file may be in both. A turn
    recorded while an earlier turn's sub-agent was writing says so, because some
    of its changes may not be its own.

    Args:
        rows: ``AgentRunsDB.change_snapshots_for_conversation`` rows.
        replies: Known replies by ID.
        folder_state: Returns ``linked``, ``missing``, ``held`` or ``unlinked`` for
            a root.

    Returns:
        Entries whose reply is on the active branch or unknown.
    """
    groups: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for row in rows:
        if row.get("run_status") == _RUN_SUPERSEDED:
            continue
        if row.get("files_changed") or row.get("tracking_error"):
            key = (str(row.get("run_id") or ""), str(row.get("root") or ""))
            groups.setdefault(key, []).append(row)

    entries = []
    for (run_id, root), windows in groups.items():
        first = windows[0]
        # A queued agent has no reply of its own, only the message that asked it.
        reply = _find_reply(
            replies,
            first.get("assistant_message_id") or first.get("queued_owner_message_id"),
        )
        if reply is not None and not reply.on_branch:
            continue  # Before folder_state, which may look at the disk.
        own = [row for row in windows if row.get("kind") != _SUBAGENT_POST_TURN]
        later = [row for row in windows if row.get("kind") == _SUBAGENT_POST_TURN]
        by_turn, by_subagents = _changed(own), _changed(later)
        parts = []
        if by_turn:
            parts.append(f"{by_turn} changed")
        if by_subagents:
            lead = "then " if by_turn else ""
            noun = "" if by_turn else "changed "
            parts.append(f"{lead}{by_subagents} {noun}by sub-agents")
        parts.append(_title(PurePath(root).name or root))
        status, tone = _file_status([*own, *later], root, folder_state)
        if _changed(row for row in own if row.get("kind") == _CONCURRENT_SUBAGENT):
            # Here and not in the title, which is cut to one line.
            status += ", with sub-agent overlap"
        entries.append(
            OutputEntry(
                key=f"files:{run_id}:{root}",
                kind="Files",
                title=", ".join(parts),
                status=status,
                tone=tone,
                reply=reply,
                created_at=as_utc(first.get("created_at")),
            )
        )
    return entries


def note_entries(
    rows: Iterable[Mapping[str, Any]], replies: Replies
) -> list[OutputEntry]:
    """Project notes linked to the conversation.

    Args:
        rows: Mappings with ``id``, ``title``, ``created_at`` and ``message_id``.
        replies: Known replies by ID.

    Returns:
        Entries whose reply is on the active branch or unknown.
    """
    return _on_branch(
        OutputEntry(
            key=f"note:{row.get('id')}",
            kind="Note",
            title=_title(row.get("title")),
            status="saved",
            tone="",
            reply=_find_reply(replies, row.get("message_id")),
            created_at=as_utc(row.get("created_at")),
        )
        for row in rows
    )


def chatbook_entries(
    records: Iterable[Mapping[str, Any]], replies: Replies
) -> list[OutputEntry]:
    """Project Chatbook artifacts saved from the conversation.

    Args:
        records: Registry records already matched to the conversation.
        replies: Known replies by ID.

    Returns:
        Entries whose reply is on the active branch or unknown.
    """

    def entry(record: Mapping[str, Any]) -> OutputEntry:
        metadata = record.get("metadata")
        if not isinstance(metadata, Mapping):
            metadata = {}
        return OutputEntry(
            key=f"chatbook:{record.get('chatbook_id', record.get('id'))}",
            kind="Chatbook",
            title=_title(record.get("name")),
            status="saved",
            tone="",
            reply=_find_reply(replies, metadata.get("message_id")),
            created_at=as_utc(record.get("created_at")),
        )

    return _on_branch(map(entry, records))


def _sort_key(entry: OutputEntry) -> tuple[datetime, int, datetime]:
    """Order by the reply's time, then its number, then the item's own time.

    A known reply with no time is not saved yet, so it is the newest. In a
    temporary chat that is every reply, which leaves their numbers to decide.
    An item with no time of its own was made with the reply, so before the rest.
    """
    own = entry.created_at or _EARLIEST
    if entry.reply is None:
        return own, 0, own
    return entry.reply.created_at or _LATEST, entry.reply.ordinal or 0, own


def _reply_label(reply: ReplyRef | None, now: datetime) -> str:
    noun = "message" if reply is not None and not reply.is_reply else "reply"
    if reply is not None and reply.created_at is not None:
        try:
            local = reply.created_at.astimezone()
        except (OverflowError, ValueError, OSError):  # Outside the platform's range.
            pass
        else:
            if local.date() == now.astimezone().date():
                return f"{noun} at {local:%H:%M}"
            return f"{noun} {local:%b} {local.day}, {local:%H:%M}"
    if reply is not None and reply.ordinal is not None:
        return f"{noun} {reply.ordinal}"
    return "source reply unknown"


def outputs_section_state(
    snapshot: OutputsSnapshot | None, *, now: datetime
) -> ConsoleInspectorSectionState:
    """Build the Outputs section's rows, count and notice.

    Args:
        snapshot: The finished read, or ``None`` while the first one runs.
        now: The current time, which decides whether a reply was today.

    Returns:
        At most ``MAX_OUTPUT_ROWS`` rows, newest first, with the full count as
        the summary and one notice line per thing the rows do not say. The
        summary is empty when nothing is listed because a source failed.
    """
    if snapshot is None:
        return ConsoleInspectorSectionState(
            rows=(), summary="", notice="Reading outputs…"
        )
    entries = sorted(snapshot.entries, key=_sort_key, reverse=True)
    rows = tuple(
        InspectorSectionRow(
            row_id=entry.key,
            primary_text=f"{entry.kind:<{TITLE_COLUMN}}{entry.title}",
            secondary_text=f"{entry.status} · {_reply_label(entry.reply, now)}",
            status=entry.tone,
            # The narrowest panel would cut the reply label off one line.
            wrap_secondary=True,
        )
        for entry in entries[:MAX_OUTPUT_ROWS]
    )
    notices = []
    if not entries and not snapshot.failed:
        notices.append("No outputs in this conversation yet.")
    if len(entries) > MAX_OUTPUT_ROWS:
        notices.append(f"{len(entries) - MAX_OUTPUT_ROWS} older not shown")
    notices.extend(f"{source} couldn't be read" for source in snapshot.failed)
    if snapshot.tracking_off:
        notices.append("File changes aren't tracked here")
    summary = "" if snapshot.failed and not entries else str(len(entries))
    return ConsoleInspectorSectionState(
        rows=rows, summary=summary, notice="\n".join(notices)
    )
