"""One read of every owner behind the Console Outputs section (TASK-38935).

The UI thread captures an ``OutputsRequest``; ``read_outputs`` then runs on a
worker thread and only reads. Each owner fails on its own (ADR-436).
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any
from uuid import uuid4

from loguru import logger

from tldw_chatbook.Canvas.models import CanvasScope
from tldw_chatbook.Chat.console_outputs import (
    MediaFact,
    OutputEntry,
    OutputsSnapshot,
    Replies,
    ReplyRef,
    canvas_entries,
    chatbook_entries,
    file_entries,
    image_entries,
    note_entries,
    video_entries,
)
from tldw_chatbook.DB.base_db import operation_owned_connection
from tldw_chatbook.DB.conversation_output_queries import linked_notes, reply_times
from tldw_chatbook.Utils.timestamps import as_utc
from tldw_chatbook.Workspaces.change_bounds import change_review_enabled_globally
from tldw_chatbook.Workspaces.change_review_consent import ChangeReviewState
from tldw_chatbook.Workspaces.models import RuntimeBindingStatus
from tldw_chatbook.Workspaces.registry_service import same_local_folder


@dataclass(frozen=True, slots=True)
class OutputsRequest:
    """What the UI thread captured about the chat to read.

    A message ID here is the saved one, or the native one if it is unsaved.

    Attributes:
        session_id: The native Console session.
        conversation_id: The saved conversation, or ``None`` without one.
        run_conversation_id: How runs and Canvases are keyed: the saved
            conversation's ID, else the session's.
        workspace_id: The chat's workspace.
        temporary: Whether the chat is temporary.
        branch_ids: The active branch, from ``canvas_active_path_message_ids``.
        reply_ids: The assistant replies within ``branch_ids``, in order.
        known_ids: In a temporary chat, every message ID on any branch.
        unsaved_ids: In a saved chat, the branch IDs with no saved row yet.
        images: Generated images.
        videos: Generated videos.
    """

    session_id: str
    conversation_id: str | None
    run_conversation_id: str
    workspace_id: str
    temporary: bool
    branch_ids: tuple[str, ...]
    reply_ids: tuple[str, ...]
    known_ids: frozenset[str]
    unsaved_ids: frozenset[str]
    images: tuple[MediaFact, ...]
    videos: tuple[MediaFact, ...]


@dataclass(frozen=True, slots=True)
class OutputsSources:
    """The owners to read; any may be ``None``.

    An absent ``canvas``, ``runs_db``, ``notes_db`` or ``chatbooks`` holds nothing.
    The others answer a question about the chat, so their absence is a failure:
    ``chat_db`` places a saved chat's replies, ``video_store`` says whether a video
    is still there, and ``registry`` whether changes are tracked.

    Attributes:
        chat_db: The ``CharactersRAGDB`` holding the conversation and its Canvases.
        notes_db: The ``CharactersRAGDB`` holding the notes.
        runs_db: The ``AgentRunsDB``.
        canvas: The ``ConsoleCanvasController``.
        video_store: The ``VideoStore``.
        chatbooks: The ``LocalChatbookService``.
        registry: The ``LocalWorkspaceRegistryService``.
    """

    chat_db: Any
    notes_db: Any
    runs_db: Any
    canvas: Any
    video_store: Any
    chatbooks: Any
    registry: Any


def _replies(request: OutputsRequest, chat_db: Any) -> Replies:
    """Index every message an output could name as its source."""
    times: dict[str, Any] = {}
    if request.conversation_id is not None:
        with operation_owned_connection(chat_db, read_only=True):
            times = reply_times(chat_db, request.conversation_id)
    branch = frozenset(request.branch_ids)
    ordinals = {reply_id: n for n, reply_id in enumerate(request.reply_ids, start=1)}
    others = [i for i in request.branch_ids if i not in ordinals]
    other_ordinals = {message_id: n for n, message_id in enumerate(others, start=1)}
    return {
        message_id: ReplyRef(
            on_branch=message_id in branch,
            created_at=as_utc(times.get(message_id)),
            ordinal=ordinals.get(message_id, other_ordinals.get(message_id)),
            is_reply=message_id not in other_ordinals,
        )
        for message_id in {*times, *request.known_ids, *branch}
    }


def _video_status(store: Any, fact: MediaFact) -> str:
    """Tell a temporary file from a recovered copy, which the store keeps apart."""
    status, path = store.resolve_state(
        fact.reply_id, fact.video_name, extension=fact.video_extension
    )
    if status != "ready" or path is None:
        return "missing"
    return "temporary" if path.is_relative_to(store.root) else "saved"


def _read_canvases(
    request: OutputsRequest, sources: OutputsSources, replies: Replies
) -> list[OutputEntry]:
    # The Canvas owner refuses a whole branch over one ID with no saved row, such
    # as the reply that is streaming now.
    branch = tuple(i for i in request.branch_ids if i not in request.unsaved_ids)
    if sources.canvas is None or not branch:
        return []
    if not request.temporary and request.conversation_id is None:
        return []  # Not saved yet, so there is nothing to check the branch against.
    scope = CanvasScope(
        request.session_id,
        request.run_conversation_id,
        branch,
        None,
        None,
        run_id=str(uuid4()),
        ephemeral=request.temporary,
    )
    # The controller opens its own handle; this outer scope keeps it a plain read.
    with operation_owned_connection(sources.chat_db, read_only=True):
        items = sources.canvas.list_session_canvases(scope, temporary=request.temporary)
    return canvas_entries(items, replies, temporary=request.temporary)


def _is_tracking_off(request: OutputsRequest, registry: Any) -> bool:
    if not change_review_enabled_globally():
        return True
    consent = registry.read_change_review_consent(request.workspace_id).state
    if consent is ChangeReviewState.UNAVAILABLE:
        raise RuntimeError("change review consent is unavailable")
    return consent is ChangeReviewState.DISABLED


def _read_files(
    request: OutputsRequest, sources: OutputsSources, replies: Replies
) -> tuple[list[OutputEntry], bool]:
    """Return the changed-files entries and whether tracking is off."""
    runs_db, registry = sources.runs_db, sources.registry
    rows: list[dict[str, Any]] = []
    if runs_db is not None:
        with operation_owned_connection(runs_db, read_only=True):
            rows = runs_db.change_snapshots_for_conversation(
                request.run_conversation_id
            )

    @cache
    def folders() -> tuple[Any, ...]:
        # Read once, and only if a row needs it: this looks at each one on disk.
        return registry.list_folder_bindings(request.workspace_id)

    @cache
    def folder_state(root: str) -> str:
        path = Path(root)
        for folder in folders():  # Folders of one workspace never overlap.
            linked = Path(folder.locator)
            if not any(same_local_folder(p, linked) for p in (path, *path.parents)):
                continue
            if folder.status is RuntimeBindingStatus.BLOCKED:
                return "held"  # It came with an import nobody has reviewed yet.
            if folder.status is RuntimeBindingStatus.MISSING:
                return "missing"
            # A nested repository has its own root and can go on its own.
            # Path.is_dir would raise if a folder above it cannot be searched.
            return "linked" if os.path.isdir(root) else "missing"
        return "unlinked"

    with operation_owned_connection(getattr(registry, "db", None), read_only=True):
        tracking_off = _is_tracking_off(request, registry)
        return file_entries(rows, replies, folder_state), tracking_off


def _read_notes(
    request: OutputsRequest, sources: OutputsSources, replies: Replies
) -> list[OutputEntry]:
    if sources.notes_db is None or request.conversation_id is None:
        return []
    with operation_owned_connection(sources.notes_db, read_only=True):
        rows = linked_notes(sources.notes_db, request.conversation_id)
    return note_entries(rows, replies)


def _read_chatbooks(
    request: OutputsRequest, sources: OutputsSources, replies: Replies
) -> list[OutputEntry]:
    if sources.chatbooks is None or request.conversation_id is None:
        return []
    snapshot = sources.chatbooks.artifact_read_snapshot()
    records = snapshot.records_for_conversation(request.conversation_id)
    return chatbook_entries(records, replies)


def read_outputs(request: OutputsRequest, sources: OutputsSources) -> OutputsSnapshot:
    """Read what one conversation produced. Blocking: call it on a worker thread.

    This writes nothing itself, but the video store may finish its own interrupted
    recovery work when it opens an existing recovery catalog.

    A source that fails is named in ``failed`` and the others still appear. If the
    conversation's messages cannot be read, no output can be placed on or off the
    active branch, so every source fails.

    Args:
        request: The chat, branch and media captured on the UI thread.
        sources: The owners to read.

    Returns:
        Every output on the active branch or with an unknown reply.
    """
    entries: list[OutputEntry] = []
    failed: list[str] = []
    replies: Replies = {}
    tracking_off = False

    def files() -> list[OutputEntry]:
        nonlocal tracking_off
        found, tracking_off = _read_files(request, sources, replies)
        return found

    readers: dict[str, Callable[[], list[OutputEntry]]] = {
        "Images": lambda: image_entries(
            request.images, replies, temporary=request.temporary
        ),
        "Videos": lambda: video_entries(
            request.videos,
            replies,
            {
                fact.reply_id: _video_status(sources.video_store, fact)
                for fact in request.videos
            },
        ),
        "Canvases": lambda: _read_canvases(request, sources, replies),
        "File changes": files,
        "Notes": lambda: _read_notes(request, sources, replies),
        "Chatbook artifacts": lambda: _read_chatbooks(request, sources, replies),
    }
    try:
        replies = _replies(request, sources.chat_db)
    except Exception as exc:  # noqa: BLE001 -- shown to the user as failed sources
        _log_failure("Messages", exc)
        return OutputsSnapshot(entries=(), failed=tuple(readers))
    for source, read in readers.items():
        try:
            entries.extend(read())
        except Exception as exc:  # noqa: BLE001 -- one source must not hide the rest
            _log_failure(source, exc)
            failed.append(source)
    return OutputsSnapshot(tuple(entries), tuple(failed), tracking_off)


def _log_failure(source: str, exc: Exception) -> None:
    # The type only: an owner's message may name a file or quote a title.
    logger.warning(
        "Console outputs: {} could not be read ({})", source, type(exc).__name__
    )
