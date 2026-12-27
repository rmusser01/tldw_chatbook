"""When the Console's Outputs section reads, and what it shows (TASK-38935).

The UI thread captures the chat, ``read_outputs`` runs on a worker thread, and
the result is shown only if it is the newest read of a chat, branch and workspace
that are still current. Nothing is read while the panel or the section is closed.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from loguru import logger
from textual.css.query import QueryError

from ...Chat.console_chat_models import FEEDBACK_ACTIVE_RUN_STATUSES, ConsoleMessageRole
from ...Chat.console_inspector_state import ConsoleInspectorSectionState
from ...Chat.console_outputs import (
    OUTPUTS_SECTION_ID,
    MediaFact,
    OutputsSnapshot,
    outputs_section_state,
)
from ...Widgets.Console.console_inspector_section import ConsoleInspectorSection

if TYPE_CHECKING:
    from ...Chat.console_chat_models import ConsoleRunStatus
    from ...Chat.console_chat_store import ConsoleChatSession, ConsoleChatStore
    from ...Chat.console_outputs_reader import OutputsRequest, OutputsSources

_CLOSED = ConsoleInspectorSectionState(rows=(), summary="")
_UNREADABLE = OutputsSnapshot(entries=(), failed=("Outputs",))
#: A replaced read keeps its pool thread until it ends, however long that takes.
_MAX_LIVE_READS = 2


@dataclass(slots=True)
class _Reads:
    """What one mounted section has read.

    Attributes:
        count: Reads started or given up; only the newest may be shown.
        key: The chat the newest read is for (see ``_current``), ``None`` before
            the first, or the session alone when the result was not shown.
        runs_seen: How much of the session's run history that read covers.
        publications: The change-record revision when that read started.
        running: Whether that read has not landed yet.
        shown: Whether the session's rows are on screen.
    """

    count: int = 0
    key: tuple[Any, ...] | None = None
    runs_seen: int = 0
    publications: int = 0
    running: bool = False
    shown: bool = False


def _reads(section: ConsoleInspectorSection) -> _Reads:
    """Return the section's own record, so a rebuilt section reads afresh."""
    return section.__dict__.setdefault("_outputs_reads", _Reads())


def _section(screen: Any) -> ConsoleInspectorSection | None:
    try:
        return screen.query_one("#console-outputs-section", ConsoleInspectorSection)
    except QueryError:
        return None


def _open_section(screen: Any) -> ConsoleInspectorSection | None:
    """Return the section if the panel and the section are both open."""
    rail_state = getattr(screen, "_last_console_rail_state", None)
    if not getattr(rail_state, "right_open", False):
        return None
    section = _section(screen)
    return section if section is not None and section.open else None


def _current(
    screen: Any,
) -> tuple[ConsoleChatStore, ConsoleChatSession, tuple[Any, ...]] | None:
    """Return the store, the active session and the four values a read is for."""
    store = screen._console_chat_store
    if store is None:
        return None
    session = next(
        (item for item in store.sessions() if item.id == store.active_session_id), None
    )
    if session is None:
        return None
    key = (
        session.id,
        session.persisted_conversation_id,
        store.active_leaf(session.id),
        session.workspace_id,
    )
    return store, session, key


def _run_history(
    screen: Any, session_id: str
) -> tuple[bool, Sequence[ConsoleRunStatus]]:
    """Return whether the session's reply is running, and its run statuses."""
    controller = screen._console_chat_controller
    if controller is None:
        return False, ()
    running = (
        controller.run_state_for(session_id).status in FEEDBACK_ACTIVE_RUN_STATUSES
    )
    return running, controller.run_state_history_for(session_id)


def _publications(screen: Any) -> int:
    """Return how often changed files were recorded, for any chat.

    They are written on another thread after the reply has ended. The Console
    keeps syncing until they are.
    """
    coordinator = screen._console_runtime().change_review_coordinator
    return coordinator.publication_signal.snapshot().revision if coordinator else 0


def sync(screen: Any) -> None:
    """Read again if the chat changed, a reply finished or its files were recorded.

    Runs on every Console sync, so it compares a few values and reads nothing
    itself. While a reply runs, a change waits for its end unless the section has
    nothing to show yet. Newly recorded files wait for a read in progress.

    Never raises: the rest of the Console's sync comes after it.

    Args:
        screen: The Console screen.
    """
    _guarded(screen, _sync_open)


def _sync_open(screen: Any, section: ConsoleInspectorSection) -> None:
    current = _current(screen)
    if current is None:
        _forget(section)
        return
    key, reads = current[2], _reads(section)
    if reads.key is not None and reads.key[0] == key[0]:
        running, history = _run_history(screen, key[0])
        if running:
            if reads.shown or key == reads.key:
                return
        elif key == reads.key and FEEDBACK_ACTIVE_RUN_STATUSES.isdisjoint(
            history[reads.runs_seen :]
        ):
            if reads.running or reads.publications == _publications(screen):
                return
    _read(screen, section)


def request_refresh(screen: Any) -> None:
    """Read again now, if the section is open.

    Never raises: the save it follows has already succeeded.

    Args:
        screen: The Console screen.
    """
    _guarded(screen, _read)


def _guarded(screen: Any, step: Callable[[Any, ConsoleInspectorSection], None]) -> None:
    """Run ``step`` if the section is open, and show a failure instead of raising."""
    section = None
    try:
        section = _open_section(screen)
        if section is not None:
            step(screen, section)
    except Exception as exc:  # noqa: BLE001 -- see the callers
        failed = outputs_section_state(_UNREADABLE, now=_now())
        if section is None or section.notice != failed.notice:
            _failed(exc)  # Once: every sync may fail the same way.
        if section is not None:
            # The section may be what failed. Forgetting makes the next sync read.
            with suppress(Exception):
                _forget(section)
                section.sync_state(failed)


def handle_toggled(screen: Any, *, open: bool) -> None:
    """Remember the section's open state, and read or forget to match it.

    Args:
        screen: The Console screen.
        open: The state the user just chose.
    """
    screen._set_console_rail_preference(
        section_updates={OUTPUTS_SECTION_ID: open}, notify_on_failure=False
    )
    _follow(screen)


def sync_visibility(screen: Any, *, rail_state: Any) -> None:
    """Mount the section when the panel opens, and read or forget to match it.

    Args:
        screen: The Console screen.
        rail_state: The panel state just applied.
    """
    if rail_state.right_open:
        from .right_rail import ConsoleInspectorRail

        for rail in screen.query("#console-right-rail"):
            if isinstance(rail, ConsoleInspectorRail):
                rail.ensure_outputs_section(outputs_open=rail_state.outputs_open)
    _follow(screen)


def _follow(screen: Any) -> None:
    if _open_section(screen) is not None:
        sync(screen)
    elif (section := _section(screen)) is not None:
        _forget(section)


def _forget(section: ConsoleInspectorSection) -> None:
    """Drop the rows and any read still running."""
    reads = _reads(section)
    if reads.key is None:
        return
    reads.count += 1
    reads.key, reads.running, reads.shown = None, False, False
    section.set_view_all_busy(False)
    section.sync_state(_CLOSED)


def _read(screen: Any, section: ConsoleInspectorSection) -> None:
    """Capture the chat on this thread and start one read of it."""
    current = _current(screen)
    # Quit waits for the reads it finds, so none may start after that.
    if current is None or getattr(screen, "_console_chat_tearing_down", False):
        return
    store, session, key = current
    reads = _reads(section)
    running, history = _run_history(screen, session.id)
    # Before the capture, so files recorded during this read cause another.
    reads.publications = _publications(screen)
    if reads.key is None or reads.key[0] != key[0]:
        reads.shown = False
        section.sync_state(outputs_section_state(None, now=_now()))
    reads.count += 1
    reads.key, reads.running = key, True
    # A running reply's own status stays unseen, so its end is noticed.
    reads.runs_seen = len(history) - running
    section.set_view_all_busy(True)
    try:
        request, sources = _request(store, session), _sources(screen, store)
        screen.run_worker(
            _read_and_show(screen, section, reads.count, key, request, sources),
            group="console-outputs",
            exclusive=True,
            exit_on_error=False,
        )
    except Exception as exc:  # noqa: BLE001 -- one odd chat must not stop the Console
        _show(screen, section, reads.count, key, _failed(exc))


async def _read_and_show(
    screen: Any,
    section: ConsoleInspectorSection,
    number: int,
    key: tuple[Any, ...],
    request: OutputsRequest,
    sources: OutputsSources,
) -> None:
    reads = _reads(section)
    try:
        from ...Backup_Recovery.participants import run_finite_local_worker
        from ...Chat.console_outputs_reader import read_outputs
        from .view_workers import owned_display_read

        places = screen.__dict__.setdefault(
            "_outputs_read_places", asyncio.Semaphore(_MAX_LIVE_READS)
        )
        # Starting a read cancels the one before it, so at most one waits here.
        async with places:
            if number != reads.count or getattr(
                screen, "_console_chat_tearing_down", False
            ):
                raise asyncio.CancelledError  # Closed, or quitting, meanwhile.
            # A cancelled read ends with its thread, so quit retires no owner under
            # it. No one database: ``run_finite_local_worker`` retires what it opens.
            snapshot = await owned_display_read(
                None, run_finite_local_worker, read_outputs, request, sources
            )
    except asyncio.CancelledError:
        if number == reads.count:  # Nothing replaced it, so it still says so.
            reads.running = False
            reads.key = key[:1]  # As in ``_show``: the next sync reads.
            section.set_view_all_busy(False)
        raise
    except Exception as exc:  # noqa: BLE001 -- shown to the user as a failed read
        snapshot = _failed(exc)
    _show(screen, section, number, key, snapshot)


def _show(
    screen: Any,
    section: ConsoleInspectorSection,
    number: int,
    key: tuple[Any, ...],
    snapshot: OutputsSnapshot,
) -> None:
    """Show a finished read, unless a newer one or another chat took its place."""
    reads = _reads(section)
    if number != reads.count or not section.is_attached or section._pruning:
        return
    reads.running = False
    section.set_view_all_busy(False)
    current = _current(screen)
    if current is None or current[2] != key:
        reads.key = key[:1]  # Matches no chat's four values, so the next sync reads.
        return
    reads.shown = True
    section.sync_state(outputs_section_state(snapshot, now=_now()))
    if reads.publications != _publications(screen):
        section.call_later(sync, screen)  # The Console may not sync again.


def _failed(exc: Exception) -> OutputsSnapshot:
    # The type only: the message may name a file or quote a title.
    logger.warning("Console outputs could not be read ({})", type(exc).__name__)
    return _UNREADABLE


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _request(store: ConsoleChatStore, session: ConsoleChatSession) -> OutputsRequest:
    """Capture the chat's branch and media; this walks the branch's messages.

    A temporary chat's other branches are walked too: only its messages say
    which replies it still has.
    """
    from ...Chat.console_outputs_reader import OutputsRequest

    walk = (
        store.all_messages_for_session
        if session.ephemeral
        else store.messages_for_session
    )
    messages = {_storage_id(message): message for message in walk(session.id)}
    branch = store.canvas_active_path_message_ids(session.id)
    replies = [
        (reply_id, messages[reply_id])
        for reply_id in branch
        if messages[reply_id].role is ConsoleMessageRole.ASSISTANT
    ]
    conversation_id = session.persisted_conversation_id
    return OutputsRequest(
        session_id=session.id,
        conversation_id=conversation_id,
        run_conversation_id=conversation_id or session.id,
        workspace_id=session.workspace_id,
        temporary=session.ephemeral,
        branch_ids=branch,
        reply_ids=tuple(reply_id for reply_id, _ in replies),
        known_ids=frozenset(messages) if session.ephemeral else frozenset(),
        unsaved_ids=frozenset(
            i
            for i in branch
            if not session.ephemeral and messages[i].persisted_message_id is None
        ),
        images=tuple(
            MediaFact(
                reply_id,
                reply.generation_metadata[0].prompt,
                len(reply.generation_metadata),
                sum(item.data is not None for item in reply.attachments),
            )
            for reply_id, reply in replies
            if reply.generation_metadata
        ),
        videos=tuple(
            MediaFact(
                reply_id,
                reply.video_metadata.prompt,
                video_name=reply.video_metadata.name,
                video_extension=_video_extension(reply.video_metadata.container),
            )
            for reply_id, reply in replies
            if reply.video_metadata is not None
        ),
    )


def _storage_id(message: Any) -> str:
    from .video import ConsoleVideoController

    return ConsoleVideoController._video_storage_message_id(message)


def _video_extension(container: object) -> str:
    """Return the file extension, or ``""``, which the store finds no video for."""
    from ...Video_Generation.video_formats import canonical_video_extension

    try:
        return canonical_video_extension(container)
    except ValueError:
        return ""


def _sources(screen: Any, store: ConsoleChatStore) -> OutputsSources:
    """Collect the owners the app already has open; opens none itself."""
    from ...Chat.console_outputs_reader import OutputsSources
    from .side_chat_retention import _app_value
    from .wiring import _review_selection_agent_runs_db

    app = screen.app_instance
    notes = _app_value(lambda: app.notes_scope_service)
    return OutputsSources(
        chat_db=getattr(store.persistence, "db", None),
        # Not ``notes_db()``, which can open a handle.
        notes_db=getattr(
            getattr(notes, "local_notes_service", None), "unified_db_template", None
        ),
        runs_db=_review_selection_agent_runs_db(screen),
        canvas=screen._console_runtime().canvas_controller,
        video_store=_app_value(lambda: app.generated_video_store),
        chatbooks=_app_value(lambda: app.local_chatbook_service),
        registry=_app_value(lambda: app.workspace_registry_service),
    )
