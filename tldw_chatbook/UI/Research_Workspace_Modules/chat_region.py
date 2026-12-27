"""Research's mounted conversation, composer, and explicit consent controls."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import replace
from typing import Any

from loguru import logger
from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.message import Message
from textual.widgets import (
    Button,
    Checkbox,
    Collapsible,
    Input,
    ListView,
    Select,
    Static,
    TextArea,
)

from ...Chat.console_chat_models import derive_console_session_title
from ...Research_Workspace.chat_models import (
    ResearchChatMode,
    ResearchChatSessionRequest,
    ResearchChatStaleError,
    ResearchChatTurnRequest,
    ResearchRetrievalSettings,
    may_repeat_sources,
)
from ...Research_Workspace.chat_service import ResearchChatStopped, unless_stopped
from ...Research_Workspace.contracts import (
    CapabilityUnavailableError,
    QualifiedWorkspaceRef,
    WorkspaceDataSource,
)
from ...Research_Workspace.egress_consent import ResearchEgressConsentService
from ...Research_Workspace.layout_state import ResearchPanePreferences
from ...Research_Workspace.overlay_store import (
    OverlayConflictError,
    ResearchChatPreferences,
    ResearchPresentationOverlay,
)
from ...Utils.prune_safe_select import PruneSafeMountMixin
from ...Widgets.confirmation_dialog import ConfirmationDialog, await_quit_prompt
from .chat_message import ResearchChatMessage, ResearchChatMessageEditor
from .citation_detail import ResearchCitationDetail
from .quick_note_modals import ResearchNoteSwitchRecoveryModal
from .saved_messages_section import ResearchSavedMessagesSection

_SESSION_PAGE = 50
_SESSION_LOOKUP_PAGES = 10
_UNSAVED_ANSWER = (
    "The last answer here was not saved. Retry saves it without asking the provider "
    "again."
)
#: Messages one read returns. A full page means that earlier ones may exist.
_MESSAGE_PAGE = 100
_TITLE_CHARS = 60


class _DraftConflictError(OverlayConflictError):
    """Another window saved a different draft since this one was read."""


class ResearchChatRegion(PruneSafeMountMixin, Vertical):
    """Publish conversation results only to their still-current workspace."""

    can_focus = True

    class OverlayUpdated(Message):
        def __init__(self, overlay: ResearchPresentationOverlay) -> None:
            super().__init__()
            self.overlay = overlay

    class CaptureRequested(Message):
        def __init__(self, ref: QualifiedWorkspaceRef, row: Mapping[str, Any]) -> None:
            super().__init__()
            self.ref = ref
            self.row = row

    class MessageSelectionChanged(Message):
        def __init__(self, ref: QualifiedWorkspaceRef | None, available: bool) -> None:
            super().__init__()
            self.ref = ref
            self.available = available

    def __init__(self, *, controller=None, overlay_store=None, **kwargs) -> None:
        super().__init__(**kwargs)
        self.controller = controller
        self.overlay_store = overlay_store
        self.ref = None
        self._generation = 0
        self._session = ""
        self._sessions = ()
        self._more_sessions = False
        self._session_offset = 0
        self._load_failed = False
        self._ready = False
        self._busy = False
        self._cancel = None
        self._retry = None
        self._retry_stale = False
        self._resume = None
        self._session_request = None
        self._more_messages = False
        self._saved_preferences = None
        self._saved_draft = ""
        self._draft_from_sources = False
        self._overlay_lock = asyncio.Lock()
        self._undo = None
        self._editing = False
        self._speech_destination = None

    def compose(self) -> ComposeResult:
        yield Static(
            "Grounded Chat", id="research-chat-heading", classes="research-pane-title"
        )
        yield Static(
            "Select a Research workspace to start a conversation.",
            id="research-chat-status",
            markup=False,
        )
        yield Static(
            "Processing route appears before sending.",
            id="research-chat-route",
            markup=False,
        )
        with VerticalScroll(id="research-chat-scroll"):
            yield from self._compose_controls()
            # Synced messages stay readable while Grounded Chat is unavailable.
            with Collapsible(title="Saved workspace messages", collapsed=True):
                yield ResearchSavedMessagesSection()

    def _compose_controls(self) -> ComposeResult:
        with Vertical(id="research-chat-controls"):
            with Horizontal(classes="research-chat-row"):
                yield Select(
                    [],
                    prompt="Conversation",
                    id="research-chat-session",
                    classes="research-chat-field",
                )
                yield Button(
                    "New", id="research-chat-new", classes="research-chat-action"
                )
                yield Button(
                    "Older",
                    id="research-chat-older",
                    classes="research-chat-action",
                    tooltip="Load older conversations",
                )
            with Horizontal(classes="research-chat-row"):
                yield Select(
                    [
                        ("Sources off", "general"),
                        ("Grounded", "rag"),
                        ("Auto retrieval", "auto"),
                    ],
                    value="auto",
                    allow_blank=False,
                    id="research-chat-mode",
                    classes="research-chat-field",
                )
                yield Input(
                    placeholder="Provider",
                    id="research-chat-provider",
                    classes="research-chat-field",
                )
                yield Input(
                    placeholder="Model",
                    id="research-chat-model",
                    classes="research-chat-field",
                )
            yield Static(
                "Sources: checking selection", id="research-chat-sources", markup=False
            )
            with Collapsible(title="Retrieval options", collapsed=True):
                with Horizontal(classes="research-chat-row"):
                    yield Select(
                        [("FTS", "fts"), ("Vector", "semantic"), ("Hybrid", "hybrid")],
                        value="fts",
                        allow_blank=False,
                        id="research-chat-retrieval",
                        classes="research-chat-field",
                    )
                    yield Input(
                        "5",
                        placeholder="Results",
                        type="integer",
                        id="research-chat-top-k",
                        classes="research-chat-field",
                        tooltip="Maximum results between 1 and 50",
                    )
                    yield Input(
                        placeholder="Score threshold",
                        type="number",
                        id="research-chat-threshold",
                        classes="research-chat-field",
                    )
                with Horizontal(classes="research-chat-row"):
                    yield Checkbox("Rerank", id="research-chat-rerank")
                    yield Checkbox(
                        "Citations", value=True, id="research-chat-include-citations"
                    )
            with Horizontal(
                id="research-chat-earlier-row", classes="research-chat-row"
            ):
                yield Static(
                    "Earlier messages are not shown.", id="research-chat-earlier-notice"
                )
                yield Button(
                    "Show earlier",
                    id="research-chat-earlier",
                    classes="research-chat-action",
                )
            yield ListView(id="research-chat-transcript")
            yield Static("", id="research-chat-stream", markup=False)
            with Horizontal(
                id="research-chat-message-actions", classes="research-chat-row"
            ):
                yield Button(
                    "Copy",
                    id="research-chat-copy",
                    disabled=True,
                    classes="research-chat-action",
                )
                yield Button(
                    "Citations",
                    id="research-chat-citations",
                    disabled=True,
                    classes="research-chat-action",
                )
                yield Button(
                    "Save to Note",
                    id="research-chat-note",
                    disabled=True,
                    classes="research-chat-action",
                )
                yield Button(
                    "Read aloud",
                    id="research-chat-speak",
                    compact=True,
                    classes="research-chat-action",
                )
            with Horizontal(
                id="research-chat-revision-actions", classes="research-chat-row"
            ):
                yield Button(
                    "Edit",
                    id="research-chat-edit",
                    compact=True,
                    classes="research-chat-action",
                )
                yield Button(
                    "Delete",
                    id="research-chat-delete",
                    compact=True,
                    classes="research-chat-action",
                )
                yield Button(
                    "Undo",
                    id="research-chat-undo",
                    compact=True,
                    classes="research-chat-action",
                )
                yield Button(
                    "Branch",
                    id="research-chat-branch",
                    compact=True,
                    classes="research-chat-action",
                )
                yield Button(
                    "Regenerate",
                    id="research-chat-regenerate",
                    compact=True,
                    classes="research-chat-action",
                )
            yield TextArea(id="research-chat-composer", disabled=True)
            with Horizontal(classes="research-chat-row"):
                yield Button(
                    "Send",
                    id="research-chat-send",
                    variant="primary",
                    disabled=True,
                    classes="research-chat-action",
                )
                yield Button(
                    "Stop",
                    id="research-chat-stop",
                    disabled=True,
                    classes="research-chat-action",
                )
                yield Button(
                    "Clear draft",
                    id="research-chat-clear",
                    disabled=True,
                    classes="research-chat-action",
                )
                yield Button(
                    "Retry",
                    id="research-chat-retry",
                    disabled=True,
                    classes="research-chat-action",
                )

    def on_mount(self) -> None:
        self._sync_controls()

    def set_workspace(self, ref: QualifiedWorkspaceRef | None) -> None:
        if ref == self.ref and not self._load_failed:
            return
        self._load_failed = False
        self.ref = ref
        self._generation += 1
        self._ready = False
        self._session = ""
        self._sessions = ()
        self._more_sessions = False
        self._more_messages = False
        self._retry = self._resume = self._session_request = None
        self._undo = None
        self._speech_destination = None
        self._saved_draft = ""
        self._saved_preferences = None
        self._load_draft("")
        self.query_one("#research-chat-route", Static).update(
            "Processing route appears before sending."
        )
        self.post_message(self.MessageSelectionChanged(ref, False))
        self._sync_sessions()
        self._sync_controls()
        self._status(
            "Loading workspace conversation…"
            if ref
            else "Select a Research workspace to start a conversation."
        )
        self.run_worker(
            self._load_workspace(ref, self._generation),
            group="research-chat-view",
            exclusive=True,
            exit_on_error=False,
        )

    @property
    def _composer(self) -> TextArea:
        return self.query_one("#research-chat-composer", TextArea)

    def _load_draft(self, text: str, *, from_sources: bool = False) -> None:
        """Replace the draft and say whether it holds a Studio output.

        Typing never removes that mark, because undo can bring the output back.
        """
        self._composer.load_text(text)
        self._draft_from_sources = from_sources

    @property
    def _selected_row(self) -> Mapping[str, Any] | None:
        item = self.query_one(ListView).highlighted_child
        return item.row if isinstance(item, ResearchChatMessage) else None

    @property
    def is_busy(self) -> bool:
        return self._busy

    @property
    def blocks_quit(self) -> bool:
        """Busy with more than an open message editor, whose own quit check ran."""
        return self._busy and not self._editing

    @property
    def has_dirty_draft(self) -> bool:
        return self.ref is not None and self._composer.text != self._saved_draft

    def _port(self, ref: QualifiedWorkspaceRef):
        return (
            self.controller.port_for_data_source(ref.data_source)
            if self.controller
            else None
        )

    def _current(self, ref, generation: int) -> bool:
        return self.is_mounted and self.ref == ref and self._generation == generation

    def _status(self, text: str) -> None:
        self.query_one("#research-chat-status", Static).update(text)

    @property
    def conversation_id(self) -> str:
        return self._session

    def _stream(self, text: str) -> None:
        stream = self.query_one("#research-chat-stream", Static)
        stream.update(text)
        stream.display = bool(text)

    async def _load_workspace(self, ref, generation: int) -> None:
        await self.query_one(ListView).clear()
        self._stream("")
        port = self._port(ref) if ref else None
        if port is None or not hasattr(port, "chat_capability"):
            if ref and self._current(ref, generation):
                self._load_failed = True
                self._status("Chat is unavailable for this workspace.")
            return
        try:
            capability = await port.chat_capability(ref)
            if not self._current(ref, generation):
                return
            if not capability.available:
                self._load_failed = True
                self._status(
                    f"{capability.user_message} {capability.recovery_action}".strip()
                )
                return
            overlay = (
                await asyncio.to_thread(self.overlay_store.load, ref)
                if self.overlay_store
                else None
            )
            if not self._current(ref, generation):
                return
            if overlay:
                self._saved_draft = overlay.chat_draft
                self._load_draft(
                    overlay.chat_draft, from_sources=overlay.chat_draft_from_sources
                )
            self._show_preferences(overlay.chat_preferences if overlay else None)
            saved_id = overlay.chat_conversation_id if overlay else ""
            ids = set()
            self._session_offset = 0
            # ponytail: looks through 500 conversations for the remembered one, then
            # opens the newest. A get-by-ID port call would remove the cap.
            for _ in range(_SESSION_LOOKUP_PAGES):
                if not await self._read_sessions(ref, generation):
                    return
                ids = {row.conversation_id for row in self._sessions}
                if not saved_id or saved_id in ids or not self._more_sessions:
                    break
            if saved_id in ids:
                self._session = saved_id
            elif self._sessions and (saved_id or not self._saved_draft):
                self._session = self._sessions[0].conversation_id
            else:
                self._session = ""  # The draft is for a conversation not started yet.
            self._sync_sessions()
            await self._load_transcript(ref, generation, self._session, overlay=overlay)
            if self._current(ref, generation):
                self._ready = True
                self._status(
                    _UNSAVED_ANSWER
                    if self._unsaved_request
                    else "Write a question, or select a saved conversation."
                )
                self._sync_controls()
                self.run_worker(
                    self._resolve_speech(ref, generation),
                    group="research-chat-speech",
                    exclusive=True,
                    exit_on_error=False,
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if self._current(ref, generation):
                self._load_failed = True
                self._show_error(exc, "Chat could not load for this workspace.")

    async def _read_sessions(self, ref, generation: int) -> bool:
        """Append the next page of conversations; False when the view moved on."""
        page = await self._port(ref).list_chat_sessions(
            ref, limit=_SESSION_PAGE, offset=self._session_offset
        )
        if not self._current(ref, generation):
            return False
        known = {row.conversation_id for row in self._sessions}
        self._sessions += tuple(
            row
            for row in page.items
            if row.ref == ref and row.conversation_id not in known
        )
        self._session_offset += len(page.items)
        self._more_sessions = bool(page.has_more and page.items)
        return True

    @on(Button.Pressed, "#research-chat-older")
    def older_sessions(self) -> None:
        self._run(self._load_older_sessions())

    async def _load_older_sessions(self) -> None:
        if await self._read_sessions(self.ref, self._generation):
            self._sync_sessions()
            self._status("Older conversations loaded.")

    def _sync_sessions(self) -> None:
        chooser = self.query_one("#research-chat-session", Select)
        with chooser.prevent(Select.Changed):
            chooser.set_options(
                [(Text(row.title), row.conversation_id) for row in self._sessions]
            )
            chooser.value = self._session or Select.NULL

    def _sync_controls(self) -> None:
        controls = self.query_one("#research-chat-controls")
        controls.display = self._ready or bool(self._saved_draft)
        self.query_one("#research-chat-route").display = self._ready
        disabled = not self._ready or self._busy
        for name in (
            "session",
            "new",
            "older",
            "earlier",
            "mode",
            "provider",
            "model",
            "composer",
            "send",
            "clear",
            "retrieval",
            "top-k",
            "threshold",
            "rerank",
            "include-citations",
        ):
            self.query_one(f"#research-chat-{name}").disabled = disabled
        self.query_one("#research-chat-older", Button).display = self._more_sessions
        self.query_one("#research-chat-earlier-row").display = self._more_messages
        threshold = self.query_one("#research-chat-threshold", Input)
        scored = self._threshold_applies
        threshold.disabled = disabled or not scored
        threshold.placeholder = (
            "Score threshold" if scored else "Threshold: Vector only"
        )
        if not scored:
            threshold.value = ""  # Never show a value that is not applied.
        self.query_one("#research-chat-stop", Button).disabled = (
            not self._busy or self._cancel is None
        )
        retry = self.query_one("#research-chat-retry", Button)
        unsaved = self._unsaved_request
        retry.disabled = disabled or not (unsaved or self._retry or self._resume)
        retry.label = "Regenerate" if self._resume and not unsaved else "Retry"
        for name in ("copy", "note", "citations", "speak"):
            self.query_one(f"#research-chat-{name}", Button).disabled = (
                disabled or self._selected_row is None
            )
        self.query_one("#research-chat-speak", Button).display = (
            self._speech_destination is not None
        )
        port = self._port(self.ref) if self.ref else None
        row = self._selected_row or {}
        actions = {
            "edit": "edit_chat_message",
            "delete": "delete_chat_message",
            "undo": "restore_chat_messages",
            "branch": "branch_chat_session",
            "regenerate": "branch_chat_session",
        }
        visible = False
        for name, method in actions.items():
            button = self.query_one(f"#research-chat-{name}", Button)
            button.display = callable(getattr(port, method, None))
            visible |= button.display
            available = (
                self._undo and self._undo[:2] == (self.ref, self._session)
                if name == "undo"
                else row
            )
            if self.ref and self.ref.data_source is WorkspaceDataSource.SERVER:
                available = type(row.get("version")) is int and (
                    name != "edit" or row.get("sender") == "user"
                )
            button.disabled = disabled or not available
        self.query_one("#research-chat-revision-actions").display = visible

    def sync_sources(self, page, readiness) -> None:
        source_count = len(page.desired_source_ids)
        ready_ids = {
            item.source_id
            for item in readiness
            if not item.stale and (item.fts_ready or item.vector_ready)
        }
        visible = tuple(source for source in page.items if source.selected)
        count = sum(source.source_id in ready_ids for source in visible)
        detail = f"Sources: {source_count} selected"
        if len(visible) == source_count:
            detail += f" · {count} ready"
        titles = ", ".join(source.title for source in visible[:3])
        self.query_one("#research-chat-sources", Static).update(
            f"{detail} · {titles}" if titles else detail
        )

    async def _load_transcript(
        self,
        ref,
        generation: int,
        conversation_id: str,
        *,
        overlay=None,
        save=False,
        keep=False,
        select="",
    ) -> None:
        """Show a conversation; ``save`` also remembers it, once its rows are read.

        ``keep`` reloads as many messages as are shown and stays at the same one,
        or goes to the message ``select``.
        """
        if not self._current(ref, generation):
            return
        transcript = self.query_one(ListView)
        shown = (
            [item.row["id"] for item in transcript.query(ResearchChatMessage)]
            if keep
            else []
        )
        at = transcript.index
        place = [*(shown if at is None else shown[: at + 1]), select]
        rows, more = (), bool(conversation_id)
        while more and (not rows or len(rows) < len(shown)):
            page = await self._port(ref).load_chat_messages(
                ref, conversation_id, **({"skip": len(rows)} if rows else {})
            )
            rows, more = (*page, *rows), len(page) >= _MESSAGE_PAGE
        if not self._current(ref, generation) or conversation_id != self._session:
            return
        if save:
            overlay = await self._save_draft()
            if not self._current(ref, generation):
                return
        await transcript.clear()
        self._more_messages = more
        if rows:
            await transcript.extend(ResearchChatMessage(row) for row in rows)
            # After a deletion, the nearest message above it that is still there.
            index_of = {row["id"]: index for index, row in enumerate(rows)}
            transcript.index = next(
                (index_of[key] for key in reversed(place) if key in index_of),
                len(rows) - 1,
            )
        self._resume = None
        if overlay and rows:
            tail = rows[-1]
            for receipt in reversed(overlay.chat_append_receipts):
                if receipt.conversation_id == conversation_id and (
                    receipt.user_message_id == tail["id"]
                    if receipt.stage == "user_committed"
                    # The question was saved but its reply was lost.
                    else receipt.stage == "pending"
                    and (tail.get("role") or tail.get("sender")) == "user"
                ):
                    self._resume = tail
                    break

    @on(Button.Pressed, "#research-chat-earlier")
    def earlier_messages(self) -> None:
        self._run(self._load_earlier_messages())

    async def _load_earlier_messages(self) -> None:
        ref, generation, session = self.ref, self._generation, self._session
        transcript = self.query_one(ListView)
        shown = [item.row["id"] for item in transcript.query(ResearchChatMessage)]
        rows = await self._port(ref).load_chat_messages(ref, session, skip=len(shown))
        if not self._current(ref, generation) or self._session != session:
            return
        self._more_messages = len(rows) >= _MESSAGE_PAGE
        items = [ResearchChatMessage(row) for row in rows if row["id"] not in shown]
        if items:
            selected = transcript.index
            await transcript.insert(0, items)
            transcript.index = None if selected is None else selected + len(items)
        self._status("Earlier messages loaded." if items else "No earlier messages.")

    @property
    def _unsaved_request(self) -> ResearchChatTurnRequest | None:
        """The turn of a finished answer here that is not saved yet."""
        port = self._port(self.ref) if self.ref and self._session else None
        find = getattr(port, "unsaved_chat_request", None)
        return find(self.ref, self._session) if find else None

    @property
    def _threshold_applies(self) -> bool:
        """Local FTS has no score, and Local Hybrid only scores by rank."""
        local = self.ref and self.ref.data_source is WorkspaceDataSource.LOCAL
        method = self.query_one("#research-chat-retrieval", Select).value
        return not local or method == "semantic"

    @on(Select.Changed, "#research-chat-retrieval")
    def retrieval_changed(self) -> None:
        self._sync_controls()

    def _preferences(self) -> ResearchChatPreferences | None:
        """The options on screen, or None while one of them is not usable."""
        try:
            return ResearchChatPreferences(
                self.query_one("#research-chat-mode", Select).value,
                self.query_one("#research-chat-provider", Input).value.strip(),
                self.query_one("#research-chat-model", Input).value.strip(),
                self._retrieval_options(),
            )
        except ValueError:
            return None

    def _show_preferences(self, saved: ResearchChatPreferences | None) -> None:
        """Show the options last used here, or the app's configured provider."""
        if saved is None:
            defaults = {}
            if self.ref.data_source is WorkspaceDataSource.LOCAL:
                defaults = self.app.app_config.get("chat_defaults") or {}
            mode, options = ResearchChatMode.AUTO, ResearchRetrievalSettings()
            provider = str(defaults.get("provider") or "")
            model = str(defaults.get("model") or "")
        else:
            mode, options = saved.mode, saved.retrieval
            provider, model = saved.provider, saved.model
        for name, value in (
            ("mode", mode.value),
            ("provider", provider),
            ("model", model),
            ("retrieval", options.mode.value),
            ("top-k", str(options.top_k)),
            ("threshold", "" if options.threshold is None else str(options.threshold)),
            ("rerank", options.rerank),
            ("include-citations", options.citations),
        ):
            self.query_one(f"#research-chat-{name}").value = value
        self._saved_preferences = self._preferences()

    def _store_state(
        self,
        ref,
        old_draft,
        new_draft,
        from_sources,
        conversation,
        fingerprint,
        preferences=None,
    ):
        store = self.overlay_store
        if store is None:
            raise ValueError("Device workspace storage is unavailable.")
        for _ in range(3):
            current = store.load(ref)
            current_draft = current.chat_draft if current else ""
            if current_draft not in {old_draft, new_draft}:
                raise _DraftConflictError("The chat draft changed in another session.")
            approvals = current.chat_egress_consents if current else ()
            if fingerprint is not None:
                approvals = ResearchEgressConsentService().approve(
                    fingerprint, approvals
                )
            if (
                current
                and current.chat_conversation_id == conversation
                and current_draft == new_draft
                and current.chat_draft_from_sources == from_sources
                and approvals == current.chat_egress_consents
                and preferences in {None, current.chat_preferences}
            ):
                return current
            try:
                return store.save(
                    ref,
                    current.preferences if current else ResearchPanePreferences(),
                    expected_revision=current.revision if current else 0,
                    chat_draft=new_draft,
                    chat_draft_from_sources=from_sources,
                    chat_conversation_id=conversation,
                    chat_egress_consents=approvals,
                    chat_preferences=preferences,
                )
            except OverlayConflictError:
                continue
        raise OverlayConflictError(
            "The chat draft could not be saved while the workspace was changing."
        )

    async def _save_draft(self, *, fingerprint=None) -> ResearchPresentationOverlay:
        ref, generation, conversation = self.ref, self._generation, self._session
        draft = self._composer.text
        preferences = self._preferences()
        if preferences == self._saved_preferences:
            preferences = None
        if ref is None:
            raise ValueError("Select a Research workspace first.")
        async with self._overlay_lock:
            if not self._current(ref, generation):
                raise ValueError(
                    "The Research workspace changed before the draft could be saved."
                )
            try:
                saved = await asyncio.to_thread(
                    self._store_state,
                    ref,
                    self._saved_draft,
                    draft,
                    self._draft_from_sources and bool(draft),
                    conversation,
                    fingerprint,
                    preferences,
                )
            except _DraftConflictError as exc:
                if not draft and not self._saved_draft:
                    # Nothing is written here, so show the other session's draft.
                    latest = await asyncio.to_thread(self.overlay_store.load, ref)
                    if (
                        latest
                        and self._current(ref, generation)
                        and not self._composer.text
                    ):
                        self._saved_draft = latest.chat_draft
                        self._load_draft(
                            latest.chat_draft,
                            from_sources=latest.chat_draft_from_sources,
                        )
                        raise OverlayConflictError(str(exc)) from None
                raise
            if self._current(ref, generation):
                self._saved_draft = saved.chat_draft
                self._saved_preferences = preferences or self._saved_preferences
                self.post_message(self.OverlayUpdated(saved))
            return saved

    async def _resolve_unsaved_draft(self) -> bool:
        """Ask which draft to keep; only this answer may replace another session's."""
        ref, generation = self.ref, self._generation
        from_sources = self._draft_from_sources
        action = await self._ask_about_unsaved_draft()
        if action not in {"retry", "discard"} or not self._current(ref, generation):
            return False
        try:
            latest = await asyncio.to_thread(self.overlay_store.load, ref)
            if latest and self._current(ref, generation):
                self._saved_draft = latest.chat_draft
                from_sources = latest.chat_draft_from_sources
        except (OSError, ValueError) as exc:
            # The next save reports storage that is still unavailable.
            logger.warning("Research Chat draft reload failed ({})", type(exc).__name__)
        if action == "discard":
            self._load_draft(self._saved_draft, from_sources=from_sources)
        return True

    def explain_busy(self) -> None:
        """Say why the active Chat action keeps the person in this workspace."""
        if self._overlay_lock.locked():
            message = "Research Chat is still saving. Try again in a moment."
        elif self._cancel is not None:
            message = "Stop the active answer before leaving this workspace."
        else:
            message = "Wait for the Chat action to finish before leaving this workspace."
        self._status(message)
        self.notify(message, severity="warning")

    async def flush_pending_chat(self, *, quitting: bool = False) -> bool:
        """Keep a draft in its visible workspace and veto during an active send.

        A quit asks its own question about an unsaved draft, so it gets the plain
        answer; every other way out offers to retry or discard here.
        """
        if quitting:
            # An action waiting on a stuck save looks busy for ever. Wait for that
            # save here, where the quit's limit covers it.
            async with self._overlay_lock:
                pass
            if self.blocks_quit:
                return True  # No save failed; ``confirm_quit`` refuses while busy.
        elif self._busy:
            self.explain_busy()
            return False
        while self.has_dirty_draft:
            try:
                await self._save_draft()
            except (OSError, ValueError, OverlayConflictError) as exc:
                self._show_error(exc, "The Chat draft could not be saved.")
                if quitting:
                    return False
                if not await self._resolve_unsaved_draft():
                    return False
        if self._ready and self._preferences() not in {None, self._saved_preferences}:
            try:
                await self._save_draft()
            except (OSError, ValueError, OverlayConflictError) as exc:
                # Losing the last options is no reason to keep anyone here.
                logger.warning(
                    "Research Chat options were not saved ({})", type(exc).__name__
                )
        return True

    async def _ask_about_unsaved_draft(self) -> str | None:
        """Await the choice through a worker, including during app navigation."""
        reason = str(self.query_one("#research-chat-status", Static).render())
        worker = self.run_worker(
            await_quit_prompt(
                self.app,
                ResearchNoteSwitchRecoveryModal(
                    "Chat draft was not saved",
                    f"{reason} Retry to keep your draft, discard it, or cancel to "
                    "stay in this workspace.",
                    "Discard draft",
                ),
                no_answer=None,
                vanished_notice=None,
            ),
            group="research-chat-draft-recovery",
            exit_on_error=False,
        )
        return await worker.wait()

    async def add_output_to_draft(self, ref, title: str, content: str) -> None:
        from ...Research_Workspace.chat_models import validate_chat_draft

        if self.ref != ref or self._busy or not self._ready:
            raise ValueError("Open the workspace conversation before discussing the output.")
        prompt = f'Discuss the Studio output "{title}".\n\n{content}'
        draft = validate_chat_draft(f"{self._composer.text.rstrip()}\n\n{prompt}".lstrip())
        self._load_draft(draft, from_sources=True)
        self.query_one("#research-chat-mode", Select).value = ResearchChatMode.RAG
        self._retry = None
        await self._save_draft()
        self._status("Studio output added to the draft.")

    @on(Select.Changed, "#research-chat-session")
    def session_changed(self, event: Select.Changed) -> None:
        if self._busy or event.value is Select.NULL or event.value == self._session:
            return
        self._run(self._switch_session(str(event.value)))

    async def _switch_session(self, conversation_id: str) -> None:
        ref, generation = self.ref, self._generation
        previous = self._session, self._retry, self._resume
        self._session, self._retry, self._resume = conversation_id, None, None
        self._sync_sessions()
        try:
            await self._load_transcript(ref, generation, conversation_id, save=True)
        except Exception:
            # The transcript on screen still belongs to the previous conversation.
            if self._current(ref, generation):
                self._session, self._retry, self._resume = previous
                self._sync_sessions()
            raise
        if self._current(ref, generation):
            self._status(
                _UNSAVED_ANSWER if self._unsaved_request else "Conversation loaded."
            )

    @on(Button.Pressed, "#research-chat-new")
    def new_session(self) -> None:
        self._run(self._new_session())

    async def _new_session(self) -> None:
        await self._switch_session("")
        self._status("New conversation. Your first question becomes its title.")
        self._composer.focus()

    async def _create_session(self, question: str) -> str:
        title = derive_console_session_title(question, max_length=_TITLE_CHARS)
        if self._session_request is None or self._session_request.title != title:
            self._session_request = ResearchChatSessionRequest(title)
        # A repeat after a lost reply keeps its operation ID, so the server returns
        # the conversation it already made instead of adding another.
        session = await self._port(self.ref).create_chat_session(
            self.ref, self._session_request
        )
        self._session_request = None
        if session.ref != self.ref:
            raise ValueError("New conversation belongs to a different workspace.")
        self._sessions = (session, *self._sessions)
        return session.conversation_id

    @on(Button.Pressed, "#research-chat-clear")
    def clear(self) -> None:
        self._load_draft("")
        self._retry = None
        self._run(self._save_draft())

    @on(Button.Pressed, "#research-chat-send")
    def send(self) -> None:
        self._retry = self._resume = None
        self._run(self._send(), answer=True)

    @on(Button.Pressed, "#research-chat-stop")
    def stop(self) -> None:
        if self._cancel is not None:
            self._cancel.set()

    @on(Button.Pressed, "#research-chat-retry")
    def retry(self) -> None:
        if (unsaved := self._unsaved_request) is not None:
            self._run(self._send(previous=unsaved), answer=True)
        elif self._resume is not None:
            self._run(self._send(retry_user=self._resume), answer=True)
        elif (
            self._retry is not None
            and not self._retry_stale
            and self._retry.user_text == self._composer.text
        ):
            self._run(self._send(previous=self._retry), answer=True)
        else:
            self.send()

    def _run(self, operation, *, answer: bool = False) -> None:
        if self._busy or not self._ready:
            operation.close()
            return
        self._busy = True
        self._cancel = asyncio.Event() if answer else None
        self._sync_controls()
        self.run_worker(
            self._run_guarded(operation),
            group="research-chat-action",
            exit_on_error=False,
        )

    async def _run_guarded(self, operation) -> None:
        try:
            await operation
        except asyncio.CancelledError:
            raise
        except ResearchChatStopped:
            self._status("Stopped. Your draft remains available.")
        except Exception as exc:
            self._show_error(
                exc, "Chat could not complete the action. Your draft remains available."
            )
            if isinstance(exc, _DraftConflictError):
                # Otherwise every later action would meet the same conflict.
                if await self._resolve_unsaved_draft():
                    self._status(
                        "Draft kept here. Try again."
                        if self.has_dirty_draft
                        else "Saved draft loaded."
                    )
        finally:
            self._cancel = None
            self._busy = False
            if self.is_mounted:
                self._stream("")
                self._sync_controls()

    def _show_error(self, exc, fallback: str) -> None:
        logger.warning(
            "Research Chat action failed (error_type={})", type(exc).__name__
        )
        if isinstance(exc, CapabilityUnavailableError):
            capability = exc.capability
            self._status(
                f"{capability.user_message} {capability.recovery_action}".strip()
            )
        elif type(exc) in {
            ValueError,
            ResearchChatStaleError,
            OverlayConflictError,
            _DraftConflictError,
        }:
            self._status(str(exc))
        else:
            self._status(fallback)

    def _retrieval_options(self) -> ResearchRetrievalSettings:
        def number(name: str, convert, low, high, message: str):
            try:
                value = convert(self.query_one(f"#research-chat-{name}", Input).value)
            except ValueError:
                value = None
            if value is None or not low <= value <= high:
                raise ValueError(message)
            return value

        threshold = None
        if (
            self._threshold_applies
            and self.query_one("#research-chat-threshold", Input).value.strip()
        ):
            threshold = number(
                "threshold",
                float,
                0,
                1,
                "Set the score threshold to a number between 0 and 1, or leave it blank.",
            )
        return ResearchRetrievalSettings(
            mode=self.query_one("#research-chat-retrieval", Select).value,
            top_k=number(
                "top-k", int, 1, 50, "Set Results to a whole number between 1 and 50."
            ),
            threshold=threshold,
            rerank=self.query_one("#research-chat-rerank", Checkbox).value,
            citations=self.query_one(
                "#research-chat-include-citations", Checkbox
            ).value,
        )

    async def _send(self, *, previous=None, retry_user=None) -> None:
        ref, generation = self.ref, self._generation
        if previous:
            question = previous.user_text
        else:
            question = retry_user["content"] if retry_user else self._composer.text
        if not question.strip():
            self._status("Write a question before sending.")
            return
        request = previous or await self._prepare_request(
            question,
            retry_user_message_id=retry_user["id"] if retry_user else "",
            from_sources=may_repeat_sources(retry_user)
            if retry_user
            else self._draft_from_sources,
        )
        if not await self._approve(request, ref, generation):
            return
        if not self._session:
            self._session = await self._create_session(question)
            self._sync_sessions()
            await self._save_draft()
        await self._deliver(
            replace(request, conversation_id=self._session), ref, generation
        )

    async def _prepare_request(
        self,
        question: str,
        *,
        retry_user_message_id: str = "",
        from_sources: bool = False,
    ) -> ResearchChatTurnRequest:
        """Check every option, source and route before anything is created or sent."""
        ref, port = self.ref, self._port(self.ref)
        capture = self.controller.capture_request()
        mode = ResearchChatMode(self.query_one("#research-chat-mode", Select).value)
        settings = self._retrieval_options()
        provider = self.query_one("#research-chat-provider", Input).value.strip()
        model = self.query_one("#research-chat-model", Input).value.strip()
        sources = (
            ()
            if mode is ResearchChatMode.GENERAL
            else await unless_stopped(port.capture_chat_sources(ref), self._cancel)
        )
        if mode is ResearchChatMode.RAG and not any(
            source.ready_modes for source in sources
        ):
            raise ValueError("Grounded requires a selected ready source")
        route = await unless_stopped(
            port.resolve_chat_route(ref, provider, model), self._cancel
        )
        return ResearchChatTurnRequest(
            ref,
            self._session or "new",  # Replaced once the conversation exists.
            question,
            mode,
            sources,
            settings,
            route,
            capture.context_revision,
            retry_user_message_id=retry_user_message_id,
            question_from_sources=from_sources,
        )

    async def _approve(self, request, ref, generation: int) -> bool:
        """Show the route, and ask before Local excerpts leave the device."""
        if self._cancel.is_set():
            raise ResearchChatStopped
        if not self._current(ref, generation):
            return False
        route = request.processing_route
        self.query_one("#research-chat-route", Static).update(
            f"Processing: {route.endpoint_class.replace('_', ' ') or route.processor} · "
            + f"{route.provider or 'server default'} / {route.model}"
        )
        saved = await self._save_draft()
        preflight = ResearchEgressConsentService().preflight(
            request, saved.chat_egress_consents
        )
        if preflight is not None:
            evidence = []
            if preflight.source_count:
                evidence.append(
                    f"{preflight.source_body_mode} from {preflight.source_count} "
                    f"selected source(s) ({', '.join(preflight.source_types)})"
                )
            if request.question_from_sources:
                evidence.append(
                    "a question with a Studio output made from your sources"
                )
            prompt = ConfirmationDialog(
                title="Send Local source evidence?",
                message=f"Send {' and '.join(evidence)} to {preflight.provider}. Destination is on the {preflight.endpoint_class.replace('_', ' ')}. Redaction policy is {preflight.redaction_policy}.",
                confirm_label="Continue",
                cancel_label="Cancel",
            )
            if await self.app.push_screen_wait(prompt) is not True:
                self._status("Send cancelled. Draft retained.")
                return False
            await self._save_draft(fingerprint=preflight)
        if self._cancel.is_set():
            raise ResearchChatStopped
        return self._current(ref, generation)

    async def _deliver(self, request, ref, generation: int) -> None:
        capture = self.controller.capture_request()
        if self._cancel.is_set():
            raise ResearchChatStopped
        if not self._current(ref, generation):
            return
        question = request.user_text
        self._retry, self._retry_stale = request, False
        kept = self._unsaved_request
        chunks = []
        self._status("Waiting for the answer…")

        def show(chunk: str) -> None:
            if self._current(ref, generation) and self.controller.is_current_request(
                capture
            ):
                chunks.append(chunk)
                self._stream("".join(chunks))

        try:
            result = await self._port(ref).send_chat_turn(request, show, self._cancel)
        except Exception as exc:
            self._retry_stale = isinstance(exc, ResearchChatStaleError)
            with suppress(Exception):  # The turn's own error says more.
                await self._show_kept_answer(kept, ref, generation)
            raise
        if not self._current(ref, generation) or not self.controller.is_current_request(
            capture
        ):
            return
        if result.assistant_message_id:
            if self._composer.text == question:
                self._load_draft("")
            self._retry = self._resume = None
            # Show the saved answer first: saving the draft can fail.
            await self._load_transcript(ref, generation, self._session)
            if not self._current(ref, generation):
                return
            await self._save_draft()
        else:
            await self._show_kept_answer(kept, ref, generation)
        status = {
            "complete": "Answer saved",
            "cancelled": "Stopped",
            "failed": "Answer failed. Retry or edit the draft.",
        }[result.status]
        if result.status == "failed" and result.assistant_message_id:
            status = "Answer interrupted. Partial answer saved."
        disclosure = result.retrieval_disclosure
        if result.effective_retrieval is not None:
            methods = {"fts": "FTS", "semantic": "Vector", "hybrid": "Hybrid"}
            effective = methods[result.effective_retrieval.value]
            requested = methods[result.requested_retrieval.value]
            disclosure += f" · {effective}"
            if effective != requested:
                disclosure += f" ({requested} requested)"
        self._status(" · ".join(filter(None, (status, disclosure, result.notice))))

    async def _show_kept_answer(self, kept, ref, generation: int) -> None:
        """Show an earlier answer that this turn saved before it fell short."""
        if (
            kept is not None
            and self._current(ref, generation)
            and self._unsaved_request is not kept
        ):
            await self._load_transcript(ref, generation, self._session)

    @on(ListView.Highlighted, "#research-chat-transcript")
    def message_highlighted(self) -> None:
        self._sync_controls()
        self.post_message(
            self.MessageSelectionChanged(self.ref, self._selected_row is not None)
        )

    @on(Button.Pressed, "#research-chat-copy")
    def copy_message(self) -> None:
        if self._selected_row:
            self.app.copy_to_clipboard(str(self._selected_row.get("content") or ""))
            self._status("Message copied.")

    @on(Button.Pressed, "#research-chat-citations")
    def show_citations(self) -> None:
        if self._selected_row:
            self.app.push_screen(ResearchCitationDetail(self._selected_row))

    @on(Button.Pressed, "#research-chat-note")
    def capture(self) -> None:
        if self.ref and self._selected_row and self._ready and not self._busy:
            self.post_message(self.CaptureRequested(self.ref, self._selected_row))

    async def _resolve_speech(self, ref, generation) -> None:
        if ref.data_source is not WorkspaceDataSource.LOCAL:
            return
        try:
            handler = await self.app._ensure_tts_handler()
            if handler is None:
                return
            destination = await handler.resolve_console_speech_destination(None, None)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                "Research chat speech probe failed (exception_category={})",
                type(exc).__name__,
            )
            return
        if self._current(ref, generation):
            self._speech_destination = destination
            self._sync_controls()

    @on(Button.Pressed, "#research-chat-speak")
    def speak_message(self) -> None:
        if self._selected_row and self._speech_destination is not None:
            self._run(self._speak(self._selected_row))

    async def _speak(self, row) -> None:
        ref, generation, session = self.ref, self._generation, self._session
        handler = await self.app._ensure_tts_handler()
        if handler is None:
            return
        destination = await handler.resolve_console_speech_destination(None, None)
        if destination is None:
            self._speech_destination = None
            self._status("Speech is unavailable.")
            return
        if (
            await self.app.push_screen_wait(
                ConfirmationDialog(
                    title="Read message aloud?",
                    message=f"Process this message with {destination.provider_label} at {destination.sanitized_destination}.",
                    confirm_label="Speak",
                )
            )
            is not True
            or not self._current(ref, generation)
            or self._session != session
        ):
            return
        await self._port(ref).check_chat_message(ref, session, row)
        if not self._current(ref, generation) or self._session != session:
            return
        played = await handler.speak_guarded_utterance(
            row["content"],
            assistant_kind=None,
            character_ref=None,
            expected_destination_fingerprint=destination.fingerprint,
            validator=lambda: (
                self._current(ref, generation) and self._session == session
            ),
        )
        if self._current(ref, generation) and self._session == session:
            self._status("Reading complete." if played else "Speech could not be played.")

    @on(Button.Pressed, "#research-chat-edit")
    def edit_selected(self) -> None:
        if self._selected_row is not None:
            self._run(self._edit_message(self._selected_row))

    async def _edit_message(self, row) -> None:
        ref, generation, session = self.ref, self._generation, self._session
        body = None
        while True:
            self._editing = True
            try:
                body = await self.app.push_screen_wait(
                    ResearchChatMessageEditor(row["content"], draft=body)
                )
            finally:
                self._editing = False
            if body is None or not self._current(ref, generation) or self._session != session:
                return
            try:
                await self._port(ref).edit_chat_message(ref, session, row, body)
                break
            except Exception as exc:
                if not self._current(ref, generation) or self._session != session:
                    return
                self._show_error(exc, "The message could not be saved.")
                self.notify(
                    "The message could not be saved. Your edit is still open.",
                    severity="error",
                )
        if not self._current(ref, generation) or self._session != session:
            return
        await self._load_transcript(ref, generation, session, keep=True)
        if self._current(ref, generation) and self._session == session:
            self._status("Message saved.")

    @on(Button.Pressed, "#research-chat-delete")
    def delete_selected(self) -> None:
        if self._selected_row is not None:
            self._run(self._delete_message(self._selected_row))

    async def _delete_message(self, row) -> None:
        ref, generation, session = self.ref, self._generation, self._session
        port = self._port(ref)
        restorable = callable(getattr(port, "restore_chat_messages", None))
        if (
            await self.app.push_screen_wait(
                ConfirmationDialog(
                    title="Delete message?",
                    message="Delete this message and its replies?"
                    if restorable
                    else "Delete this message from the server conversation?",
                    confirm_label="Delete",
                )
            )
            is not True
            or not self._current(ref, generation)
            or self._session != session
        ):
            return
        tombstones = await port.delete_chat_message(ref, session, row)
        if not self._current(ref, generation) or self._session != session:
            return
        self._undo = (ref, session, tombstones) if tombstones and restorable else None
        await self._load_transcript(ref, generation, session, keep=True)
        if self._current(ref, generation) and self._session == session:
            self._status("Message deleted.")

    @on(Button.Pressed, "#research-chat-undo")
    def undo_delete(self) -> None:
        if self._undo and self._undo[:2] == (self.ref, self._session):
            self._run(self._restore_messages(*self._undo))

    async def _restore_messages(self, ref, session, tombstones) -> None:
        generation = self._generation
        await self._port(ref).restore_chat_messages(ref, session, tombstones)
        if not self._current(ref, generation) or self._session != session:
            return
        self._undo = None
        await self._load_transcript(
            ref, generation, session, keep=True, select=tombstones[0][0]
        )
        if self._current(ref, generation) and self._session == session:
            self._status("Messages restored.")

    @on(Button.Pressed, "#research-chat-branch")
    @on(Button.Pressed, "#research-chat-regenerate")
    def branch_selected(self, event: Button.Pressed) -> None:
        if self._selected_row is not None:
            regenerate = event.button.id == "research-chat-regenerate"
            self._run(self._branch(self._selected_row, regenerate), answer=regenerate)

    async def _branch(self, row, regenerate: bool) -> None:
        ref, generation = self.ref, self._generation
        port = self._port(ref)
        request = None
        if regenerate:
            # Settle everything that can refuse the answer before a branch exists.
            # The branch then supplies the question in place of this one.
            question = next(
                (
                    item.row
                    for item in self.query(ResearchChatMessage)
                    if item.row["id"] == row.get("parent_message_id")
                    and (row.get("role") or row.get("sender")) == "assistant"
                ),
                row,
            )
            request = await self._prepare_request(
                "?", from_sources=may_repeat_sources(question)
            )
            if not await self._approve(request, ref, generation):
                return
        branch = await port.branch_chat_session(
            ref, self._session, row, at_question=regenerate
        )
        if not self._current(ref, generation):
            return
        if branch.ref != ref:
            raise ValueError("New conversation belongs to a different workspace.")
        self._sessions = (branch, *self._sessions)
        await self._switch_session(branch.conversation_id)
        if request is None:
            self._status("Branch created.")
            return
        rows = await port.load_chat_messages(ref, self._session)
        if rows:
            self._resume = rows[-1]
            await self._deliver(
                replace(
                    request,
                    conversation_id=self._session,
                    user_text=rows[-1]["content"],
                    retry_user_message_id=rows[-1]["id"],
                ),
                ref,
                generation,
            )
