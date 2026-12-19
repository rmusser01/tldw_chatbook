"""Independent Console side question with opt-in note and draft retention."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import replace
from pathlib import Path
from time import monotonic

from loguru import logger
from rich.text import Text
from textual import events, on
from textual.app import ComposeResult
from textual.containers import Horizontal, HorizontalScroll, Vertical, VerticalScroll
from textual.css.query import NoMatches
from textual.screen import ModalScreen
from textual.widgets import Button, Select, Static, TextArea

from tldw_chatbook.Chat.console_chat_models import ConsoleProviderSelection
from tldw_chatbook.Chat.console_side_chat import (
    SIDE_CHAT_BUFFER_CAP,
    AdvisorChoice,
    ConsoleSideChatService,
    SideChatContextNotice,
    SideChatOutcome,
    SideChatSnapshot,
    cap_reply_buffer,
)
from tldw_chatbook.Widgets.Console.console_selection_menu import selection_note_buttons
from tldw_chatbook.Widgets.modal_dismissal import SafeModalDismissMixin
from tldw_chatbook.Widgets.status_line import set_status_line

_IDENTITY = "#console-side-chat-identity"
_QUOTE = "#console-side-chat-quote"
_PROMPT = "#console-side-chat-prompt"
_REPLY = "#console-side-chat-reply"
_STATUS = "#console-side-chat-status"
_SEND = "#console-side-chat-send"
_STOP = "#console-side-chat-stop"
_RETRY = "#console-side-chat-retry"
_COPY = "#console-side-chat-copy"
_CLOSE = "#console-side-chat-close"
_CONFIRM = "#console-side-chat-confirm"
_PREVIEW = "#console-side-chat-preview"
_DEFAULT = "side-chat"

# Bare widget ids (Textual identifiers must not include the ``#``).
_ID_MODAL = "console-side-chat-modal"
_ID_IDENTITY = "console-side-chat-identity"
_ID_QUOTE_SCROLL = "console-side-chat-quote-scroll"
_ID_QUOTE = "console-side-chat-quote"
_ID_PROMPT = "console-side-chat-prompt"
_ID_REPLY = "console-side-chat-reply"
_ID_STATUS = "console-side-chat-status"
_ID_SEND = "console-side-chat-send"
_ID_STOP = "console-side-chat-stop"
_ID_RETRY = "console-side-chat-retry"
_ID_COPY = "console-side-chat-copy"
_ID_CLOSE = "console-side-chat-close"

_RETAIN_ACTIONS = {
    "console-side-chat-create-note": "create-note",
    "console-side-chat-create-note-go": "create-and-go",
    "console-side-chat-add-to-draft": "add-to-draft",
}
RetainAnswer = Callable[[str, str, bool, Callable[[], bool]], Awaitable[bool]]
_PARENT_CHANGED = (
    "The originating conversation changed or closed. Reopen the side question there."
)

SIDE_CHAT_WORKER_GROUP = "console-side-chat"


class ConsoleSideChatModal(SafeModalDismissMixin, ModalScreen[bool | None]):
    """Ask about a captured conversation, optionally focusing on a selection."""

    CSS_PATH = str(
        Path(__file__).resolve().parents[2]
        / "css"
        / "screen_modal_console_side_chat.tcss"
    )

    SAFE_MODAL_CONTENT = "#console-side-chat-modal"
    BINDINGS = (
        ("escape", "request_safe_cancel", "Cancel"),
        ("ctrl+enter", "send_prompt", "Send"),
    )

    def __init__(
        self,
        *,
        service: ConsoleSideChatService,
        provider_selection: ConsoleProviderSelection | None,
        sidechat_model: str,
        quote: str,
        auto_send_prompt: str | None,
        callback: Callable[[SideChatOutcome], object] | None = None,
        snapshot: SideChatSnapshot | None = None,
        origin_is_current: Callable[[], bool] | None = None,
        retain_answer: RetainAnswer | None = None,
    ) -> None:
        super().__init__(classes="console-side-chat-screen")
        self._snapshot = snapshot
        self._origin_is_current = origin_is_current
        self._retain_answer = retain_answer
        self._retention_pending = False
        self._retained: dict[str, tuple[str, bool]] = {}
        self._partial = True
        self._started_at = 0.0
        self._service = service
        self._provider_selection = provider_selection
        self._sidechat_model = sidechat_model
        self._quote = quote
        self._auto_send_prompt = auto_send_prompt
        self._callback = callback
        self._sidechat_worker = None
        self._request_counter = 0
        self._active_request_id: int | None = None
        self._stopping_request: int | None = None
        self._last_prompt: str | None = None
        self._last_advisor: AdvisorChoice | None = None
        self._advisor_streaming = True
        self._advisor_picker: Select | None = None
        self._confirmation: asyncio.Future[bool] | None = None
        self._reply_text = ""

    def compose(self) -> ComposeResult:
        with Vertical(id=_ID_MODAL):
            yield Static("Side Chat", classes="console-modal-header")
            yield Static(
                self._requested_identity(),
                id=_ID_IDENTITY,
                markup=False,
            )
            with VerticalScroll(id="console-side-chat-reply-scroll"):
                if self._auto_send_prompt is None and self._snapshot is not None:
                    choices = self._service.advisor_choices()
                    if choices:
                        self._advisor_picker = Select(
                            [
                                (
                                    Text(f"Side chat · {self._requested_identity()}"),
                                    _DEFAULT,
                                ),
                                *(
                                    (Text(f"Advisor · {c.provider} / {c.model}"), c)
                                    for c in choices
                                ),
                            ],
                            id="console-side-chat-advisor",
                            value=_DEFAULT,
                            allow_blank=False,
                            classes="form-select",
                        )
                        yield self._advisor_picker
                yield Static(
                    self._snapshot.summary if self._snapshot else "",
                    id="console-side-chat-context",
                    markup=False,
                )
                yield Static(self._quote, id=_ID_QUOTE, markup=False)
                yield TextArea("", id=_ID_PROMPT, placeholder="Ask a side question…")
                yield Static("", id="console-side-chat-preview", markup=False)
                yield Static("", id="console-side-chat-answer-label")
                yield Static("", id=_ID_REPLY, markup=False)
            yield Static("", id=_ID_STATUS, markup=False)
            yield Static("", id="console-side-chat-retention-status", markup=False)
            with HorizontalScroll(id="console-side-chat-retain-actions"):
                yield from selection_note_buttons("console-side-chat")
                draft = Button(
                    "Add to parent draft", id="console-side-chat-add-to-draft"
                )
                draft.tooltip = (
                    "Append this answer to the originating chat’s unsent draft."
                )
                yield draft
            with Horizontal(id="console-side-chat-actions"):
                yield Button("Send", id=_ID_SEND, variant="primary")
                yield Button(
                    "Ask advisor", id="console-side-chat-confirm", variant="primary"
                )
                yield Button("Stop", id=_ID_STOP)
                yield Button("Retry", id=_ID_RETRY)
                yield Button("Copy reply", id=_ID_COPY, disabled=True)
                yield Button("Close", id=_ID_CLOSE)

    # Textual composes MRO message handlers, so this event-shaped handler
    # runs alongside (not instead of) the mixin's opener-focus capture.
    def on_mount(self, event: events.Mount) -> None:  # type: ignore[override]
        del event
        auto_mode = self._auto_send_prompt is not None
        try:
            self.query_one(_PROMPT, TextArea).display = not auto_mode
        except NoMatches:
            pass
        self.query_one(_QUOTE).display = bool(self._quote)
        self.query_one("#console-side-chat-context").display = (
            self._snapshot is not None
        )
        self._retention_status("")
        self._sync_answer_actions()
        self._set_action_visible(_SEND, not auto_mode)
        self._set_action_visible(_CONFIRM, False)
        self.query_one(_PREVIEW).display = False
        self._set_action_visible(_STOP, False)
        self._set_action_visible(_RETRY, False)
        if auto_mode:
            self._start_sidechat(self._auto_send_prompt or "")
        else:
            self.query_one(_PROMPT, TextArea).focus()

    def on_unmount(self) -> None:
        # The mixin's own on_unmount (opener-ref release) also runs via the
        # composed MRO dispatch.
        self._request_counter += 1
        self._active_request_id = None
        worker = self._sidechat_worker
        if worker is not None and not worker.is_finished:
            worker.cancel()

    # ------------------------------------------------------------------
    # Worker choreography (mirrors the prompt-improvement flow)
    # ------------------------------------------------------------------

    def _parent_current(self) -> bool:
        return self._origin_is_current is None or self._origin_is_current()

    def _start_sidechat(
        self,
        prompt: str,
        advisor: AdvisorChoice | None = None,
        *,
        streaming: bool = True,
    ) -> None:
        if self._active_request_id is not None or self._retention_pending:
            return
        if not self._parent_current():
            self._set_status(_PARENT_CHANGED)
            return
        self._stopping_request = None
        self._last_prompt = prompt
        self._last_advisor = advisor
        self._advisor_streaming = streaming
        self._reply_text = ""
        self._partial = True
        self._retained.clear()
        self._retention_status("")
        self._update_reply("")
        self._sync_answer_actions()
        self._request_counter += 1
        self._started_at = monotonic()
        request_id = self._request_counter
        self._active_request_id = request_id
        self._set_streaming(True)
        self._update_identity(
            f"Advisor #{request_id} · {self._identity_text(advisor.provider, advisor.model)}"
            if advisor
            else self._requested_identity()
        )
        self._set_status("Preparing review…" if advisor else "Streaming…")
        self._sidechat_worker = self.run_worker(
            self._run_sidechat(request_id, prompt),
            exclusive=False,
            group=SIDE_CHAT_WORKER_GROUP,
        )

    async def _run_sidechat(self, request_id: int, prompt: str) -> None:
        try:
            async for item in self._service.run(
                selection_quote=self._quote,
                prompt=prompt,
                provider_selection=self._provider_selection,
                sidechat_model=self._sidechat_model,
                snapshot=self._snapshot,
                advisor=self._last_advisor,
                review_advisor=self._review_advisor,
                advisor_streaming=self._advisor_streaming,
                origin_is_current=lambda: (
                    self._active_request_id == request_id
                    and self._stopping_request != request_id
                    and self._parent_current()
                ),
            ):
                if self._request_counter != request_id:
                    return  # a newer request (or dismissal) owns the UI now
                if self._stopping_request == request_id:
                    # Stop freezes the visible text immediately. Pricing may
                    # finish later and can only refresh this request's receipt.
                    if isinstance(item, SideChatOutcome) and item.status == "cancelled":
                        if self._active_request_id == request_id:
                            self._finish_sidechat(
                                request_id, replace(item, text=self._reply_text)
                            )
                        elif item.accounting and self._parent_current():
                            self._update_receipt(request_id, item)
                    return
                if not self._parent_current():
                    self._active_request_id = None
                    self._set_streaming(False)
                    self._set_status(_PARENT_CHANGED)
                    return
                if isinstance(item, SideChatContextNotice):
                    set_status_line(self, "#console-side-chat-context", item.summary)
                elif isinstance(item, SideChatOutcome):
                    self._finish_sidechat(request_id, item)
                    return
                elif isinstance(item, str):
                    self._append_delta(item)
        except asyncio.CancelledError:
            # The service yields its cancelled outcome before re-raising;
            # the outcome was handled above, so let cancellation finish.
            raise
        except Exception as exc:  # report the type without logging prompt or reply text
            logger.warning("Console side-chat worker failed ({})", type(exc).__name__)
            if (
                self._active_request_id == request_id
                and self._stopping_request != request_id
            ):
                self._active_request_id = None
                self._set_streaming(False)
                self._set_status(
                    "The side chat could not run. Check the provider and retry."
                )
                self._show_retry_actions()

    def _finish_sidechat(self, request_id: int, outcome: SideChatOutcome) -> None:
        if self._active_request_id != request_id:
            return
        self._active_request_id = None
        self._set_streaming(False)
        if outcome.retry_without_streaming:
            self._advisor_streaming = False
        if not self._parent_current():
            self._set_status(_PARENT_CHANGED)
            return
        self._update_receipt(request_id, outcome)
        self._reply_text = cap_reply_buffer(outcome.text)
        self._partial = (
            outcome.status != "complete" or len(self._reply_text) > SIDE_CHAT_BUFFER_CAP
        )
        self._update_reply(self._reply_text)
        self._sync_answer_actions()
        if outcome.status == "complete":
            self._set_status("Complete.")
            self._set_action_visible(_SEND, self._auto_send_prompt is None)
        elif outcome.status == "cancelled":
            self._set_status("Cancelled.")
            self._show_retry_actions()
        else:
            error = outcome.error or "the provider reported an error"
            self._set_status(f"Provider error: {error}")
            self._show_retry_actions()
        if self._callback is not None:
            try:
                self._callback(outcome)
            except Exception as exc:
                logger.warning(
                    "Console side-chat callback failed ({})", type(exc).__name__
                )

    def _update_receipt(self, request_id: int, outcome: SideChatOutcome) -> None:
        if not (outcome.provider or outcome.model):
            return
        identity = self._identity_text(outcome.provider, outcome.model)
        if self._last_advisor:
            identity = f"Advisor #{request_id} · {identity}"
            if outcome.accounting:
                identity += f" · {outcome.accounting}"
        self._update_identity(identity)

    def _stop_streaming(self) -> None:
        worker = self._sidechat_worker
        if self._active_request_id is None or worker is None:
            return
        request_id = self._active_request_id
        self._stopping_request = request_id
        self._set_status("Cancelling…")
        worker.cancel()
        # A worker cancelled before its first yield may never emit an outcome.
        # Settle the exact text already shown, even if the provider ignores Stop.
        self.call_next(
            self._finish_sidechat,
            request_id,
            SideChatOutcome(
                text=self._reply_text, provider="", model="", status="cancelled"
            ),
        )

    # ------------------------------------------------------------------
    # Dismissal contract
    # ------------------------------------------------------------------

    async def _perform_safe_cancel(self, *, source: str) -> None:
        del source
        await self.run_cancel_effect_once(self._cancel_sidechat_worker)
        self.dismiss_safe_once(None)

    async def _cancel_sidechat_worker(self) -> None:
        self._request_counter += 1  # invalidate retention callbacks before popping
        self._active_request_id = None  # dismissing: in-flight outcomes stale
        worker = self._sidechat_worker
        if worker is not None and not worker.is_finished:
            worker.cancel()

    # ------------------------------------------------------------------
    # Buttons
    # ------------------------------------------------------------------

    @on(Select.Changed, "#console-side-chat-advisor")
    def _advisor_changed(self, event: Select.Changed) -> None:
        event.stop()
        self.query_one(_SEND, Button).label = (
            "Review" if isinstance(event.value, AdvisorChoice) else "Send"
        )

    async def _review_advisor(
        self, summary: str, history: tuple[tuple[str, str], ...]
    ) -> bool:
        """Wait for explicit consent to send this prepared question and history."""
        confirmation = asyncio.get_running_loop().create_future()
        self._confirmation = confirmation
        set_status_line(self, "#console-side-chat-context", summary)
        details = [f"Question\n{self._last_prompt}"]
        if self._quote:
            details.append(f"Selected text\n{self._quote}")
        details.extend(f"Parent · {role}\n{body}" for role, body in history)
        preview = self.query_one(_PREVIEW, Static)
        preview.update("\n\n".join(details))
        preview.display = True
        self.query_one(_PROMPT).display = False
        self.query_one(_QUOTE).display = False
        self.query_one("#console-side-chat-reply-scroll").scroll_home(animate=False)
        self._set_status("Review before sending.")
        self._set_action_visible(_CONFIRM, True)
        self.query_one(_CONFIRM, Button).focus()
        try:
            confirmed = await confirmation
            if confirmed:
                self._set_status(
                    "Streaming…" if self._advisor_streaming else "Waiting for advisor…"
                )
            return confirmed
        finally:
            if self._confirmation is confirmation and self.is_mounted:
                self._clear_review()

    def _clear_review(self) -> None:
        self._confirmation = None
        self._set_action_visible(_CONFIRM, False)
        preview = self.query_one(_PREVIEW, Static)
        preview.display = False
        preview.update("")
        self.query_one(_PROMPT).display = True
        self.query_one(_QUOTE).display = bool(self._quote)

    @on(Button.Pressed, _CONFIRM)
    def _confirm(self, event: Button.Pressed) -> None:
        event.stop()
        if (
            self._confirmation is not None
            and not self._confirmation.done()
            and event.time >= self._started_at
        ):
            self._confirmation.set_result(True)

    def action_send_prompt(self) -> None:
        """Submit the current Ask-mode prompt via Ctrl+Enter."""
        if (
            self._auto_send_prompt is not None
            or self._active_request_id is not None
            or self._confirmation is not None
        ):
            return
        self._submit_prompt()

    def _submit_prompt(self) -> None:
        # Send always submits the CURRENT TextArea content (Ask mode only).
        prompt = self.query_one(_PROMPT, TextArea).text
        if not prompt.strip():
            self._set_status("Type a question first.")
            return
        choice = (
            self._advisor_picker.value if self._advisor_picker is not None else None
        )
        self._start_sidechat(
            prompt, choice if isinstance(choice, AdvisorChoice) else None
        )

    @on(Button.Pressed, _SEND)
    def _send(self, event: Button.Pressed) -> None:
        event.stop()
        self._submit_prompt()

    @on(Button.Pressed, _COPY)
    def _copy_reply(self, event: Button.Pressed) -> None:
        event.stop()
        if not self._reply_text:
            return
        try:
            self.app.copy_to_clipboard(self._reply_text)
        except AttributeError:
            self._set_status("Clipboard copy unavailable.")
        else:
            self._set_status("Copied reply to clipboard.")

    @on(Button.Pressed, _STOP)
    def _stop(self, event: Button.Pressed) -> None:
        event.stop()
        self._stop_streaming()

    @on(Button.Pressed, _RETRY)
    def _retry(self, event: Button.Pressed) -> None:
        event.stop()
        # Retry re-sends the last prompt UNCHANGED — it deliberately does
        # not read the TextArea; edited text goes through Send instead.
        prompt = self._last_prompt or self._auto_send_prompt
        if prompt is None:
            prompt = self.query_one(_PROMPT, TextArea).text
        if not prompt.strip():
            self._set_status("Type a question first.")
            return
        self._start_sidechat(
            prompt, self._last_advisor, streaming=self._advisor_streaming
        )

    @on(Button.Pressed, "#console-side-chat-retain-actions Button")
    def _retain(self, event: Button.Pressed) -> None:
        event.stop()
        action = _RETAIN_ACTIONS[event.button.id or ""]
        if (
            self._retain_answer is None
            or self._retention_pending
            or event.time < self._started_at
            or self.app.screen is not self
            or not self._reply_text.strip()
            or self._already_retained(action)
        ):
            return
        if not self._parent_current():
            self._retention_status(_PARENT_CHANGED)
            return
        self._retention_pending = True
        self._sync_answer_actions()
        self._retention_status("Keeping answer…")
        self.run_worker(
            self._keep_answer(
                action, self._reply_text, self._partial, self._request_counter
            ),
            group="console-side-chat-retention",
        )

    async def _keep_answer(
        self, action: str, answer: str, partial: bool, request_id: int
    ) -> None:
        def is_current() -> bool:
            return (
                request_id == self._request_counter
                and self.is_mounted
                and self.app.screen is self
                and self._parent_current()
            )

        try:
            if not is_current():
                self._retention_status(_PARENT_CHANGED)
                return
            assert self._retain_answer is not None
            if not await self._retain_answer(action, answer, partial, is_current):
                self._retention_status("Could not keep this answer. Try again.")
                return
            if request_id != self._request_counter or not self.is_mounted:
                return
            self._retained[self._retention_destination(action)] = (answer, partial)
            message = (
                "Added to parent draft."
                if action == "add-to-draft"
                else "Note created."
            )
            if partial and self._active_request_id == request_id:
                message += " You can keep an updated answer when streaming ends."
            if action == "create-and-go":
                if is_current():
                    self.dismiss_safe_once(True)
                    return
                message += (
                    " The original view changed. Open the saved note in its Library."
                )
            self._retention_status(message)
        except ValueError as exc:
            self._retention_status(str(exc))
        except Exception as exc:
            logger.warning(
                "Console side-chat retention failed ({})", type(exc).__name__
            )
            self._retention_status("Could not keep this answer. Try again.")
        finally:
            self._retention_pending = False
            if self.is_mounted and request_id == self._request_counter:
                self._sync_answer_actions()

    @staticmethod
    def _retention_destination(action: str) -> str:
        return "draft" if action == "add-to-draft" else "note"

    def _already_retained(self, action: str) -> bool:
        saved = self._retained.get(self._retention_destination(action))
        # Repeat keys during streaming must not create one note per delta.
        return saved is not None and (
            self._active_request_id is not None
            or saved == (self._reply_text, self._partial)
        )

    def _sync_answer_actions(self) -> None:
        has_answer = bool(self._reply_text.strip())
        label = self.query_one("#console-side-chat-answer-label", Static)
        label.display = has_answer
        label.update("Partial answer" if self._partial else "Answer")
        self.query_one("#console-side-chat-retain-actions").display = (
            has_answer and self._retain_answer is not None
        )
        for button_id, action in _RETAIN_ACTIONS.items():
            self.query_one(f"#{button_id}", Button).disabled = (
                self._retention_pending or self._already_retained(action)
            )
        for selector in (_RETRY, _SEND):
            self.query_one(selector, Button).disabled = self._retention_pending

    def _retention_status(self, text: str) -> None:
        if set_status_line(self, "#console-side-chat-retention-status", text):
            self.query_one("#console-side-chat-retention-status").display = bool(text)

    @on(Button.Pressed, _CLOSE)
    async def _close(self, event: Button.Pressed) -> None:
        event.stop()
        await self.request_safe_cancel(source="button")

    # ------------------------------------------------------------------
    # UI helpers
    # ------------------------------------------------------------------

    def _set_status(self, message: str) -> None:
        set_status_line(self, _STATUS, message)

    def _set_action_visible(self, selector: str, visible: bool) -> None:
        try:
            self.query_one(selector, Button).display = visible
        except NoMatches:
            return

    def _show_retry_actions(self) -> None:
        """Actions after a cancelled/errored stream.

        Retry always re-sends the last prompt unchanged (``_last_prompt``).
        In Ask mode the prompt TextArea is still visible and editable, so
        Send must come back alongside Retry — otherwise an edited prompt
        could only be silently re-sent unchanged. Send always reads the
        TextArea. In auto mode there is no prompt area, so Retry alone.
        """
        self._set_action_visible(_RETRY, True)
        self._set_action_visible(_SEND, self._auto_send_prompt is None)

    def _set_streaming(self, active: bool) -> None:
        self._set_action_visible(_STOP, active)
        if self._advisor_picker is not None:
            self._advisor_picker.disabled = active
            self._advisor_picker.display = not (
                active and self._last_advisor is not None
            )
            self.query_one(_PROMPT, TextArea).read_only = (
                active and self._last_advisor is not None
            )
            if not active:
                self._advisor_picker.value = _DEFAULT
                if self._confirmation is not None:
                    self._clear_review()
        if active:
            self._set_action_visible(_SEND, False)
            self._set_action_visible(_RETRY, False)

    def _append_delta(self, delta: str) -> None:
        # Cap the in-memory accumulator too, not just the rendered copy: a
        # multi-gigabyte stream would otherwise grow ``_reply_text``
        # without bound between renders (T4 review).
        first_visible_delta = not self._reply_text.strip() and bool(delta.strip())
        self._reply_text = cap_reply_buffer(self._reply_text + delta)
        self._update_reply(self._reply_text)
        if first_visible_delta:
            self._sync_answer_actions()

    def _update_reply(self, text: str) -> None:
        try:
            self.query_one(_REPLY, Static).update(text)
        except NoMatches:
            pass
        try:
            self.query_one(_COPY, Button).disabled = not bool(text)
        except NoMatches:
            return

    def _update_identity(self, text: str) -> None:
        try:
            self.query_one(_IDENTITY, Static).update(text)
        except NoMatches:
            return

    # ------------------------------------------------------------------
    # Requested provider·model identity
    # ------------------------------------------------------------------

    def _requested_identity(self) -> str:
        configured = (self._sidechat_model or "").strip()
        if configured and "/" in configured:
            return configured
        provider = str(getattr(self._provider_selection, "provider", "") or "")
        model = configured or str(
            getattr(self._provider_selection, "explicit_model", "") or ""
        )
        return self._identity_text(provider, model)

    @staticmethod
    def _identity_text(provider: str, model: str) -> str:
        if provider and model:
            return f"{provider}·{model}"
        return provider or model or "session model"
