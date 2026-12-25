"""Pure selected-message action contracts for the native Console transcript."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from hashlib import sha256
from typing import TYPE_CHECKING, Literal

from markdown_it import MarkdownIt

from tldw_chatbook.Chat.console_chat_fork import ConsoleForkEligibility
from tldw_chatbook.Chat.console_chat_models import (
    CONSOLE_ACTIVITY_REFUSAL_STATUSES,
    CONSOLE_DISPATCH_DISCARDED_COPY,
    ConsoleActivityPresentation,
    ConsoleChatMessage,
    ConsoleMessageRole,
)
from tldw_chatbook.Chat.console_ephemeral import blocked_reason
from tldw_chatbook.Chat.message_metadata import (
    DELEGATED_REQUEST_COPY,
    is_delegated_message,
    is_user_turn,
)

if TYPE_CHECKING:
    from tldw_chatbook.Canvas.compiler import CanvasCompileError
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
    from tldw_chatbook.Chat.console_message_delete import ConsoleDeleteScope


#: Save & Send refused: see ``held_question_is_next``.
SAVE_AND_SEND_NOT_NEXT_COPY = (
    "Nothing was sent. The held message is not the last one shown, "
    "or Continue was already used after it."
)


def is_refused_echo(message: ConsoleChatMessage) -> bool:
    """Whether ``message`` is a USER echo refused before the send was accepted.

    Args:
        message: A transcript row.

    Returns:
        True for a failed, never-persisted USER row (the optimistic echo a
        refused send leaves behind), otherwise False.
    """
    return (
        message.role is ConsoleMessageRole.USER
        and message.status == "failed"
        and message.persisted_message_id is None
    )


def is_pending_echo(message: ConsoleChatMessage) -> bool:
    """Whether ``message`` is a question whose send is not accepted or refused yet.

    Args:
        message: A transcript row.

    Returns:
        True while its send is being checked, or is held for the user's choice.
    """
    return (
        bool(getattr(message, "awaits_acceptance", False))
        and message.persisted_message_id is None
    )


def turn_user(rows: Sequence[ConsoleChatMessage]) -> ConsoleChatMessage | None:
    """Return the question a reply placed after ``rows`` belongs to.

    Args:
        rows: The active-path rows above the reply, oldest first.

    Returns:
        The nearest USER row that was sent (or is being answered via Continue),
        or ``None``. A refused echo was never saved or sent, so it owns no reply
        (TASK-52063); nor does a request sent to a named agent (TASK-41282).
    """
    return next(
        (
            row
            for row in reversed(rows)
            if is_user_turn(row) and not is_refused_echo(row)
        ),
        None,
    )


def held_question_is_next(
    store: ConsoleChatStore, session_id: str, message_id: str | None
) -> bool:
    """Whether a question held on a card can go out as its chat's next message.

    Its request is built from the rows shown, without failed ones, so elsewhere (a
    swipe, /rewind) the question would be missing from it. A recorded attempt means
    that Continue may have sent it already.

    Args:
        store: The store that holds the chat.
        session_id: The chat's session.
        message_id: The held question.

    Returns:
        True when it is the last question or reply shown, and no attempt names it.
    """
    session = next((s for s in store.sessions() if s.id == session_id), None)
    if session is None:
        return False
    last = next(
        (
            row.id
            for row in store.iter_messages_newest_first(session_id)
            if row.role in {ConsoleMessageRole.USER, ConsoleMessageRole.ASSISTANT}
            and row.status != "failed"
        ),
        None,
    )
    if last is None or last != message_id:
        return False
    return all(
        attempt.user_message_id != message_id
        for attempt in session.prompt_mixin_attempts.values()
    )


def _reply_text(message: ConsoleChatMessage) -> str:
    """Read reply text while excluding the authored dispatch-discard marker.

    Args:
        message: Assistant reply on the active path.

    Returns:
        Stripped reply text, or empty for the authored discarded-reply marker.
    """
    text = message.content.strip()
    if (
        message.assistant_generation_state == "discarded"
        and text == CONSOLE_DISPATCH_DISCARDED_COPY
    ):
        return ""
    return text


def left_out_notice(store: ConsoleChatStore, session_id: str) -> str:
    """Say that saving a temporary chat left its unsent questions out.

    Args:
        store: The store that was asked to save it.
        session_id: The chat's session, which may be closed by now.

    Returns:
        The notice, or "" when nothing was left out or the chat is not saved.
    """
    session = next((s for s in store.sessions() if s.id == session_id), None)
    if session is None or session.ephemeral:
        return ""
    messages = store.all_messages_for_session(session_id)
    has_refused = any(map(is_refused_echo, messages))
    has_pending = any(map(is_pending_echo, messages))
    if has_refused and has_pending:
        return (
            "Chat saved, without the messages that were not sent (lost when you "
            "close the chat) or the message that is not sent yet (saved once its "
            "send is accepted)."
        )
    if has_refused:
        return (
            "Chat saved, without the messages that were not sent. "
            "Those are lost when you close the chat."
        )
    if has_pending:
        return (
            "Chat saved, without the message that is not sent yet. "
            "It is saved once its send is accepted."
        )
    return ""


def resend_target_id(messages: Sequence[ConsoleChatMessage]) -> str | None:
    """Return the last USER row's id when its turn is broken, else ``None``.

    Args:
        messages: The session's active-path rows, oldest first.

    Returns:
        The id of the user message Resend re-runs, or ``None`` when the last
        turn is healthy, partial, still running, has no user message, or was
        sent to an agent. An unpersisted user row with no reply is an in-flight
        send (validating, or paused for preparation), never a broken one. Any
        tool output, text from an earlier reply, or a restored (not live) failed reply with text
        makes the turn partial: the clear would tombstone it. A live failed
        reply keeps Resend even with partial text; it is retried in place.
    """
    index = next(
        (
            position
            for position in range(len(messages) - 1, -1, -1)
            if messages[position].role is ConsoleMessageRole.USER
        ),
        None,
    )
    if index is None:
        return None
    user = messages[index]
    if is_delegated_message(user):
        return None
    replies = [
        row for row in messages[index + 1 :] if row.role is ConsoleMessageRole.ASSISTANT
    ]
    if is_refused_echo(user):
        return None if replies else user.id
    if user.status != "complete" or any(
        row.role is ConsoleMessageRole.TOOL and row.content.strip()
        for row in messages[index + 1 :]
    ):
        return None
    if not replies:
        return user.id if user.persisted_message_id is not None else None
    last = replies[-1]
    if last.status in {"pending", "streaming"}:
        return None
    if any(_reply_text(reply) for reply in replies[:-1]):
        return None
    if last.status == "failed":
        return user.id
    ended = last.status == "stopped" or last.assistant_generation_state in {
        "failed",
        "stopped",
        "discarded",
    }
    return user.id if ended and not _reply_text(last) else None


ConsoleActionStatus = Literal[
    "completed",
    "wip",
    "blocked",
    "continue_requested",
    "edit_requested",
    "fork_requested",
    "canvas_open_requested",
    "canvas_repair_requested",
]
ConsoleSpeechPresentationState = Literal[
    "idle",
    "generating",
    "playing",
    "stopped",
    "failed",
]


@dataclass(frozen=True)
class ConsoleMessageAction:
    """One visible action in the selected-message action row."""

    action_id: str
    label: str
    enabled: bool = True
    disabled_reason: str = ""
    #: TASK-33628.2: a legend that replaces the row guide while this action
    #: is on screen (a pending delete's scoped question).
    guide: str = ""


@dataclass(frozen=True, slots=True)
class ConsoleCanvasHtmlBlock:
    """One parsed assistant HTML-fence candidate for a Canvas action.

    Compatibility is deliberately deferred to the bounded import service.
    The optional fields remain for compatibility with existing consumers.
    """

    index: int
    identity: str
    html: str
    compatible: bool | None = None
    compatibility_codes: tuple[str, ...] = ()
    language: str = "html"


def assistant_canvas_html_blocks(
    message: ConsoleChatMessage,
) -> tuple[ConsoleCanvasHtmlBlock, ...]:
    """Parse Canvas-eligible HTML fences without inspecting rendered Markdown."""

    if (
        message.role is not ConsoleMessageRole.ASSISTANT
        or message.status != "complete"
    ):
        return ()
    blocks: list[ConsoleCanvasHtmlBlock] = []
    ordinals = {"html": 0, "mermaid": 0}
    for token in MarkdownIt("commonmark").parse(message.content):
        language = (
            token.info.strip().split(maxsplit=1)[0].casefold() if token.info else ""
        )
        if token.type != "fence" or language not in ordinals:
            continue
        index = ordinals[language]
        ordinals[language] += 1
        blocks.append(
            ConsoleCanvasHtmlBlock(
                index=index,
                identity=f"{message.id}:canvas-{language}:{index}",
                html=token.content,
                language=language,
            )
        )
    return tuple(blocks)


def canvas_block_origin_turn_id(
    message: ConsoleChatMessage,
    block_index: int,
    *,
    language: str = "html",
) -> str:
    """Return a restart-stable, source-free identity for one Canvas import.

    A hydrated persisted turn identity is preferred when the message owns one.
    Ordinary persisted assistant rows currently do not, so their persisted
    message id plus parsed block position is the deterministic fallback.
    Hashing keeps the storage-facing identifier bounded and prevents either
    identity from leaking into incidental diagnostics. Temporary messages
    remain scoped to their in-memory turn/message identity and session lifecycle.
    """

    if message.persisted_message_id is not None:
        stable_owner = message.trace_turn_id or message.persisted_message_id
        digest = sha256(
            (
                f"{stable_owner}\0{block_index}"
                if language == "html"
                else f"{stable_owner}\0canvas-mermaid\0{block_index}"
            ).encode("utf-8")
        ).hexdigest()
        return f"canvas-import-{digest}"
    return message.turn_id or message.trace_turn_id or message.id


def resolve_canvas_html_block(
    message: ConsoleChatMessage, reference: ConsoleCanvasBlockReference
) -> ConsoleCanvasHtmlBlock | None:
    """Resolve one exact parsed block at the immediate trusted consumer seam."""

    if message.id != reference.message_id:
        return None
    if reference.message_digest and reference.message_digest != sha256(
        message.content.encode("utf-8", errors="surrogatepass")
    ).hexdigest():
        return None
    block = next(
        (
            block
            for block in assistant_canvas_html_blocks(message)
            if block.index == reference.block_index
            and block.identity == reference.identity
            and block.language == reference.language
        ),
        None,
    )
    if block is not None and block.language == "mermaid":
        from tldw_chatbook.Canvas.authoring import wrap_mermaid_document

        return replace(block, html=wrap_mermaid_document(block.html))
    return block


@dataclass(frozen=True, slots=True)
class ConsoleMessageActionGroups:
    """Stable direct, overflow, and media action groups for one row."""

    primary: tuple[ConsoleMessageAction, ...]
    overflow: tuple[ConsoleMessageAction, ...]
    media: tuple[ConsoleMessageAction, ...]


@dataclass(frozen=True)
class ConsoleHeaderSpeechPresentation:
    """Visible speech action and bounded lifecycle copy for one message header."""

    action: ConsoleMessageAction | None
    status_label: str = ""


def _speech_visible(message: ConsoleChatMessage) -> bool:
    """Return whether a message may expose trusted Manual Speak."""
    return (
        message.role is ConsoleMessageRole.ASSISTANT
        and message.status == "complete"
        and bool(message.content.strip())
    )


def _capturable_assistant_answer(message: ConsoleChatMessage) -> bool:
    """Whether this row is a finished assistant answer worth capturing.

    task-32146: a completed ASSISTANT row with text. Spelled out here rather
    than borrowed from ``_speech_visible`` (fix round 1, review finding 6)
    so a future trust or TTS-availability condition on speech never gates
    capture by accident. A pending/streaming row has no final answer to
    file, and a USER row is the question, not the answer.
    """
    return (
        message.role is ConsoleMessageRole.ASSISTANT
        and message.status == "complete"
        and bool(message.content.strip())
    )


def resolve_console_header_speech(
    message: ConsoleChatMessage,
    state: ConsoleSpeechPresentationState,
    *,
    selected: bool = False,
) -> ConsoleHeaderSpeechPresentation:
    """Resolve the header speech presentation for a Console message.

    The header never hosts the idle Speak action: speak lives in the
    selected-message action row with the other per-message options. The
    header shows only active-playback lifecycle status (generating/playing)
    and its terminal states (stopped/failed), which must stay visible even
    when the message is deselected so playback remains controllable.
    """
    if not _speech_visible(message):
        return ConsoleHeaderSpeechPresentation(action=None)
    if state == "idle":
        return ConsoleHeaderSpeechPresentation(action=None)
    if state == "generating":
        return ConsoleHeaderSpeechPresentation(
            action=ConsoleMessageAction(
                "speak-stop",
                "⏹",
                enabled=False,
                disabled_reason="Speech audio is being generated.",
            ),
            status_label="Generating",
        )
    if state == "playing":
        return ConsoleHeaderSpeechPresentation(
            action=ConsoleMessageAction("speak-stop", "⏹"),
            status_label="Playing",
        )
    if state == "stopped":
        return ConsoleHeaderSpeechPresentation(
            action=ConsoleMessageAction("speak", "🔊"),
            status_label="Stopped",
        )
    if state == "failed":
        return ConsoleHeaderSpeechPresentation(
            action=ConsoleMessageAction("speak", "🔊"),
            status_label="Failed",
        )
    return ConsoleHeaderSpeechPresentation(action=ConsoleMessageAction("speak", "🔊"))


@dataclass(frozen=True)
class ConsoleCanvasBlockReference:
    """Source-free identity resolved only by the immediate Console consumer."""

    message_id: str
    block_index: int
    identity: str
    create_new: bool
    language: str = "html"
    message_digest: str = ""


@dataclass(frozen=True)
class ConsoleActionResult:
    """Result of dispatching a Console selected-message action."""

    action_id: str
    status: ConsoleActionStatus
    visible_copy: str
    clipboard_text: str | None = None
    target_message_id: str | None = None
    target_content: str | None = None
    target_invocation_id: str | None = None
    canvas_block_ref: ConsoleCanvasBlockReference | None = None


def canvas_compile_repair_result(
    action_id: str,
    message: ConsoleChatMessage,
    reference: ConsoleCanvasBlockReference,
    error: CanvasCompileError,
) -> ConsoleActionResult:
    """Return bounded repair guidance after off-loop import validation fails."""

    codes = ", ".join(issue.code for issue in error.issues) or "unsupported input"
    return ConsoleActionResult(
        action_id=action_id,
        status="canvas_repair_requested",
        visible_copy="Prepared a Canvas compatibility repair request.",
        target_message_id=message.id,
        target_content=(
            (
                "Please rewrite Mermaid block "
                if reference.language == "mermaid"
                else "Please rewrite HTML block "
            )
            + f"{reference.block_index + 1} from your previous response as one "
            + (
                "complete HTML document with escaped text-only Mermaid declarations. "
                "Use its exact admitted profile; unavailable profiles remain source-only. "
                if reference.language == "mermaid"
                else "self-contained Canvas V1 HTML document with inline CSS and JavaScript only. "
            )
            + f"Resolve these compatibility issues: {codes}."
        ),
        target_invocation_id=reference.identity,
    )


@dataclass(frozen=True)
class ConsoleSaveDestination:
    """One Save as destination shown in the Console save modal."""

    label: str
    available: bool
    reason: str = ""


#: task-2154.14 (DS-01): legend segments for the row under a selected
#: message, naming each glyph-only button in words so the meaning is on
#: screen instead of behind a tooltip. Text-labeled buttons (Save as...,
#: Full output, Review, Try, keep) already name themselves and are omitted.
#: The key hints (c/e/r) mirror ConsoleTranscript.BINDINGS; `r` also presses
#: a row's Retry or Resend swap (TASK-33661), so those name their key too.
ACTION_GUIDE_SEGMENTS: tuple[tuple[str, str], ...] = (
    ("copy", "c Copy"),
    ("speak", "🔊 Speak"),
    ("speak-stop", "⏹ Stop speech"),
    ("edit", "e Edit"),
    ("fork", "f Fork"),
    ("regenerate", "r ♻ Regenerate"),
    ("retry", "r Retry"),
    ("resend", "r Resend"),
    ("continue", "---> Continue"),
    ("feedback", "👍/👎 Rate"),
    ("delete", "🗑 Delete"),
    ("variant-previous", "</> Variants"),
    ("video-play", "▶ Play"),
    ("video-save-copy", "Save copy"),
)


def action_row_guide(actions: list[ConsoleMessageAction]) -> str:
    """Build the always-visible legend for a selected message's action row.

    The legend is derived from the row's ACTUAL actions, in button order, so
    a row without Speak never names a 🔊 the user cannot see and the
    speak-stop swap reads "⏹ Stop speech" instead of pointing at a 🔊 that
    is not there. Only glyph-only buttons need naming (DS-01); the key
    hints and j/k/Esc framing come from task-362's static guide, which this
    replaces. A disabled Fork is never advertised as ``f Fork`` (TASK-33621.10):
    ``f`` would only repeat the refusal, which the transcript shows instead.

    Args:
        actions: The row's actions as returned by
            ``ConsoleMessageActionService.available_actions`` (``feedback``
            still grouped as one entry).

    Returns:
        The one-line guide, e.g. ``Guide: j/k select · c Copy · 🔊 Speak ·
        e Edit · r ♻ Regenerate · ---> Continue · 👍/👎 Rate · 🗑 Delete ·
        Esc clear``.
    """
    override = next((action.guide for action in actions if action.guide), "")
    if override:
        return override
    segments_by_id = dict(ACTION_GUIDE_SEGMENTS)
    parts: list[str] = []
    for action in actions:
        if action.action_id == "fork" and not action.enabled:
            continue
        segment = segments_by_id.get(action.action_id)
        if segment is not None and segment not in parts:
            parts.append(segment)
    if not parts:
        return "Guide: j/k select · Esc clear"
    return f"Guide: j/k select · {' · '.join(parts)} · Esc clear"


class ConsoleMessageActionService:
    """Resolve and dispatch safe Console selected-message actions."""

    FEEDBACK_PLAIN_LABELS: tuple[str, str] = ("👍", "👎")

    _COMPLETED_ACTIONS: tuple[tuple[str, str], ...] = (
        ("copy", "Copy"),
        ("speak", "🔊"),
        ("edit", "Edit"),
        ("save-as", "Save as..."),
        ("fork", "Fork"),
        ("regenerate", "♻"),
        ("continue", "--->"),
        ("feedback", "Feedback"),
        ("delete", "🗑"),
        # task-32146: capture THIS answer (narrowest scope) ahead of the two
        # span actions below. Same overflow-only, routed-before-``dispatch()``
        # shape as they have. The label is 15 characters because the More
        # menu is a fixed 24 cells wide and silently truncates past that --
        # live check showed "Save answer as note" rendering as "Save answer
        # as", the same cut the two labels below already take.
        ("capture-note", "Capture as note"),
        # TASK-31759: More-menu note actions over the active-path span up
        # to and including the selected message. Overflow-only (never in
        # ``_PRIMARY_ACTION_IDS``) and dispatched by the UI router before
        # ``dispatch()`` -- same pattern as ``save-as``.
        ("summarize-note", "Summarize up to here as note"),
        ("save-transcript-note", "Save transcript up to here as note"),
    )
    #: TASK-1860: reveals the FULL tool result behind a truncated marker.
    #: Offered only for a TOOL marker that actually carries more than its
    #: `content` shows -- an expand control that opens an identical view is
    #: the same dead affordance TASK-1843 removed from the Inspector.
    _TOOL_OUTPUT_ACTIONS: tuple[tuple[str, str], ...] = (
        ("tool-output", "Full output"),
    )
    #: task-32279: a REFUSED step never produced tool output -- what it hides
    #: is the refusal sent to the model ("Do not retry this call..."), which
    #: read as the tool's own result under the TASK-1860 copy.
    #: TASK-33621.34: the merge 35b8300999 took dev's side of this file and
    #: dropped this relabel; the raw-CLI branch keeps "Full output" because a
    #: cancelled or timed-out command also reads `blocked`, and its body is
    #: the command's own output.
    _TOOL_REFUSAL_OUTPUT_ACTIONS: tuple[tuple[str, str], ...] = (
        ("tool-output", "Sent to the model"),
    )
    #: TASK-1366: a diff-carrying marker whose stripped result FIT the
    #: preview has no fuller text to show -- expansion reveals the inline
    #: diff row instead, so the affordance says what it opens.
    _TOOL_DIFF_ACTIONS: tuple[tuple[str, str], ...] = (("tool-output", "Diff"),)
    #: TASK-1972: offered only on a change-summary row (one carrying the
    #: run id it reviews). Opens the Change Review screen for THAT turn.
    _REVIEW_CHANGES_ACTIONS: tuple[tuple[str, str], ...] = (
        ("review-changes", "Review"),
    )
    _VARIANT_NAV_ACTIONS: tuple[tuple[str, str], ...] = (
        ("variant-previous", "<"),
        ("variant-next", ">"),
    )
    _KEEP_ACTION: tuple[tuple[str, str], ...] = (("keep", "keep"),)
    _SPEAK_STOP_ACTION: tuple[str, str] = ("speak-stop", "⏹")
    _IMAGE_VIEW_ACTIONS: tuple[tuple[str, str], ...] = (("toggle-image-view", "View"),)
    _SAVE_IMAGE_ACTIONS: tuple[tuple[str, str], ...] = (("save-image", "Save Image"),)
    #: task-3401.5: offered only on a video-generation message (one carrying
    #: video_metadata). Play opens the ephemeral file with the OS player;
    #: Save copies it out of the ephemeral store -- the only byte escape
    #: hatch, and always an explicit user act (ADR-044).
    _VIDEO_ACTIONS: tuple[tuple[str, str], ...] = (
        ("video-play", "▶"),
        ("video-save-copy", "Save"),
    )
    #: Enablement reason shared by both video actions when the file is gone.
    _VIDEO_FILE_MISSING_REASON = (
        "The ephemeral video file is gone — regenerate to recreate it."
    )
    _QUARANTINED_FEEDBACK_REASON = (
        "Reload the canonical generation before recording feedback."
    )
    _VIEW_ORIGINAL_ATTEMPT_ACTION: tuple[tuple[str, str], ...] = (
        ("view-original-attempt", "View original attempt"),
    )
    _AGENT_RUN_ACTION: tuple[tuple[str, str], ...] = (("agent-run", "View agent"),)
    #: What only a turn of the main model offers, never a request to an agent.
    _MAIN_TURN_ACTION_IDS = frozenset({"edit", "resend", "continue", "regenerate"})
    _PRIMARY_ACTION_IDS = frozenset(
        {
            "copy",
            "speak",
            "speak-stop",
            "edit",
            "fork",
            "regenerate",
            "retry",
            "resend",
            "continue",
            "agent-run",
        }
    )
    _SPECIALIZED_ACTION_IDS = frozenset(
        {"raw-cli-stop", "tool-output", "review-changes"}
    )
    _MEDIA_ACTION_IDS = frozenset(
        {
            "variant-previous",
            "variant-next",
            "keep",
            "toggle-image-view",
            "save-image",
            "video-play",
            "video-save-copy",
        }
    )

    @staticmethod
    def _has_tool_output(message: ConsoleChatMessage) -> bool:
        """Whether this row hides tool output its `content` does not show."""
        if message.role is not ConsoleMessageRole.TOOL:
            return False
        # Deliberately NOT "is the full text absent from content": an
        # EXPANDED row does contain it, and that must not remove the control
        # that collapses it again. Whether there is more to show is settled
        # once, when the marker is built.
        # TASK-1366: a diff-carrying marker always has more to show -- the
        # inline diff row -- even when the stripped result was short enough
        # that `tool_output_full` is None (the common case for file writes).
        return bool(message.tool_output_full) or message.tool_diff is not None

    @staticmethod
    def _is_refusal_marker(message: ConsoleChatMessage) -> bool:
        """Whether this marker's hidden text is a refusal sent to the model."""
        presentation = message.activity_presentation
        return (
            presentation is not None
            and presentation.status in CONSOLE_ACTIVITY_REFUSAL_STATUSES
        )

    @staticmethod
    def _has_image(message: ConsoleChatMessage) -> bool:
        return message.image_data is not None or bool(message.image_mime_type)

    @staticmethod
    def _speak_visible(message: ConsoleChatMessage) -> bool:
        """Offer speech only for trusted completed assistant text."""
        return _speech_visible(message)

    def __init__(
        self,
        *,
        available_save_destinations: set[str] | None = None,
        unavailable_save_reasons: dict[str, str] | None = None,
        canvas_enabled_reader: Callable[[], bool] | None = None,
        canvas_disabled_reader: Callable[[], bool] | None = None,
    ) -> None:
        self.available_save_destinations = set(available_save_destinations or ())
        self.unavailable_save_reasons = dict(unavailable_save_reasons or {})
        if canvas_enabled_reader is None:
            from tldw_chatbook.Canvas.config_policy import get_canvas_execution_enabled

            canvas_enabled_reader = get_canvas_execution_enabled
        self._canvas_enabled_reader = canvas_enabled_reader
        self._canvas_disabled_reader = canvas_disabled_reader
        self._canvas_disabled_latched = False
        self._canvas_enabled()

    def _read_canvas_enabled(self) -> bool:
        """Read the configured switch without changing the restart latch."""

        try:
            return self._canvas_enabled_reader() is True
        except Exception:  # noqa: BLE001 - action availability fails closed
            return False

    def _canvas_enabled(self) -> bool:
        """Return availability, latching an observed disable until restart."""

        if self._canvas_disabled_latched:
            return False
        if not self._read_canvas_enabled():
            # An app-owned predicate only controls whether denial is permanent;
            # it never grants availability after the actual reader refuses.
            try:
                self._canvas_disabled_latched = (
                    self._canvas_disabled_reader is None
                    or self._canvas_disabled_reader() is not False
                )
            except Exception:  # noqa: BLE001 - unavailable policy fails closed
                self._canvas_disabled_latched = True
            return False
        return True

    @classmethod
    def _base_actions_with(
        cls, inserted: tuple[tuple[str, str], ...]
    ) -> list[tuple[str, str]]:
        """Return the base row with extras before the Fork/Regenerate pair."""
        actions: list[tuple[str, str]] = []
        for action_id, label in cls._COMPLETED_ACTIONS:
            if action_id == "fork":
                actions.extend(inserted)
            actions.append((action_id, label))
        return actions

    def available_actions(
        self,
        message: ConsoleChatMessage,
        *,
        generation_variant_count: int = 0,
        generation_browsed_index: int = 0,
        speaking_message_id: str | None = None,
        original_attempt_available: bool = False,
        ephemeral: bool = False,
        video_file_available: bool = False,
        fork_eligibility: ConsoleForkEligibility = ConsoleForkEligibility(True),
        resend_available: bool = False,
    ) -> list[ConsoleMessageAction]:
        """Return canonical selected-message actions for a transcript message.

        Args:
            message: Transcript message to resolve actions for.
            generation_variant_count: Number of image-generation variants
                carried by this message (0 for a non-generation message).
                When > 0 this gates `<`/`>`/Keep INSTEAD of the text-sibling
                ``sibling_count``/``sibling_index`` fields on ``message`` --
                an image-variant set and a text-sibling set are mutually
                exclusive shapes (spec §5.1). Defaults to 0 so existing
                callers that don't pass these kwargs see byte-identical
                behavior.
            generation_browsed_index: Currently browsed variant index for a
                generation message (ignored when ``generation_variant_count``
                is 0).
            speaking_message_id: id of the Console message currently driving
                TTS playback, if any (task-559 unit 2). When it matches
                ``message.id`` the row's 🔊 speak action swaps to a ⏹
                speak-stop action in the same slot -- mirrors how the
                generation card's browsed index swaps in "Keep". Defaults to
                ``None`` so existing callers see byte-identical behavior.
            original_attempt_available: Whether this completed assistant has
                a current-session original-attempt preview. Defaults to false;
                plain/export helpers intentionally never pass it.
            ephemeral: Whether the active session is temporary, which blocks
                the row actions that would write a derived artifact to disk
                (currently just Save Image).
            fork_eligibility: Store-derived active-prefix durability result.
                Message-local settled/content checks remain presentation-only;
                this service never infers persisted lineage from message fields.
            resend_available: Whether this user row is the broken last turn
                that Resend may re-run (TASK-33661). The caller derives it from
                the active path (``resend_target_id``) and
                the live-run gate; this service never infers it from one row.
        """
        if not isinstance(fork_eligibility, ConsoleForkEligibility):
            raise TypeError("fork_eligibility must be ConsoleForkEligibility")
        raw_cli = message.raw_cli_presentation
        if raw_cli is not None:
            actions: list[ConsoleMessageAction] = []
            if raw_cli.lifecycle_state in {"starting", "running"}:
                actions.append(ConsoleMessageAction("raw-cli-stop", "Stop"))
            elif raw_cli.lifecycle_state == "stopping":
                actions.append(
                    ConsoleMessageAction(
                        "raw-cli-stop",
                        "Stopping…",
                        enabled=False,
                        disabled_reason="Raw CLI cancellation is already in progress.",
                    )
                )
            if self._has_tool_output(message):
                actions.append(ConsoleMessageAction("tool-output", "Full output"))
            return actions
        disabled_reason = self._disabled_reason(message)
        is_generation_message = generation_variant_count > 0
        completed_actions = list(self._COMPLETED_ACTIONS)
        extra_actions: list[tuple[str, str]] = []
        if (
            original_attempt_available
            and message.status == "complete"
            and self._is_assistant_message(message)
        ):
            extra_actions.extend(self._VIEW_ORIGINAL_ATTEMPT_ACTION)
        if is_generation_message:
            if generation_variant_count > 1:
                extra_actions.extend(self._VARIANT_NAV_ACTIONS)
            if generation_browsed_index != 0:
                extra_actions.extend(self._KEEP_ACTION)
        elif message.sibling_count > 1:
            extra_actions.extend(self._VARIANT_NAV_ACTIONS)
        if extra_actions:
            completed_actions = self._base_actions_with(tuple(extra_actions))
        if self._has_tool_output(message):
            # Diff-only marker (no fuller TEXT behind the preview): the
            # expand control opens the inline diff row, so label it that
            # way. Full-output and full-output+diff markers keep the
            # TASK-1860 copy, except a refused step's (task-32279).
            if message.tool_output_full:
                completed_actions = completed_actions + list(
                    self._TOOL_REFUSAL_OUTPUT_ACTIONS
                    if self._is_refusal_marker(message)
                    else self._TOOL_OUTPUT_ACTIONS
                )
            else:
                completed_actions = completed_actions + list(self._TOOL_DIFF_ACTIONS)
        if getattr(message, "change_review_run_id", None):
            completed_actions = completed_actions + list(self._REVIEW_CHANGES_ACTIONS)
        if any(not a.is_image for a in message.attachments):
            # The image viewer addresses the scalar slot. A mixed file message
            # can always export every original, including empty documents.
            if message.attachments[0].is_image:
                completed_actions += list(self._IMAGE_VIEW_ACTIONS)
            completed_actions += [("save-image", "Save attachments")]
        elif self._has_image(message):
            completed_actions += list(self._IMAGE_VIEW_ACTIONS) + list(self._SAVE_IMAGE_ACTIONS)
        if getattr(message, "video_metadata", None) is not None:
            completed_actions = completed_actions + list(self._VIDEO_ACTIONS)
        if self._canvas_enabled():
            for block in assistant_canvas_html_blocks(message):
                prefix = "canvas-open" if block.language == "html" else "canvas-open-mermaid"
                completed_actions.extend(
                    (
                        (f"{prefix}-{block.index}", "Open in Canvas"),
                        (f"{prefix}-new-{block.index}", "Open as new"),
                    )
                )
        if not self._is_forkable_row(message):
            completed_actions = [
                (action_id, label)
                for action_id, label in completed_actions
                if action_id != "fork"
            ]
        if not _capturable_assistant_answer(message):
            completed_actions = [
                (action_id, label)
                for action_id, label in completed_actions
                if action_id != "capture-note"
            ]
        if not self._speak_visible(message):
            completed_actions = [
                (action_id, label)
                for action_id, label in completed_actions
                if action_id != "speak"
            ]
        elif speaking_message_id == message.id:
            completed_actions = [
                (self._SPEAK_STOP_ACTION[0], self._SPEAK_STOP_ACTION[1])
                if action_id == "speak"
                else (action_id, label)
                for action_id, label in completed_actions
            ]
        presentation = message.activity_presentation
        if (
            isinstance(presentation, ConsoleActivityPresentation)
            and presentation.kind == "thinking"
            and presentation.status == "unavailable"
        ):
            # TASK-32312: content-free proprietary evidence has no editable
            # text; only displayable thinking blocks offer the edit action.
            completed_actions = [
                (action_id, label)
                for action_id, label in completed_actions
                if action_id != "edit"
            ]
        if is_delegated_message(message):
            completed_actions = [
                (action_id, label)
                for action_id, label in completed_actions
                if action_id not in self._MAIN_TURN_ACTION_IDS
            ]
            # Copies have no run to show, and a Temporary Chat's runs are not listed.
            if message.metadata.delegated_run_id and not ephemeral:
                completed_actions += self._AGENT_RUN_ACTION
        elif resend_available and message.role is ConsoleMessageRole.USER:
            # TASK-33661: a broken last user turn swaps the disabled ♻ for
            # Resend and drops Continue, mirroring the failed-assistant swap
            # below: continuing from it parented the reply under the stale
            # failure row instead of re-running the turn.
            completed_actions = [
                ("resend", "Resend")
                if action_id == "regenerate"
                else (action_id, label)
                for action_id, label in completed_actions
                if action_id != "continue"
            ]
        if message.status == "failed" and self._is_assistant_message(message):
            # Retry regenerates a failed ASSISTANT response. A failed USER row —
            # e.g. the TASK-457(a) optimistic echo rejected before any provider
            # send — has nothing to regenerate, so it must not offer retry (the
            # user re-sends from the composer instead). Speak and Continue are
            # also absent: a failed response is retried in place rather than
            # read aloud or extended as a new assistant turn.
            count = message.mixin_usage_count
            marked = message.metadata is not None and (
                message.metadata.mixin_snapshot_schema_version is not None
                or message.metadata.mixin_attempt_id is not None
            )
            missing = count is None and (
                marked
                or message.persisted_message_id is not None
                or message.mixin_replay_status == "unavailable"
            )
            retry_action = (
                ("regenerate", "Regenerate with current mix-ins")
                if missing
                else (
                    "retry",
                    "Retry with original mix-ins"
                    if count is not None and count > 0
                    else "Retry",
                )
            )
            completed_actions = [
                retry_action if action_id == "regenerate" else (action_id, label)
                for action_id, label in completed_actions
                if action_id not in {"speak", "continue"}
            ]
        return [
            ConsoleMessageAction(
                action_id=action_id,
                label=label,
                enabled=disabled_reason == ""
                and self._action_enabled(
                    action_id,
                    message,
                    generation_variant_count=generation_variant_count,
                    generation_browsed_index=generation_browsed_index,
                    ephemeral=ephemeral,
                    video_file_available=video_file_available,
                    fork_eligibility=fork_eligibility,
                ),
                disabled_reason=disabled_reason
                or self._action_disabled_reason(
                    action_id,
                    message,
                    generation_variant_count=generation_variant_count,
                    generation_browsed_index=generation_browsed_index,
                    ephemeral=ephemeral,
                    video_file_available=video_file_available,
                    fork_eligibility=fork_eligibility,
                ),
            )
            for action_id, label in completed_actions
        ]

    def plain_action_labels(self, message: ConsoleChatMessage) -> list[str]:
        """Return terminal-width labels for a message action row."""
        return self.expand_plain_action_labels(self.selected_row_actions(message))

    def action_groups(
        self,
        message: ConsoleChatMessage,
        *,
        generation_variant_count: int = 0,
        generation_browsed_index: int = 0,
        speaking_message_id: str | None = None,
        original_attempt_available: bool = False,
        ephemeral: bool = False,
        video_file_available: bool = False,
        fork_eligibility: ConsoleForkEligibility = ConsoleForkEligibility(True),
        pending_delete: ConsoleDeleteScope | None = None,
        resend_available: bool = False,
    ) -> ConsoleMessageActionGroups:
        """Resolve the row once, then split direct, overflow, and media actions.

        Args:
            message: Transcript message to resolve.
            generation_variant_count: Generated-image variant count.
            generation_browsed_index: Selected generated-image position.
            speaking_message_id: Message currently driving speech playback.
            original_attempt_available: Whether a safe original preview exists.
            ephemeral: Whether disk-writing media actions must be blocked.
            video_file_available: Whether the ephemeral video bytes still exist.
            fork_eligibility: Store-derived active-prefix durability result.
            pending_delete: The armed delete scope; on its own message the
                direct row becomes ``[Delete N messages] [Cancel]`` with the
                scoped question as the legend (TASK-33628.2).
            resend_available: Whether this user row is a broken last turn.

        Returns:
            Immutable primary, overflow, and media action tuples.
        """

        actions = tuple(
            self.available_actions(
                message,
                generation_variant_count=generation_variant_count,
                generation_browsed_index=generation_browsed_index,
                speaking_message_id=speaking_message_id,
                original_attempt_available=original_attempt_available,
                ephemeral=ephemeral,
                video_file_available=video_file_available,
                fork_eligibility=fork_eligibility,
                resend_available=resend_available,
            )
        )
        if not self._is_forkable_row(message):
            return ConsoleMessageActionGroups(
                primary=tuple(
                    action
                    for action in actions
                    if action.action_id in self._SPECIALIZED_ACTION_IDS
                ),
                overflow=(),
                media=(),
            )
        overflow = self._overflow_actions(actions)
        if message.role == ConsoleMessageRole.ASSISTANT:
            overflow = (ConsoleMessageAction("copy-all", "Copy all"), *overflow)
        primary_ids = self._PRIMARY_ACTION_IDS
        if generation_variant_count == 0:
            primary_ids = primary_ids | {
                "variant-previous",
                "variant-next",
                "toggle-image-view",
                "save-image",
            }
        primary = tuple(action for action in actions if action.action_id in primary_ids)
        if overflow:
            overflow_enabled = any(action.enabled for action in overflow)
            primary += (
                ConsoleMessageAction(
                    "more",
                    "More…",
                    enabled=overflow_enabled,
                    disabled_reason=(
                        "" if overflow_enabled else overflow[0].disabled_reason
                    ),
                ),
            )
        media = tuple(
            action
            for action in actions
            if action.action_id in self._MEDIA_ACTION_IDS
            and (
                action.action_id
                not in {
                    "variant-previous",
                    "variant-next",
                    "keep",
                    "toggle-image-view",
                    "save-image",
                }
                or generation_variant_count > 0
            )
        )
        if pending_delete is not None and pending_delete.message_id == message.id:
            primary = (
                ConsoleMessageAction(
                    "delete-confirm",
                    pending_delete.confirm_label,
                    guide=pending_delete.guide,
                ),
                ConsoleMessageAction("delete-cancel", "Cancel"),
            )
            overflow = ()
        return ConsoleMessageActionGroups(
            primary=primary,
            overflow=overflow,
            media=media,
        )

    @staticmethod
    def _overflow_actions(
        actions: tuple[ConsoleMessageAction, ...],
    ) -> tuple[ConsoleMessageAction, ...]:
        overflow: list[ConsoleMessageAction] = []
        for action in actions:
            if action.action_id == "save-as":
                overflow.append(
                    ConsoleMessageAction(
                        "save-as",
                        "Save as…",
                        action.enabled,
                        action.disabled_reason,
                    )
                )
            elif action.action_id == "view-original-attempt":
                overflow.append(action)
            elif action.action_id == "feedback":
                overflow.extend(
                    (
                        ConsoleMessageAction(
                            "feedback-up",
                            "Helpful",
                            action.enabled,
                            action.disabled_reason,
                        ),
                        ConsoleMessageAction(
                            "feedback-down",
                            "Not helpful",
                            action.enabled,
                            action.disabled_reason,
                        ),
                    )
                )
            elif action.action_id == "delete":
                overflow.append(
                    ConsoleMessageAction(
                        "delete",
                        "Delete",
                        action.enabled,
                        action.disabled_reason,
                    )
                )
            elif action.action_id.startswith("canvas-open"):
                overflow.append(action)
            elif action.action_id in {
                "capture-note",
                "summarize-note",
                "save-transcript-note",
            }:
                overflow.append(action)
        return tuple(overflow)

    def selected_row_actions(
        self,
        message: ConsoleChatMessage,
        *,
        generation_variant_count: int = 0,
        generation_browsed_index: int = 0,
        speaking_message_id: str | None = None,
        original_attempt_available: bool = False,
        ephemeral: bool = False,
        video_file_available: bool = False,
        fork_eligibility: ConsoleForkEligibility = ConsoleForkEligibility(True),
    ) -> list[ConsoleMessageAction]:
        """Return the selected-message action row, including Speak/Stop.

        Speak is a per-message option like copy/edit: it renders in the
        action row of the SELECTED message and swaps to speak-stop while
        that message is the active TTS speaking message. The header keeps
        only active-playback lifecycle status (generating/playing/stopped/
        failed) so playback stays controllable after deselection.
        """
        return list(
            self.action_groups(
                message,
                generation_variant_count=generation_variant_count,
                generation_browsed_index=generation_browsed_index,
                speaking_message_id=speaking_message_id,
                original_attempt_available=original_attempt_available,
                ephemeral=ephemeral,
                video_file_available=video_file_available,
                fork_eligibility=fork_eligibility,
            ).primary
        )

    def plain_action_row(self, message: ConsoleChatMessage) -> str:
        """Return a terminal-readable action row for plain transcript exports."""
        return " ".join(self.plain_action_labels(message))

    def plain_action_guide(self, message: ConsoleChatMessage) -> str:
        """Return the action-row legend for plain transcript exports.

        Same un-keyworded ``available_actions`` call as ``plain_action_row``,
        so an export's legend names exactly the glyphs its action row shows.
        """
        return action_row_guide(self.selected_row_actions(message))

    @classmethod
    def expand_plain_action_labels(
        cls, actions: list[ConsoleMessageAction]
    ) -> list[str]:
        """Expand grouped UI actions into the labels shown in plain text."""
        labels: list[str] = []
        for action in actions:
            if action.action_id == "feedback":
                labels.extend(cls.FEEDBACK_PLAIN_LABELS)
            else:
                labels.append(action.label)
        return labels

    def save_as_destinations(
        self, message: ConsoleChatMessage
    ) -> list[ConsoleSaveDestination]:
        """Return Save as destinations, including explicit unavailable entries."""
        _ = message
        labels = ("Chatbook", "Note", "Media", "Prompt")
        destinations: list[ConsoleSaveDestination] = []
        for label in labels:
            available = label in self.available_save_destinations
            reason = ""
            if not available:
                reason = (
                    self.unavailable_save_reasons.get(label)
                    or f"Save as {label} is not available in this session."
                )
            destinations.append(
                ConsoleSaveDestination(label=label, available=available, reason=reason)
            )
        return destinations

    def dispatch(
        self, action_id: str, message: ConsoleChatMessage
    ) -> ConsoleActionResult:
        """Dispatch a pure action result without touching UI or persistence."""
        if action_id == "raw-cli-stop":
            raw_cli = message.raw_cli_presentation
            if raw_cli is None or raw_cli.lifecycle_state not in {
                "starting",
                "running",
            }:
                return ConsoleActionResult(
                    action_id=action_id,
                    status="blocked",
                    visible_copy="Raw CLI command is no longer running.",
                )
            return ConsoleActionResult(
                action_id=action_id,
                status="completed",
                visible_copy="Stopping raw CLI command…",
                target_message_id=message.id,
                target_invocation_id=raw_cli.invocation_id,
            )
        if message.status in {"pending", "streaming"}:
            return ConsoleActionResult(
                action_id=action_id,
                status="blocked",
                visible_copy=self._disabled_reason(message),
            )
        if action_id in self._MAIN_TURN_ACTION_IDS and is_delegated_message(message):
            return ConsoleActionResult(
                action_id=action_id,
                status="blocked",
                visible_copy=DELEGATED_REQUEST_COPY,
                target_message_id=message.id,
            )
        if action_id.startswith("canvas-open-"):
            if not self._canvas_enabled():
                return ConsoleActionResult(
                    action_id=action_id,
                    status="blocked",
                    visible_copy=(
                        "Canvas is disabled. Restart Chatbook after re-enabling it."
                    ),
                    target_message_id=message.id,
                )
            try:
                block_index = int(action_id.rsplit("-", 1)[1])
            except (ValueError, IndexError):
                block_index = -1
            blocks = assistant_canvas_html_blocks(message)
            language = "mermaid" if action_id.startswith("canvas-open-mermaid-") else "html"
            block = next((item for item in blocks if item.index == block_index
                          and item.language == language), None)
            if block is None:
                return ConsoleActionResult(
                    action_id=action_id,
                    status="blocked",
                    visible_copy="That source block is no longer available.",
                    target_message_id=message.id,
                )
            create_new = "-new-" in action_id
            if language == "mermaid":
                from tldw_chatbook.Canvas.authoring import wrap_mermaid_document
                from tldw_chatbook.Canvas.limits import CanvasLimitError

                try:
                    wrap_mermaid_document(block.html)
                except CanvasLimitError:
                    return ConsoleActionResult(
                        action_id=action_id, status="blocked",
                        visible_copy=("Mermaid source must be nonempty valid Unicode "
                                      "within 8 KiB. Shorten or split the diagram."),
                        target_message_id=message.id,
                    )
            return ConsoleActionResult(
                action_id=action_id,
                status="canvas_open_requested",
                visible_copy=(
                    "Opening source as a new Canvas."
                    if create_new
                    else "Opening source in Canvas."
                ),
                target_message_id=message.id,
                canvas_block_ref=ConsoleCanvasBlockReference(
                    message_id=message.id,
                    block_index=block.index,
                    identity=block.identity,
                    create_new=create_new,
                    language=language,
                    message_digest=sha256(message.content.encode(
                        "utf-8", errors="surrogatepass"
                    )).hexdigest(),
                ),
            )
        if (
            action_id in {"feedback-up", "feedback-down"}
            and message.generation_projection_quarantined
        ):
            return ConsoleActionResult(
                action_id=action_id,
                status="blocked",
                visible_copy=self._QUARANTINED_FEEDBACK_REASON,
                target_message_id=message.id,
            )
        if action_id == "copy":
            return ConsoleActionResult(
                action_id=action_id,
                status="completed",
                visible_copy="Copied message to clipboard.",
                clipboard_text=message.content,
            )
        if action_id == "view-original-attempt":
            return ConsoleActionResult(
                action_id=action_id,
                status="completed",
                visible_copy="Toggled original attempt preview.",
                target_message_id=message.id,
            )
        if action_id == "speak":
            return ConsoleActionResult(
                action_id=action_id,
                status="completed",
                visible_copy="Speaking message.",
                target_message_id=message.id,
                target_content=message.content,
            )
        if action_id == "speak-stop":
            # task-559 unit 2: stop is safe to request unconditionally --
            # the app-level TTSPlaybackEvent(action="stop") handler already
            # no-ops when nothing is playing/cached for this message id.
            return ConsoleActionResult(
                action_id=action_id,
                status="completed",
                visible_copy="Stopped speaking.",
                target_message_id=message.id,
            )
        if action_id == "retry" and message.status == "failed":
            return ConsoleActionResult(
                action_id=action_id,
                status="completed",
                visible_copy="Retrying failed response.",
            )
        if action_id == "resend" and message.role is ConsoleMessageRole.USER:
            return ConsoleActionResult(
                action_id=action_id,
                status="completed",
                visible_copy="Resending this turn.",
                target_message_id=message.id,
            )
        if action_id == "edit":
            target_content = (
                message.variants.current.content
                if message.variants is not None
                else message.content
            )
            return ConsoleActionResult(
                action_id=action_id,
                status="edit_requested",
                visible_copy="Opened Edit Message.",
                target_message_id=message.id,
                target_content=target_content,
            )
        if action_id == "fork":
            return ConsoleActionResult(
                action_id=action_id,
                status="fork_requested",
                visible_copy="Opened Fork chat.",
                target_message_id=message.id,
            )
        if action_id in {"feedback-up", "feedback-down"}:
            feedback = "up" if action_id == "feedback-up" else "down"
            return ConsoleActionResult(
                action_id=action_id,
                status="completed",
                visible_copy=f"Marked message feedback: {feedback}.",
                target_message_id=message.id,
                target_content=feedback,
            )
        if action_id == "delete":
            return ConsoleActionResult(
                action_id=action_id,
                status="completed",
                visible_copy="Deleted message from transcript.",
                target_message_id=message.id,
            )
        if action_id in {"variant-previous", "variant-next"}:
            return ConsoleActionResult(
                action_id=action_id,
                status="completed",
                visible_copy="Selected response variant.",
            )
        if action_id == "keep":
            return ConsoleActionResult(
                action_id=action_id,
                status="completed",
                visible_copy="Kept this variant as the message's canonical image.",
                target_message_id=message.id,
            )
        if (
            action_id == "regenerate"
            and not ConsoleMessageActionService._is_assistant_message(message)
        ):
            return ConsoleActionResult(
                action_id=action_id,
                status="blocked",
                visible_copy="Only assistant messages can be regenerated.",
            )
        if (
            action_id == "continue"
            and message.status == "failed"
            and ConsoleMessageActionService._is_assistant_message(message)
        ):
            return ConsoleActionResult(
                action_id=action_id,
                status="blocked",
                visible_copy="Retry the failed response instead.",
            )
        if action_id == "continue":
            target_content = (
                message.variants.current.content
                if message.variants is not None
                else message.content
            )
            return ConsoleActionResult(
                action_id=action_id,
                status="continue_requested",
                visible_copy="Continuing from selected message.",
                target_message_id=message.id,
                target_content=target_content,
            )
        if action_id == "toggle-image-view":
            return ConsoleActionResult(
                action_id=action_id,
                status="completed",
                visible_copy="Toggled image view.",
                target_message_id=message.id,
            )
        if action_id == "save-image":
            return ConsoleActionResult(
                action_id=action_id,
                status="completed",
                visible_copy="Saving image to disk.",
                target_message_id=message.id,
            )
        if action_id == "video-play":
            return ConsoleActionResult(
                action_id=action_id,
                status="completed",
                visible_copy="Opening video with the system player.",
                target_message_id=message.id,
            )
        if action_id == "video-save-copy":
            return ConsoleActionResult(
                action_id=action_id,
                status="completed",
                visible_copy="Saving a copy of the video to disk.",
                target_message_id=message.id,
            )
        return ConsoleActionResult(
            action_id=action_id,
            status="wip",
            visible_copy=f"WIP: {action_id} is not wired yet.",
        )

    @staticmethod
    def _disabled_reason(message: ConsoleChatMessage) -> str:
        if message.status in {"pending", "streaming"}:
            return "Wait for response to finish before using message actions."
        return ""

    @staticmethod
    def _variant_action_enabled(
        action_id: str,
        message: ConsoleChatMessage,
        *,
        generation_variant_count: int = 0,
        generation_browsed_index: int = 0,
    ) -> bool:
        if generation_variant_count > 0:
            # Generation-variant boundary check takes precedence over the
            # text-sibling fields for these two ids (spec §7) -- a
            # generation message never carries text siblings.
            if action_id == "variant-previous":
                return generation_browsed_index > 0
            if action_id == "variant-next":
                return generation_browsed_index < generation_variant_count - 1
            return True
        if action_id == "variant-previous":
            return message.sibling_index > 0
        if action_id == "variant-next":
            return message.sibling_index < message.sibling_count - 1
        return True

    @staticmethod
    def _action_enabled(
        action_id: str,
        message: ConsoleChatMessage,
        *,
        generation_variant_count: int = 0,
        generation_browsed_index: int = 0,
        ephemeral: bool = False,
        video_file_available: bool = False,
        fork_eligibility: ConsoleForkEligibility = ConsoleForkEligibility(True),
    ) -> bool:
        if action_id == "regenerate":
            return ConsoleMessageActionService._is_assistant_message(message)
        if action_id == "fork":
            return not ConsoleMessageActionService._fork_disabled_reason(
                message,
                fork_eligibility,
            )
        if action_id in {"feedback", "feedback-up", "feedback-down"}:
            return not message.generation_projection_quarantined
        if action_id in {"save-image", "capture-note"}:
            return blocked_reason(action_id, ephemeral=ephemeral) is None
        if action_id in {"video-play", "video-save-copy"}:
            return video_file_available
        return ConsoleMessageActionService._variant_action_enabled(
            action_id,
            message,
            generation_variant_count=generation_variant_count,
            generation_browsed_index=generation_browsed_index,
        )

    @staticmethod
    def _action_disabled_reason(
        action_id: str,
        message: ConsoleChatMessage,
        *,
        generation_variant_count: int = 0,
        generation_browsed_index: int = 0,
        ephemeral: bool = False,
        video_file_available: bool = False,
        fork_eligibility: ConsoleForkEligibility = ConsoleForkEligibility(True),
    ) -> str:
        if (
            action_id == "regenerate"
            and not ConsoleMessageActionService._is_assistant_message(message)
        ):
            return "Only assistant messages can be regenerated."
        if action_id == "fork":
            return ConsoleMessageActionService._fork_disabled_reason(
                message,
                fork_eligibility,
            )
        if (
            action_id in {"feedback", "feedback-up", "feedback-down"}
            and message.generation_projection_quarantined
        ):
            return ConsoleMessageActionService._QUARANTINED_FEEDBACK_REASON
        if action_id in {"save-image", "capture-note"}:
            return blocked_reason(action_id, ephemeral=ephemeral) or ""
        if action_id in {"video-play", "video-save-copy"} and not video_file_available:
            return ConsoleMessageActionService._VIDEO_FILE_MISSING_REASON
        if action_id in {
            "variant-previous",
            "variant-next",
        } and not ConsoleMessageActionService._variant_action_enabled(
            action_id,
            message,
            generation_variant_count=generation_variant_count,
            generation_browsed_index=generation_browsed_index,
        ):
            return "No response variant in that direction."
        return ""

    @staticmethod
    def _is_assistant_message(message: ConsoleChatMessage) -> bool:
        role = getattr(message.role, "value", message.role)
        return str(role).lower() == ConsoleMessageRole.ASSISTANT.value

    @staticmethod
    def _is_forkable_row(message: ConsoleChatMessage) -> bool:
        role = getattr(message.role, "value", message.role)
        return (
            str(role).lower()
            in {ConsoleMessageRole.USER.value, ConsoleMessageRole.ASSISTANT.value}
            and message.activity_presentation is None
        )

    @staticmethod
    def _fork_disabled_reason(
        message: ConsoleChatMessage,
        eligibility: ConsoleForkEligibility,
    ) -> str:
        if message.status in {"pending", "streaming"}:
            return "Wait for this message to finish before forking."
        if not eligibility.eligible:
            # The store's refusal names the blocking row and the nearest
            # boundary to fork from instead (TASK-33621.10); the generic
            # state reasons below only cover a caller with no store verdict.
            return eligibility.reason or "This message cannot be forked."
        if message.status == "discarded":
            return "Discarded messages cannot be forked."
        if message.status in {"stopped", "failed"} and not message.content.strip():
            return "This partial response has no content to fork."
        if (
            message.status != "complete"
            and not ConsoleMessageActionService._is_assistant_message(message)
        ):
            return "Only complete user messages can be forked."
        return ""
