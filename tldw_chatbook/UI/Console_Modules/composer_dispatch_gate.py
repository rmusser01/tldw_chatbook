"""Single-source Composer primary action & Enter dispatch gate (ADR-375 Spec §5.1)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import re
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from tldw_chatbook.Chat.console_session_settings import ConsoleSettingsReadiness

from rich.cells import cell_len
from textual.app import ScreenStackError
from textual.color import Color
from textual.containers import Horizontal
from textual.css.query import NoMatches
from textual.dom import NoScreen
from textual.message_pump import NoActiveAppError
from textual.widgets import Button

from tldw_chatbook.Widgets.glyph_fallback import (
    resolve_chrome_glyphs,
    resolve_glyph,
)

from tldw_chatbook.Chat.console_display_state import (
    _SETUP_STRIP_COPY,
    _SETUP_STRIP_FALLBACK,
    CONSOLE_BLOCKER_ARCHIVE_INFLIGHT,
    CONSOLE_BLOCKER_IMAGE_UNSUPPORTED,
    CONSOLE_BLOCKER_LIBRARY_EVIDENCE,
    CONSOLE_EMERGENCY_STOP_SEND_REASON,
    QUEUE_REASON_FULL,
    QUEUE_REASON_PREPARING,
    SEND_LABEL_PREPARING,
    SEND_LABEL_QUEUE,
    SEND_LABEL_QUEUE_FULL,
    SEND_LABEL_SENDING,
    ConsoleAttachmentBlock,
    ConsoleBlockedReason,
    build_console_disabled_reason,
    console_blocked_reason,
    console_blocker_opens_setup,
    format_console_reason_chrome,
)
from tldw_chatbook.Chat.console_prompt_queue import MAX_CONSOLE_QUEUE_ENTRIES

DEFAULT_QUEUE_CAP = MAX_CONSOLE_QUEUE_ENTRIES
RAW_CLI_NARROW_PROMOTE_COLS = 110
CONSOLE_COMPACT_HEIGHT_ROWS = 35
_ALPHA_SUFFIX_RE = re.compile(r"(.+)\s+(\d{1,3})%")

SEND_READY_TOOLTIP = "Send the active Console session draft."
SEND_EMPTY_TOOLTIP = "Type a message to send."
QUEUE_READY_TOOLTIP = "Queue this draft after the current turn."
QUEUE_EMPTY_TOOLTIP = "Type a message to queue."
QUEUE_RIDERS_BLOCKED_TOOLTIP = "Remove attachments or staged evidence before queueing."
QUEUE_RIDERS_BLOCKED_STRIP = "Remove attachments or evidence before queueing"

RAW_CLI_EMPTY_TOOLTIP = "Type a command after ! to run."
RAW_CLI_LOCKED_TOOLTIP = (
    "Raw CLI is Locked. Unlock it in Settings > Privacy & Security, "
    "then arm it for this launch."
)
RAW_CLI_UNARMED_TOOLTIP = (
    "Raw CLI is not armed for this launch. Arm it here, behind its danger disclosure."
)
RAW_CLI_ARMED_TOOLTIP = "Run this raw command with host-user authority."

DISPATCH_RECOVERY_TOOLTIP = "Resolve the response recovery above before sending."
WAKE_TURN_TOOLTIP = (
    "A background sub-agent result is being delivered. Wait for it to finish."
)
RUN_BLOCKED_TOOLTIP = "Wait for the active Console run to finish before sending."

_STOCK_SEND_GATE_CODE: object | None = None


@dataclass(frozen=True, slots=True)
class ComposerDispatchGate:
    """Unified readiness, presentation, and refusal state for Console submission."""

    mode: Literal["send", "queue", "raw_cli", "preparing", "blocked"]
    can_submit: bool
    can_acknowledge_optimistic: bool
    primary_label: str
    primary_variant: Literal["primary", "default", "warning", "error"]
    primary_disabled: bool
    primary_tooltip: str
    inline_consequence: str
    refusal_code: str | None


def _normalize_raw_cli_authority(authority: str | None) -> str:
    if authority == "armed":
        return "armed"
    if authority in {"unlocked", "unarmed"}:
        return "unlocked"
    return "locked"


def _extract_raw_command(draft_text: str, command_text: str | None) -> str:
    if command_text is not None:
        return command_text
    if draft_text.startswith("! "):
        return draft_text[2:]
    return draft_text


def _derive_raw_cli_gate(
    draft_text: str,
    command_text: str | None,
    raw_cli_authority: str | None,
) -> ComposerDispatchGate:
    cmd = _extract_raw_command(draft_text, command_text)
    if not cmd.strip():
        return ComposerDispatchGate(
            mode="raw_cli",
            can_submit=False,
            can_acknowledge_optimistic=False,
            primary_label="Run (Host)",
            primary_variant="default",
            primary_disabled=True,
            primary_tooltip=RAW_CLI_EMPTY_TOOLTIP,
            inline_consequence="Type a command after ! to run",
            refusal_code="raw_cli_empty",
        )
    authority = _normalize_raw_cli_authority(raw_cli_authority)
    if authority == "locked":
        return ComposerDispatchGate(
            mode="raw_cli",
            can_submit=False,
            can_acknowledge_optimistic=False,
            primary_label="Locked",
            primary_variant="default",
            primary_disabled=True,
            primary_tooltip=RAW_CLI_LOCKED_TOOLTIP,
            inline_consequence="Raw CLI locked",
            refusal_code="raw_cli_locked",
        )
    if authority == "unlocked":
        return ComposerDispatchGate(
            mode="raw_cli",
            can_submit=False,
            can_acknowledge_optimistic=False,
            primary_label=f"Arm{resolve_glyph('…')}",
            primary_variant="warning",
            primary_disabled=False,
            primary_tooltip=RAW_CLI_UNARMED_TOOLTIP,
            inline_consequence="",
            refusal_code="raw_cli_unarmed",
        )
    return ComposerDispatchGate(
        mode="raw_cli",
        can_submit=True,
        can_acknowledge_optimistic=False,
        primary_label="Run (Host)",
        primary_variant="error",
        primary_disabled=False,
        primary_tooltip=RAW_CLI_ARMED_TOOLTIP,
        inline_consequence="",
        refusal_code=None,
    )


def _resolve_queue_ownership(
    *,
    run_active: bool,
    preparing: bool,
    sending: bool,
    queue_count: int,
    queue_owned: bool | None,
    normalized_label: str,
) -> bool:
    if queue_owned is not None:
        return bool(queue_owned)
    if normalized_label in {SEND_LABEL_QUEUE, SEND_LABEL_QUEUE_FULL}:
        return True
    if normalized_label in {SEND_LABEL_PREPARING, SEND_LABEL_SENDING, "Send"}:
        return queue_count > 0
    return bool((run_active and not preparing and not sending) or queue_count > 0)


def derive_composer_dispatch_gate(
    *,
    draft_text: str = "",
    raw_cli_kind: Literal["chat", "escaped_chat", "raw"] = "chat",
    raw_cli_authority: str | None = "locked",
    command_text: str | None = None,
    has_sendable_payload: bool | None = None,
    run_active: bool = False,
    preparing: bool = False,
    sending: bool = False,
    queue_owned: bool | None = None,
    queue_count: int = 0,
    queue_cap: int = DEFAULT_QUEUE_CAP,
    has_pending_attachments: bool = False,
    has_staged_evidence: bool = False,
    setup_blocked_reason: str | ConsoleBlockedReason = "",
    attachment_block: ConsoleAttachmentBlock | None = None,
    attachment_block_reason: str = "",
    dispatch_recovery_blocked: bool = False,
    emergency_stop_held: bool = False,
    wake_turn_active: bool = False,
    send_blocked: bool = False,
    send_label: str | None = None,
    queue_blocked_reason: str = "",
    ready_send_tooltip: str = SEND_READY_TOOLTIP,
) -> ComposerDispatchGate:
    """Derive the single authoritative composer gate state per ADR-375 Spec §5.1."""
    if raw_cli_kind == "raw":
        return _derive_raw_cli_gate(draft_text, command_text, raw_cli_authority)

    normalized_label = (send_label or "").strip()
    effective_sending = bool(sending or normalized_label == SEND_LABEL_SENDING)
    effective_preparing = bool(preparing or normalized_label == SEND_LABEL_PREPARING)
    is_queue_owned = _resolve_queue_ownership(
        run_active=run_active,
        preparing=effective_preparing,
        sending=effective_sending,
        queue_count=queue_count,
        queue_owned=queue_owned,
        normalized_label=normalized_label,
    )
    setup_reason = console_blocked_reason(setup_blocked_reason)
    att_block = attachment_block
    if att_block is None and attachment_block_reason.strip():
        att_block = ConsoleAttachmentBlock(
            notice="this model can't accept images",
            reason=attachment_block_reason.strip(),
        )
    queue_reason = str(queue_blocked_reason or "").strip()
    stripped_draft = draft_text.strip()
    has_payload = (
        bool(stripped_draft)
        if has_sendable_payload is None
        else bool(has_sendable_payload)
    )
    is_slash = draft_text.lstrip().startswith("/")
    ack_ok = bool(stripped_draft) and not is_slash

    blocked_label = normalized_label or (
        SEND_LABEL_SENDING
        if (effective_sending and not is_queue_owned)
        else (
            SEND_LABEL_PREPARING
            if (effective_preparing and not is_queue_owned)
            else (SEND_LABEL_QUEUE if is_queue_owned else "Send")
        )
    )

    dash = resolve_glyph("—")
    queue_reason_chrome = format_console_reason_chrome(queue_reason, dash=dash)

    if dispatch_recovery_blocked:
        return ComposerDispatchGate(
            mode="blocked",
            can_submit=False,
            can_acknowledge_optimistic=False,
            primary_label=blocked_label,
            primary_variant="default",
            primary_disabled=True,
            primary_tooltip=DISPATCH_RECOVERY_TOOLTIP,
            inline_consequence=f"Send blocked {dash} resolve response recovery first",
            refusal_code="dispatch_recovery",
        )
    if wake_turn_active:
        return ComposerDispatchGate(
            mode="blocked",
            can_submit=False,
            can_acknowledge_optimistic=False,
            primary_label=blocked_label,
            primary_variant="default",
            primary_disabled=True,
            primary_tooltip=WAKE_TURN_TOOLTIP,
            inline_consequence=f"Send blocked {dash} delivering a sub-agent result",
            refusal_code="wake_turn",
        )
    if emergency_stop_held:
        emergency_copy = format_console_reason_chrome(
            CONSOLE_EMERGENCY_STOP_SEND_REASON, dash=dash
        )
        return ComposerDispatchGate(
            mode="blocked",
            can_submit=False,
            can_acknowledge_optimistic=False,
            primary_label=blocked_label,
            primary_variant="default",
            primary_disabled=True,
            primary_tooltip=emergency_copy,
            inline_consequence=emergency_copy,
            refusal_code="emergency_stop",
        )
    if setup_reason:
        if setup_reason.code == CONSOLE_BLOCKER_IMAGE_UNSUPPORTED:
            notice = setup_reason.notice or "this model can't accept images"
            inline = f"Send blocked {dash} {notice}"
            refusal = "vision_attachment"
        else:
            inline = format_console_reason_chrome(
                _SETUP_STRIP_COPY.get(setup_reason.code, _SETUP_STRIP_FALLBACK),
                dash=dash,
            )
            refusal = "setup"
        return ComposerDispatchGate(
            mode="blocked",
            can_submit=False,
            can_acknowledge_optimistic=False,
            primary_label=blocked_label,
            primary_variant="default",
            primary_disabled=True,
            primary_tooltip=setup_reason.text,
            inline_consequence=inline,
            refusal_code=refusal,
        )

    if is_queue_owned and (queue_count >= queue_cap or normalized_label == SEND_LABEL_QUEUE_FULL):
        queue_full_copy = format_console_reason_chrome(QUEUE_REASON_FULL, dash=dash)
        return ComposerDispatchGate(
            mode="blocked",
            can_submit=False,
            can_acknowledge_optimistic=False,
            primary_label=SEND_LABEL_QUEUE_FULL,
            primary_variant="default",
            primary_disabled=True,
            primary_tooltip=queue_reason_chrome or queue_full_copy,
            inline_consequence=queue_full_copy,
            refusal_code="queue_full",
        )
    if is_queue_owned and (has_pending_attachments or has_staged_evidence):
        return ComposerDispatchGate(
            mode="blocked",
            can_submit=False,
            can_acknowledge_optimistic=False,
            primary_label=SEND_LABEL_QUEUE,
            primary_variant="default",
            primary_disabled=True,
            primary_tooltip=QUEUE_RIDERS_BLOCKED_TOOLTIP,
            inline_consequence=QUEUE_RIDERS_BLOCKED_STRIP,
            refusal_code="queue_riders_blocked",
        )
    if att_block is not None:
        notice = att_block.notice.strip() or "this model can't accept images"
        return ComposerDispatchGate(
            mode="blocked",
            can_submit=False,
            can_acknowledge_optimistic=False,
            primary_label=blocked_label,
            primary_variant="default",
            primary_disabled=True,
            primary_tooltip=att_block.reason,
            inline_consequence=f"Send blocked {dash} {notice}",
            refusal_code="vision_attachment",
        )

    if effective_sending and not is_queue_owned:
        reason = queue_reason_chrome or QUEUE_REASON_PREPARING
        return ComposerDispatchGate(
            mode="preparing",
            can_submit=False,
            can_acknowledge_optimistic=False,
            primary_label=SEND_LABEL_SENDING,
            primary_variant="default",
            primary_disabled=True,
            primary_tooltip=reason,
            inline_consequence=reason,
            refusal_code="preparing",
        )
    if effective_preparing and not is_queue_owned:
        reason = queue_reason_chrome or QUEUE_REASON_PREPARING
        return ComposerDispatchGate(
            mode="preparing",
            can_submit=False,
            can_acknowledge_optimistic=False,
            primary_label=normalized_label or SEND_LABEL_PREPARING,
            primary_variant="default",
            primary_disabled=True,
            primary_tooltip=reason,
            inline_consequence=reason,
            refusal_code="preparing",
        )

    if is_queue_owned:
        if send_blocked or queue_reason:
            tooltip = queue_reason_chrome or RUN_BLOCKED_TOOLTIP
            inline = queue_reason_chrome or f"Send blocked {dash} wait for the active run to finish"
            return ComposerDispatchGate(
                mode="blocked",
                can_submit=False,
                can_acknowledge_optimistic=False,
                primary_label=normalized_label or SEND_LABEL_QUEUE,
                primary_variant="default",
                primary_disabled=True,
                primary_tooltip=tooltip,
                inline_consequence=inline,
                refusal_code="run_blocked",
            )
        if not has_payload:
            return ComposerDispatchGate(
                mode="queue",
                can_submit=False,
                can_acknowledge_optimistic=False,
                primary_label=normalized_label or SEND_LABEL_QUEUE,
                primary_variant="default",
                primary_disabled=True,
                primary_tooltip=QUEUE_EMPTY_TOOLTIP,
                inline_consequence="Type to queue",
                refusal_code="empty_draft",
            )
        return ComposerDispatchGate(
            mode="queue",
            can_submit=True,
            can_acknowledge_optimistic=False,
            primary_label=normalized_label or SEND_LABEL_QUEUE,
            primary_variant="primary",
            primary_disabled=False,
            primary_tooltip=QUEUE_READY_TOOLTIP,
            inline_consequence="",
            refusal_code=None,
        )

    if send_blocked or queue_reason:
        tooltip = queue_reason_chrome or RUN_BLOCKED_TOOLTIP
        inline = queue_reason_chrome or f"Send blocked {dash} wait for the active run to finish"
        return ComposerDispatchGate(
            mode="blocked",
            can_submit=False,
            can_acknowledge_optimistic=False,
            primary_label=normalized_label or "Send",
            primary_variant="default",
            primary_disabled=True,
            primary_tooltip=tooltip,
            inline_consequence=inline,
            refusal_code="run_blocked",
        )

    if not has_payload:
        return ComposerDispatchGate(
            mode="send",
            can_submit=False,
            can_acknowledge_optimistic=False,
            primary_label=normalized_label or "Send",
            primary_variant="default",
            primary_disabled=True,
            primary_tooltip=SEND_EMPTY_TOOLTIP,
            inline_consequence="",
            refusal_code="empty_draft",
        )

    return ComposerDispatchGate(
        mode="send",
        can_submit=True,
        can_acknowledge_optimistic=ack_ok,
        primary_label=normalized_label or "Send",
        primary_variant="primary",
        primary_disabled=False,
        primary_tooltip=ready_send_tooltip,
        inline_consequence="",
        refusal_code=None,
    )


def _has_custom_send_gate(screen: Any) -> bool:
    """Return True when tests/subclasses replaced ``ChatScreen._console_send_gate``."""
    global _STOCK_SEND_GATE_CODE
    if "_console_send_gate" in getattr(screen, "__dict__", {}):
        return True
    method = getattr(screen, "_console_send_gate", None)
    if not callable(method):
        return False
    if _STOCK_SEND_GATE_CODE is None:
        from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

        _STOCK_SEND_GATE_CODE = ChatScreen._console_send_gate.__code__
    func = getattr(method, "__func__", method)
    return getattr(func, "__code__", None) is not _STOCK_SEND_GATE_CODE


def _side_effect_free_screen_blockers(
    screen: Any,
    session_id: str | None,
) -> tuple[ConsoleBlockedReason, ConsoleAttachmentBlock | None, bool]:
    """Read send/attachment blockers without consuming pending handoffs."""
    emergency_stop_held = bool(getattr(screen, "_console_emergency_stop_copy", ""))
    if emergency_stop_held:
        from .composer_run_controls import emergency_stop_still_held

        emergency_stop_held = emergency_stop_still_held(screen)

    if _has_custom_send_gate(screen):
        gate_reason = console_blocked_reason(screen._console_send_gate())
        if gate_reason:
            if gate_reason.code == CONSOLE_BLOCKER_IMAGE_UNSUPPORTED:
                return (
                    ConsoleBlockedReason(),
                    ConsoleAttachmentBlock(
                        notice=gate_reason.notice or "this model can't accept images",
                        reason=gate_reason.text,
                    ),
                    emergency_stop_held,
                )
            return gate_reason, None, emergency_stop_held

    app = getattr(screen, "app_instance", None)
    conv_fn = getattr(screen, "_current_console_conversation_id", None)
    if callable(conv_fn) and app is not None:
        conv_id = conv_fn()
        if conv_id in getattr(app, "_conversation_archive_inflight", ()):
            return (
                ConsoleBlockedReason(
                    "Archive change in progress. Your draft is preserved.",
                    code=CONSOLE_BLOCKER_ARCHIVE_INFLIGHT,
                ),
                None,
                emergency_stop_held,
            )

    # Peek staged evidence availability without claiming pending_handoffs.
    launch = getattr(screen, "_pending_console_launch_context", None)
    if launch is not None:
        from tldw_chatbook.Chat.console_display_state import (
            build_console_evidence_display_state,
        )

        source = str(getattr(launch, "source", "") or "").lower()
        if "rag" in source or "library" in source:
            evidence_state = build_console_evidence_display_state(launch)
            if evidence_state is None or evidence_state.available_count == 0:
                return (
                    ConsoleBlockedReason(
                        "Console send blocked: Library search has no available evidence. "
                        "Review source authority before sending.",
                        code=CONSOLE_BLOCKER_LIBRARY_EVIDENCE,
                    ),
                    None,
                    emergency_stop_held,
                )

    setup_reason = ConsoleBlockedReason()
    att_block: ConsoleAttachmentBlock | None = None
    composer_blocker_fn = getattr(screen, "_console_composer_send_blocker", None)
    if callable(composer_blocker_fn):
        blocker = console_blocked_reason(composer_blocker_fn())
        if blocker.code == CONSOLE_BLOCKER_IMAGE_UNSUPPORTED:
            att_block = ConsoleAttachmentBlock(
                notice=blocker.notice or "this model can't accept images",
                reason=blocker.text,
            )
        elif blocker:
            setup_reason = blocker

    return setup_reason, att_block, emergency_stop_held


def derive_screen_composer_dispatch_gate(
    screen: Any,
    *,
    stash: Any | None = None,
    composer: Any | None = None,
    session_id: str | None = None,
    blocked_turn_fn: Callable[[Any], str] | None = None,
) -> ComposerDispatchGate:
    """Derive ``ComposerDispatchGate`` cleanly from live Console screen state."""
    from tldw_chatbook.Widgets.Console.console_composer_bar import (
        classify_console_raw_draft,
    )

    if composer is None:
        get_composer = getattr(screen, "_console_composer_or_none", None)
        composer = get_composer() if callable(get_composer) else None

    if stash is not None:
        classified = classify_console_raw_draft(stash)
        draft_text = classified.text
        raw_cli_kind = classified.kind
    elif composer is not None:
        draft_text = composer.draft_text()
        if getattr(composer, "_raw_cli_prefix_typed", False) and draft_text.startswith("! "):
            raw_cli_kind = "raw"
            draft_text = draft_text[2:]
        elif draft_text.startswith(r"\! "):
            raw_cli_kind = "escaped_chat"
            draft_text = draft_text[1:]
        else:
            raw_cli_kind = "chat"
    else:
        draft_text = ""
        raw_cli_kind = "chat"

    raw_authority = (
        composer.raw_cli_draft_authority()
        if composer is not None and callable(getattr(composer, "raw_cli_draft_authority", None))
        else "locked"
    )
    has_sendable = (
        composer.has_sendable_payload()
        if stash is None and composer is not None and callable(getattr(composer, "has_sendable_payload", None))
        else bool(draft_text.strip())
    )

    controller = getattr(screen, "_console_chat_controller", None)
    activity = None
    is_stop_allowed = False
    if controller is not None and session_id is not None:
        activity_fn = getattr(controller, "activity_for", None)
        if callable(activity_fn):
            activity = activity_fn(session_id)
        run_state_fn = getattr(controller, "run_state_for", None)
        if callable(run_state_fn):
            is_stop_allowed = bool(getattr(run_state_fn(session_id), "is_stop_allowed", False))

    queue_count = int(getattr(activity, "queued_count", 0) or 0) if activity is not None else 0
    accepted_live = bool(getattr(activity, "accepted_live_turn", False)) if activity is not None else False
    occupies_slot = bool(getattr(activity, "occupies_slot", False)) if activity is not None else False
    queue_owned = bool(accepted_live or queue_count > 0)
    preparing = bool((occupies_slot or is_stop_allowed) and not queue_owned)
    run_active = bool(accepted_live or occupies_slot or is_stop_allowed)

    store = getattr(controller, "store", None) or getattr(screen, "_console_chat_store", None)
    recovery_fn = getattr(store, "dispatch_recovery_blocks_submission", None)
    dispatch_recovery_blocked = bool(recovery_fn(session_id)) if (session_id and callable(recovery_fn)) else False
    if blocked_turn_fn is not None and controller is not None:
        dispatch_recovery_blocked = dispatch_recovery_blocked or bool(blocked_turn_fn(controller))

    fleet = getattr(screen, "_fleet", None)
    wake_fn = getattr(fleet, "_console_wake_turn_active", None)
    wake_turn_active = bool(wake_fn(session_id)) if (session_id and callable(wake_fn)) else False

    has_pending_attachments = False
    if session_id and store is not None:
        pending_fn = getattr(store, "pending_attachments", None)
        if callable(pending_fn):
            try:
                has_pending_attachments = bool(pending_fn(session_id))
            except KeyError:
                has_pending_attachments = False

    staged_fn = getattr(screen, "_has_staged_console_evidence", None)
    has_staged_evidence = bool(staged_fn()) if callable(staged_fn) else False

    setup_reason, att_block, emergency_stop_held = _side_effect_free_screen_blockers(
        screen, session_id
    )

    image_ctrl = getattr(screen, "_image", None)
    image_edit_active = False
    if session_id and image_ctrl is not None:
        h3 = getattr(image_ctrl, "_h3_image_edit_registry", None)
        if callable(h3):
            image_edit_active = h3().active(session_id) is not None

    return derive_composer_dispatch_gate(
        draft_text=draft_text,
        raw_cli_kind=raw_cli_kind,
        raw_cli_authority=raw_authority,
        command_text=draft_text if raw_cli_kind == "raw" else None,
        has_sendable_payload=has_sendable,
        run_active=run_active,
        preparing=preparing,
        queue_owned=queue_owned,
        queue_count=queue_count,
        has_pending_attachments=has_pending_attachments,
        has_staged_evidence=has_staged_evidence,
        setup_blocked_reason=setup_reason,
        attachment_block=att_block,
        dispatch_recovery_blocked=dispatch_recovery_blocked,
        emergency_stop_held=emergency_stop_held,
        wake_turn_active=wake_turn_active,
        send_blocked=image_edit_active,
    )


def enter_console_composer_dispatch(
    screen: Any,
    composer: Any,
    guard: Callable[[], bool],
) -> None:
    """Route Enter through the single dispatch gate while preserving refusal feedback."""
    from .send_acknowledgement import request_visible_send

    gate = derive_screen_composer_dispatch_gate(
        screen,
        composer=composer,
        session_id=getattr(screen, "_console_visible_draft_session_id", None),
    )
    if (gate.mode == "raw_cli" and gate.refusal_code == "raw_cli_empty") or (
        gate.refusal_code == "queue_riders_blocked" and not composer.draft_text().strip()
    ):
        app = getattr(screen, "app_instance", None)
        notify = getattr(app, "notify", None)
        if callable(notify):
            notify(gate.primary_tooltip, severity="warning")
        return
    request_visible_send(screen, guard=guard)


def compute_inline_advisory_caps(
    *,
    row_width: int,
    left_cluster_width: int,
    actions_width: int,
    advisory_margin_allowance: int,
    draft_min_render_width: int,
    attachment_min_legible_width: int,
    attachment_max_width: int,
    active_raw_label: str,
    has_attachment: bool,
) -> tuple[bool, bool, int]:
    """Compute inline raw-CLI/attachment badge visibility preserving the 55% draft floor."""
    if row_width <= 0:
        return (
            bool(active_raw_label),
            bool(has_attachment),
            attachment_max_width if has_attachment else 0,
        )
    # Include the draft widget's 2-cell padding and 1-cell cursor slot so live
    # wrap_width always meets max(int(row_width * 0.55), draft_min_render_width).
    required_draft_box = max(int(row_width * 0.55), draft_min_render_width) + 3
    remaining = (
        row_width
        - left_cluster_width
        - actions_width
        - advisory_margin_allowance
        - required_draft_box
    )
    if remaining <= 0:
        return False, False, 0

    show_raw = False
    if active_raw_label and row_width >= RAW_CLI_NARROW_PROMOTE_COLS:
        raw_needed = cell_len(active_raw_label) + 2
        if raw_needed <= remaining:
            show_raw = True
            remaining -= raw_needed

    show_attachment = False
    attachment_cap = 0
    if has_attachment and remaining >= attachment_min_legible_width:
        show_attachment = True
        attachment_cap = min(attachment_max_width, remaining)

    return show_raw, show_attachment, attachment_cap


def apply_composer_action_state(
    composer: Any,
    *,
    has_draft: bool,
    run_active: bool,
    can_save_chatbook: bool,
    send_blocked: bool,
    setup_blocked_reason: str | ConsoleBlockedReason,
    ephemeral: bool,
    send_label: str,
    wake_turn_active: bool,
    dispatch_recovery_blocked: bool,
    queue_blocked_reason: str,
    stop_available: bool | None,
    attachment_block: ConsoleAttachmentBlock | None,
    has_pending_attachments: bool,
    has_staged_evidence: bool,
    emergency_stop_held: bool,
    queue_count: int | None,
    queue_cap: int,
    queue_owned: bool | None,
    send_button_width_fn: Callable[[str], int],
    restyle_button_fn: Callable[[Button, str, dict[str, bool]], None],
    raw_cli_presentation: Mapping[str, tuple[str, ...]],
) -> tuple[Button, str, bool, bool, bool] | None:
    """Stash state, evaluate ``derive_composer_dispatch_gate()``, and apply Send gate presentation.

    Returns:
        ``(stop_button, reason, reason_changed, effective_send_blocked, setup_reason_changed)``
        or ``None`` when the composer's action widgets are not mounted.
    """
    has_draft = bool(has_draft)
    run_active = bool(run_active)
    can_save_chatbook = bool(can_save_chatbook)
    send_blocked = bool(send_blocked)
    setup_reason = console_blocked_reason(setup_blocked_reason)
    queue_reason = queue_blocked_reason.strip()
    ephemeral = bool(ephemeral)
    setup_reason_changed = (
        composer._setup_blocked_reason != setup_reason
        or composer._queue_blocked_reason != queue_reason
        or composer._attachment_block != attachment_block
        or composer._has_pending_attachments != bool(has_pending_attachments)
        or composer._has_staged_evidence != bool(has_staged_evidence)
        or composer._emergency_stop_held != bool(emergency_stop_held)
    )
    composer._run_active = run_active
    composer._stop_available = (
        run_active if stop_available is None else bool(stop_available)
    )
    composer._caller_send_blocked = send_blocked
    composer._send_blocked = send_blocked
    composer._dispatch_recovery_blocked = bool(dispatch_recovery_blocked)
    composer._setup_blocked_reason = setup_reason
    # Replayed by `_sync_current_action_state` (keystrokes, resize).
    composer._queue_blocked_reason = queue_reason
    composer._attachment_block = attachment_block
    composer._wake_turn_active = bool(wake_turn_active)
    composer._has_pending_attachments = bool(has_pending_attachments)
    composer._has_staged_evidence = bool(has_staged_evidence)
    composer._emergency_stop_held = bool(emergency_stop_held)
    effective_queue_count = (
        composer._queued_prompt_count if queue_count is None else max(0, int(queue_count))
    )
    composer._queue_count = effective_queue_count
    composer._queue_cap = max(1, int(queue_cap))
    composer._queue_owned = queue_owned
    composer._can_save_chatbook = can_save_chatbook
    composer._ephemeral = ephemeral

    try:
        send_button = composer.query_one("#console-send-message", Button)
        stop_button = composer.query_one("#console-stop-generation", Button)
        actions = composer.query_one("#console-composer-actions", Horizontal)
    except NoMatches:
        return None

    normalized_send_label = send_label.strip() or "Send"
    composer._send_label = normalized_send_label
    # Read canonical draft text only when raw-CLI provenance is active so
    # collapsed syncs never materialize large multi-segment drafts unnecessarily.
    live_raw_draft = composer.draft_text() if composer._raw_cli_prefix_typed else ""
    raw_cli_ready = composer._raw_cli_prefix_typed and live_raw_draft.startswith("! ")
    raw_authority = (
        (composer.raw_cli_draft_authority() or "locked") if raw_cli_ready else "locked"
    )
    gate = derive_composer_dispatch_gate(
        draft_text=live_raw_draft if raw_cli_ready else ("x" if has_draft else ""),
        raw_cli_kind="raw" if raw_cli_ready else "chat",
        raw_cli_authority=raw_authority,
        has_sendable_payload=True if raw_cli_ready else has_draft,
        run_active=run_active,
        preparing=(normalized_send_label == "Preparing..."),
        sending=(normalized_send_label == "Sending..."),
        queue_owned=queue_owned,
        queue_count=effective_queue_count,
        queue_cap=composer._queue_cap,
        has_pending_attachments=composer._has_pending_attachments,
        has_staged_evidence=composer._has_staged_evidence,
        setup_blocked_reason=setup_reason,
        attachment_block=attachment_block,
        dispatch_recovery_blocked=bool(dispatch_recovery_blocked),
        emergency_stop_held=composer._emergency_stop_held,
        wake_turn_active=bool(wake_turn_active),
        send_blocked=send_blocked and not raw_cli_ready,
        send_label=normalized_send_label,
        queue_blocked_reason=queue_reason,
        ready_send_tooltip=composer.SEND_READY_TOOLTIP,
    )
    composer._ready_action_tooltip = (
        gate.primary_tooltip if gate.can_submit else composer.SEND_READY_TOOLTIP
    )
    old_mode = getattr(composer, "_send_mode", None)
    old_consequence = getattr(composer, "_inline_consequence", "")
    composer._send_mode = gate.mode
    composer._inline_consequence = gate.inline_consequence
    if composer.is_mounted:
        screen = getattr(composer, "screen", None)
        if screen is not None:
            if gate.inline_consequence != old_consequence:
                from ...Widgets.Console.console_status_chips import ConsoleStatusChips

                try:
                    chips = screen.query_one("#console-status-chips", ConsoleStatusChips)
                except NoMatches:
                    chips = None
                if chips is not None:
                    chips.sync_consequence(gate.inline_consequence)
            if gate.mode != old_mode:
                reg = getattr(screen, "_register_console_footer_shortcuts", None)
                if callable(reg):
                    reg()
    price_available = (
        gate.can_submit
        and gate.mode in {"send", "queue"}
        and composer._send_price_tooltip_provider is not None
    )
    if price_available:
        price_available = composer._send_price_is_available()
    composer._send_price_available = price_available
    # ADR-210 Step 1: retire the inline " | $" label suffix; cost remains on hover tooltip.
    displayed_send_label = gate.primary_label

    if str(send_button.label) != displayed_send_label:
        send_button.label = displayed_send_label
    composer._sync_right_cluster_layout(
        actions=actions,
        send_button=send_button,
        primary_label=displayed_send_label,
        gate_mode=gate.mode,
    )

    send_button.disabled = gate.primary_disabled
    if gate.mode == "raw_cli":
        raw_status_copy = resolve_chrome_glyphs(
            raw_cli_presentation.get(raw_authority, ("",))[0]
        )
        send_button.tooltip = (
            f"{raw_status_copy} {resolve_glyph('—')} {gate.primary_tooltip}"
            if composer._raw_cli_inline_collapsed and raw_status_copy
            else gate.primary_tooltip
        )
    elif (
        gate.can_submit
        and price_available
        and composer._pointer_is_on_send(send_button)
    ):
        send_button.tooltip = composer._derive_send_price_tooltip()
    else:
        send_button.tooltip = gate.primary_tooltip

    effective_send_blocked = gate.mode in {"blocked", "preparing"}
    composer._send_blocked = effective_send_blocked
    # TASK-33620.15.8 / TASK-36571: batch variant + readiness classes into one restyle.
    restyle_button_fn(
        send_button,
        gate.primary_variant,
        {
            "console-action-primary": gate.primary_variant == "primary",
            "console-action-subdued": gate.primary_variant == "default",
            "console-action-disabled": gate.primary_disabled,
            "console-send-ready": gate.can_submit,
            "console-send-inactive": not has_draft and gate.mode != "raw_cli",
            "console-send-blocked": effective_send_blocked,
        },
    )
    # TASK-33625.1 / TASK-33621.11: only true setup blockers open the setup wizard link.
    composer.set_class(
        effective_send_blocked
        and console_blocker_opens_setup(setup_reason)
        and not wake_turn_active
        and not dispatch_recovery_blocked
        and not composer._emergency_stop_held,
        "console-composer-setup-blocked",
    )
    if gate.mode == "raw_cli":
        reason = ""
    elif gate.refusal_code == "queue_riders_blocked":
        reason = QUEUE_RIDERS_BLOCKED_STRIP
    else:
        reason = build_console_disabled_reason(
            action_id="send",
            has_draft=has_draft,
            send_blocked=effective_send_blocked,
            setup_blocked_reason=setup_reason,
            queue_blocked_reason=CONSOLE_EMERGENCY_STOP_SEND_REASON
            if (effective_send_blocked and composer._emergency_stop_held)
            else queue_reason,
            attachment_block=attachment_block,
            wake_turn_active=wake_turn_active,
            dispatch_recovery_blocked=dispatch_recovery_blocked,
            send_label=gate.primary_label,
            dash=resolve_glyph("—"),
        )
    reason_changed = reason != composer._send_disabled_reason
    composer._send_disabled_reason = reason
    return (
        stop_button,
        reason,
        reason_changed,
        effective_send_blocked,
        setup_reason_changed,
    )


def console_send_gate_setup_copy(readiness: ConsoleSettingsReadiness) -> str:
    """Return the send gate's refusal for a provider-setup gap, or ``""``.

    Active-run admission belongs to the prompt queue: it refuses while the
    turn is preparing and admits Queue after acceptance; only actual
    provider setup gaps belong in this gate.
    """
    action = readiness.recovery_action
    if readiness.operability != "not_ready" or action == "wait_for_active_run":
        return ""
    if action == "configure_credential":
        if readiness.subscription_status == "pending":
            return "Checking Claude subscription credential. Your draft is preserved."
        if readiness.subscription_status in {"missing", "expired"}:
            return "Console send blocked: Log in with Claude Code to refresh the subscription credential."
        provider = readiness.provider_display_name or "this provider"
        return f"Console send blocked: Add an API key for {provider} before sending."
    return {
        "select_model": "Console send blocked: Select a model before sending.",
        "save_endpoint": "Console send blocked: Save the provider endpoint before sending.",
        "configure_endpoint": "Console send blocked: Enter a valid provider endpoint before sending.",
        "retry_connection": "Console send blocked: Retry the provider connection before sending.",
    }.get(action or "", "Console send blocked: Finish provider setup before sending.")


def resolve_placeholder_color(theme_variables: Mapping[str, str] | None) -> str:
    """Resolve `$ds-text-placeholder` (`$text-muted`) over `$surface` for Rich text.

    Returns a `#RRGGBB` hex string when the active theme exposes truecolor
    `text-muted` and `surface` values, or `"dim"` when unmounted or using ANSI
    default colors.
    """
    if not theme_variables:
        return "dim"
    surface_raw = theme_variables.get("surface")
    muted_raw = theme_variables.get("text-muted")
    if not surface_raw or not muted_raw:
        return "dim"
    try:
        bg = Color.parse(str(surface_raw))
    except Exception:  # noqa: BLE001 - unparseable/transparent surface uses dim fallback
        return "dim"
    if bg.a < 1 or bg.ansi is not None:
        return "dim"
    raw = str(muted_raw).strip()
    parts = raw.split()
    if parts and parts[0] == "auto":
        if len(parts) == 1:
            alpha = 1.0
        elif len(parts) == 2 and parts[1].endswith("%"):
            try:
                alpha = float(parts[1][:-1]) / 100
            except ValueError:
                return "dim"
            if not (0.0 <= alpha <= 1.0):
                return "dim"
        else:
            return "dim"
        return (bg + bg.get_contrast_text(alpha)).hex
    suffixed = _ALPHA_SUFFIX_RE.fullmatch(raw)
    try:
        if suffixed:
            color = Color.parse(suffixed.group(1)).multiply_alpha(
                int(suffixed.group(2)) / 100
            )
        else:
            color = Color.parse(raw)
    except Exception:  # noqa: BLE001 - unmeasurable theme value uses dim fallback
        return "dim"
    if color.ansi is not None:
        return "dim"
    return (bg + color).hex


def resolve_widget_placeholder_style(widget: Any, fallback: str = "dim") -> str:
    """Resolve `$ds-text-placeholder` for a mounted widget, else ``fallback``."""
    if not getattr(widget, "is_mounted", False):
        return fallback
    try:
        return resolve_placeholder_color(widget.app.theme_variables)
    except (NoActiveAppError, AttributeError):
        return fallback


def is_console_compact_viewport(widget: Any) -> bool:
    """Return True when ``widget`` sits in a compact Console viewport (<35 rows)."""
    node = widget
    while node is not None:
        has_class = getattr(node, "has_class", None)
        if callable(has_class) and has_class("-console-compact"):
            return True
        node = getattr(node, "parent", None)
    try:
        screen = widget.screen
    except (NoScreen, AttributeError):
        return False
    size = getattr(screen, "size", None)
    height = getattr(size, "height", 0)
    return isinstance(height, int) and 0 < height < CONSOLE_COMPACT_HEIGHT_ROWS


def effective_max_draft_rows(
    widget: Any,
    *,
    standard: int = 6,
    compact: int = 3,
) -> int:
    """Return the height-adaptive draft row cap (3 compact, 6 standard)."""
    return compact if is_console_compact_viewport(widget) else standard


def safe_composer_notify(
    composer: Any,
    message: str,
    *,
    severity: Literal["information", "warning", "error"] = "information",
) -> None:
    """Emit a toast notification, ignoring unmounted widget test contexts."""
    try:
        composer.notify(resolve_chrome_glyphs(message), severity=severity)
    except NoActiveAppError:
        return


def find_logical_line_start(
    canonical_text: str,
    cursor_index: int,
    token_ranges: tuple[tuple[int, int], ...] = (),
) -> int:
    """Return the canonical offset of the current logical line's start."""
    start = max(0, min(cursor_index, len(canonical_text)))
    for token_start, token_end in token_ranges:
        if token_start < start < token_end:
            start = token_start
            break

    def _token_covering(offset: int) -> tuple[int, int] | None:
        for token_start, token_end in token_ranges:
            if token_start <= offset < token_end:
                return (token_start, token_end)
        return None

    while start > 0:
        token = _token_covering(start - 1)
        if token is not None:
            start = token[0]
            continue
        if canonical_text[start - 1] == "\n":
            break
        start -= 1
    return start


def composer_delete_to_line_start(composer: Any) -> bool:
    """Delete from the current logical line start to the caret, keeping the tail."""
    return bool(composer.delete_to_line_start())


def _has_screen_text_selection(composer: Any) -> bool:
    """Return True when the mounted screen holds a non-empty text selection."""
    try:
        screen = composer.screen
    except (NoScreen, NoActiveAppError, ScreenStackError, AttributeError):
        return False
    get_selected_text = getattr(screen, "get_selected_text", None)
    if not callable(get_selected_text):
        return False
    try:
        selected = get_selected_text()
    except (NoActiveAppError, ScreenStackError):
        return False
    return isinstance(selected, str) and bool(selected)


def handle_composer_cua_clear_key(composer: Any, event: Any) -> bool:
    """Handle ADR-375 (F-09) safe Ctrl+C, Ctrl+Shift+Backspace, and line-start Ctrl+U."""
    if event.key == "ctrl+u":
        if composer.delete_to_line_start():
            composer._post_draft_changed(is_insertion=False)
        event.stop()
        event.prevent_default()
        return True
    if event.key == "ctrl+shift+backspace":
        if composer._has_any_draft_content():
            composer.clear_draft(record_history=True)
            composer._post_draft_changed(is_insertion=False)
            safe_composer_notify(composer, "Draft cleared — Ctrl+Z to undo")
        event.stop()
        event.prevent_default()
        return True
    if (
        event.key == "ctrl+c"
        and (
            composer.draft_has_focus
            or (
                not getattr(composer, "is_mounted", True)
                and bool(getattr(composer, "has_focus", False))
            )
        )
        and not composer.has_text_selection()
    ):
        if _has_screen_text_selection(composer):
            return False
        safe_composer_notify(composer, "Select text to copy.")
        event.stop()
        event.prevent_default()
        return True
    return False


def sync_console_compact_height_caps(screen: Any) -> None:
    """Refresh height-adaptive composer and evidence caps after a screen resize."""
    for composer in screen.query("#console-native-composer"):
        sync_cap = getattr(composer, "sync_compact_cap", None)
        if callable(sync_cap):
            sync_cap()
    for strip in screen.query("#console-staged-evidence-strip"):
        sync_cap = getattr(strip, "_sync_compact_cap", None)
        if callable(sync_cap):
            sync_cap()
    for tray in screen.query("#console-deck-tray"):
        sync_tray_cap = getattr(tray, "sync_compact_cap", None)
        if callable(sync_tray_cap):
            sync_tray_cap()


def derive_composer_right_cluster_plan(
    *,
    mode: str,
    primary_label: str,
    viewport_w: int,
    row_w: int,
    run_active: bool,
    stop_active: bool,
    voice_pinned: bool,
    dictation_state: str,
    dictate_compact_max_cols: int,
    voice_fold_max_cols: int,
    raw_cli_dictate_inline_min_cols: int,
    redirect_inline_min_cols: int,
    queue_drop_max_cols: int,
    redirect_action_width: int,
    stop_action_width: int,
    left_cluster_width: int,
    draft_min_render_width: int,
    send_button_width_fn: Callable[[str], int],
    dictation_label_fn: Callable[..., str],
    has_active_generation: bool | None = None,
) -> dict[str, Any]:
    """Compute responsive visibility and widths for ``#console-composer-actions``."""
    label = (primary_label or "Send").strip()
    primary_w = send_button_width_fn(label)
    eff_row_w = row_w if row_w > 0 else (max(viewport_w - 3, 0) if viewport_w > 0 else 0)

    dictate_compact = 0 < viewport_w <= dictate_compact_max_cols
    voice_folded = False
    show_dictate = True
    redirect_budgeted = mode != "raw_cli" and eff_row_w >= redirect_inline_min_cols
    show_redirect = False
    show_primary = True
    active_generation = bool(run_active) if has_active_generation is None else bool(has_active_generation)

    if mode == "raw_cli":
        if viewport_w > 0 and viewport_w < raw_cli_dictate_inline_min_cols:
            show_dictate = voice_pinned
            voice_folded = not show_dictate
    elif run_active:
        show_redirect = active_generation and redirect_budgeted
        if 0 < viewport_w <= voice_fold_max_cols:
            if voice_pinned:
                dictate_compact = True
                show_dictate = True
            else:
                show_dictate = False
                voice_folded = True

    if show_dictate:
        dict_label = dictation_label_fn(dictation_state, compact=dictate_compact)
        dict_primary_w = 5 if dictate_compact else max(9, cell_len(dict_label))
        dict_w = dict_primary_w + 2
    else:
        dict_primary_w = 0
        dict_w = 0

    def _cluster_width(prim: bool, redir: bool, stp: bool, dw: int) -> int:
        widths: list[int] = []
        if prim:
            widths.append(primary_w)
        if redir:
            widths.append(redirect_action_width)
        if stp:
            widths.append(stop_action_width)
        if dw > 0:
            widths.append(dw)
        return sum(widths) + max(0, len(widths) - 1)

    if eff_row_w > 0 and run_active:
        draft_floor = max(int(eff_row_w * 0.55), draft_min_render_width)
        budget = max(12, eff_row_w - left_cluster_width - 3 - draft_floor)
        if eff_row_w <= queue_drop_max_cols:
            show_primary = False
        if show_redirect and _cluster_width(show_primary, True, stop_active, dict_w) > budget:
            show_redirect = False
            redirect_budgeted = False
        if (
            show_dictate
            and not voice_pinned
            and _cluster_width(show_primary, show_redirect, stop_active, dict_w) > budget
        ):
            show_dictate = False
            dict_primary_w = 0
            dict_w = 0
            voice_folded = True
        if show_primary and _cluster_width(True, show_redirect, stop_active, dict_w) > budget:
            show_primary = False

    return {
        "primary_w": primary_w,
        "show_primary": show_primary,
        "redirect_budgeted": redirect_budgeted,
        "show_redirect": show_redirect,
        "show_stop": stop_active,
        "show_dictate": show_dictate,
        "dictate_compact": dictate_compact,
        "dict_primary_w": dict_primary_w,
        "voice_folded": voice_folded,
        "total_w": _cluster_width(show_primary, show_redirect, stop_active, dict_w),
    }


def apply_composer_right_cluster_layout(
    composer: Any,
    *,
    actions: Horizontal | None = None,
    send_button: Button | None = None,
    primary_label: str | None = None,
    gate_mode: str | None = None,
    swap_size_class_fn: Callable[[Any, str, str], None],
    set_actions_row_width_fn: Callable[[Horizontal, int], None],
) -> dict[str, Any]:
    """Apply responsive visibility, widths, and 1-col gaps to ``#console-composer-actions``."""
    plan = composer._right_cluster_plan(
        primary_label=primary_label, gate_mode=gate_mode
    )
    composer._send_button_width = plan["primary_w"]
    composer._redirect_budgeted = plan["redirect_budgeted"]
    composer._voice_folded_into_menu = plan["voice_folded"]
    composer._dictation_compact_mode = plan["dictate_compact"]
    composer._actions_total_width = plan["total_w"]

    sig = (
        plan["primary_w"],
        plan["show_primary"],
        plan["show_redirect"],
        plan["show_stop"],
        plan["show_dictate"],
        plan["dict_primary_w"],
        plan["dictate_compact"],
        plan["total_w"],
        composer._voice_full_width_preparing,
    )
    if sig == composer._right_cluster_signature:
        return plan

    try:
        actions_row = actions or composer.query_one("#console-composer-actions", Horizontal)
        send_btn = send_button or composer.query_one("#console-send-message", Button)
        redir_btn = composer.query_one("#console-redirect-generation", Button)
        stop_btn = composer.query_one("#console-stop-generation", Button)
        stop_trig = composer.query_one("#console-stop-menu-trigger", Button)
        mic_btn = composer.query_one("#console-dictation", Button)
        mic_trig = composer.query_one("#console-dictation-menu-trigger", Button)
    except NoMatches:
        return plan

    composer._right_cluster_signature = sig

    pw = plan["primary_w"]
    send_disp = "block" if plan["show_primary"] else "none"
    if send_btn.styles.display != send_disp:
        send_btn.styles.display = send_disp
    if not send_btn.has_class(f"w-{pw}") or send_btn.styles.min_width != pw:
        swap_size_class_fn(send_btn, "w-", f"w-{pw}")
        send_btn.styles.min_width = pw
        send_btn.styles.max_width = pw
    if not plan["show_primary"]:
        composer.focus_draft_from(send_btn)

    has_preceding = bool(plan["show_primary"])

    redir_disp = "block" if plan["show_redirect"] else "none"
    if redir_btn.styles.display != redir_disp:
        redir_btn.styles.display = redir_disp
    redir_btn.set_class(plan["show_redirect"] and has_preceding, "m-left-1")
    if plan["show_redirect"]:
        has_preceding = True
    else:
        composer.focus_draft_from(redir_btn)

    stop_disp = "block" if plan["show_stop"] else "none"
    if stop_btn.styles.display != stop_disp:
        stop_btn.styles.display = stop_disp
    if stop_trig.styles.display != stop_disp:
        stop_trig.styles.display = stop_disp
    stop_btn.set_class(has_preceding, "m-left-1")
    if plan["show_stop"]:
        has_preceding = True
    else:
        composer.focus_draft_from(stop_btn)
        composer.focus_draft_from(stop_trig)

    mic_disp = "block" if plan["show_dictate"] else "none"
    if mic_btn.styles.display != mic_disp:
        mic_btn.styles.display = mic_disp
    if mic_trig.styles.display != mic_disp:
        mic_trig.styles.display = mic_disp
    mic_btn.set_class(has_preceding, "m-left-1")
    if plan["show_dictate"]:
        dw = plan["dict_primary_w"]
        if not mic_btn.has_class(f"w-{dw}") or mic_btn.styles.min_width != dw:
            swap_size_class_fn(mic_btn, "w-", f"w-{dw}")
            mic_btn.styles.min_width = dw
            mic_btn.styles.max_width = dw
        desired_mic_label = composer._dictation_button_label(
            composer._dictation_state, compact=plan["dictate_compact"]
        )
        if str(mic_btn.label) != desired_mic_label:
            mic_btn.label = desired_mic_label
    else:
        composer.focus_draft_from(mic_btn)
        composer.focus_draft_from(mic_trig)

    if not composer._voice_full_width_preparing:
        set_actions_row_width_fn(actions_row, plan["total_w"])
    return plan


def submit_console_composer_draft(screen: Any, composer: Any) -> None:
    """Route Console draft submission through the single-source composer gate."""
    from loguru import logger

    def send_action_ready() -> bool:
        try:
            send_button = screen.query_one("#console-send-message", Button)
        except NoMatches:
            screen.app_instance.notify(
                "Console send is unavailable.", severity="error"
            )
            return False
        if not send_button.display:
            logger.warning(
                "Console send Enter: no-op press guard tripped "
                "(disabled={}, display={}) -- keeping the live draft.",
                send_button.disabled,
                send_button.display,
            )
            return False
        return True

    enter_console_composer_dispatch(screen, composer, send_action_ready)


def notify_console_voice_barge_in_key(screen: Any, key: str) -> bool:
    """Notify hands-free and realtime loops of a non-Escape key before editor consumption."""
    if not key or key == "escape":
        return False
    blocking = getattr(screen, "_console_setup_modal_blocking", None)
    if callable(blocking) and blocking():
        return False
    hands_free = getattr(screen, "_console_hands_free", None)
    if hands_free is not None:
        hands_free.controller.on_composer_key()
    realtime = getattr(screen, "_realtime", None)
    if realtime is not None:
        return bool(realtime.handle_key(key))
    return False


def handle_console_dropped_paste(screen: Any, raw_text: str) -> bool:
    """Attach a dropped image/file path if ``raw_text`` resolves to one."""
    from tldw_chatbook.Chat.console_paste_attach import (
        extract_dropped_path,
        looks_attachable,
    )

    dropped = extract_dropped_path(raw_text)
    if dropped is None or not looks_attachable(dropped.path):
        return False
    screen._dismiss_console_guidance()
    if dropped.total_dropped > 1:
        screen.app_instance.notify(
            f"Attached first 1 of {dropped.total_dropped} dropped files."
        )
    screen.run_worker(
        screen._process_console_attachment(dropped.path),
        exclusive=True,
        group="console-attachment",
    )
    return True
