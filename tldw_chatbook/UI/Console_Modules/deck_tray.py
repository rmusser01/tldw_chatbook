"""Pure priority-multiplexed deck tray state and attachment-undo helpers (ADR-376 Task 6).

Zero Textual DOM imports: all inputs arrive as domain or display-state
projections so multiplexing rules, priority auto-promotion, and ASCII-safe
chrome/user separation are purely unit-testable.
"""

from __future__ import annotations

import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import IntEnum
from types import MappingProxyType
from typing import Any, Literal

from tldw_chatbook.Chat.console_display_state import CONSOLE_STAGED_EVIDENCE_UNSTAGE_ID
from tldw_chatbook.Chat.console_prompt_queue import MAX_CONSOLE_QUEUE_ENTRIES

MAX_DECK_ATTACHMENT_CHIPS = 5
ATTACHMENT_UNDO_WINDOW_SECONDS = 5.0
_EMPTY_METADATA: Mapping[str, Any] = MappingProxyType({})
_INVALID_ID_CHARS_RE = re.compile(r"[^A-Za-z0-9_-]+")


class DeckItemKind(IntEnum):
    """Exact 7-tier deck tray priority order (lowest integer = highest priority)."""

    DISPATCH_RECOVERY = 1
    ATTACHMENT_BLOCK = 2
    RAW_CLI_BANNER = 3
    PROMPT_QUEUE = 4
    STAGED_EVIDENCE = 5
    ATTACHMENT_CHIP = 6
    PASTE_CHIP = 7


@dataclass(frozen=True, slots=True)
class DeckTrayAction:
    """One actionable control rendered inside a deck tray item row."""

    action_id: str
    label: str
    enabled: bool = True
    disabled_reason: str = ""
    button_id: str | None = None
    variant: Literal["default", "primary", "warning", "error"] = "default"
    tooltip_text: str = ""


@dataclass(frozen=True, slots=True)
class DeckTrayItem:
    """Immutable view model for a single prioritized rider or blocker in ConsoleDeckTray."""

    item_id: str
    kind: DeckItemKind
    priority: int
    severity: Literal["error", "warning", "info", "accent", "muted"]
    summary_compact: str
    summary_full: str
    pill_label: str
    actions: tuple[DeckTrayAction, ...] = ()
    detail_lines: tuple[str, ...] = ()
    dismissible: bool = False
    undo_token: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=lambda: _EMPTY_METADATA)
    #: ``(text, is_chrome)`` tuples so renderers only pass fixed UI chrome
    #: through ``resolve_chrome_glyphs`` and preserve arbitrary user strings verbatim.
    summary_segments_compact: tuple[tuple[str, bool], ...] = ()
    summary_segments_full: tuple[tuple[str, bool], ...] = ()
    summary_id: str | None = None

    def __post_init__(self) -> None:
        if type(self.metadata) is not MappingProxyType:
            object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))


@dataclass(frozen=True, slots=True)
class ConsoleDeckTrayState:
    """Immutable snapshot consumed by :class:`ConsoleDeckTray`."""

    items: tuple[DeckTrayItem, ...] = ()
    active_item_id: str | None = None
    top_priority: int | None = None
    expanded: bool = False
    visible: bool = False

    @property
    def active_item(self) -> DeckTrayItem | None:
        """Return the currently active deck item, or ``items[0]`` if visible."""
        if not self.items:
            return None
        for item in self.items:
            if item.item_id == self.active_item_id:
                return item
        return self.items[0]


@dataclass(frozen=True, slots=True)
class RawCliBannerPresentation:
    """Narrow-viewport Raw CLI host banner promoted into the deck tray."""

    visible: bool
    status: Literal["armed", "unarmed", "locked"] = "locked"
    summary_compact: str = ""
    summary_full: str = ""
    action_id: str | None = None
    action_label: str = ""


@dataclass(frozen=True, slots=True)
class PasteChipProjection:
    """Phase-3-ready summary tuple for collapsed large pastes or inline files."""

    chip_id: str
    label: str
    char_count: int
    line_count: int
    origin: Literal["paste", "file"] = "paste"


@dataclass(frozen=True, slots=True)
class AttachmentUndoRecord:
    """One removed attachment snapshot held for timed reversal."""

    session_id: str
    attachment: Any
    expires_at: float
    draft_signature: tuple[str, int] | None = None
    attachment_revision: int | None = None


class AttachmentUndoSlot:
    """Single-slot 5.0-second reversible undo buffer for attachment chip removal."""

    def __init__(self, *, window_seconds: float = ATTACHMENT_UNDO_WINDOW_SECONDS) -> None:
        self._window_seconds = window_seconds
        self._record: AttachmentUndoRecord | None = None

    def record(
        self,
        session_id: str,
        attachment: Any,
        *,
        now: float | None = None,
        draft_signature: tuple[str, int] | None = None,
        attachment_revision: int | None = None,
    ) -> AttachmentUndoRecord:
        ts = time.monotonic() if now is None else now
        entry = AttachmentUndoRecord(
            session_id=session_id,
            attachment=attachment,
            expires_at=ts + self._window_seconds,
            draft_signature=draft_signature,
            attachment_revision=attachment_revision,
        )
        self._record = entry
        return entry

    def peek(
        self,
        session_id: str | None = None,
        *,
        now: float | None = None,
    ) -> AttachmentUndoRecord | None:
        entry = self._record
        if entry is None:
            return None
        ts = time.monotonic() if now is None else now
        if ts > entry.expires_at:
            self._record = None
            return None
        if session_id is not None and entry.session_id != session_id:
            return None
        return entry

    def take(
        self,
        session_id: str | None = None,
        *,
        now: float | None = None,
    ) -> AttachmentUndoRecord | None:
        entry = self.peek(session_id, now=now)
        if entry is not None:
            self._record = None
        return entry

    def clear(self) -> None:
        self._record = None


def derive_raw_cli_banner_presentation(
    authority: str | None,
    *,
    promoted: bool,
) -> RawCliBannerPresentation:
    """Build narrow Raw CLI banner presentation when ``! `` cannot stay inline."""
    if not promoted or authority not in {"armed", "unarmed", "locked"}:
        return RawCliBannerPresentation(visible=False)
    if authority == "armed":
        copy = "! HOST SHELL · ARMED — runs unsandboxed as host user"
        return RawCliBannerPresentation(
            visible=True,
            status="armed",
            summary_compact=copy,
            summary_full=copy,
        )
    if authority == "unarmed":
        copy = "! HOST SHELL · NOT ARMED"
        return RawCliBannerPresentation(
            visible=True,
            status="unarmed",
            summary_compact=copy,
            summary_full=copy,
            action_id="raw_cli_arm",
            action_label="Arm…",
        )
    copy = "! HOST SHELL · LOCKED"
    return RawCliBannerPresentation(
        visible=True,
        status="locked",
        summary_compact=copy,
        summary_full=copy,
        action_id="raw_cli_settings",
        action_label="Settings…",
    )


def _format_human_size(size: int) -> str:
    if size >= 1024 * 1024:
        return f"{size / 1024 / 1024:.1f} MB"
    if size >= 1024:
        return f"{size / 1024:.0f} KB"
    return f"{size} B"


def _safe_id_fragment(raw: str, index: int) -> str:
    cleaned = _INVALID_ID_CHARS_RE.sub("-", str(raw or "")).strip("-")
    if not cleaned:
        cleaned = f"item-{index}"
    elif cleaned[0].isdigit():
        cleaned = f"i-{cleaned}"
    return f"{cleaned[:32]}-{index}"


def _join_segments(segments: Sequence[tuple[str, bool]]) -> str:
    return "".join(text for text, _ in segments)


def _parse_staged_overflow_count(overflow: str) -> int:
    text = str(overflow or "").strip()
    if text.startswith("+") and text.endswith(" more"):
        try:
            return max(0, int(text[1:-5].strip()))
        except ValueError:
            return 0
    return 0


def derive_deck_tray_state(
    *,
    dispatch_recovery: Any = None,
    dispatch_recovery_session_id: str | None = None,
    dispatch_recovery_assistant_id: str | None = None,
    attachment_block: Any = None,
    raw_cli_banner: RawCliBannerPresentation | None = None,
    prompt_queue: Any = None,
    staged_evidence: Any = None,
    attachments: Sequence[Any] = (),
    paste_chips: Sequence[Any] = (),
    active_item_id: str | None = None,
    previous_top_priority: int | None = None,
    expanded: bool = False,
) -> ConsoleDeckTrayState:
    """Derive the immutable sorted multiplexer state from live Console projections."""
    candidates: list[tuple[int, int, DeckTrayItem]] = []
    order = 0

    if dispatch_recovery is not None and bool(getattr(dispatch_recovery, "visible", False)):
        visible_copy = str(getattr(dispatch_recovery, "visible_copy", "") or "")
        warning = str(getattr(dispatch_recovery, "warning", "") or "")
        reason = str(getattr(dispatch_recovery, "reason", "") or "")
        segs: list[tuple[str, bool]] = []
        if visible_copy:
            segs.append((visible_copy, False))
        if warning:
            if segs:
                segs.append((" — ", True))
            segs.append((warning, False))
        if not segs:
            segs.append(("! Interrupted turn (blocks send)", True))
        summary = _join_segments(segs)
        actions = tuple(
            DeckTrayAction(
                action_id=str(act.action_id),
                label=str(act.label),
                enabled=bool(act.enabled),
                disabled_reason=str(getattr(act, "disabled_reason", "") or ""),
                button_id=f"console-dispatch-recovery-{act.action_id}",
                variant="warning" if str(act.action_id).startswith("retry") else "default",
                tooltip_text=str(getattr(act, "disabled_reason", "") or act.label),
            )
            for act in getattr(dispatch_recovery, "actions", ())
        )
        detail_lines = tuple(line for line in (warning, reason) if line)
        candidates.append(
            (
                int(DeckItemKind.DISPATCH_RECOVERY),
                order,
                DeckTrayItem(
                    item_id="dispatch-recovery",
                    kind=DeckItemKind.DISPATCH_RECOVERY,
                    priority=int(DeckItemKind.DISPATCH_RECOVERY),
                    severity="error",
                    summary_compact=summary,
                    summary_full=summary,
                    pill_label="! Interrupted",
                    actions=actions,
                    detail_lines=detail_lines if visible_copy or reason else (),
                    summary_segments_compact=tuple(segs),
                    summary_segments_full=tuple(segs),
                    summary_id="console-dispatch-recovery-copy",
                    metadata={
                        "session_id": str(dispatch_recovery_session_id or ""),
                        "assistant_message_id": str(
                            dispatch_recovery_assistant_id
                            or getattr(dispatch_recovery, "assistant_message_id", "")
                            or ""
                        ),
                        **({"reason": reason} if reason else {}),
                    },
                ),
            )
        )
        order += 1

    if attachment_block is not None:
        notice = str(getattr(attachment_block, "notice", "") or "")
        reason = str(getattr(attachment_block, "reason", "") or "")
        show_switch = bool(getattr(attachment_block, "show_switch_model", True))
        switch_label = str(getattr(attachment_block, "switch_model_label", "Switch model") or "")
        segs = [("! ", True), (notice or reason, False)]
        summary = _join_segments(segs)
        actions_list = [
            DeckTrayAction(
                action_id="remove_all_images",
                label="Remove imgs",
                enabled=True,
                button_id="console-attachment-block-remove",
                variant="warning",
                tooltip_text="Remove staged images from this session.",
            )
        ]
        if show_switch and switch_label:
            actions_list.append(
                DeckTrayAction(
                    action_id="switch_model",
                    label=switch_label,
                    enabled=True,
                    button_id="console-attachment-block-switch-model",
                    variant="default",
                    tooltip_text="Open Switch model (Alt+M). Your draft and image are kept.",
                )
            )
        candidates.append(
            (
                int(DeckItemKind.ATTACHMENT_BLOCK),
                order,
                DeckTrayItem(
                    item_id="attachment-block",
                    kind=DeckItemKind.ATTACHMENT_BLOCK,
                    priority=int(DeckItemKind.ATTACHMENT_BLOCK),
                    severity="warning",
                    summary_compact=summary,
                    summary_full=summary,
                    pill_label="! Image blocked",
                    actions=tuple(actions_list),
                    detail_lines=(reason,) if reason and reason != notice else (),
                    summary_segments_compact=tuple(segs),
                    summary_segments_full=tuple(segs),
                    summary_id="console-attachment-block-copy",
                    metadata={"reason": reason},
                ),
            )
        )
        order += 1

    if raw_cli_banner is not None and raw_cli_banner.visible:
        segs = [(raw_cli_banner.summary_full or raw_cli_banner.summary_compact, True)]
        raw_actions: tuple[DeckTrayAction, ...] = ()
        if raw_cli_banner.action_id and raw_cli_banner.action_label:
            button_id = (
                "console-deck-raw-cli-arm"
                if raw_cli_banner.action_id == "raw_cli_arm"
                else "console-deck-raw-cli-settings"
            )
            raw_actions = (
                DeckTrayAction(
                    action_id=raw_cli_banner.action_id,
                    label=raw_cli_banner.action_label,
                    enabled=True,
                    button_id=button_id,
                    variant="warning",
                    tooltip_text=raw_cli_banner.summary_full,
                ),
            )
        candidates.append(
            (
                int(DeckItemKind.RAW_CLI_BANNER),
                order,
                DeckTrayItem(
                    item_id="raw-cli-banner",
                    kind=DeckItemKind.RAW_CLI_BANNER,
                    priority=int(DeckItemKind.RAW_CLI_BANNER),
                    severity="error" if raw_cli_banner.status == "armed" else "warning",
                    summary_compact=raw_cli_banner.summary_compact,
                    summary_full=raw_cli_banner.summary_full,
                    pill_label="! HOST SHELL",
                    actions=raw_actions,
                    summary_segments_compact=tuple(segs),
                    summary_segments_full=tuple(segs),
                ),
            )
        )
        order += 1

    if prompt_queue is not None:
        count = int(getattr(prompt_queue, "count", 0) or 0)
        turn_recovery_id = getattr(prompt_queue, "turn_recovery_id", None)
        shelf_visible = bool(
            getattr(
                prompt_queue,
                "shelf_visible",
                getattr(
                    prompt_queue,
                    "visible",
                    count > 0 or turn_recovery_id is not None or bool(getattr(prompt_queue, "has_pending", False)),
                ),
            )
        )
        if shelf_visible:
            state_label = str(getattr(prompt_queue, "state_label", "") or "")
            next_preview = str(getattr(prompt_queue, "next_preview", "") or "")
            primary_action = str(getattr(prompt_queue, "primary_action", "") or "")
            pause_label = str(getattr(prompt_queue, "pause_label", "") or "")
            pause_enabled = bool(getattr(prompt_queue, "pause_enabled", False))
            paused = bool(getattr(prompt_queue, "paused", False))
            revision = int(getattr(prompt_queue, "revision", 0) or 0)

            segs = []
            if primary_action == "turn-recovery" and count == 0:
                segs.append((state_label, False))
            else:
                segs.append((f"Queue {count}/{MAX_CONSOLE_QUEUE_ENTRIES} · ", True))
                segs.append((state_label, False))
            if next_preview:
                segs.append((' · Next: "', True))
                segs.append((next_preview, False))
                segs.append(('"', True))
            summary = _join_segments(segs)

            queue_actions: list[DeckTrayAction] = []
            if primary_action == "turn-recovery" and turn_recovery_id is not None:
                queue_actions.append(
                    DeckTrayAction(
                        action_id=f"turn-recovery:restore:{turn_recovery_id}",
                        label="Restore",
                        enabled=True,
                        button_id="console-prompt-queue-manage",
                        variant="primary",
                        tooltip_text="Restore this unsent turn.",
                    )
                )
                queue_actions.append(
                    DeckTrayAction(
                        action_id=f"turn-recovery:discard:{turn_recovery_id}",
                        label="Discard",
                        enabled=True,
                        button_id="console-prompt-queue-pause",
                        variant="default",
                        tooltip_text="Discard this unsent turn.",
                    )
                )
            else:
                queue_actions.append(
                    DeckTrayAction(
                        action_id="manage",
                        label="Manage",
                        enabled=count > 0,
                        disabled_reason="" if count > 0 else "No queued prompts.",
                        button_id="console-prompt-queue-manage",
                        variant="default",
                        tooltip_text="Open the prompt queue manager.",
                    )
                )
                if pause_label:
                    queue_actions.append(
                        DeckTrayAction(
                            action_id=primary_action or "toggle-pause",
                            label=pause_label,
                            enabled=pause_enabled,
                            disabled_reason="" if pause_enabled else "Queue primary action unavailable.",
                            button_id="console-prompt-queue-pause",
                            variant="warning" if paused else "default",
                            tooltip_text=f"{pause_label} this session's prompt queue.",
                        )
                    )
            candidates.append(
                (
                    int(DeckItemKind.PROMPT_QUEUE),
                    order,
                    DeckTrayItem(
                        item_id="prompt-queue",
                        kind=DeckItemKind.PROMPT_QUEUE,
                        priority=int(DeckItemKind.PROMPT_QUEUE),
                        severity="warning" if paused or primary_action == "turn-recovery" else "info",
                        summary_compact=summary,
                        summary_full=summary,
                        pill_label=(
                            f"Queue {count}/{MAX_CONSOLE_QUEUE_ENTRIES}" if count > 0 else "Not sent"
                        ),
                        actions=tuple(queue_actions),
                        summary_segments_compact=tuple(segs),
                        summary_segments_full=tuple(segs),
                        summary_id="console-prompt-queue-summary",
                        metadata={"revision": revision},
                    ),
                )
            )
            order += 1

    if staged_evidence is not None and bool(getattr(staged_evidence, "visible", False)):
        rows = tuple(getattr(staged_evidence, "rows", ()) or ())
        overflow = str(getattr(staged_evidence, "overflow", "") or "")
        total = len(rows) + _parse_staged_overflow_count(overflow)
        if total == 0:
            total = 1
        segs = [(f"Staged evidence ({total}): ", True)]
        for r_idx, row in enumerate(rows):
            if r_idx > 0:
                segs.append((", ", True))
            segs.append((str(getattr(row, "title", "") or ""), False))
        if overflow:
            segs.append((f" ({overflow})", True))
        summary = _join_segments(segs)
        details = tuple(
            f"{getattr(row, 'title', '')} — {getattr(row, 'source', '')}" for row in rows
        ) + ((overflow,) if overflow else ())
        candidates.append(
            (
                int(DeckItemKind.STAGED_EVIDENCE),
                order,
                DeckTrayItem(
                    item_id="staged-evidence",
                    kind=DeckItemKind.STAGED_EVIDENCE,
                    priority=int(DeckItemKind.STAGED_EVIDENCE),
                    severity="accent",
                    summary_compact=summary,
                    summary_full=summary,
                    pill_label=f"Evidence ({total})",
                    actions=(
                        DeckTrayAction(
                            action_id="clear_staged_evidence",
                            label="Clear",
                            enabled=True,
                            button_id=CONSOLE_STAGED_EVIDENCE_UNSTAGE_ID,
                            variant="default",
                            tooltip_text="Drop the staged Library-RAG evidence from the next send.",
                        ),
                    ),
                    detail_lines=details,
                    summary_segments_compact=tuple(segs),
                    summary_segments_full=tuple(segs),
                ),
            )
        )
        order += 1

    for idx, attachment in enumerate(attachments):
        att_id = str(getattr(attachment, "attachment_id", "") or f"att-{idx}")
        display_name = str(getattr(attachment, "display_name", "") or "attachment")
        insert_mode = getattr(attachment, "insert_mode", "attachment")
        if insert_mode == "inline":
            raw_size = int(getattr(attachment, "original_size", 0) or 0)
        else:
            raw_size = int(
                getattr(attachment, "processed_size", 0)
                or getattr(attachment, "original_size", 0)
                or len(getattr(attachment, "data", b"") or b"")
            )
        size_text = _format_human_size(raw_size)
        compact_segs: list[tuple[str, bool]] = [
            ("📎 ", True),
            (display_name, False),
            (f" ({size_text})", True),
        ]
        full_segs = list(compact_segs)
        compact_str = _join_segments(compact_segs)
        full_str = _join_segments(full_segs)
        btn_id = f"console-deck-remove-attachment-{_safe_id_fragment(att_id, idx)}"
        candidates.append(
            (
                int(DeckItemKind.ATTACHMENT_CHIP),
                order,
                DeckTrayItem(
                    item_id=f"attachment:{att_id}",
                    kind=DeckItemKind.ATTACHMENT_CHIP,
                    priority=int(DeckItemKind.ATTACHMENT_CHIP),
                    severity="accent",
                    summary_compact=compact_str,
                    summary_full=full_str,
                    pill_label=f"📎 {display_name}",
                    actions=(
                        DeckTrayAction(
                            action_id="remove_attachment",
                            label="✕",
                            enabled=True,
                            button_id=btn_id,
                            variant="default",
                            tooltip_text=f"Remove {display_name}",
                        ),
                    ),
                    dismissible=True,
                    undo_token=att_id,
                    summary_segments_compact=tuple(compact_segs),
                    summary_segments_full=tuple(full_segs),
                    metadata={"attachment_id": att_id, "display_name": display_name},
                ),
            )
        )
        order += 1

    for idx, chip in enumerate(paste_chips):
        chip_id = str(getattr(chip, "chip_id", "") or f"paste-{idx}")
        label = str(getattr(chip, "label", "") or "Pasted text")
        char_count = int(getattr(chip, "char_count", 0) or 0)
        line_count = int(getattr(chip, "line_count", 0) or 0)
        origin = getattr(chip, "origin", "paste")
        glyph = "📄 " if origin == "file" else "📋 "
        segs = [
            (glyph, True),
            (label, False),
            (f" ({char_count} chars · {line_count} lines)", True),
        ]
        summary = _join_segments(segs)
        slug = _safe_id_fragment(chip_id, idx)
        candidates.append(
            (
                int(DeckItemKind.PASTE_CHIP),
                order,
                DeckTrayItem(
                    item_id=f"paste:{chip_id}",
                    kind=DeckItemKind.PASTE_CHIP,
                    priority=int(DeckItemKind.PASTE_CHIP),
                    severity="muted",
                    summary_compact=summary,
                    summary_full=summary,
                    pill_label=f"{glyph}{label}",
                    actions=(
                        DeckTrayAction(
                            action_id="expand_paste",
                            label="Expand Ctrl+E",
                            enabled=True,
                            button_id=f"console-deck-expand-paste-{slug}",
                            variant="default",
                            tooltip_text="Expand collapsed paste block into composer",
                        ),
                        DeckTrayAction(
                            action_id="remove_paste",
                            label="✕",
                            enabled=True,
                            button_id=f"console-deck-remove-paste-{slug}",
                            variant="default",
                            tooltip_text=f"Remove {label}",
                        ),
                    ),
                    dismissible=True,
                    undo_token=chip_id,
                    summary_segments_compact=tuple(segs),
                    summary_segments_full=tuple(segs),
                    metadata={"chip_id": chip_id, "origin": origin},
                ),
            )
        )
        order += 1

    if not candidates:
        return ConsoleDeckTrayState()

    candidates.sort(key=lambda entry: (entry[0], entry[1]))
    sorted_items = tuple(entry[2] for entry in candidates)
    new_top_priority = sorted_items[0].priority
    item_ids = {item.item_id for item in sorted_items}

    higher_priority_arrived = (
        previous_top_priority is not None and new_top_priority < previous_top_priority
    )
    if higher_priority_arrived or not active_item_id or active_item_id not in item_ids:
        resolved_active_id = sorted_items[0].item_id
    else:
        resolved_active_id = active_item_id

    return ConsoleDeckTrayState(
        items=sorted_items,
        active_item_id=resolved_active_id,
        top_priority=new_top_priority,
        expanded=bool(expanded),
        visible=True,
    )
