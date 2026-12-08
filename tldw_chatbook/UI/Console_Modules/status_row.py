"""Status-row (chips strip) placement and collapse preferences (task-17652).

The Console status strip either tops the composer cluster (the default —
owner ruling 2026-08-17) or closes the shell underneath it, the pre-17652
order from TASK-15704. The preference lives at ``[console]
status_chips_position``. (The strip's collapse preference was removed with
the collapsible itself, TASK-35160 follow-up 2026-10-16.) ChatScreen composes from these
resolvers and re-applies the position on screen resume, because the
screen instance is cached across navigation and a Settings change must
take effect without a recompose.

It also resolves what the strip's Temporary segment says (TASK-37840).
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import TYPE_CHECKING, Any, Mapping

from loguru import logger
from rich.cells import cell_len
from textual.css.query import NoMatches, QueryError

from ...Chat.console_cost_tracker import ConsoleCostState
from ...Chat.console_display_state import (
    CONSOLE_EMERGENCY_STOP_CLEAR_LABEL,
    CONSOLE_EMERGENCY_STOP_STRIP_LABEL,
    CONSOLE_SYSTEM_PROMPT_LABEL_SET,
    CONSOLE_SYSTEM_PROMPT_LABEL_UNSET,
    ConsoleControlState,
    ConsoleRetrievalScopeState,
)
from ...Chat.console_ephemeral import temporary_label
from ...Widgets.glyph_fallback import resolve_chrome_glyphs

if TYPE_CHECKING:
    from textual.widget import Widget

STATUS_CHIPS_POSITION_ABOVE = "above"
STATUS_CHIPS_POSITION_BELOW = "below"
DEFAULT_STATUS_CHIPS_POSITION = STATUS_CHIPS_POSITION_ABOVE

CONSOLE_STATUS_WIDE_COLS = 110
CONSOLE_STATUS_READY_MIN_COLS = 72
CONSOLE_CONFIG_UNREADABLE_STRIP_LABEL = (
    "Config file can't be read: showing the last loaded settings"
)

_APPROVAL_COUNT_RE = re.compile(r"(\d+)")
_CONTEXT_PCT_RE = re.compile(r"(?:Context|Ctx)\s+([0-9]+%\+?)")
_SPEND_TOKEN_PATTERN = (
    r"(?:~?\$[^\s·]+(?:\s*[⚠●○!])?"
    r"|~?[0-9.,]+[kKmMbB]?\s+tok(?:\s*[⚠●○!])?"
    r"|unavailable)"
)
_CURRENT_SPEND_RE = re.compile(
    rf"(?:Current|Now|(?:Cost|Spend)\s*:)\s*({_SPEND_TOKEN_PATTERN})",
    re.IGNORECASE,
)
_LEADING_SPEND_RE = re.compile(rf"^({_SPEND_TOKEN_PATTERN})", re.IGNORECASE)
_UNAVAILABLE_SPEND_RE = re.compile(r"\bunavailable\b", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class StatusSlotSpec:
    """Pure 4-slot status segment descriptor consumed by ConsoleStatusChips."""

    name: str
    label: str
    visible: bool = True
    actionable: bool = True
    dim: bool = False
    alert: bool = False


@dataclass(frozen=True, slots=True)
class FourSlotStatusResult:
    """Rendered 4-slot segment list plus any Slot 4 flags folded into +N ▾."""

    segments: tuple[StatusSlotSpec, ...]
    folded_flags: tuple[StatusSlotSpec, ...] = ()


def _strip_prefix(raw: str, prefix: str) -> str:
    text = str(raw or "").strip()
    if text.lower().startswith(prefix.lower()):
        return text[len(prefix) :].strip()
    return text


def _clamp_cells(text: str, max_cells: int) -> str:
    """Clamp ``text`` cleanly to ``max_cells`` terminal cells with an ellipsis."""
    if max_cells <= 0:
        return ""
    if cell_len(text) <= max_cells:
        return text
    ellipsis = resolve_chrome_glyphs("…")
    ell_w = cell_len(ellipsis)
    if max_cells <= ell_w:
        return ellipsis[:max_cells]
    budget = max_cells - ell_w
    out: list[str] = []
    used = 0
    for ch in text:
        w = cell_len(ch)
        if used + w > budget:
            break
        out.append(ch)
        used += w
    return f"{''.join(out).rstrip()}{ellipsis}"


def _format_library_label(rag_label: str, *, wide: bool) -> str:
    """Format persistent Library authority (ADR-079 / ADR-071)."""
    lowered = str(rag_label or "").strip().lower()
    if "unavailable" in lowered or lowered.startswith("library: blocked"):
        return "Library: blocked"
    auto_on = "auto on" in lowered or lowered == "library search: on"
    agent_allowed = (
        "agent access on" in lowered
        or "agent allowed" in lowered
        or lowered == "library search: on"
    )
    if wide:
        auto_word = "on" if auto_on else "off"
        agent_word = "allowed" if agent_allowed else "blocked"
        return resolve_chrome_glyphs(
            f"Library: Auto {auto_word} · Agent {agent_word}"
        )
    if auto_on and agent_allowed:
        return "Library: on"
    if auto_on:
        return "Library: auto"
    if agent_allowed:
        return "Library: agent"
    return "Library: off"


def _format_model_label(
    state: ConsoleControlState,
    *,
    wide: bool,
    model_warning: bool,
) -> str:
    """Merge Provider + Model into one clean Slot 2 label (user strings stay literal)."""
    provider = _strip_prefix(state.provider_label, "Provider:")
    model = _strip_prefix(state.model_label, "Model:")
    provider_set = bool(provider) and provider.lower() != "not selected"
    model_set = bool(model) and model.lower() != "not selected"

    if not model_set:
        base = f"{provider}/Select model" if (wide and provider_set) else "Select model"
    elif wide and provider_set:
        base = f"{provider}/{model}"
    else:
        base = model
    if model_warning:
        return f"{base}{resolve_chrome_glyphs(' ⚠')}"
    return base


def _format_cost_label(
    cost_state: ConsoleCostState,
    *,
    next_send_estimate: str,
    wide: bool,
    include_context: bool,
    include_next: bool = True,
) -> str:
    """Format Slot 3 cost & context label with keyboard-accessible next-send cost."""
    next_est = next_send_estimate.strip() if include_next else ""
    if include_next and not next_est:
        # Synthetic unit-test ConsoleCostState without a pushed next_send_estimate.
        return resolve_chrome_glyphs(
            cost_state.label if wide else (cost_state.compact_label or cost_state.label)
        )

    raw_label = cost_state.label or ""
    sep = resolve_chrome_glyphs(" · ")
    parts: list[str] = []
    lowered = raw_label.lower()
    if "pauses to compact" in lowered:
        parts.append("Pauses to compact")
    elif "high context" in lowered:
        parts.append("High context")
    if include_context:
        ctx_match = _CONTEXT_PCT_RE.search(raw_label)
        if ctx_match is not None:
            parts.append(f"ctx {ctx_match.group(1)}")
    spent_match = _CURRENT_SPEND_RE.search(raw_label) or _LEADING_SPEND_RE.search(
        raw_label
    )
    spent = spent_match.group(1).strip() if spent_match is not None else "unavailable"
    if cost_state.alert and "⚠" not in spent and "!" not in spent:
        spent = f"{spent} ⚠"
    parts.append(resolve_chrome_glyphs(spent))
    if include_next and next_est:
        next_label = f"next {next_est}" if (wide or next_est == "—") else next_est
        parts.append(resolve_chrome_glyphs(next_label))
    return sep.join(parts)


def _format_approvals_label(approvals_label: str, *, wide: bool) -> str:
    """Format active pending approvals for Slot 1."""
    match = _APPROVAL_COUNT_RE.search(str(approvals_label or ""))
    if match is None:
        return resolve_chrome_glyphs(f"◆ {approvals_label}")
    count = int(match.group(1))
    unit = "call" if count == 1 else "calls"
    if wide:
        return resolve_chrome_glyphs(f"◆ Waiting · {count} {unit} · Alt+A")
    return resolve_chrome_glyphs(f"◆ {count} wait · Alt+A")


def _line_width(segments: list[StatusSlotSpec]) -> int:
    visible = [seg for seg in segments if seg.visible and seg.label]
    if not visible:
        return 0
    return sum(cell_len(seg.label) for seg in visible) + 3 * (len(visible) - 1)


def _extract_non_default_flags(
    state: ConsoleControlState,
    *,
    scope_state: ConsoleRetrievalScopeState | None,
    wide: bool,
    auto_speak_enabled: bool,
    auto_speak_paused: bool,
    hands_free_active: bool,
    hands_free_starting: bool,
) -> list[StatusSlotSpec]:
    """Collect only active/non-default Slot 4 flags (zero-noise contract)."""
    flags: list[StatusSlotSpec] = []
    sys_label = str(state.system_prompt_label or "").strip()
    if sys_label and sys_label != CONSOLE_SYSTEM_PROMPT_LABEL_UNSET:
        compact_sys = (
            "System: set"
            if (not wide and sys_label == CONSOLE_SYSTEM_PROMPT_LABEL_SET)
            else sys_label
        )
        flags.append(StatusSlotSpec(name="system-prompt", label=compact_sys))

    assistant = str(state.assistant_label or "").strip()
    if assistant and assistant.lower() not in {"assistant: general", "general"}:
        flags.append(StatusSlotSpec(name="assistant", label=assistant))

    if scope_state is not None and (scope_state.is_scoped or scope_state.is_empty):
        if scope_state.is_empty:
            flags.append(
                StatusSlotSpec(name="scope", label="Scope: no sources", alert=True)
            )
        else:
            flags.append(
                StatusSlotSpec(name="scope", label=f"Scope: {scope_state.item_count}")
            )

    if state.sources_active:
        flags.append(
            StatusSlotSpec(
                name="sources", label=str(state.sources_label), alert=True
            )
        )

    if state.tools_active:
        tools_text = str(state.tools_label or "").strip()
        if tools_text and tools_text != "Tools: —":
            flags.append(StatusSlotSpec(name="tools", label=tools_text, alert=True))

    if hands_free_starting:
        flags.append(
            StatusSlotSpec(
                name="voice-hands-free",
                label=resolve_chrome_glyphs("Hands-free starting…"),
                alert=True,
            )
        )
    elif hands_free_active:
        flags.append(
            StatusSlotSpec(
                name="voice-hands-free",
                label="Hands-free on",
                alert=True,
            )
        )

    if auto_speak_enabled:
        flags.append(
            StatusSlotSpec(
                name="voice-auto-speak",
                label="Speak paused" if auto_speak_paused else "Speaking replies",
                dim=not auto_speak_paused,
                alert=auto_speak_paused,
            )
        )
    return flags


def build_four_slot_status_segments(
    state: ConsoleControlState,
    *,
    usable_width: int,
    scope_state: ConsoleRetrievalScopeState | None = None,
    ephemeral: bool = False,
    temporary_capture_on: bool = False,
    cost_state: ConsoleCostState | None = None,
    next_send_estimate: str = "",
    run_visible: bool = False,
    run_copy: str = "",
    consequence: str = "",
    rate_visible: bool = False,
    rate_copy: str = "",
    config_unreadable: bool = False,
    held_slots: int = 0,
    focus_mode: bool = False,
    pending_hooks: int = 0,
    model_warning: bool = False,
    auto_speak_enabled: bool = False,
    auto_speak_paused: bool = False,
    hands_free_active: bool = False,
    hands_free_starting: bool = False,
) -> FourSlotStatusResult:
    """Build 4 compacted zero-noise status slots bounded cleanly to ``usable_width``."""
    width = max(int(usable_width or 0), 20)
    wide = width >= CONSOLE_STATUS_WIDE_COLS
    held = bool(state.emergency_stop_held)
    run_text = (run_copy or "").strip()
    consequence_text = resolve_chrome_glyphs((consequence or "").strip())
    rate_text = (rate_copy or "").strip()
    show_rate = bool(rate_visible and rate_text)

    flags = _extract_non_default_flags(
        state,
        scope_state=scope_state,
        wide=wide,
        auto_speak_enabled=auto_speak_enabled,
        auto_speak_paused=auto_speak_paused,
        hands_free_active=hands_free_active,
        hands_free_starting=hands_free_starting,
    )

    def _assemble(
        *,
        lib_wide: bool,
        model_wide: bool,
        cost_wide: bool,
        include_ctx: bool,
        include_ready: bool,
        compact_alerts: bool,
        compact_temp: bool,
        keep_flags: int,
        include_next: bool = True,
        run_clamp: int | None = None,
        model_clamp: int | None = None,
    ) -> tuple[list[StatusSlotSpec], tuple[StatusSlotSpec, ...]]:
        slot1: list[StatusSlotSpec] = []
        if held:
            estop_label = (
                resolve_chrome_glyphs("! Held")
                if compact_alerts
                else CONSOLE_EMERGENCY_STOP_STRIP_LABEL
            )
            slot1.append(
                StatusSlotSpec(
                    name="estop", label=estop_label, actionable=False, alert=True
                )
            )
            slot1.append(
                StatusSlotSpec(
                    name="estop-clear",
                    label=CONSOLE_EMERGENCY_STOP_CLEAR_LABEL,
                    alert=True,
                )
            )
        if config_unreadable:
            cfg_label = (
                resolve_chrome_glyphs("! Config error")
                if compact_alerts
                else CONSOLE_CONFIG_UNREADABLE_STRIP_LABEL
            )
            slot1.append(
                StatusSlotSpec(
                    name="config-unreadable",
                    label=cfg_label,
                    actionable=False,
                    alert=True,
                )
            )
        if held_slots > 0:
            # TASK-41307: shown only while an unproven cleanup holds a slot.
            slot1.append(
                StatusSlotSpec(
                    name="held-slots",
                    label=f"Held tool slots: {held_slots}",
                    alert=True,
                )
            )
        if state.approvals_active:
            slot1.append(
                StatusSlotSpec(
                    name="approvals",
                    label=_format_approvals_label(
                        state.approvals_label, wide=(wide and not compact_alerts)
                    ),
                    alert=True,
                )
            )
        if ephemeral:
            temp_label = (
                resolve_chrome_glyphs("◌ Temp")
                if compact_temp
                else resolve_chrome_glyphs(
                    temporary_label(capture_on=temporary_capture_on)
                )
            )
            slot1.append(StatusSlotSpec(name="temporary", label=temp_label))

        if run_visible:
            base_run = resolve_chrome_glyphs(f"Run: {run_text or 'Working.'}")
            if run_clamp is not None:
                base_run = _clamp_cells(base_run, run_clamp)
            slot1.append(StatusSlotSpec(name="run", label=base_run))
        elif consequence_text:
            label = (
                _clamp_cells(consequence_text, run_clamp)
                if run_clamp is not None
                else consequence_text
            )
            slot1.append(StatusSlotSpec(name="run", label=label, alert=True))
        elif include_ready and not show_rate and width >= CONSOLE_STATUS_READY_MIN_COLS:
            slot1.append(StatusSlotSpec(name="run", label="Ready", dim=True))

        if show_rate:
            slot1.append(
                StatusSlotSpec(name="rate", label=rate_text, actionable=False)
            )

        lib_seg = StatusSlotSpec(
            name="library",
            label=_format_library_label(state.rag_label, wide=lib_wide),
            dim="off" in _format_library_label(state.rag_label, wide=False)
            and "unavailable" not in state.rag_label.lower(),
            alert="unavailable" in state.rag_label.lower()
            or "blocked · policy" in state.rag_label.lower(),
        )

        if focus_mode:
            if pending_hooks > 0:
                slot1.append(
                    StatusSlotSpec(
                        name="hooks",
                        label=f"Hooks: {pending_hooks}",
                        actionable=False,
                        alert=True,
                    )
                )
            slot1.append(lib_seg)

        model_text = _format_model_label(
            state, wide=model_wide, model_warning=model_warning
        )
        if model_clamp is not None:
            model_text = _clamp_cells(model_text, model_clamp)
        slot2 = [StatusSlotSpec(name="model", label=model_text)]

        slot3: list[StatusSlotSpec] = []
        if cost_state is not None:
            slot3.append(
                StatusSlotSpec(
                    name="cost",
                    label=_format_cost_label(
                        cost_state,
                        next_send_estimate=next_send_estimate,
                        wide=cost_wide,
                        include_context=include_ctx,
                        include_next=include_next,
                    ),
                    dim=not cost_state.alert,
                    alert=cost_state.alert,
                )
            )

        kept = list(flags[:keep_flags])
        folded = tuple(flags[keep_flags:])
        slot4: list[StatusSlotSpec] = []
        if not focus_mode:
            slot4.append(lib_seg)
        slot4.extend(kept)
        if folded:
            slot4.append(
                StatusSlotSpec(
                    name="flags-overflow",
                    label=resolve_chrome_glyphs(f"+{len(folded)} ▾"),
                    actionable=True,
                )
            )
        return [*slot1, *slot2, *slot3, *slot4], folded

    # Compaction stages, ordered to eliminate overflow without clipping words
    # and while preserving full active-run/temporary/alert copy whenever room exists.
    stages = [
        # (lib_wide, model_wide, cost_wide, include_ctx, include_ready, compact_alerts, compact_temp, include_next)
        (wide, wide, wide, True, True, False, False, True),
        (wide, wide, wide, False, True, False, False, True),
        (False, wide, wide, True, True, False, False, True),
        (False, wide, False, False, True, False, False, True),
        (False, False, False, True, True, False, False, True),
        (False, False, False, False, True, False, False, True),
        (False, False, False, False, False, False, False, True),
        (False, False, False, False, False, True, False, True),
        (False, False, False, False, False, True, True, True),
        (False, False, False, False, False, True, True, False),
    ]
    seen_stages: set[tuple[bool, ...]] = set()
    best_segs: list[StatusSlotSpec] = []
    best_folded: tuple[StatusSlotSpec, ...] = ()
    for stage in stages:
        if stage in seen_stages:
            continue
        seen_stages.add(stage)
        (
            lib_wide,
            model_wide,
            cost_wide,
            include_ctx,
            include_ready,
            compact_alerts,
            compact_temp,
            include_next,
        ) = stage
        for keep in range(len(flags), -1, -1):
            segs, folded = _assemble(
                lib_wide=lib_wide,
                model_wide=model_wide,
                cost_wide=cost_wide,
                include_ctx=include_ctx,
                include_ready=include_ready,
                compact_alerts=compact_alerts,
                compact_temp=compact_temp,
                keep_flags=keep,
                include_next=include_next,
            )
            best_segs, best_folded = segs, folded
            if _line_width(segs) <= width:
                return FourSlotStatusResult(
                    segments=tuple(segs), folded_flags=folded
                )

    # Final safety pass: clamp long model names first (preserving live active-run
    # status labels like "Run: Searching Library…"), then idle consequence text.
    final_segs, final_folded = best_segs, best_folded
    if _line_width(final_segs) > width:
        model_seg = next((s for s in final_segs if s.name == "model"), None)
        model_cap: int | None = None
        if model_seg is not None and cell_len(model_seg.label) > 6:
            model_cap = max(
                6,
                cell_len(model_seg.label) - (_line_width(final_segs) - width),
            )
            final_segs, final_folded = _assemble(
                lib_wide=False,
                model_wide=False,
                cost_wide=False,
                include_ctx=False,
                include_ready=False,
                compact_alerts=True,
                compact_temp=True,
                keep_flags=0,
                include_next=False,
                model_clamp=model_cap,
            )
        if _line_width(final_segs) > width and not run_visible:
            excess = _line_width(final_segs) - width
            run_seg = next((s for s in final_segs if s.name == "run"), None)
            if run_seg is not None and cell_len(run_seg.label) > 18:
                run_cap = max(16, cell_len(run_seg.label) - excess)
                final_segs, final_folded = _assemble(
                    lib_wide=False,
                    model_wide=False,
                    cost_wide=False,
                    include_ctx=False,
                    include_ready=False,
                    compact_alerts=True,
                    compact_temp=True,
                    keep_flags=0,
                    include_next=False,
                    run_clamp=run_cap,
                    model_clamp=model_cap,
                )
    return FourSlotStatusResult(segments=tuple(final_segs), folded_flags=final_folded)


def persistent_authority_text(screen: Any) -> str:
    """Return the persistent Library authority text visible on ``screen``."""
    try:
        chips = screen.query_one("#console-status-chips")
    except (NoMatches, QueryError):
        return ""
    seg_text = getattr(chips, "segment_text", None)
    if callable(seg_text):
        text = str(seg_text("library") or "")
        if text:
            return text
    plain_reader = getattr(chips, "rendered_plain_text", None)
    if callable(plain_reader):
        plain = str(plain_reader() or "")
        if "Library:" in plain:
            return plain
    return ""


def initial_status_strip_flags(screen: Any, session: Any) -> dict[str, bool]:
    """Resolve frame-1 model_warning and voice flags for ConsoleStatusChips."""
    from ...Chat.console_chat_store import ConsoleSettingsComponent
    from .hands_free import ConsoleHandsFreeSession

    failures = (
        getattr(session, "settings_persistence_failures", None)
        if session is not None
        else None
    ) or {}
    model_warning = ConsoleSettingsComponent.GENERATION_SETTINGS in failures
    preferences = (
        getattr(session, "speech_preferences", None) if session is not None else None
    )
    auto_speak_enabled = bool(getattr(preferences, "auto_speak", False))
    auto_speak_paused = bool(
        auto_speak_enabled and getattr(preferences, "paused", False)
    )
    hands_free_ctrl = getattr(screen, "_hands_free", None)
    hands_free_active = (
        bool(hands_free_ctrl.console_hands_free_exit_available())
        if hands_free_ctrl is not None
        else False
    )
    hands_free_starting = bool(
        hands_free_active
        and isinstance(
            getattr(hands_free_ctrl, "_console_hands_free", None),
            ConsoleHandsFreeSession,
        )
        and getattr(hands_free_ctrl, "_console_dictation_state", None) == "starting"
    )
    return {
        "model_warning": model_warning,
        "auto_speak_enabled": auto_speak_enabled,
        "auto_speak_paused": auto_speak_paused,
        "hands_free_active": hands_free_active,
        "hands_free_starting": hands_free_starting,
    }



def _console_section(app_config: Mapping[str, Any] | None) -> Mapping[str, Any]:
    """Return the ``[console]`` mapping from an app-config tree, or ``{}``."""
    if not isinstance(app_config, Mapping):
        return {}
    console_config = app_config.get("console")
    return console_config if isinstance(console_config, Mapping) else {}


def resolve_status_chips_position(app_config: Mapping[str, Any] | None) -> str:
    """Return ``"above"`` or ``"below"`` for the status-row placement.

    Args:
        app_config: The application config mapping (``[console]
            status_chips_position`` is the governing key).

    Returns:
        The validated position; anything unrecognized falls back to the
        default rather than propagating a typo into compose order.
    """
    raw = _console_section(app_config).get("status_chips_position")
    if isinstance(raw, str):
        value = raw.strip().lower()
        if value in (STATUS_CHIPS_POSITION_ABOVE, STATUS_CHIPS_POSITION_BELOW):
            return value
    return DEFAULT_STATUS_CHIPS_POSITION


def poke_console_setting(app_config: Any, key: str, value: Any) -> None:
    """Update a ``[console]`` value in the live in-memory config tree.

    ADR-020-style immediate effect: the app captures ``app_config`` once at
    startup, so a disk write alone would not take effect until restart.
    Both the working ``console`` section and the raw comprehensive tree are
    updated so every reader agrees.
    """
    if not isinstance(app_config, dict):
        return
    console_section = app_config.get("console")
    if not isinstance(console_section, dict):
        console_section = {}
        app_config["console"] = console_section
    console_section[key] = value
    raw = app_config.get("COMPREHENSIVE_CONFIG_RAW")
    if isinstance(raw, dict):
        raw.setdefault("console", {})[key] = value


def apply_status_chips_position(screen: Any) -> bool:
    """Move the mounted chips strip to the configured side of the composer.

    "Above" means directly above the composer's top gap — BELOW the
    transient strips (staged evidence, prompt queue), which sit at the top
    of the control deck at all times (task-17661). "Below" restores the
    TASK-15704 bottom row. Never raises: a screen mid-teardown or a strip
    not yet mounted is a no-op, not an error.

    Args:
        screen: The mounted ChatScreen (anything exposing ``query_one`` and
            ``app_instance``).

    Returns:
        True when the strip actually moved.
    """
    try:
        chips = screen.query_one("#console-status-chips")
        composer = screen.query_one("#console-native-composer")
    except Exception:
        return False
    parent = chips.parent
    if parent is None or parent is not composer.parent:
        return False
    position = resolve_status_chips_position(
        getattr(getattr(screen, "app_instance", None), "app_config", None)
    )
    children: list["Widget"] = list(parent.children)
    try:
        chips_index = children.index(chips)
        composer_index = children.index(composer)
        if position == STATUS_CHIPS_POSITION_ABOVE:
            if chips_index == composer_index - 1:
                return False
            parent.move_child(chips, before=composer)
        else:
            if chips_index == composer_index + 1:
                return False
            parent.move_child(chips, after=composer)
    except Exception:
        logger.opt(exception=True).warning("status_chips_position_apply_failed")
        return False
    return True





def temporary_segment_state(screen: Any) -> tuple[bool, bool]:
    """Return ``(ephemeral, capture_on)`` for the active Console chat.

    TASK-37840 (owner decision 2026-10-30): the Temporary segment reads
    'capture on' while a still-temporary chat's next send is captured (and
    so pauses on Save chat to capture this send). Read off the same session
    fields the tab strip's ◌ decode reads, so the two cannot disagree.

    Args:
        screen: The Console screen.

    Returns:
        Whether the active chat is temporary, and whether its next send is
        captured (False for a saved chat).
    """
    from tldw_chatbook.Chat.console_exchange_capture import (
        temporary_chat_captures_next_send,
    )

    if not screen._console_active_session_is_ephemeral():
        return False, False
    store = getattr(screen, "_console_chat_store", None)
    active_id = getattr(store, "active_session_id", None)
    session = next(
        (item for item in (store.sessions() if store else ()) if item.id == active_id),
        None,
    )
    if session is None:
        return True, False
    return True, temporary_chat_captures_next_send(
        session.capture_enabled_override, session.next_capture_enabled
    )


def sync_temporary_segment(screen: Any, status_chips: Any = None) -> bool:
    """Push the active chat's Temporary state to the status strip.

    Args:
        screen: The Console screen.
        status_chips: The mounted ``ConsoleStatusChips`` when the caller
            already holds it; otherwise it is looked up.

    Returns:
        True when the segment changed; False when it did not or no strip
        is mounted.
    """
    if status_chips is None:
        try:
            status_chips = screen.query_one("#console-status-chips")
        except QueryError:
            return False
    ephemeral, capture_on = temporary_segment_state(screen)
    return status_chips.sync_temporary_chip(ephemeral, capture_on=capture_on)

