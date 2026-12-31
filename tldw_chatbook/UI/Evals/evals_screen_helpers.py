"""Cohesive WF13 layout, focus, optional-dependency, and run-feedback helpers for EvalsScreen."""

from __future__ import annotations

import asyncio
import sqlite3
from typing import TYPE_CHECKING, Any, Mapping

from textual.css.query import QueryError
from textual.widgets import Static

from ...Evals.word_bench.models import CellError
from ...Evals.word_bench.storage import load_grid
from ..Lab_Modules.lab_rail_layout import (
    LAB_RAIL_INSPECTOR,
    LAB_RAIL_LEFT,
    LabRailLayout,
)
from ..Lab_Modules.lab_workbench import LabWorkbench
from ..Screens.lab_frame import LabStatusChip

if TYPE_CHECKING:
    from ..Screens.evals_screen import EvalsScreen

#: Narrow-terminal threshold below which Inspector auto-collapses ephemerally
#: so the Detail pane keeps generous usable width (`>= 45` cols at `80x24`).
EVALS_NARROW_WIDTH_THRESHOLD = 100

_INITIAL_FOCUS_CANDIDATES: tuple[str, ...] = (
    "#evals-rail-row-benches-0",
    "#evals-create-sample-bench",
    "#evals-rail-new-skill-eval",
    "#evals-rail-open-settings",
    "#evals-rail-toggle-benches",
)

_DATASETS_TOOLTIP = (
    "Optional 'datasets' package not installed "
    "(pip install datasets). Local CSV/JSON/text datasets "
    "work normally."
)

_DATASETS_HELP_NOTE = (
    "HuggingFace datasets support requires the optional "
    "'datasets' package (pip install datasets); local "
    "CSV/JSON/text datasets work without it."
)

_CELL_ERROR_REASON_LABELS: dict[str, str] = {
    "unreachable": "server unreachable",
}


def effective_rail_layout(screen: EvalsScreen) -> LabRailLayout:
    """Compute the displayed rail layout without mutating persisted prefs.

    When the viewport is narrow (`width < EVALS_NARROW_WIDTH_THRESHOLD`),
    the Inspector auto-collapses ephemerally so the Detail pane retains
    usable width (`>= 45` cols at `80x24`). Explicit rail toggles while
    narrow apply ephemerally without persisting to `lab_rail_store`.
    """
    if not screen._is_narrow:
        return screen.rail_layout
    collapsed = set(screen.rail_layout.collapsed)
    if LAB_RAIL_INSPECTOR not in screen._narrow_user_expanded:
        collapsed.add(LAB_RAIL_INSPECTOR)
    collapsed.update(screen._narrow_user_collapsed)
    collapsed.difference_update(screen._narrow_user_expanded)
    return LabRailLayout(collapsed=frozenset(collapsed))


def sync_narrow_layout(screen: EvalsScreen) -> None:
    """Apply ephemeral narrow-width rail layout and CSS classes on mount/resize."""
    if not screen.is_mounted:
        return
    width = screen.size.width
    if width <= 0:
        return
    narrow = width < EVALS_NARROW_WIDTH_THRESHOLD
    if narrow != screen._is_narrow:
        screen._is_narrow = narrow
        if not narrow:
            screen._narrow_user_expanded.clear()
            screen._narrow_user_collapsed.clear()
    if screen.has_class("evals-narrow") != screen._is_narrow:
        screen.set_class(screen._is_narrow, "evals-narrow")
    try:
        rail = screen.query_one("#lab-rail")
    except QueryError:
        rail = None
    if rail is not None and rail.has_class("evals-narrow-rail") != screen._is_narrow:
        rail.set_class(screen._is_narrow, "evals-narrow-rail")
    try:
        workbench = screen.query_one(LabWorkbench)
    except QueryError:
        return
    effective = effective_rail_layout(screen)
    if workbench.rail_layout != effective:
        workbench.apply_rail_layout(effective)


def toggle_narrow_lab_rail(screen: EvalsScreen, rail: str) -> None:
    """Toggle a Lab rail ephemerally while narrow, keeping at most one rail open."""
    currently_collapsed = effective_rail_layout(screen).is_collapsed(rail)
    other = LAB_RAIL_LEFT if rail == LAB_RAIL_INSPECTOR else LAB_RAIL_INSPECTOR
    if currently_collapsed:
        screen._narrow_user_expanded.add(rail)
        screen._narrow_user_collapsed.discard(rail)
        screen._narrow_user_expanded.discard(other)
        screen._narrow_user_collapsed.add(other)
    else:
        screen._narrow_user_expanded.discard(rail)
        screen._narrow_user_collapsed.add(rail)
    try:
        screen.query_one(LabWorkbench).apply_rail_layout(
            effective_rail_layout(screen)
        )
    except QueryError:
        pass


def focus_initial_control(screen: EvalsScreen) -> bool:
    """Move initial focus off `#nav-home` onto `#lab-rail` / primary control."""
    if not screen.is_mounted or screen._selection.kind != "none":
        return False
    focused = screen.app.focused if screen.is_running else None
    focused_id = getattr(focused, "id", None)
    if focused is not None and focused_id != "nav-home":
        in_nav = any(
            getattr(node, "id", None) == "main-nav-bar"
            for node in focused.ancestors_with_self
        )
        is_visible = all(
            getattr(node, "display", True)
            for node in focused.ancestors_with_self
        )
        if not in_nav and is_visible:
            return False
    effective = effective_rail_layout(screen)
    if not effective.is_collapsed(LAB_RAIL_LEFT):
        for candidate_id in _INITIAL_FOCUS_CANDIDATES:
            try:
                widget = screen.query_one(candidate_id)
            except QueryError:
                continue
            if widget.display and not widget.disabled:
                widget.focus()
                return True
        try:
            rail = screen.query_one("#lab-rail")
            for child in rail.query("Button"):
                if child.display and not child.disabled:
                    child.focus()
                    return True
        except QueryError:
            pass
    else:
        try:
            screen.query_one("#lab-rail-open").focus()
            return True
        except QueryError:
            pass
    return False


def datasets_status_chips(hf_available: bool) -> tuple[LabStatusChip, ...]:
    """Return status chips disclosing a missing optional `datasets` package."""
    if hf_available:
        return ()
    return (
        LabStatusChip(
            chip_id="datasets",
            text="HF datasets: not installed",
        ),
    )


def datasets_help_notes(hf_available: bool) -> tuple[str, ...]:
    """Return optional-dependency note for F1 help when `datasets` is missing."""
    return () if hf_available else (_DATASETS_HELP_NOTE,)


def apply_datasets_chip_tooltip(screen: EvalsScreen, hf_available: bool) -> None:
    """Attach hover tooltip to the missing-datasets status chip when mounted."""
    if hf_available:
        return
    try:
        chip = screen.query_one("#lab-status-chip-datasets", Static)
        chip.tooltip = _DATASETS_TOOLTIP
    except QueryError:
        pass


def _summarize_cell_error_reasons(db: Any, run_group_id: str) -> str:
    """Inspect stored `CellError.reason` values for a 100%-failed run group."""
    try:
        grid = load_grid(db, run_group_id)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, sqlite3.Error):
        return "see cell errors"
    cells = grid.get("cells") or {}
    reasons: list[str] = []
    seen: set[str] = set()
    for cell in cells.values():
        if isinstance(cell, CellError):
            raw = str(cell.reason or "").strip()
            if raw and raw not in seen:
                seen.add(raw)
                reasons.append(raw)
    if not reasons or len(reasons) > 3:
        return "see cell errors"
    labels = [
        _CELL_ERROR_REASON_LABELS.get(reason, reason.replace("_", " "))
        for reason in reasons
    ]
    return ", ".join(labels)


def run_group_failure_summary(db: Any, run_group_id: str) -> tuple[bool, int, str]:
    """Return ``(all_failed, total_cells, reason_summary)`` for ``run_group_id``."""
    if db is None or not run_group_id:
        return False, 0, ""
    try:
        counts = db.run_group_cell_failure_counts()
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, sqlite3.Error):
        return False, 0, ""
    total_cells, errored_cells = counts.get(run_group_id, (0, 0))
    all_failed = total_cells > 0 and errored_cells == total_cells
    if not all_failed:
        return False, total_cells, ""
    return True, total_cells, _summarize_cell_error_reasons(db, run_group_id)


async def async_run_group_failure_summary(
    db: Any, run_group_id: str
) -> tuple[bool, int, str]:
    """Run ``run_group_failure_summary`` off the Textual event loop when file-backed."""
    if getattr(db, "is_memory_db", False):
        return run_group_failure_summary(db, run_group_id)
    return await asyncio.to_thread(run_group_failure_summary, db, run_group_id)


def format_run_completion_notification(
    *,
    is_sample: bool,
    was_cancelled: bool,
    all_failed: bool,
    total_cells: int,
    failure_reason: str,
    auto_navigated: bool,
) -> tuple[str, str]:
    """Build ``(message, severity)`` for a settled word-bench or sample run."""
    if is_sample:
        if was_cancelled and auto_navigated:
            return "Sample bench created; run cancelled.", "information"
        if all_failed:
            reason = failure_reason or "see cell errors"
            suffix = "." if auto_navigated else " — see the Runs section."
            return (
                f"Sample bench created, but all {total_cells} cells failed ({reason}){suffix}",
                "warning",
            )
        return (
            "Sample bench created and run."
            if auto_navigated
            else "Sample bench created and run — see the Runs section.",
            "information",
        )
    if was_cancelled and auto_navigated:
        return "Bench run cancelled.", "information"
    if all_failed:
        reason = failure_reason or "see cell errors"
        suffix = "." if auto_navigated else " — see the Runs section."
        return (
            f"Bench run finished, but all {total_cells} cells failed ({reason}){suffix}",
            "warning",
        )
    return (
        "Bench run finished."
        if auto_navigated
        else "Bench run finished — see the Runs section.",
        "information",
    )


def restore_lab_footer_shortcuts(screen: EvalsScreen) -> None:
    """Clear Evals grid shortcuts and restore Lab baseline footer shortcuts."""
    screen.clear_footer_shortcuts(source="evals-grid")
    source, lab_shortcuts = screen._lab_footer_registration()
    registration = (source, tuple(lab_shortcuts))
    if getattr(screen, "_footer_shortcut_registration", None) != registration:
        screen.register_footer_shortcuts(source=source, shortcuts=lab_shortcuts)


def _extract_chat_reply_text(response: Any) -> str:
    """The generated text out of one ``chat_api_call(streaming=False)`` reply."""
    if isinstance(response, str):
        return response
    if isinstance(response, Mapping):
        choices = response.get("choices")
        if isinstance(choices, list) and choices:
            first = choices[0]
            message = first.get("message") if isinstance(first, Mapping) else None
            if isinstance(message, Mapping):
                content = message.get("content")
                if content is None or isinstance(content, str):
                    return content or ""
    raise ValueError(
        f"llama.cpp chat response had no usable message content: {response!r}"
    )
