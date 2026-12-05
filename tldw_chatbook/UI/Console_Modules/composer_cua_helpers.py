"""Console composer theme color resolution, compact-height caps, and CUA key helpers."""

from __future__ import annotations

from collections.abc import Mapping
import re
from typing import Any, Literal

from textual.app import ScreenStackError
from textual.color import Color
from textual.dom import NoScreen
from textual.message_pump import NoActiveAppError

from tldw_chatbook.Widgets.glyph_fallback import resolve_chrome_glyphs

CONSOLE_COMPACT_HEIGHT_ROWS = 35
_ALPHA_SUFFIX_RE = re.compile(r"(.+)\s+(\d{1,3})%")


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
    """Return the canonical offset of the current logical line's start.

    Collapsed or confirm paste tokens behave as indivisible inline atoms so
    internal newlines inside a collapsed payload do not split the line and
    tokens are never sliced open.
    """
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
    preserve_raw_cli_prefix = composer._begin_raw_cli_mutation()
    composer._ensure_editable_segments()
    composer._clamp_cursor()
    canonical = composer._canonical_draft_text()
    cursor = composer._cursor_index
    if cursor == 0:
        composer._finish_raw_cli_mutation(preserve_raw_cli_prefix)
        return False
    token_ranges: list[tuple[int, int]] = []
    offset = 0
    for segment in composer._segments:
        segment_end = offset + len(segment.text)
        if segment.collapse_state in {"collapsed", "confirm"}:
            token_ranges.append((offset, segment_end))
        offset = segment_end
    start = find_logical_line_start(canonical, cursor, tuple(token_ranges))
    if start == cursor:
        composer._finish_raw_cli_mutation(preserve_raw_cli_prefix)
        return False
    replaces_selection = bool(
        composer._draft_selection_all or composer._draft_selection_range is not None
    )
    composer._mark_manual_draft_edit()
    composer._record_undo_snapshot(coalesce=False)
    composer._clear_draft_selection()
    composer._reset_pending_unfurl_state()
    composer._delete_canonical_range(start, cursor)
    composer._finish_raw_cli_mutation(
        preserve_raw_cli_prefix,
        mutation_start=start,
        replaces_selection=replaces_selection,
    )
    composer._sync_hidden_input()
    composer._refresh_visible_draft()
    composer._sync_interaction_classes()
    composer._sync_current_action_state()
    return True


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
        and composer.has_focus
        and not composer.has_full_draft_selection()
        and composer._draft_selection_range is None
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
        refresh = getattr(composer, "_refresh_visible_draft", None)
        if callable(refresh):
            refresh()
    for strip in screen.query("#console-staged-evidence-strip"):
        sync_cap = getattr(strip, "_sync_compact_cap", None)
        if callable(sync_cap):
            sync_cap()
    for tray in screen.query("#console-deck-tray"):
        sync_tray_cap = getattr(tray, "sync_compact_cap", None)
        if callable(sync_tray_cap):
            sync_tray_cap()
