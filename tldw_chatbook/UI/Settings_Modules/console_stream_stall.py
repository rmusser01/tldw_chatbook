"""Settings Console Behavior: the stream stall timeout (TASK-47852).

``[chat_defaults] stream_stall_timeout_seconds`` is how long a reply may go
quiet before the Console stops waiting. The stall failure used to send users
to ``config.toml``; this is the control it names now. Imported lazily by
``SettingsScreen`` to keep ``settings_screen.py`` within its size budget.
"""

from __future__ import annotations

import math
import os
from typing import TYPE_CHECKING

from textual.css.query import QueryError
from textual.widgets import Input, Static

from ...state.settings_config_models import SettingsCategoryId, SettingsDraft

if TYPE_CHECKING:
    from textual.app import ComposeResult

    from ..Screens.settings_screen import SettingsScreen

STREAM_STALL_KEY = "stream_stall_timeout_seconds"
STREAM_STALL_INPUT_ID = "settings-console-stream-stall-timeout"
STREAM_STALL_ENV = "TLDW_STREAM_STALL_TIMEOUT_SECONDS"
#: The row label; the search index entry must contain it (label sweep).
STREAM_STALL_ROW_LABEL = "Timeout (seconds)"
#: Shorter than this, a slow but working model would be cut off mid-thought.
MIN_STREAM_STALL_SECONDS = 10
#: An hour: past it the turn is lost, not slow.
MAX_STREAM_STALL_SECONDS = 3600
STREAM_STALL_RANGE_COPY = (
    f"Stream stall timeout must be {MIN_STREAM_STALL_SECONDS} to "
    f"{MAX_STREAM_STALL_SECONDS} seconds, or 0 for no limit."
)


def loaded_stream_stall_seconds(screen: SettingsScreen) -> str:
    """The saved timeout as the Console reads it, as field text."""
    from ...Chat.stream_stall_watchdog import DEFAULT_STALL_TIMEOUT_SECONDS

    raw = screen._chat_defaults().get(STREAM_STALL_KEY, DEFAULT_STALL_TIMEOUT_SECONDS)
    try:
        value = float(raw)
    except (TypeError, ValueError):
        value = DEFAULT_STALL_TIMEOUT_SECONDS
    if not math.isfinite(value):
        value = DEFAULT_STALL_TIMEOUT_SECONDS
    return f"{max(value, 0.0):g}"


def stream_stall_value(screen: SettingsScreen) -> str:
    """Draft-first text backing the field."""
    draft = screen._settings_drafts.get(SettingsCategoryId.CONSOLE_BEHAVIOR)
    if draft is not None and STREAM_STALL_KEY in draft.values:
        return str(draft.values[STREAM_STALL_KEY])
    return loaded_stream_stall_seconds(screen)


def normalise_stream_stall_seconds(value: object) -> int:
    """Return the whole seconds to save, or raise ``ValueError`` with the range."""
    text = str(value).strip()
    if not text.isdigit():
        raise ValueError(STREAM_STALL_RANGE_COPY)
    seconds = int(text)
    if seconds != 0 and not (
        MIN_STREAM_STALL_SECONDS <= seconds <= MAX_STREAM_STALL_SECONDS
    ):
        raise ValueError(STREAM_STALL_RANGE_COPY)
    return seconds


def stream_stall_help(screen: SettingsScreen) -> str:
    """One plain line: what the timeout does, and an env override if set."""
    text = (
        "How long a reply may go quiet before the Console stops waiting and "
        "says the provider stopped sending. Raise it for a slow local model "
        "that pauses while it thinks. 0 turns the check off; the connection's "
        "read timeout still applies, and Stop ends a reply."
    )
    override = os.environ.get(STREAM_STALL_ENV, "").strip()
    if override:
        text += (
            f" {STREAM_STALL_ENV} is set ({override[:12]}) and is used instead "
            "until you unset it."
        )
    return text


def compose_console_stream_stall(screen: SettingsScreen) -> ComposeResult:
    """Yield the stream stall timeout row."""
    from textual.containers import Horizontal

    yield Static("Stream stall timeout", classes="destination-section")
    with Horizontal(classes="settings-input-row"):
        yield Static(STREAM_STALL_ROW_LABEL, classes="settings-input-label")
        yield Input(
            value=stream_stall_value(screen),
            id=STREAM_STALL_INPUT_ID,
            classes="settings-compact-input",
            placeholder="90",
            restrict=r"^[0-9]*$",
        )
    yield Static(
        stream_stall_help(screen),
        id=f"{STREAM_STALL_INPUT_ID}-help",
        classes="settings-detail-row",
        markup=False,  # it may quote the env var's value
    )


def handle_stream_stall_changed(screen: SettingsScreen, event: Input.Changed) -> None:
    """Stage one edit; mount-time and stale queued values are not edits."""
    event.stop()
    if event.value != event.input.value or event.value == stream_stall_value(screen):
        return
    category = SettingsCategoryId.CONSOLE_BEHAVIOR
    draft = screen._settings_drafts.setdefault(
        category, SettingsDraft(category=category)
    )
    draft.set_value(STREAM_STALL_KEY, loaded_stream_stall_seconds(screen), event.value)
    if not draft.is_dirty:
        screen._settings_drafts.pop(category, None)
    screen._mark_console_behavior_settings_staged()


def sync_console_stream_stall(screen: SettingsScreen) -> None:
    """Show the saved (or staged) value after a save, revert or re-entry."""
    try:
        control = screen.query_one(f"#{STREAM_STALL_INPUT_ID}", Input)
    except QueryError:
        return
    with control.prevent(Input.Changed):
        control.value = stream_stall_value(screen)
