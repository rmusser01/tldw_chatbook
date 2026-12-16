"""Settings Console Behavior audio notifications helpers and preview orchestration.

Kept in ``UI/Settings_Modules/`` and imported lazily by ``SettingsScreen`` so
neither this module nor ``Utils/audio_notifications.py`` inflates the Settings
route's pre-import payload budget (ADR-097 / ADR-383).
"""

from __future__ import annotations

import asyncio
import contextlib
import math
import threading
from threading import get_ident
from typing import TYPE_CHECKING, Any

from loguru import logger
from textual.containers import Horizontal
from textual.css.query import QueryError
from textual.widgets import Button, Checkbox, Collapsible, Input, Select, Static

from ...Utils.input_validation import escape_markup
from ...state.settings_config_models import SettingsCategoryId, SettingsDraft

if TYPE_CHECKING:
    from textual.app import ComposeResult

    from ...Utils.audio_notifications import ConsoleAudioNotificationSettings
    from ..Screens.settings_screen import SettingsScreen

AUDIO_NOTIFICATION_ENV_VAR = "TLDW_CONSOLE_AUDIO_NOTIFICATIONS"

CONSOLE_AUDIO_NOTIFICATION_KEYS = frozenset(
    {
        "audio_notifications.enabled",
        "audio_notifications.mode",
        "audio_notifications.focus_policy",
        "audio_notifications.volume",
        "audio_notifications.cooldown_seconds",
        "audio_notifications.suppress_during_speech",
        "audio_notifications.run_finished",
        "audio_notifications.run_failed",
        "audio_notifications.ask_user",
        "audio_notifications.needs_approval",
        "audio_notifications.custom_sound_path",
        "audio_notifications.custom_sound_run_finished",
        "audio_notifications.custom_sound_run_failed",
        "audio_notifications.custom_sound_ask_user",
        "audio_notifications.custom_sound_needs_approval",
    }
)

CONSOLE_AUDIO_NOTIFICATION_SAVE_ORDER = (
    "audio_notifications.enabled",
    "audio_notifications.mode",
    "audio_notifications.focus_policy",
    "audio_notifications.volume",
    "audio_notifications.cooldown_seconds",
    "audio_notifications.suppress_during_speech",
    "audio_notifications.run_finished",
    "audio_notifications.run_failed",
    "audio_notifications.ask_user",
    "audio_notifications.needs_approval",
    "audio_notifications.custom_sound_path",
    "audio_notifications.custom_sound_run_finished",
    "audio_notifications.custom_sound_run_failed",
    "audio_notifications.custom_sound_ask_user",
    "audio_notifications.custom_sound_needs_approval",
)

CONSOLE_AUDIO_NOTIFICATION_CUSTOM_PATH_FIELDS = (
    (
        "custom_sound_path",
        "Custom sound file",
        "settings-console-audio-notifications-custom-path",
    ),
    (
        "custom_sound_run_finished",
        "Turn finished custom sound",
        "settings-console-audio-notifications-custom-run-finished",
    ),
    (
        "custom_sound_run_failed",
        "Turn failed custom sound",
        "settings-console-audio-notifications-custom-run-failed",
    ),
    (
        "custom_sound_ask_user",
        "Agent question custom sound",
        "settings-console-audio-notifications-custom-ask-user",
    ),
    (
        "custom_sound_needs_approval",
        "Approval needed custom sound",
        "settings-console-audio-notifications-custom-needs-approval",
    ),
)

CONSOLE_AUDIO_NOTIFICATION_CUSTOM_PATH_KEY_BY_WIDGET_ID = {
    widget_id: key
    for key, _label, widget_id in CONSOLE_AUDIO_NOTIFICATION_CUSTOM_PATH_FIELDS
}

_CHECKBOX_WIDGET_KEY_BY_ID = {
    "settings-console-audio-notifications-enabled": "enabled",
    "settings-console-audio-notifications-suppress-speech": "suppress_during_speech",
    "settings-console-audio-notifications-run-finished": "run_finished",
    "settings-console-audio-notifications-run-failed": "run_failed",
    "settings-console-audio-notifications-ask-user": "ask_user",
    "settings-console-audio-notifications-needs-approval": "needs_approval",
}

CONSOLE_AUDIO_CUSTOM_FALLBACK_NOTE = (
    "Custom mode has no audio file configured; built-in chimes will be used as "
    "fallback until a file is configured."
)

_VOLUME_ERROR_MESSAGE = (
    "Audio notification volume must be an integer between 0 and 100."
)
_COOLDOWN_ERROR_MESSAGE = (
    "Audio notification cooldown must be a number between 0 and 30 seconds."
)


def loaded_console_audio_notifications(screen: SettingsScreen) -> dict[str, object]:
    """Return normalized ``[console.audio_notifications]`` config values (ignoring env)."""
    from ...Utils.audio_notifications import normalize_console_audio_notifications

    return normalize_console_audio_notifications(
        screen._console_settings().get("audio_notifications"),
        env={},
    ).to_config()


def console_audio_notification_value(screen: SettingsScreen, key: str) -> object:
    """Draft-first read backing Console audio-notification controls."""
    draft_key = f"audio_notifications.{key}"
    draft = screen._settings_drafts.get(SettingsCategoryId.CONSOLE_BEHAVIOR)
    if draft is not None and draft_key in draft.values:
        return draft.values[draft_key]
    return loaded_console_audio_notifications(screen).get(key)


def stage_console_audio_notification_value(
    screen: SettingsScreen, key: str, value: object
) -> None:
    """Stage one audio-notification field into the Console Behavior draft."""
    category = SettingsCategoryId.CONSOLE_BEHAVIOR
    draft = screen._settings_drafts.setdefault(
        category, SettingsDraft(category=category)
    )
    draft.set_value(
        f"audio_notifications.{key}",
        loaded_console_audio_notifications(screen).get(key),
        value,
    )
    if not draft.is_dirty:
        screen._settings_drafts.pop(category, None)


def console_audio_notifications_env_note_text() -> str:
    """Return escaped UI banner copy when ``TLDW_CONSOLE_AUDIO_NOTIFICATIONS`` overrides."""
    from ...Utils.audio_notifications import get_audio_notifications_env_override

    env_enabled, env_raw = get_audio_notifications_env_override()
    if env_enabled is None or env_raw is None:
        return ""
    return (
        f"Effective enabled state is overridden by "
        f"{AUDIO_NOTIFICATION_ENV_VAR}={escape_markup(env_raw)}."
    )


def format_audio_volume_percent(value: object) -> str:
    """Format a normalized ``[0.0, 1.0]`` volume (or invalid raw string) for UI display."""
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        numeric = float(value)
        if math.isfinite(numeric):
            return str(int(round(numeric * 100)))
    return "60"


def parse_audio_volume_percent_input(raw: str) -> float:
    """Parse an ASCII integer percentage string ``'0'..'100'`` into ``[0.0, 1.0]``."""
    if not isinstance(raw, str):
        raise ValueError(_VOLUME_ERROR_MESSAGE)
    cleaned = raw.strip()
    if not cleaned or not cleaned.isascii() or not cleaned.isdigit():
        raise ValueError(_VOLUME_ERROR_MESSAGE)
    pct = int(cleaned)
    if pct < 0 or pct > 100:
        raise ValueError(_VOLUME_ERROR_MESSAGE)
    return round(pct / 100.0, 2)


def normalise_console_audio_volume(value: object) -> float:
    """Normalize a staged volume (fractional ``[0.0, 1.0]`` number or ``'0'..'100'`` string)."""
    if isinstance(value, bool) or value is None:
        raise ValueError(_VOLUME_ERROR_MESSAGE)
    if isinstance(value, str):
        return parse_audio_volume_percent_input(value)
    if isinstance(value, (int, float)):
        numeric = float(value)
        if not math.isfinite(numeric) or numeric < 0.0 or numeric > 1.0:
            raise ValueError(_VOLUME_ERROR_MESSAGE)
        return round(numeric, 2)
    raise ValueError(_VOLUME_ERROR_MESSAGE)


def format_audio_cooldown_seconds(value: object) -> str:
    """Format a cooldown float (or invalid raw string) cleanly for UI display."""
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        numeric = float(value)
        if math.isfinite(numeric):
            return f"{round(numeric, 4):g}"
    return "1.5"


def normalise_console_audio_cooldown(value: object) -> float:
    """Normalize a cooldown number or string into ``[0.0, 30.0]`` seconds."""
    if isinstance(value, bool) or value is None:
        raise ValueError(_COOLDOWN_ERROR_MESSAGE)
    if isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            raise ValueError(_COOLDOWN_ERROR_MESSAGE)
        try:
            parsed = float(cleaned)
        except ValueError as exc:
            raise ValueError(_COOLDOWN_ERROR_MESSAGE) from exc
    elif isinstance(value, (int, float)):
        parsed = float(value)
    else:
        raise ValueError(_COOLDOWN_ERROR_MESSAGE)
    if not math.isfinite(parsed) or parsed < 0.0 or parsed > 30.0:
        raise ValueError(_COOLDOWN_ERROR_MESSAGE)
    return parsed


def sync_console_audio_custom_field_state(
    screen: SettingsScreen, mode: str
) -> None:
    """Dim (never hide) custom-path inputs when ``mode != 'custom'``."""
    custom_disabled = str(mode or "chime") != "custom"
    for _key, _label, widget_id in CONSOLE_AUDIO_NOTIFICATION_CUSTOM_PATH_FIELDS:
        try:
            screen.query_one(f"#{widget_id}", Input).disabled = custom_disabled
        except QueryError:
            pass


def build_console_audio_preview_settings(
    screen: SettingsScreen,
) -> ConsoleAudioNotificationSettings:
    """Validate & build preview settings from loaded config + unsaved draft."""
    from ...Utils.audio_notifications import normalize_console_audio_notifications

    merged = loaded_console_audio_notifications(screen)
    draft = screen._settings_drafts.get(SettingsCategoryId.CONSOLE_BEHAVIOR)
    if draft is not None:
        for key in CONSOLE_AUDIO_NOTIFICATION_SAVE_ORDER:
            if key in draft.values:
                merged[key.removeprefix("audio_notifications.")] = draft.values[key]
    volume = normalise_console_audio_volume(merged.get("volume"))
    cooldown = normalise_console_audio_cooldown(merged.get("cooldown_seconds"))
    merged["enabled"] = True
    merged["volume"] = volume
    merged["cooldown_seconds"] = cooldown
    return normalize_console_audio_notifications(merged, env={})


def _shutdown_preview_fallback_dispatcher(screen: SettingsScreen) -> None:
    """Shut down and clear any temporary Settings preview dispatcher."""
    fallback = getattr(
        screen, "_audio_notification_preview_fallback_dispatcher", None
    )
    if fallback is None:
        return
    screen._audio_notification_preview_fallback_dispatcher = None
    try:
        fallback.shutdown(timeout=1.0)
    except Exception:  # noqa: BLE001 -- shutdown must not block unmount/leave
        logger.debug("Settings audio fallback dispatcher shutdown failed.")


def _cancel_active_preview_event(screen: SettingsScreen) -> None:
    """Signal and clear any active audio preview cancellation event."""
    cancel_event = getattr(screen, "_audio_notification_preview_cancel_event", None)
    if cancel_event is not None:
        cancel_event.set()
        screen._audio_notification_preview_cancel_event = None


def cancel_audio_notification_preview(screen: SettingsScreen) -> None:
    """Cancel in-flight audio previews and tear down any fallback dispatcher."""
    from textual.message_pump import NoActiveAppError

    screen._audio_notification_preview_session += 1
    _cancel_active_preview_event(screen)
    try:
        screen.workers.cancel_group(screen, "settings_audio_preview")
    except (NoActiveAppError, RuntimeError):
        pass
    _shutdown_preview_fallback_dispatcher(screen)


def cancel_audio_preview_for_category_leave(
    screen: SettingsScreen, category_value: str
) -> None:
    """Cancel preview & fallback dispatcher when leaving Console Behavior."""
    if category_value != SettingsCategoryId.CONSOLE_BEHAVIOR.value:
        cancel_audio_notification_preview(screen)


def compose_console_audio_notifications(screen: SettingsScreen) -> ComposeResult:
    """Yield the Console Behavior Audio notifications settings section."""
    from ...Widgets.state_checkbox import StateCheckbox
    from ..Screens.settings_screen import SettingsResultLine

    yield Static("Audio notifications", classes="destination-section")
    audio_env_note = console_audio_notifications_env_note_text()
    audio_env_note_widget = Static(
        audio_env_note,
        id="settings-console-audio-notifications-env-note",
        classes="settings-status-row",
    )
    audio_env_note_widget.display = bool(audio_env_note)
    yield audio_env_note_widget
    yield StateCheckbox(
        "Enable audio notifications",
        value=bool(console_audio_notification_value(screen, "enabled")),
        id="settings-console-audio-notifications-enabled",
        tooltip=(
            "Play audible notifications for Console events. Off by default; "
            "replaces the legacy off-screen terminal bell while enabled."
        ),
    )
    audio_mode = str(console_audio_notification_value(screen, "mode") or "chime")
    with Horizontal(classes="settings-input-row settings-select-row"):
        yield Static("Sound mode", classes="settings-input-label")
        yield Select(
            [
                ("Built-in chime", "chime"),
                ("Terminal bell", "bell"),
                ("Custom audio file", "custom"),
            ],
            value=audio_mode,
            id="settings-console-audio-notifications-mode",
            classes="settings-compact-select",
            allow_blank=False,
            compact=True,
        )
    with Horizontal(classes="settings-input-row settings-select-row"):
        yield Static("When to play", classes="settings-input-label")
        yield Select(
            [
                ("When unfocused", "unfocused"),
                ("Always", "always"),
            ],
            value=str(
                console_audio_notification_value(screen, "focus_policy") or "unfocused"
            ),
            id="settings-console-audio-notifications-focus-policy",
            classes="settings-compact-select",
            allow_blank=False,
            compact=True,
            tooltip="Play only when another tab, screen, or window has focus, or always.",
        )
    with Horizontal(classes="settings-input-row"):
        yield Static("Volume (%)", classes="settings-input-label")
        yield Input(
            value=format_audio_volume_percent(
                console_audio_notification_value(screen, "volume")
            ),
            id="settings-console-audio-notifications-volume",
            classes="settings-compact-input",
            placeholder="60",
            restrict=r"^[0-9]*$",
            tooltip="Playback volume from 0 to 100%.",
        )
    with Horizontal(classes="settings-input-row"):
        yield Static("Cooldown (s)", classes="settings-input-label")
        yield Input(
            value=format_audio_cooldown_seconds(
                console_audio_notification_value(screen, "cooldown_seconds")
            ),
            id="settings-console-audio-notifications-cooldown",
            classes="settings-compact-input",
            placeholder="1.5",
            restrict=r"^[0-9]*\.?[0-9]*$",
            tooltip="Minimum seconds between notifications (0 to 30).",
        )
    yield StateCheckbox(
        "Suppress while speaking or dictating",
        value=bool(
            console_audio_notification_value(screen, "suppress_during_speech")
        ),
        id="settings-console-audio-notifications-suppress-speech",
        tooltip="Skip audio notifications while TTS speech or dictation is active.",
    )
    yield StateCheckbox(
        "Sound: turn finished",
        value=bool(console_audio_notification_value(screen, "run_finished")),
        id="settings-console-audio-notifications-run-finished",
        tooltip="Audio notification when a Console turn finishes.",
    )
    yield StateCheckbox(
        "Sound: turn failed",
        value=bool(console_audio_notification_value(screen, "run_failed")),
        id="settings-console-audio-notifications-run-failed",
        tooltip="Audio notification when a Console turn fails.",
    )
    yield StateCheckbox(
        "Sound: agent question",
        value=bool(console_audio_notification_value(screen, "ask_user")),
        id="settings-console-audio-notifications-ask-user",
        tooltip="Audio notification when an agent asks a question.",
    )
    yield StateCheckbox(
        "Sound: approval needed",
        value=bool(console_audio_notification_value(screen, "needs_approval")),
        id="settings-console-audio-notifications-needs-approval",
        tooltip="Audio notification when a tool call requires approval.",
    )
    custom_disabled = audio_mode != "custom"
    any_override_set = any(
        bool(str(console_audio_notification_value(screen, key) or "").strip())
        for key in (
            "custom_sound_run_finished",
            "custom_sound_run_failed",
            "custom_sound_ask_user",
            "custom_sound_needs_approval",
        )
    )
    with Horizontal(classes="settings-input-row"):
        yield Static("Custom sound file", classes="settings-input-label")
        yield Input(
            value=str(
                console_audio_notification_value(screen, "custom_sound_path") or ""
            ),
            id="settings-console-audio-notifications-custom-path",
            classes="settings-compact-input",
            placeholder="/path/to/chime.wav",
            disabled=custom_disabled,
            tooltip="Shared custom audio file (WAV, AIFF, FLAC, OGG, MP3, M4A).",
        )
    with Collapsible(
        title="Per-event custom sound overrides",
        id="settings-console-audio-notifications-custom-overrides",
        collapsed=not any_override_set,
    ):
        for label, key, widget_id in (
            (
                "Turn finished",
                "custom_sound_run_finished",
                "settings-console-audio-notifications-custom-run-finished",
            ),
            (
                "Turn failed",
                "custom_sound_run_failed",
                "settings-console-audio-notifications-custom-run-failed",
            ),
            (
                "Agent question",
                "custom_sound_ask_user",
                "settings-console-audio-notifications-custom-ask-user",
            ),
            (
                "Approval needed",
                "custom_sound_needs_approval",
                "settings-console-audio-notifications-custom-needs-approval",
            ),
        ):
            with Horizontal(classes="settings-input-row"):
                yield Static(label, classes="settings-input-label")
                yield Input(
                    value=str(console_audio_notification_value(screen, key) or ""),
                    id=widget_id,
                    classes="settings-compact-input",
                    placeholder="/path/to/chime.wav",
                    disabled=custom_disabled,
                )
    with Horizontal(classes="settings-input-row settings-select-row"):
        yield Static("Preview event", classes="settings-input-label")
        yield Select(
            [
                ("Turn finished", "run_finished"),
                ("Turn failed", "run_failed"),
                ("Agent question", "ask_user"),
                ("Approval needed", "needs_approval"),
            ],
            value=screen._audio_notification_preview_kind,
            id="settings-console-audio-notifications-test-kind",
            classes="settings-compact-select",
            allow_blank=False,
            compact=True,
        )
    with Horizontal(classes="settings-action-row"):
        yield Button(
            "Test sound",
            id="settings-console-audio-notifications-test",
            tooltip="Play a one-shot preview using the current unsaved settings.",
        )
    yield SettingsResultLine(
        screen._audio_notification_preview_result,
        id="settings-console-audio-notifications-test-result",
        classes="settings-status-row",
    )


def sync_console_audio_notifications(screen: SettingsScreen) -> None:
    """Synchronize Console audio notification controls without firing stage handlers."""
    screen._syncing_console_audio_notifications = True
    try:
        env_note = console_audio_notifications_env_note_text()
        try:
            env_note_widget = screen.query_one(
                "#settings-console-audio-notifications-env-note", Static
            )
            env_note_widget.update(env_note)
            env_note_widget.display = bool(env_note)
        except QueryError:
            pass
        for selector, key in (
            ("#settings-console-audio-notifications-enabled", "enabled"),
            (
                "#settings-console-audio-notifications-suppress-speech",
                "suppress_during_speech",
            ),
            ("#settings-console-audio-notifications-run-finished", "run_finished"),
            ("#settings-console-audio-notifications-run-failed", "run_failed"),
            ("#settings-console-audio-notifications-ask-user", "ask_user"),
            ("#settings-console-audio-notifications-needs-approval", "needs_approval"),
        ):
            try:
                checkbox = screen.query_one(selector, Checkbox)
                with checkbox.prevent(Checkbox.Changed):
                    checkbox.value = bool(console_audio_notification_value(screen, key))
            except QueryError:
                pass
        audio_mode = str(console_audio_notification_value(screen, "mode") or "chime")
        for selector, value in (
            ("#settings-console-audio-notifications-mode", audio_mode),
            (
                "#settings-console-audio-notifications-focus-policy",
                str(
                    console_audio_notification_value(screen, "focus_policy")
                    or "unfocused"
                ),
            ),
            (
                "#settings-console-audio-notifications-test-kind",
                screen._audio_notification_preview_kind or "run_finished",
            ),
        ):
            try:
                select = screen.query_one(selector, Select)
                with select.prevent(Select.Changed):
                    select.value = value
            except QueryError:
                pass
        try:
            vol_input = screen.query_one(
                "#settings-console-audio-notifications-volume", Input
            )
            with vol_input.prevent(Input.Changed):
                vol_input.value = format_audio_volume_percent(
                    console_audio_notification_value(screen, "volume")
                )
        except QueryError:
            pass
        try:
            cooldown_input = screen.query_one(
                "#settings-console-audio-notifications-cooldown", Input
            )
            with cooldown_input.prevent(Input.Changed):
                cooldown_input.value = format_audio_cooldown_seconds(
                    console_audio_notification_value(screen, "cooldown_seconds")
                )
        except QueryError:
            pass
        for field_key, _label, widget_id in CONSOLE_AUDIO_NOTIFICATION_CUSTOM_PATH_FIELDS:
            try:
                path_input = screen.query_one(f"#{widget_id}", Input)
                with path_input.prevent(Input.Changed):
                    path_input.value = str(
                        console_audio_notification_value(screen, field_key) or ""
                    )
            except QueryError:
                pass
        sync_console_audio_custom_field_state(screen, audio_mode)
        screen._set_static_text(
            "#settings-console-audio-notifications-test-result",
            screen._audio_notification_preview_result,
        )
    finally:
        screen._syncing_console_audio_notifications = False


def handle_audio_checkbox_changed(
    screen: SettingsScreen, event: Checkbox.Changed
) -> None:
    """Stage changes for any Console audio notification checkbox."""
    event.stop()
    if screen._syncing_console_audio_notifications:
        return
    widget_id = getattr(event.checkbox, "id", None)
    key = _CHECKBOX_WIDGET_KEY_BY_ID.get(widget_id) if isinstance(widget_id, str) else None
    if key is None:
        return
    stage_console_audio_notification_value(screen, key, bool(event.value))
    screen._mark_console_behavior_settings_staged()


def handle_audio_select_changed(screen: SettingsScreen, event: Select.Changed) -> None:
    """Handle mode, focus-policy, or preview-event Select changes."""
    event.stop()
    if screen._syncing_console_audio_notifications:
        return
    widget_id = getattr(event.select, "id", None)
    if widget_id == "settings-console-audio-notifications-test-kind":
        screen._audio_notification_preview_kind = str(event.value or "run_finished")
        return
    if widget_id == "settings-console-audio-notifications-mode":
        next_mode = str(event.value or "chime")
        stage_console_audio_notification_value(screen, "mode", next_mode)
        sync_console_audio_custom_field_state(screen, next_mode)
        screen._mark_console_behavior_settings_staged()
    elif widget_id == "settings-console-audio-notifications-focus-policy":
        stage_console_audio_notification_value(
            screen, "focus_policy", str(event.value or "unfocused")
        )
        screen._mark_console_behavior_settings_staged()


def handle_audio_input_changed(screen: SettingsScreen, event: Input.Changed) -> None:
    """Stage edits for volume, cooldown, and custom audio file inputs."""
    if screen._syncing_console_audio_notifications:
        return
    widget_id = getattr(event.input, "id", None)
    if not isinstance(widget_id, str):
        return
    raw = str(event.value)
    if widget_id == "settings-console-audio-notifications-volume":
        event.stop()
        loaded_volume = loaded_console_audio_notifications(screen).get("volume")
        if raw.strip() == format_audio_volume_percent(loaded_volume):
            staged: object = loaded_volume
        else:
            try:
                staged = parse_audio_volume_percent_input(raw)
            except ValueError:
                staged = raw
        stage_console_audio_notification_value(screen, "volume", staged)
        screen._mark_console_behavior_settings_staged()
        return
    if widget_id == "settings-console-audio-notifications-cooldown":
        event.stop()
        loaded_cooldown = loaded_console_audio_notifications(screen).get(
            "cooldown_seconds"
        )
        if raw.strip() == format_audio_cooldown_seconds(loaded_cooldown):
            staged = loaded_cooldown
        else:
            try:
                staged = normalise_console_audio_cooldown(raw)
            except ValueError:
                staged = raw
        stage_console_audio_notification_value(screen, "cooldown_seconds", staged)
        screen._mark_console_behavior_settings_staged()
        return
    key = CONSOLE_AUDIO_NOTIFICATION_CUSTOM_PATH_KEY_BY_WIDGET_ID.get(widget_id)
    if key is not None:
        event.stop()
        stage_console_audio_notification_value(screen, key, raw.strip())
        screen._mark_console_behavior_settings_staged()


def _resolve_console_runtime(screen: SettingsScreen, app_ref: Any) -> Any:
    for owner in (app_ref, screen.app_instance):
        if owner is None:
            continue
        try:
            runtime = owner.console_runtime
        except AttributeError:
            runtime = None
        if runtime is not None:
            return runtime
    return None


def handle_audio_test_pressed(
    screen: SettingsScreen, event: Button.Pressed
) -> None:
    """Validate draft settings and run an exclusive ``settings_audio_preview`` worker."""
    event.stop()
    try:
        kind_select = screen.query_one(
            "#settings-console-audio-notifications-test-kind", Select
        )
        event_kind = str(kind_select.value or "run_finished")
    except QueryError:
        event_kind = screen._audio_notification_preview_kind or "run_finished"
    screen._audio_notification_preview_kind = event_kind
    try:
        draft_settings = build_console_audio_preview_settings(screen)
    except ValueError as exc:
        safe_error = escape_markup(str(exc))
        screen._audio_notification_preview_result = safe_error
        screen._set_static_text(
            "#settings-console-audio-notifications-test-result",
            safe_error,
        )
        return

    _cancel_active_preview_event(screen)
    cancel_event = threading.Event()
    screen._audio_notification_preview_cancel_event = cancel_event
    screen._audio_notification_preview_session += 1
    session = screen._audio_notification_preview_session
    runner = screen._audio_notification_preview_runner
    app_ref = screen.app
    try:
        is_headless = bool(app_ref.is_headless) if app_ref is not None else False
    except AttributeError:
        is_headless = False
    try:
        ui_loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
    except RuntimeError:
        ui_loop = None
    dispatcher: Any | None = None
    if runner is None:
        runtime = _resolve_console_runtime(screen, app_ref)
        ensure_dispatcher = (
            getattr(runtime, "ensure_audio_notification_dispatcher", None)
            if runtime is not None
            else None
        )
        if callable(ensure_dispatcher):
            dispatcher = ensure_dispatcher()
        else:
            dispatcher = getattr(
                screen, "_audio_notification_preview_fallback_dispatcher", None
            )
            if dispatcher is None:
                from ...Utils.audio_notifications import (
                    ConsoleAudioNotificationDispatcher,
                )

                dispatcher = ConsoleAudioNotificationDispatcher()
                screen._audio_notification_preview_fallback_dispatcher = dispatcher

    def ui_safe_bell() -> None:
        if app_ref is None or cancel_event.is_set():
            return
        try:
            bell = app_ref.bell
        except AttributeError:
            return
        if not callable(bell):
            return

        def _guarded_bell() -> None:
            if (
                cancel_event.is_set()
                or session != screen._audio_notification_preview_session
                or not screen.is_attached
                or not screen.is_mounted
            ):
                return
            bell()

        try:
            app_thread_id = app_ref._thread_id
        except AttributeError:
            app_thread_id = None
        if isinstance(app_thread_id, int) and get_ident() == app_thread_id:
            _guarded_bell()
            return
        if ui_loop is not None and not ui_loop.is_closed():
            with contextlib.suppress(RuntimeError):
                ui_loop.call_soon_threadsafe(_guarded_bell)
            return
        try:
            call_from_thread = app_ref.call_from_thread
        except AttributeError:
            call_from_thread = None
        if callable(call_from_thread):
            call_from_thread(_guarded_bell)
        else:
            _guarded_bell()

    async def _run_preview() -> None:
        try:
            if runner is not None:
                result = await asyncio.to_thread(runner, event_kind, draft_settings)
            else:
                assert dispatcher is not None
                result = await asyncio.to_thread(
                    dispatcher.preview,
                    event_kind,
                    settings=draft_settings,
                    bell_callback=ui_safe_bell,
                    is_headless=is_headless,
                    cancel_event=cancel_event,
                )
        except asyncio.CancelledError:
            cancel_event.set()
            raise
        except Exception as exc:
            logger.debug(
                "Settings audio notification preview failed (error_type={}).",
                type(exc).__name__,
            )
            message = "Audio preview failed."
        else:
            message = str(getattr(result, "message", "") or "")
        finally:
            if (
                getattr(screen, "_audio_notification_preview_cancel_event", None)
                is cancel_event
            ):
                screen._audio_notification_preview_cancel_event = None
        if (
            cancel_event.is_set()
            or session != screen._audio_notification_preview_session
            or not screen.is_attached
            or not screen.is_mounted
        ):
            return
        safe_message = escape_markup(message)
        screen._audio_notification_preview_result = safe_message
        screen._set_static_text(
            "#settings-console-audio-notifications-test-result",
            safe_message,
        )

    screen.run_worker(
        _run_preview(),
        exclusive=True,
        group="settings_audio_preview",
    )


def prepare_console_audio_notifications_save(
    screen: SettingsScreen,
    dirty_values: dict[str, object],
) -> tuple[dict[str, object] | None, bool]:
    """Validate and prepare staged audio notification values for Console Behavior save.

    Returns:
        ``(validated_config_dict_or_none, audio_custom_fallback_note)``.

    Raises:
        ValueError: When volume, cooldown, or a configured custom sound file is invalid.
    """
    if not any(
        key.startswith("audio_notifications.")
        and key in CONSOLE_AUDIO_NOTIFICATION_KEYS
        for key in dirty_values
    ):
        return (None, False)

    from ...Utils.audio_notifications import (
        normalize_console_audio_notifications,
        validate_custom_sound_path,
    )

    merged = loaded_console_audio_notifications(screen)
    for key in CONSOLE_AUDIO_NOTIFICATION_SAVE_ORDER:
        if key in dirty_values:
            merged[key.removeprefix("audio_notifications.")] = dirty_values[key]
    merged["volume"] = normalise_console_audio_volume(merged.get("volume"))
    merged["cooldown_seconds"] = normalise_console_audio_cooldown(
        merged.get("cooldown_seconds")
    )
    for field_key, _label, _widget_id in CONSOLE_AUDIO_NOTIFICATION_CUSTOM_PATH_FIELDS:
        merged[field_key] = str(merged.get(field_key) or "").strip()

    audio_custom_fallback_note = False
    if str(merged.get("mode") or "") == "custom":
        for field_key, label, _widget_id in CONSOLE_AUDIO_NOTIFICATION_CUSTOM_PATH_FIELDS:
            raw_path = str(merged.get(field_key) or "")
            if raw_path:
                resolved, reason = validate_custom_sound_path(raw_path)
                if resolved is None:
                    raise ValueError(
                        f"{label}: "
                        f"{escape_markup(reason or 'Custom sound path is invalid.')}"
                    )
        audio_custom_fallback_note = not any(
            bool(merged.get(field_key))
            for field_key, _label, _widget_id in CONSOLE_AUDIO_NOTIFICATION_CUSTOM_PATH_FIELDS
        )

    validated = normalize_console_audio_notifications(merged, env={}).to_config()
    return (validated, audio_custom_fallback_note)
