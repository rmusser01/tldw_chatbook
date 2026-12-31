"""Image Gen and Video Gen Settings save/revert dispatch and Video Gen probe helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING

from loguru import logger
from textual.css.query import QueryError
from textual.widgets import Button, Input, Static

from ...state.settings_config_models import SettingsCategoryId
from ...Video_Generation.config import get_video_generation_config
from .settings_video_gen_defaults import (
    BACKEND_IDS as VIDEO_GEN_BACKEND_IDS,
    FIELD_SCHEMA as VIDEO_GEN_FIELD_SCHEMA,
    effective_placeholder as video_gen_effective_placeholder,
    effective_secret_value as video_gen_effective_secret_value,
    probe_backend as video_gen_probe_backend,
)

if TYPE_CHECKING:
    from ...Widgets.settings_video_gen_panel import VideoGenSettingsPanel
    from ..Screens.settings_screen import SettingsScreen

MEDIA_GEN_CATEGORIES: frozenset[SettingsCategoryId] = frozenset(
    {
        SettingsCategoryId.IMAGE_GENERATION,
        SettingsCategoryId.VIDEO_GENERATION,
    }
)


def is_media_gen_category(category: SettingsCategoryId) -> bool:
    """Return True when ``category`` is Image Gen or Video Gen."""
    return category in MEDIA_GEN_CATEGORIES


def try_save_media_gen_category(
    screen: SettingsScreen, category: SettingsCategoryId
) -> bool:
    """Dispatch Settings ``s`` save for Image Gen or Video Gen categories."""
    if category not in MEDIA_GEN_CATEGORIES:
        return False
    if not screen._category_has_unsaved_changes(category):
        screen.app.notify("No Settings changes to save.", severity="information")
        return True
    if category is SettingsCategoryId.IMAGE_GENERATION:
        screen._handle_image_gen_save()
    else:
        screen._handle_video_gen_save()
    return True


def try_revert_media_gen_category(
    screen: SettingsScreen, category: SettingsCategoryId
) -> bool:
    """Dispatch Settings ``r`` revert for Image Gen or Video Gen categories."""
    if category not in MEDIA_GEN_CATEGORIES:
        return False
    if not screen._category_has_unsaved_changes(category):
        screen.app.notify("No Settings changes to revert.", severity="information")
        return True
    if category is SettingsCategoryId.IMAGE_GENERATION:
        screen.run_worker(screen._handle_image_gen_revert(), exclusive=False)
    else:
        screen.run_worker(screen._handle_video_gen_revert(), exclusive=False)
    return True


def video_gen_test_form_values(
    panel: VideoGenSettingsPanel, backend_id: str
) -> dict[str, str]:
    """Read current non-secret form values for a Video Gen backend probe."""
    form_values: dict[str, str] = {}
    for spec in VIDEO_GEN_FIELD_SCHEMA[backend_id]:
        if spec.kind in ("secret", "bool"):
            continue
        try:
            current = panel.query_one(
                f"#settings-videogen-field-{backend_id}-{spec.toml_key}", Input
            ).value.strip()
        except QueryError:
            current = ""
        form_values[spec.toml_key] = current
    return form_values


def video_gen_test_secret(
    panel: VideoGenSettingsPanel, backend_id: str
) -> str | None:
    """Read any pasted secret field value for a Video Gen backend probe."""
    secret_spec = next(
        (
            spec
            for spec in VIDEO_GEN_FIELD_SCHEMA[backend_id]
            if spec.kind == "secret"
        ),
        None,
    )
    if secret_spec is None:
        return None
    try:
        return panel.query_one(
            f"#settings-videogen-field-{backend_id}-{secret_spec.toml_key}", Input
        ).value.strip()
    except QueryError:
        return ""


def video_gen_set_test_buttons_disabled(
    screen: SettingsScreen, disabled: bool
) -> None:
    """Toggle all Video Gen per-backend Test buttons while a probe runs."""
    for backend_id in VIDEO_GEN_BACKEND_IDS:
        try:
            screen.query_one(
                f"#settings-videogen-test-{backend_id}", Button
            ).disabled = disabled
        except QueryError:
            continue


def handle_video_gen_test(
    screen: SettingsScreen, backend_id: str, panel_cls: type
) -> None:
    """Start a bounded Video Gen reachability probe from the current form."""
    if screen._video_gen_probe_in_flight:
        return
    try:
        panel = screen.query_one("#settings-videogen-panel", panel_cls)
    except QueryError:
        return
    form_values = video_gen_test_form_values(panel, backend_id)
    secret = video_gen_test_secret(panel, backend_id)
    screen._video_gen_probe_in_flight = True
    video_gen_set_test_buttons_disabled(screen, True)
    screen._video_gen_probe_worker(
        backend_id, form_values, secret, screen._video_gen_probe_session
    )


def run_video_gen_probe(
    backend_id: str, form_values: dict[str, str], secret: str | None
) -> str:
    """Execute one Video Gen probe off the UI thread and return its status badge."""
    badge = "Unreachable: probe error"
    try:
        cfg = get_video_generation_config(reload=True)
        resolved_values = {
            key: value or video_gen_effective_placeholder(cfg, backend_id, key)
            for key, value in form_values.items()
        }
        resolved_secret = (
            video_gen_effective_secret_value(cfg, backend_id)
            if secret == ""
            else secret
        )
        badge = video_gen_probe_backend(backend_id, resolved_values, resolved_secret).badge
    except Exception as exc:  # noqa: BLE001 - any escape must degrade safely
        logger.debug(
            f"Video Gen probe for {backend_id!r} raised {type(exc).__name__}"
        )
    return badge


def apply_video_gen_probe_result(
    screen: SettingsScreen, backend_id: str, badge: str, session: int
) -> None:
    """Apply a Video Gen probe badge if its panel session is still current."""
    if session != screen._video_gen_probe_session:
        return
    screen._video_gen_probe_in_flight = False
    video_gen_set_test_buttons_disabled(screen, False)
    try:
        screen.query_one(f"#settings-videogen-status-{backend_id}", Static).update(
            badge
        )
    except QueryError:
        pass
