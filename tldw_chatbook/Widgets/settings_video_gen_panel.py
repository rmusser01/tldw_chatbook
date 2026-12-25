"""Settings > Video Gen panel (task-3401.12, AC1/AC3).

Self-contained editor pattern mirroring ``settings_image_gen_panel.py``:
compose-only against the live ``VideoGenerationConfig`` + the raw
``[video_generation]`` section (via ``load_user_video_generation_table()``
for input values, ``effective_placeholder`` for placeholders -- the
set-vs-default blur rule is unchanged). Secrets are never echoed; the
source line reports where the effective secret came from. The screen owns
staging/saving (``settings-videogen-`` ids); this widget only renders.

The Diagnostics section (AC3) reports per-backend configured status, the
minimax key source, and playback-tool availability (ffmpeg/ffplay/yt-dlp)
-- generation's own binary-level health read.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.css.query import QueryError
from textual.widgets import Button, Checkbox, Collapsible, Input, Select, Static

from tldw_chatbook.UI.Settings_Modules.settings_video_gen_defaults import (
    BACKEND_IDS,
    BACKEND_LABELS,
    DEFAULT_BACKEND_SELECT_ID,
    FIELD_SCHEMA,
    RETENTION_CHOICES,
    RETENTION_SELECT_ID,
    VideoGenDraftValues,
    build_backend_rows,
    effective_placeholder,
    load_user_video_generation_table,
    playback_tool_rows,
)
from tldw_chatbook.Video_Generation.video_templates import (
    BUILTIN_VIDEO_TEMPLATES,
    get_all_video_templates,
)
from tldw_chatbook.Widgets.settings_image_gen_panel import switch_word, toggle_label
from tldw_chatbook.Widgets.state_checkbox import StateCheckbox

_GENERATION_DEFAULT_FIELDS: tuple[tuple[str, str], ...] = (
    ("retention_ttl_hours", "Retention TTL (hours)"),
    ("max_store_mb", "Store cap (MB)"),
)

_STREAM_HINT_TEXT = "Stream URLs play via /stream-video <url> in the Console"


def _key_source_line(key_source: str) -> str:
    """Map a raw ``key_source`` value to the display text (image-panel strings)."""
    if key_source == "config":
        return "local config key saved"
    if key_source.startswith("env:"):
        return f"env: {key_source.split(':', 1)[1]}"
    if key_source == "keyring":
        return "keyring"
    if key_source == "checking":
        return "checking…"
    return "missing"


def _secret_placeholder(key_source: str) -> str:
    if key_source == "config":
        return "Local config key saved; paste a replacement to change it"
    return "Paste a key/token to save locally in config"


def _advanced_keys_hint(backend_id: str) -> str:
    return (
        f"Advanced keys for {BACKEND_LABELS[backend_id]} live in config.toml -> "
        f"[video_generation.{backend_id}] (not editable here)."
    )


def _template_count_line() -> str:
    all_templates = get_all_video_templates()
    builtin_count = len(BUILTIN_VIDEO_TEMPLATES)
    user_count = max(len(all_templates) - builtin_count, 0)
    return (
        f"{builtin_count} built-in + {user_count} user styles · "
        "/generate-video @<style> · user styles via [video_generation.styles.<id>]"
    )


class VideoGenSettingsPanel(Vertical):
    """Browse + edit Video Gen backend defaults. Title is rendered by the screen."""

    def __init__(
        self,
        *args: Any,
        overlay: Mapping[str, Any] | None = None,
        config: Any = None,
        cleared_key_sources: Mapping[str, str] | None = None,
        **kwargs: Any,
    ) -> None:
        """Create the panel.

        Args:
            *args: Positional arguments forwarded to ``Vertical``.
            overlay: The screen's staged, unsaved values (empty means render
                straight from disk).
            config: The effective ``VideoGenerationConfig``, loaded off the UI
                thread by the screen. ``None`` composes only a pending
                "Loading..." line until the screen supplies it.
            cleared_key_sources: Backend id to the key source that applies
                once its locally saved secret is cleared, for each
                ``cleared::`` overlay key. A missing entry renders as
                "checking...".
            **kwargs: Keyword arguments forwarded to ``Vertical``.
        """
        super().__init__(*args, **kwargs)
        # TASK-32926: the effective config resolves backend secrets through
        # the OS keyring (seconds on Linux), so the screen loads it -- and
        # the after-Clear key sources for ``cleared::`` overlay keys -- on a
        # worker and hands them in. ``None`` renders a pending placeholder.
        self.config: Any = config
        self.cleared_key_sources: Mapping[str, str] = cleared_key_sources or {}
        # Mirror of the image panel's overlay contract: the screen's staged
        # (unsaved) values, keyed like the draft ("" for nothing staged).
        self.overlay: Mapping[str, Any] = overlay or {}

    def compose(self) -> ComposeResult:
        if self.config is None:
            yield Static(
                "Loading Video Gen settings…",
                id="settings-videogen-loading",
                classes="settings-videogen-hint",
            )
            return
        cfg = self.config
        raw_top: Mapping = load_user_video_generation_table()
        rows = build_backend_rows(cfg)
        overlay = self.overlay

        effective_default_backend = overlay.get("default_backend", cfg.default_backend)
        selected_backend = (
            effective_default_backend
            if effective_default_backend in BACKEND_IDS
            else BACKEND_IDS[0]
        )
        overlay_enabled_backends = overlay.get("enabled_backends")

        yield Static("Backends", classes="destination-section")
        with Horizontal(classes="settings-input-row settings-select-row"):
            yield Static("Default backend", classes="settings-input-label")
            yield Select(
                [
                    (BACKEND_LABELS[backend_id], backend_id)
                    for backend_id in BACKEND_IDS
                ],
                value=(
                    effective_default_backend
                    if effective_default_backend in BACKEND_IDS
                    else Select.NULL
                ),
                id=DEFAULT_BACKEND_SELECT_ID,
                classes="settings-compact-select",
                allow_blank=True,
                compact=True,
            )
        for row in rows:
            is_enabled = (
                row.backend_id in overlay_enabled_backends
                if overlay_enabled_backends is not None
                else row.enabled
            )
            with Horizontal(
                id=f"settings-videogen-backend-{row.backend_id}",
                classes="settings-imagegen-backend-row",
            ):
                yield Static(
                    row.label,
                    classes="settings-input-label settings-imagegen-backend-label",
                )
                status_text = (
                    "Local (unverified)"
                    if row.backend_id == "comfyui" and row.configured
                    else ("Configured" if row.configured else "Not configured")
                )
                yield Static(
                    status_text,
                    id=f"settings-videogen-status-{row.backend_id}",
                    classes="settings-imagegen-badge",
                )
                yield StateCheckbox(
                    switch_word(is_enabled),
                    value=is_enabled,
                    id=f"settings-videogen-enabled-{row.backend_id}",
                    tooltip="Whether this backend participates in generation.",
                )
                yield Static(
                    "★ Default" if row.backend_id == selected_backend else "",
                    id=f"settings-videogen-default-marker-{row.backend_id}",
                    classes="settings-imagegen-default-marker",
                )
                yield Button(
                    "Test",
                    id=f"settings-videogen-test-{row.backend_id}",
                )

        yield Static("Backend settings", classes="destination-section")
        with VerticalScroll(id="settings-videogen-editor"):
            for row in rows:
                backend_id = row.backend_id
                raw_backend: Mapping = raw_top.get(backend_id) or {}
                with Collapsible(
                    title=BACKEND_LABELS[backend_id],
                    collapsed=(backend_id != selected_backend),
                    id=f"settings-videogen-editor-{backend_id}",
                ):
                    for spec in FIELD_SCHEMA[backend_id]:
                        field_overlay_key = f"field::{backend_id}::{spec.toml_key}"
                        if spec.kind == "secret":
                            cleared_key = f"cleared::{backend_id}::{spec.toml_key}"
                            key_source = (
                                self.cleared_key_sources.get(backend_id, "checking")
                                if cleared_key in overlay
                                else row.key_source
                            )
                        if spec.kind == "bool":
                            with Horizontal(classes="settings-input-row"):
                                yield StateCheckbox(
                                    toggle_label(
                                        spec.label,
                                        bool(
                                            overlay.get(
                                                field_overlay_key,
                                                raw_backend.get(spec.toml_key, False),
                                            )
                                        ),
                                    ),
                                    value=bool(
                                        overlay.get(
                                            field_overlay_key,
                                            raw_backend.get(spec.toml_key, False),
                                        )
                                    ),
                                    id=f"settings-videogen-field-{backend_id}-{spec.toml_key}",
                                    tooltip=(
                                        "Allow uploading locally generated images to this "
                                        "cloud backend as i2v first frames (privacy gate)."
                                    ),
                                )
                            continue
                        row_classes = (
                            "settings-imagegen-secret-row"
                            if spec.kind == "secret"
                            else "settings-input-row"
                        )
                        with Horizontal(classes=row_classes):
                            yield Static(spec.label, classes="settings-input-label")
                            if spec.kind == "secret":
                                yield Input(
                                    value=str(overlay.get(field_overlay_key, "")),
                                    id=f"settings-videogen-field-{backend_id}-{spec.toml_key}",
                                    classes="settings-compact-input",
                                    placeholder=_secret_placeholder(key_source),
                                    password=True,
                                )
                                yield Button(
                                    "Clear",
                                    id=f"settings-videogen-clear-{backend_id}-{spec.toml_key}",
                                    classes="settings-imagegen-clear-button",
                                    tooltip=(
                                        "Clears the locally saved key -- "
                                        "env/keyring sources still apply."
                                    ),
                                )
                            else:
                                raw_value = raw_backend.get(spec.toml_key)
                                default_value = (
                                    "" if raw_value is None else str(raw_value)
                                )
                                yield Input(
                                    value=str(
                                        overlay.get(field_overlay_key, default_value)
                                    ),
                                    id=f"settings-videogen-field-{backend_id}-{spec.toml_key}",
                                    classes="settings-compact-input",
                                    placeholder=effective_placeholder(
                                        cfg, backend_id, spec.toml_key
                                    ),
                                )
                        if spec.kind == "secret":
                            yield Static(
                                _key_source_line(key_source),
                                id=f"settings-videogen-key-source-{backend_id}",
                                classes="settings-imagegen-hint settings-imagegen-key-source",
                            )
                    yield Static(
                        _advanced_keys_hint(backend_id),
                        id=f"settings-videogen-advanced-hint-{backend_id}",
                        classes="settings-imagegen-hint",
                    )

        yield Static("Generation defaults", classes="destination-section")
        with Horizontal(classes="settings-input-row settings-select-row"):
            yield Static("Retention", classes="settings-input-label")
            retention_value = str(overlay.get("retention", cfg.retention))
            yield Select(
                [
                    ("session (wipe on app start)", "session"),
                    ("ttl (keep N hours)", "ttl"),
                ],
                value=(
                    retention_value
                    if retention_value in RETENTION_CHOICES
                    else RETENTION_CHOICES[0]
                ),
                id=RETENTION_SELECT_ID,
                classes="settings-compact-select",
                allow_blank=False,
                compact=True,
            )
        yield StateCheckbox(
            toggle_label(
                "Confirm cost before paid generation",
                bool(
                    overlay.get(
                        "confirm_cost_estimate", bool(cfg.confirm_cost_estimate)
                    )
                ),
            ),
            value=bool(
                overlay.get("confirm_cost_estimate", bool(cfg.confirm_cost_estimate))
            ),
            id="settings-videogen-confirm_cost_estimate",
            tooltip="Ask before spending on a paid (cloud) video generation.",
        )
        for key, label in _GENERATION_DEFAULT_FIELDS:
            with Horizontal(classes="settings-input-row"):
                yield Static(label, classes="settings-input-label")
                raw_value = raw_top.get(key)
                default_value = "" if raw_value is None else str(raw_value)
                yield Input(
                    value=str(overlay.get(key, default_value)),
                    id=f"settings-videogen-{key}",
                    classes="settings-compact-input",
                    placeholder=str(getattr(cfg, key)),
                )

        yield Static("Style templates", classes="destination-section")
        yield Static(
            _template_count_line(),
            id="settings-videogen-template-count",
            classes="settings-imagegen-hint",
        )
        yield Static(
            _STREAM_HINT_TEXT,
            id="settings-videogen-stream-hint",
            classes="settings-imagegen-hint",
        )

        yield Static("Diagnostics", classes="destination-section")
        for row in rows:
            yield Static(
                f"{row.label}: {'configured' if row.configured else 'not configured'}"
                + (
                    f" · key: {_key_source_line(row.key_source)}"
                    if row.backend_id == "minimax"
                    else ""
                ),
                id=f"settings-videogen-diag-{row.backend_id}",
                classes="settings-imagegen-hint",
            )
        for tool, found in playback_tool_rows():
            yield Static(
                f"{tool}: {'found' if found else 'MISSING (playback/streaming degraded)'}",
                id=f"settings-videogen-diag-tool-{tool}",
                classes=(
                    "settings-imagegen-hint"
                    if found
                    else "settings-imagegen-hint settings-imagegen-key-source"
                ),
            )

        with Horizontal(classes="settings-action-row"):
            yield Button("Save", id="settings-videogen-save", disabled=not overlay)
            yield Button("Revert", id="settings-videogen-revert", disabled=not overlay)
        yield Static(
            "",
            id="settings-videogen-save-result",
            classes="settings-imagegen-hint",
        )


def _draft_values_for_save(panel, values) -> VideoGenDraftValues:
    backend_fields: dict = {}
    cleared_fields: dict[str, list[str]] = {}
    for key, value in values.items():
        if key.startswith("field::"):
            _prefix, backend_id, toml_key = key.split("::", 2)
            backend_fields.setdefault(backend_id, {})[toml_key] = value
        elif key.startswith("cleared::"):
            _prefix, backend_id, toml_key = key.split("::", 2)
            cleared_fields.setdefault(backend_id, []).append(toml_key)

    # Checkbox/Select values are ALWAYS read live (no blank ambiguity --
    # the image block's rule), so an untouched toggle still lands.
    enabled_backends = [
        backend_id
        for backend_id in BACKEND_IDS
        if panel.query_one(f"#settings-videogen-enabled-{backend_id}", Checkbox).value
    ]
    default_backend_widget_value = panel.query_one(
        "#settings-videogen-default_backend", Select
    ).value
    default_backend = (
        default_backend_widget_value
        if isinstance(default_backend_widget_value, str)
        else None
    )
    retention_widget_value = panel.query_one(
        "#settings-videogen-retention", Select
    ).value
    retention = (
        retention_widget_value if isinstance(retention_widget_value, str) else None
    )
    confirm_cost_estimate = bool(
        panel.query_one("#settings-videogen-confirm_cost_estimate", Checkbox).value
    )
    # bool-kind backend fields (e.g. minimax allow_uploads) read live too.
    for backend_id in BACKEND_IDS:
        for spec in FIELD_SCHEMA.get(backend_id, ()):
            if spec.kind != "bool":
                continue
            try:
                value = panel.query_one(
                    f"#settings-videogen-field-{backend_id}-{spec.toml_key}",
                    Checkbox,
                ).value
            except QueryError:
                continue
            backend_fields.setdefault(backend_id, {})[spec.toml_key] = bool(value)

    return VideoGenDraftValues(
        default_backend=default_backend,
        enabled_backends=enabled_backends,
        retention=retention,
        retention_ttl_hours=values.get("retention_ttl_hours"),
        max_store_mb=values.get("max_store_mb"),
        confirm_cost_estimate=confirm_cost_estimate,
        backend_fields=backend_fields,
        cleared_fields=cleared_fields,
    )
