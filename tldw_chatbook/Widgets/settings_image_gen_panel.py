"""Settings > Image Gen panel (tasks 4-5 of the Settings > Image Gen plan).

Self-contained editor pattern (mirrors ``InternalPromptsPanel`` /
``SettingsThemeEditor``): owns its own compose against the live
``ImageGenerationConfig`` + the raw ``[image_generation]`` config section.
The screen composes this widget with a single line (see the
``IMAGE_GENERATION`` branch in ``settings_screen.py``'s
``_render_detail_pane``), keeping the 13k-line monolith's diff to a single
import + one compose branch. All Input.Changed/Select.Changed/
Checkbox.Changed/Button.Pressed handling lives in ``settings_screen.py``
(the sibling-category idiom: the SCREEN owns staging into
``self._settings_drafts[IMAGE_GENERATION]``, not the widget) -- this module
stays a thin, mostly-declarative compose().

Values come from ``load_user_image_generation_table()`` (the USER'S OWN
unmerged config-file value when set, ``effective_placeholder`` when unset),
NOT ``SettingsConfigAdapter().load()``'s config -- the adapter's config is
deep-merged with ``config.py``'s bundled default template, which bakes a
literal value into nearly every backend field; reading it directly would
make a field the user never touched look "set" instead of showing its
placeholder (see that helper's docstring for the full set-vs-default-blur
story). Secrets are never echoed -- the input is always empty (or the
user's own not-yet-saved paste this session, via ``overlay``); a source
line next to it reports where the *effective* secret came from
(``ImageGenBackendRow.key_source``, or the screen-supplied
``cleared_key_sources`` -- ``key_source_after_clear()`` resolved off the UI
thread -- when the field was cleared this session), reusing the exact three/four display
strings the design spec pins: ``"env: <VAR>"``, ``"local config key
saved"``, ``"keyring"``, ``"missing"``. SwarmUI's ``swarm_token`` is
optional for local installs, so its ``"missing"`` state renders with a
neutral (non-warning) CSS class per ``ImageGenBackendRow.secret_optional``
-- the text itself is unchanged, only the styling differs.

``overlay`` (task 5): a flat ``dict[str, Any]`` mirroring
``self._settings_drafts[IMAGE_GENERATION].values`` on the screen --
present only while the category has unsaved edits (empty/absent means
"nothing staged, render straight from disk"). Lets a category-switch
recompose show the user's still-unsaved typing back rather than silently
reverting it. Keys: ``"default_backend"``, ``"enabled_backends"``,
``"context_llm_enabled"``, the four generation-default scalar keys, and
``"field::<backend_id>::<toml_key>"`` / ``"cleared::<backend_id>::<toml_key>"``
per edited/cleared backend field -- see ``settings_screen.py``'s
``_image_gen_stage`` and ``_image_gen_draft_values_for_save``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Button, Checkbox, Collapsible, Input, Select, Static

from tldw_chatbook.Media_Creation.generation_templates import (
    BUILTIN_TEMPLATES,
    get_all_templates,
)
from tldw_chatbook.UI.Settings_Modules.settings_image_gen_defaults import (
    BACKEND_IDS,
    BACKEND_LABELS,
    FIELD_SCHEMA,
    ImageGenBackendRow,
    ImageGenDraftValues,
    build_backend_rows,
    effective_placeholder,
    load_user_image_generation_table,
)
from tldw_chatbook.Widgets.state_checkbox import StateCheckbox

# Generation-defaults scalar fields, in display order. `context_llm_enabled`
# is rendered separately as a Checkbox (booleans have no placeholder analog).
_GENERATION_DEFAULT_FIELDS: tuple[tuple[str, str], ...] = (
    ("default_batch", "Default batch"),
    ("max_variants_per_message", "Max variants / message"),
    ("context_llm_turns", "Context LLM turns"),
    ("context_llm_timeout_seconds", "Context LLM timeout (s)"),
)

_DEMO_HINT_TEXT = (
    "Test a generation end-to-end: command palette → Image Gen (dev)"
)


def _key_source_line(key_source: str) -> str:
    """Map a raw ``key_source`` value to the design spec's exact display text.

    One of ``"env: <VAR>"``, ``"local config key saved"``, ``"keyring"``, or
    ``"missing"`` -- never the raw ``"env:<VAR>"``/``"config"`` loader
    spelling verbatim.
    """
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
    """Providers & Models convention: placeholder communicates saved-state.

    A masked secret input is never pre-filled with the saved value -- the
    placeholder says whether pasting will replace an existing local key or
    create a new one.
    """
    if key_source == "config":
        return "Local config key saved; paste a replacement to change it"
    return "Paste a key/token to save locally in config"


def _advanced_keys_hint(backend_id: str) -> str:
    return (
        f"Advanced keys for {BACKEND_LABELS[backend_id]} live in config.toml -> "
        f"[image_generation.{backend_id}] (not editable here)."
    )


def _template_count_line() -> str:
    all_templates = get_all_templates(reload=True)
    builtin_count = len(BUILTIN_TEMPLATES)
    user_count = max(len(all_templates) - builtin_count, 0)
    return (
        f"{builtin_count} built-in + {user_count} user templates · manage via "
        "[image_generation.styles.<id>] or <user_data_dir>/image_generation_styles/ "
        "(editing UI planned)"
    )


def switch_word(value: bool) -> str:
    """Bare On/Off state word for width-constrained toggle rows (task-1561)."""
    return "On" if value else "Off"


def toggle_label(name: str, value: bool) -> str:
    """Checkbox label that carries the state in TEXT too (task-1561), so the
    row reads without the glyph."""
    return f"{name}: on" if value else f"{name}: off"


class ImageGenSettingsPanel(Vertical):
    """Browse + edit Image Gen backend defaults. Title is rendered by the screen."""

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
            config: The effective ``ImageGenerationConfig``, loaded off the UI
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
        # See module docstring's "overlay" section. Mutable so a caller can
        # update it in place before calling `recompose()` (e.g. clearing it
        # to `{}` right after a successful save/revert).
        self.overlay: Mapping[str, Any] = overlay or {}

    def compose(self) -> ComposeResult:
        if self.config is None:
            yield Static(
                "Loading Image Gen settings…",
                id="settings-imagegen-loading",
                classes="settings-imagegen-hint",
            )
            return
        cfg = self.config
        # Display-only, UNMERGED with config.py's baked default template --
        # see load_user_image_generation_table()'s docstring. Using the
        # merged SettingsConfigAdapter().load() config here would make an
        # untouched field (e.g. openrouter's default_model) render as a
        # VALUE instead of a placeholder.
        raw_top: Mapping = load_user_image_generation_table()
        rows = build_backend_rows(cfg)
        rows_by_id: dict[str, ImageGenBackendRow] = {
            row.backend_id: row for row in rows
        }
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
                id="settings-imagegen-default_backend",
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
                id=f"settings-imagegen-backend-{row.backend_id}",
                classes="settings-imagegen-backend-row",
            ):
                yield Static(
                    row.label,
                    classes="settings-input-label settings-imagegen-backend-label",
                )
                yield Static(
                    "Configured" if row.configured else "Not configured",
                    id=f"settings-imagegen-status-{row.backend_id}",
                    classes="settings-imagegen-badge",
                )
                yield StateCheckbox(
                    switch_word(is_enabled),
                    value=is_enabled,
                    id=f"settings-imagegen-enabled-{row.backend_id}",
                    tooltip="Whether this backend participates in generation.",
                )
                yield Static(
                    "★ Default" if row.backend_id == selected_backend else "",
                    id=f"settings-imagegen-default-marker-{row.backend_id}",
                    classes="settings-imagegen-default-marker",
                )
                yield Button(
                    "Test",
                    id=f"settings-imagegen-test-{row.backend_id}",
                )

        yield Static("Backend settings", classes="destination-section")
        with VerticalScroll(id="settings-imagegen-editor"):
            for backend_id in BACKEND_IDS:
                row = rows_by_id[backend_id]
                raw_backend: Mapping = raw_top.get(backend_id) or {}
                with Collapsible(
                    title=BACKEND_LABELS[backend_id],
                    collapsed=(backend_id != selected_backend),
                    id=f"settings-imagegen-editor-{backend_id}",
                ):
                    if backend_id == "comfyui":
                        yield Static(
                            "ComfyUI sends the source image and instruction to the configured "
                            "server. ComfyUI retains inputs and saved outputs according to the "
                            "server operator's policy.",
                            id="settings-imagegen-comfyui-disclosure",
                            classes="settings-imagegen-hint",
                        )
                    for spec in FIELD_SCHEMA[backend_id]:
                        field_overlay_key = f"field::{backend_id}::{spec.toml_key}"
                        if spec.kind == "secret":
                            cleared_key = f"cleared::{backend_id}::{spec.toml_key}"
                            key_source = (
                                self.cleared_key_sources.get(backend_id, "checking")
                                if cleared_key in overlay
                                else row.key_source
                            )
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
                                    id=f"settings-imagegen-field-{backend_id}-{spec.toml_key}",
                                    classes="settings-compact-input",
                                    placeholder=_secret_placeholder(key_source),
                                    password=True,
                                )
                                yield Button(
                                    "Clear",
                                    id=f"settings-imagegen-clear-{backend_id}-{spec.toml_key}",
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
                                    id=f"settings-imagegen-field-{backend_id}-{spec.toml_key}",
                                    classes="settings-compact-input",
                                    placeholder=effective_placeholder(
                                        cfg, backend_id, spec.toml_key
                                    ),
                                )
                        if spec.kind == "secret":
                            source_classes = (
                                "settings-imagegen-hint settings-imagegen-key-source"
                            )
                            if row.secret_optional and key_source == "missing":
                                source_classes += (
                                    " settings-imagegen-key-source-neutral"
                                )
                            yield Static(
                                _key_source_line(key_source),
                                id=f"settings-imagegen-key-source-{backend_id}",
                                classes=source_classes,
                            )
                        if (
                            backend_id == "openrouter"
                            and spec.toml_key == "default_model"
                        ):
                            yield Static(
                                "env OPENROUTER_IMAGE_MODEL overrides this",
                                classes="settings-imagegen-hint",
                            )
                    yield Static(
                        _advanced_keys_hint(backend_id),
                        id=f"settings-imagegen-advanced-hint-{backend_id}",
                        classes="settings-imagegen-hint",
                    )

        yield Static("Generation defaults", classes="destination-section")
        yield StateCheckbox(
            toggle_label(
                "Context LLM",
                bool(overlay.get("context_llm_enabled", bool(cfg.context_llm_enabled))),
            ),
            value=overlay.get("context_llm_enabled", bool(cfg.context_llm_enabled)),
            id="settings-imagegen-context_llm_enabled",
            tooltip=(
                "Whether the LLM-composed context prompt is attempted before "
                "falling back to the keyword extractor."
            ),
        )
        for key, label in _GENERATION_DEFAULT_FIELDS:
            with Horizontal(classes="settings-input-row"):
                yield Static(label, classes="settings-input-label")
                raw_value = raw_top.get(key)
                default_value = "" if raw_value is None else str(raw_value)
                yield Input(
                    value=str(overlay.get(key, default_value)),
                    id=f"settings-imagegen-{key}",
                    classes="settings-compact-input",
                    placeholder=str(getattr(cfg, key)),
                )

        yield Static("Style templates", classes="destination-section")
        yield Static(
            _template_count_line(),
            id="settings-imagegen-template-count",
            classes="settings-imagegen-hint",
        )
        yield Static(
            _DEMO_HINT_TEXT,
            id="settings-imagegen-demo-hint",
            classes="settings-imagegen-hint",
        )

        with Horizontal(classes="settings-action-row"):
            yield Button("Save", id="settings-imagegen-save", disabled=not overlay)
            yield Button("Revert", id="settings-imagegen-revert", disabled=not overlay)
        yield Static(
            "",
            id="settings-imagegen-save-result",
            classes="settings-imagegen-hint",
        )


def _draft_values_for_save(panel, values) -> ImageGenDraftValues:
    backend_fields: dict[str, dict[str, str]] = {}
    cleared_fields: dict[str, list[str]] = {}
    for key, value in values.items():
        if key.startswith("field::"):
            _prefix, backend_id, toml_key = key.split("::", 2)
            backend_fields.setdefault(backend_id, {})[toml_key] = value
        elif key.startswith("cleared::"):
            _prefix, backend_id, toml_key = key.split("::", 2)
            cleared_fields.setdefault(backend_id, []).append(toml_key)

    # enabled_backends/default_backend/context_llm_enabled are ALWAYS
    # read live off the mounted widgets (never from `values`) -- see
    # the class-comment above for why this is safe and required (an
    # untouched checkbox/select must still be reflected, since it's
    # never staged unless the user actually toggles it).
    enabled_backends = [
        backend_id
        for backend_id in BACKEND_IDS
        if panel.query_one(f"#settings-imagegen-enabled-{backend_id}", Checkbox).value
    ]
    default_backend_widget_value = panel.query_one(
        "#settings-imagegen-default_backend", Select
    ).value
    default_backend = (
        default_backend_widget_value
        if isinstance(default_backend_widget_value, str)
        else None
    )
    context_llm_enabled = bool(
        panel.query_one("#settings-imagegen-context_llm_enabled", Checkbox).value
    )

    return ImageGenDraftValues(
        default_backend=default_backend,
        enabled_backends=enabled_backends,
        default_batch=values.get("default_batch"),
        max_variants_per_message=values.get("max_variants_per_message"),
        context_llm_enabled=context_llm_enabled,
        context_llm_turns=values.get("context_llm_turns"),
        context_llm_timeout_seconds=values.get("context_llm_timeout_seconds"),
        backend_fields=backend_fields,
        cleared_fields=cleared_fields,
    )
