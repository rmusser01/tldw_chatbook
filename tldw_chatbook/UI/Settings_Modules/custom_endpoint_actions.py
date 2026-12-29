"""Custom-endpoint actions and template-modal helpers for SettingsScreen (WF1)."""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping
from typing import TYPE_CHECKING

from textual.app import ComposeResult
from textual.containers import Horizontal
from textual.widgets import Button

from ...Chat.custom_endpoint_registry import (
    CUSTOM_ENDPOINT_ID_PREFIX,
    entry_for,
    load_custom_endpoints,
)
from ..Navigation.conversation_settings_navigation import (
    ConversationSettingsReturnOutcome,
)
from ...Widgets.Console.console_endpoint_template_modal import (
    ConsoleEndpointTemplateModal,
)

if TYPE_CHECKING:
    from ..Screens.settings_screen import SettingsScreen


def compose_new_custom_endpoint_bar() -> ComposeResult:
    """Compose the primary 'New custom endpoint…' button bar."""
    with Horizontal(classes="settings-action-row"):
        yield Button(
            "New custom endpoint…",
            id="settings-cep-new",
            variant="primary",
            tooltip=(
                "Create a named custom endpoint (OpenAI-compatible, Ollama, "
                "llama.cpp, vLLM, or Anthropic-compatible) from a starter template."
            ),
        )


def compose_custom_endpoint_action_buttons(
    slug: str,
    *,
    is_active_default: bool,
    is_loaded: bool,
    detach_visible: bool,
) -> ComposeResult:
    """Compose the per-row action buttons for one named custom endpoint."""
    with Horizontal(classes="settings-action-row"):
        yield Button(
            "Active default" if is_active_default else "Use as default",
            id=f"settings-cep-use-{slug}",
            variant="default" if is_active_default else "primary",
            disabled=is_active_default,
            classes="" if is_loaded else "settings-gated-profile-hidden",
            tooltip=(
                "Current Console default provider."
                if is_active_default
                else "Make this custom endpoint the default Console provider."
            ),
        )
        yield Button(
            "Rename",
            id=f"settings-cep-rename-{slug}",
            tooltip="Rename this endpoint. Its id never changes.",
        )
        yield Button(
            "Edit",
            id=f"settings-cep-edit-{slug}",
            tooltip="Edit the endpoint URL, Env var, or model list. Existing conversations re-resolve on their next send.",
        )
        yield Button(
            "Duplicate",
            id=f"settings-cep-duplicate-{slug}",
            classes="" if is_loaded else "settings-gated-profile-hidden",
            tooltip=(
                "Create another endpoint from this one via the "
                "template flow: same family, new URL (a full copy "
                "stays one row below the preselected starter)."
            ),
        )
        yield Button(
            "Detach references",
            id=f"settings-cep-detach-{slug}",
            classes="" if detach_visible else "settings-gated-profile-hidden",
            tooltip=(
                "Keep each referencing conversation's current "
                "endpoint as conversation-only, then delete the "
                "entry."
            ),
        )
        yield Button(
            "Delete",
            id=f"settings-cep-delete-{slug}",
            tooltip=(
                "Delete this endpoint. Blocked while any "
                "conversation still references it."
            ),
        )


def _read_providers_models(screen: SettingsScreen) -> dict[str, object]:
    app_instance = screen.app_instance
    if app_instance is None:
        return {}
    try:
        providers_models = app_instance.providers_models
    except AttributeError:
        return {}
    return dict(providers_models) if isinstance(providers_models, Mapping) else {}


def open_custom_endpoint_template_modal(
    screen: SettingsScreen,
    *,
    config: Mapping[str, object],
    template_provider: str | None = None,
) -> None:
    """Push the shared ConsoleEndpointTemplateModal with app config & models."""
    screen.app.push_screen(
        ConsoleEndpointTemplateModal(
            app_config=config,
            providers_models=_read_providers_models(screen),
            template_provider=template_provider,
        )
    )


def custom_endpoint_new_requested(screen: SettingsScreen) -> None:
    """Open the custom endpoint template modal directly from Settings (WF1-1)."""
    config = screen._app_config_mapping()
    if isinstance(config, MutableMapping):
        screen._poke_custom_endpoints_into_app_config()
        config = screen._app_config_mapping()
    open_custom_endpoint_template_modal(screen, config=config, template_provider=None)


def custom_endpoint_duplicate_requested(screen: SettingsScreen, slug: str) -> None:
    """Open the template modal seeded from one named custom endpoint row."""
    provider_id = f"{CUSTOM_ENDPOINT_ID_PREFIX}{slug}"
    config = screen._app_config_mapping()
    if isinstance(config, MutableMapping):
        screen._poke_custom_endpoints_into_app_config()
        config = screen._app_config_mapping()
    if entry_for(config, provider_id) is None:
        fresh = screen._custom_endpoints_view_config()
        if entry_for(fresh, provider_id) is None:
            screen._custom_endpoints_status_update(
                f"Endpoint '{slug}' is no longer available; the list was refreshed."
            )
            screen._refresh_custom_endpoints_section()
            return
        config = fresh
    open_custom_endpoint_template_modal(
        screen, config=config, template_provider=provider_id
    )


def custom_endpoint_use_as_default_requested(screen: SettingsScreen, slug: str) -> None:
    """Persist a named custom endpoint as ``chat_defaults`` (WF1-1)."""
    entry = load_custom_endpoints(screen._custom_endpoints_view_config()).get(slug)
    if entry is None:
        screen._custom_endpoints_report(
            f"Endpoint '{slug}' is no longer available; the list was refreshed."
        )
        return
    provider_id = f"{CUSTOM_ENDPOINT_ID_PREFIX}{slug}"
    default_model = entry.models[0] if entry.models else ""
    screen._custom_endpoints_use_default_worker(
        provider_id, entry.display_name, default_model
    )


def custom_endpoint_default_applied(
    screen: SettingsScreen,
    provider_id: str,
    display_name: str,
    default_model: str,
) -> None:
    """Mirror the new default custom endpoint into app config and UI."""
    app_config = screen._app_config_mapping()
    if isinstance(app_config, MutableMapping):
        existing = app_config.get("chat_defaults")
        updated = dict(existing) if isinstance(existing, Mapping) else {}
        updated["provider"] = provider_id
        updated["model"] = default_model
        app_config["chat_defaults"] = updated
    if not screen.is_attached:
        return
    screen._custom_endpoints_report(
        f"Set '{display_name}' as the default Console provider."
    )
    refresh_defaults = getattr(screen, "_refresh_provider_defaults_on_resume", None)
    if callable(refresh_defaults):
        refresh_defaults()
    if screen._provider_return_target is not None:
        screen._provider_return_outcome = (
            ConversationSettingsReturnOutcome.PROVIDER_SETTINGS_SAVED
        )
        screen._update_provider_return_widgets()
