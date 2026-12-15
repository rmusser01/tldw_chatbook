"""Pure presentation records for task-oriented provider Settings."""

import logging
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal, Protocol

from ...Chat.console_provider_endpoints import (
    configured_provider_endpoint,
    first_configured_endpoint,
    safe_endpoint_display,
)
from ...Chat.provider_setup_persistence import MLX_HOST_PORT_PROVIDER_KEYS
from ...Chat.console_session_settings import normalize_llamacpp_base_url
from ...Chat.custom_endpoint_registry import (
    CUSTOM_ENDPOINT_ID_PREFIX,
    ENDPOINT_FAMILIES,
    ENV_VAR_NAME_RULE_COPY,
    CustomEndpointEntry,
    build_entry_mutation,
    custom_endpoint_refusals,
    derive_slug,
    family_execution_key,
    family_normalizes_like_llama,
    load_custom_endpoints,
    split_custom_endpoint_id,
    validate_entry,
)
from ...Chat.provider_catalog import (
    PROVIDER_CUSTOM_GROUP_KEYS,
    PROVIDER_LEGACY_ALIAS_KEYS,
    provider_display_name,
)
from ...Chat.provider_readiness import (
    get_provider_readiness,
    provider_config_key,
    provider_credential_source,
)
from ...config import (
    DEFAULT_CONFIG_FROM_TOML,
    ProviderSettingsError,
    delete_settings_from_cli_config,
    normalize_provider_config_key,
    provider_settings_for_key,
    save_settings_to_cli_config,
)
from ...Utils.input_validation import validate_env_var_reference

logger = logging.getLogger(__name__)


class ProviderCatalogEntry(Protocol):
    """Catalog fields required by the provider picker presentation."""

    readiness_key: str
    display_name: str
    requires_api_key: bool


@dataclass(frozen=True, slots=True)
class SettingsOverviewRow:
    """One user-facing Settings overview row."""

    key: str
    label: str
    value: str


@dataclass(frozen=True, slots=True)
class SettingsOverviewPresentation:
    """Primary user tasks and secondary diagnostic Settings rows."""

    primary_rows: tuple[SettingsOverviewRow, ...]
    advanced_rows: tuple[SettingsOverviewRow, ...]


@dataclass(frozen=True, slots=True)
class ProviderPickerOption:
    """One immutable provider choice or picker action."""

    provider_id: str | None
    label: str
    search_text: str
    saved_unknown: bool = False
    action: Literal["select", "enter_provider_id"] = "select"


@dataclass(frozen=True, slots=True)
class ProviderPickerGroup:
    """One stable provider-picker section."""

    group_id: str
    label: str
    options: tuple[ProviderPickerOption, ...]


class CustomEndpointSessionSettings(Protocol):
    """Session-settings fields the custom endpoint reference guard reads."""

    provider: str


class CustomEndpointSession(Protocol):
    """Console session fields the custom endpoint management seams read."""

    id: str
    settings: CustomEndpointSessionSettings | None


class CustomEndpointReferenceStore(Protocol):
    """Store surface the custom endpoint management seams rely on.

    Implemented by ``ConsoleChatStore``; ``replace_session_settings`` is the
    store's existing wholesale settings mutation path (the same apply path
    the Console settings modal result uses), so detached sessions keep every
    store invariant (payload revisions, user-work marks).
    """

    def sessions(self) -> Sequence[CustomEndpointSession]:
        """Return every live session, newest-last creation order."""

    def session_settings(self, session_id: str) -> CustomEndpointSessionSettings | None:
        """Return the session's current settings, or None when unknown.

        Args:
            session_id: Store-assigned session id.

        Returns:
            The session's live settings snapshot, or None when the store
            does not know the id.
        """

    def replace_session_settings(self, session_id: str, settings: Any) -> object:
        """Wholesale-replace one session's settings, preserving invariants.

        Args:
            session_id: Store-assigned session id.
            settings: The frozen replacement settings snapshot.

        Returns:
            The store's mutation result token (shape defined by the store).
        """


_PRIMARY_OVERVIEW_ROWS = (
    ("configuration", "Configuration"),
    ("last_connection_test", "Last connection test"),
    # TASK-34100.18 (spec D3.5): whether a tldw server is in use, with the
    # runtime-source switch that used to sit collapsed in Advanced.
    ("tldw_server", "tldw server"),
    ("storage_privacy", "Storage & privacy"),
    ("sync", "Sync"),
)

_ADVANCED_OVERVIEW_ROWS = (
    ("runtime_ownership", "Active source"),
    ("server_binding", "Server connection"),
    ("handoff", "Conversation updates"),
)

_PROVIDER_GROUPS = (
    ("cloud", "Cloud"),
    ("local", "Local"),
    ("custom", "Custom & legacy aliases"),
)
#: TASK-33007.2: providers the user set up lead the picker.
_CONFIGURED_GROUP = ("configured", "Configured")


def _overview_rows(
    snapshot: Mapping[str, object],
    definitions: tuple[tuple[str, str], ...],
) -> tuple[SettingsOverviewRow, ...]:
    return tuple(
        SettingsOverviewRow(
            key=key,
            label=label,
            value=str(snapshot.get(key) or "Not available"),
        )
        for key, label in definitions
    )


def build_settings_overview(
    snapshot: Mapping[str, object],
) -> SettingsOverviewPresentation:
    """Build the stable user-task overview from already-resolved display values."""

    return SettingsOverviewPresentation(
        primary_rows=_overview_rows(snapshot, _PRIMARY_OVERVIEW_ROWS),
        advanced_rows=_overview_rows(snapshot, _ADVANCED_OVERVIEW_ROWS),
    )


_CUSTOM_PROVIDER_KEYS = frozenset(
    normalize_provider_config_key(key) for key in PROVIDER_CUSTOM_GROUP_KEYS
)


def _provider_group_id(entry: ProviderCatalogEntry) -> str:
    provider_key = normalize_provider_config_key(entry.readiness_key)
    if provider_key in _CUSTOM_PROVIDER_KEYS:
        return "custom"
    return "cloud" if entry.requires_api_key else "local"


def _matches_query(option: ProviderPickerOption, query: str) -> bool:
    return not query or query in option.search_text.casefold()


def provider_matches_query(label: object, provider_id: object, query: object) -> bool:
    """Settings' provider-search rule, shared with first-run setup (TASK-34100.6).

    Args:
        label: The provider's display name.
        provider_id: Its readiness key.
        query: The typed filter text.

    Returns:
        True when the trimmed, case-folded query occurs in "label id".
    """
    normalized = str(query or "").strip().casefold()
    return not normalized or normalized in f"{label} {provider_id}".casefold()


def build_provider_picker_groups(
    catalog: Sequence[ProviderCatalogEntry],
    saved_provider: object,
    query: object,
    configured: Collection[str] = (),
) -> tuple[ProviderPickerGroup, ...]:
    """Build stable searchable provider groups without normalizing saved display text.

    TASK-33007.2: providers in ``configured`` lead in a "Configured" group,
    then Cloud, Local, and Custom & legacy aliases. A configured custom slot
    leads too; a legacy alias always stays last (task-180, ADR-311).

    Args:
        catalog: Selectable provider catalog entries.
        saved_provider: The saved provider text, kept verbatim when unknown.
        query: Filter text matched against display name and provider id.
        configured: Provider keys, any spelling, that have a credential or
            an endpoint of the user's own.

    Returns:
        The non-empty groups in display order, ending with the manual action.
    """

    normalized_query = str(query or "").strip().casefold()
    configured_keys = {normalize_provider_config_key(key) for key in configured}
    known_provider_keys = {
        normalize_provider_config_key(entry.readiness_key) for entry in catalog
    }
    grouped: dict[str, list[ProviderPickerOption]] = {
        group_id: [] for group_id, _label in (_CONFIGURED_GROUP, *_PROVIDER_GROUPS)
    }
    for entry in catalog:
        provider_id = str(entry.readiness_key)
        label = str(entry.display_name)
        option = ProviderPickerOption(
            provider_id=provider_id,
            label=label,
            search_text=f"{label} {provider_id}".casefold(),
        )
        if not _matches_query(option, normalized_query):
            continue
        group_id = _provider_group_id(entry)
        provider_key = normalize_provider_config_key(provider_id)
        if (
            provider_key in configured_keys
            and provider_key not in PROVIDER_LEGACY_ALIAS_KEYS
        ):
            group_id = _CONFIGURED_GROUP[0]
        grouped[group_id].append(option)

    groups: list[ProviderPickerGroup] = []
    saved_text = str(saved_provider or "")
    saved_unknown = bool(saved_text.strip()) and (
        normalize_provider_config_key(saved_text) not in known_provider_keys
    )
    if saved_unknown:
        saved_option = ProviderPickerOption(
            provider_id=saved_text,
            label=f"{saved_text} (saved provider)",
            search_text=saved_text.casefold(),
            saved_unknown=True,
        )
        if _matches_query(saved_option, normalized_query):
            groups.append(
                ProviderPickerGroup("saved", "Saved provider", (saved_option,))
            )

    for group_id, label in (_CONFIGURED_GROUP, *_PROVIDER_GROUPS):
        options = tuple(
            sorted(
                grouped[group_id],
                key=lambda option: (
                    option.label.casefold(),
                    str(option.provider_id).casefold(),
                ),
            )
        )
        if options:
            groups.append(ProviderPickerGroup(group_id, label, options))

    groups.append(
        ProviderPickerGroup(
            "actions",
            "Other",
            (
                ProviderPickerOption(
                    provider_id=None,
                    label="Enter provider ID",
                    search_text="enter provider id manual custom",
                    action="enter_provider_id",
                ),
            ),
        )
    )
    return tuple(groups)


def provider_picker_summary(groups: Sequence[ProviderPickerGroup]) -> str:
    """Say in one line how the unfiltered provider list is ordered.

    Args:
        groups: ``build_provider_picker_groups`` output for an empty query.

    Returns:
        E.g. "3 of 60 configured · listed first": counts, not names, so it
        fits the Provider row's help at 211x44 (TASK-33007 capture fix 5).
    """
    listed = {_CONFIGURED_GROUP[0], *(group_id for group_id, _ in _PROVIDER_GROUPS)}
    counts = {
        group.group_id: len(group.options)
        for group in groups
        if group.group_id in listed
    }
    configured = counts.get(_CONFIGURED_GROUP[0], 0)
    total = sum(counts.values())
    if not configured:
        return f"none of {total} configured yet"
    return f"{configured} of {total} configured · listed first"


def configured_provider_keys(
    catalog: Sequence[ProviderCatalogEntry],
    app_config: Mapping[str, object],
    endpoint_keys: Sequence[str],
    *,
    environ: Mapping[str, str] | None = None,
) -> frozenset[str]:
    """Return the catalog providers the user has set up (TASK-33007.2 AC#2).

    A provider counts when it has a credential (a key saved in config or one
    its env var resolves) or an endpoint the user changed. Every profile
    carries the shipped template's localhost endpoints, so an endpoint equal
    to the template's proves nothing (the rule of ``has_usable_chat_provider``'s
    any-provider question, the setup offer).

    Args:
        catalog: The provider catalog to check.
        app_config: The live configuration snapshot.
        endpoint_keys: The ``api_settings`` fields that hold an endpoint.
        environ: Environment mapping, injectable for tests.

    Returns:
        The normalized keys of the configured providers.
    """
    api_settings = app_config.get("api_settings")
    shipped_settings = DEFAULT_CONFIG_FROM_TOML.get("api_settings")
    configured: set[str] = set()
    for entry in catalog:
        provider_key = normalize_provider_config_key(entry.readiness_key)
        # A saved key counts before readiness can send with it (a base URL
        # still to set); readiness adds a ready Claude subscription.
        if (
            provider_credential_source(entry.readiness_key, app_config, environ=environ)
            or get_provider_readiness(
                entry.readiness_key,
                app_config,
                environ=environ,
                background_credentials=True,
            ).api_key_source
        ):
            configured.add(provider_key)
            continue
        try:
            own = provider_settings_for_key(api_settings, provider_key)
            shipped = provider_settings_for_key(shipped_settings, provider_key)
        except ProviderSettingsError:
            continue
        if provider_key in MLX_HOST_PORT_PROVIDER_KEYS:
            # TASK-41145 review r15ep-rev2 I-2: MLX-LM's endpoint is its host
            # and port; the old template's api_url placeholder is ignored.
            if configured_provider_endpoint(provider_key, own) != (
                configured_provider_endpoint(provider_key, shipped)
            ):
                configured.add(provider_key)
            continue
        if any(
            str(own.get(key) or "").strip() and own.get(key) != shipped.get(key)
            for key in endpoint_keys
        ):
            configured.add(provider_key)
    return frozenset(configured)


#: User-facing family labels for the custom endpoints overview rows.
_CUSTOM_ENDPOINT_FAMILY_LABELS = {
    "llama_cpp": "llama.cpp",
    "openai_compatible": "OpenAI-compatible",
    "ollama": "Ollama",
}

#: The built-in provider slots eligible for one-way conversion (ADR-343).
_CONVERTIBLE_SLOT_IDS = frozenset({"custom", "custom_2"})


def custom_endpoint_rows(
    app_config: Mapping[str, object],
) -> tuple[SettingsOverviewRow, ...]:
    """Build one overview row per registry entry (ADR-343 task-7).

    Each row carries the display name, family label,
    ``safe_endpoint_display(base_url)`` (credentials never render), and the
    cached model count. Rows follow ``load_custom_endpoints`` iteration
    order, which is the same creation (config file) order
    ``build_console_provider_options`` renders entries in.

    Args:
        app_config: The full CLI config mapping.

    Returns:
        Rows keyed by the entry's ``custom-ep:<slug>`` provider id; empty
        when the registry has no entries. An entry refused at load follows
        the valid ones and reads "not loaded" with its reason in place of
        its endpoint (TASK-40300), so it can be edited or deleted here.
    """
    rows: list[SettingsOverviewRow] = []
    refusals = custom_endpoint_refusals(app_config)
    for entry in load_custom_endpoints(app_config, include_refused=True).values():
        family_label = _CUSTOM_ENDPOINT_FAMILY_LABELS.get(
            entry.family, entry.family
        )
        endpoint_display = safe_endpoint_display(entry.base_url) or "not set"
        if entry.slug in refusals:
            endpoint_display = f"not loaded: {refusals[entry.slug]}"
        model_count = len(entry.models)
        models_label = f"{model_count} model" if model_count == 1 else f"{model_count} models"
        rows.append(
            SettingsOverviewRow(
                key=f"{CUSTOM_ENDPOINT_ID_PREFIX}{entry.slug}",
                label=entry.display_name,
                value=f"{family_label} · {endpoint_display} · {models_label}",
            )
        )
    return tuple(rows)


def conversations_referencing_endpoint(
    store: CustomEndpointReferenceStore, provider_id: str
) -> list[str]:
    """Return the ids of sessions whose settings use ``provider_id``.

    Args:
        store: Console store holding the live native sessions.
        provider_id: Candidate provider id (e.g. ``custom-ep:gpu``).

    Returns:
        Session ids, in ``store.sessions()`` order; empty when nothing
        references the provider.
    """
    referencing: list[str] = []
    for session in store.sessions():
        settings = getattr(session, "settings", None)
        if getattr(settings, "provider", None) == provider_id:
            referencing.append(str(session.id))
    return referencing


def _detach_base_url(
    entry: CustomEndpointEntry, settings: CustomEndpointSessionSettings
) -> str | None:
    """Return the ``base_url`` a detached session keeps.

    A session that already carries its own ``base_url`` keeps it
    untouched; a blank one (the registry entry was its only endpoint
    source) takes the entry's ``base_url``, which ``load_custom_endpoints``
    already family-normalized (llama families through the same llama
    normalization the load path uses). Without this, a blank session URL
    would fall back to the family default endpoint, losing the
    conversation's current endpoint — contradicting the detach copy,
    status text, and user guide.
    """
    current = getattr(settings, "base_url", None)
    if isinstance(current, str) and current.strip():
        return current
    return entry.base_url


class DetachRefused(RuntimeError):
    """Detach would move conversations onto a URL Console refuses (TASK-40300).

    Attributes:
        user_copy: What the Custom endpoints status line says; it names the
            entry, never its URL.
    """

    def __init__(self, user_copy: str) -> None:
        super().__init__(user_copy)
        self.user_copy = user_copy


def _detach_refusal(entry: CustomEndpointEntry, urls: list[str | None]) -> str:
    """Why detaching ``entry`` is refused, or "" (review r14ep-rev2 M-e).

    Detach moves each conversation to the family provider with ``urls``, the
    endpoint each would keep; that provider's reading must accept every one
    (review r14ep-rev3 I-2: an ollama ``?token=`` entry and a conversation's
    own relaxed URL moved). An OpenAI-compatible base such as DeepInfra's
    ``/v1/openai`` that only a named entry accepts (owner decision
    2026-11-13) gets its own copy: the entry keeps working.
    """
    from tldw_chatbook.Provider_Contract.provider_endpoint_contract import (
        endpoint_refusal,
    )

    name = entry.display_name
    if urls and entry.family not in ENDPOINT_FAMILIES:
        # TASK-41144: no adapter serves a family Chatbook does not know (one
        # hand-written in config.toml), so its conversations have nowhere to
        # go. The family string is never shown: it is untrusted config text.
        return (
            f"Detach blocked: '{name}' has an endpoint family Chatbook does not "
            "know, so its conversations have no provider to move to. Switch "
            "those conversations to another provider, then delete it."
        )
    provider = family_execution_key(entry.family)
    refused = [url for url in urls if endpoint_refusal(provider, url or "")]
    if not refused:
        return ""
    if entry.family != "openai_compatible" or any(
        endpoint_refusal(provider, url or "", custom_endpoint=True) for url in refused
    ):
        if entry.base_url not in refused:
            # Review r14ep-rev4 M-1: only conversations' own URLs are refused,
            # which Edit cannot change.
            return (
                f"Detach blocked: some '{name}' conversations keep their own "
                "endpoint URL, which Console refuses. Switch those conversations "
                "to another provider, then delete it."
            )
        return (
            f"Detach blocked: '{name}' conversations would move to an endpoint "
            "URL Console refuses. Fix it with Edit, or switch those "
            "conversations to another provider, then delete it."
        )
    return (
        f"Detach blocked: '{name}' conversations use an OpenAI-compatible base "
        "that only a named endpoint accepts (its v1 is not the last part of the "
        f"path), so they would lose their endpoint. '{name}' keeps working; "
        "switch those conversations to another provider, then delete it."
    )


def detach_and_delete_entry(
    app_config: Mapping[str, object],
    store: CustomEndpointReferenceStore | None,
    provider_id: str,
) -> None:
    """Detach every referencing session, then delete the registry entry.

    Detach re-points each referencing session's ``settings.provider`` at the
    entry's family execution key. A session that already carries a
    ``base_url`` keeps it untouched; a blank one (the registry entry was
    its only endpoint source) takes the entry's ``base_url`` — already
    family-normalized by ``load_custom_endpoints`` — so in both cases the
    endpoint survives as a session-only override instead of falling back
    to the family default. The session settings are frozen dataclasses
    replaced wholesale through the store's ``replace_session_settings``
    path (the settings-modal apply seam). The entry is then removed from
    config via ``delete_settings_from_cli_config("custom_endpoints", [slug])``.

    Args:
        app_config: The full CLI config mapping (entry family source).
        store: Console store holding the live native sessions, or None when
            no Console store exists (no live sessions to detach).
        provider_id: A ``custom-ep:<slug>`` id naming a valid entry.

    Raises:
        DetachRefused: Referencing sessions would move onto a URL Console
            refuses (TASK-40300 review r14ep-rev2 M-e), or to a family no
            adapter serves (TASK-41144); nothing changes.
        KeyError: Unknown session id reported by the store.
        RuntimeError: The config delete failed (referencing sessions that
            were detached keep their conversation-only endpoints; retrying
            the delete is safe).
    """
    slug = split_custom_endpoint_id(provider_id)
    if slug is None:
        return
    entry = load_custom_endpoints(app_config, include_refused=True).get(slug)
    if entry is None:
        return
    family_provider = family_execution_key(entry.family)
    references = (
        conversations_referencing_endpoint(store, provider_id) if store is not None else []
    )
    moves = [
        (
            session_id,
            replace(
                settings,
                provider=family_provider,
                base_url=_detach_base_url(entry, settings),
            ),
        )
        for session_id in references
        if store is not None
        and (settings := store.session_settings(session_id)) is not None
    ]
    if refusal := _detach_refusal(entry, [settings.base_url for _, settings in moves]):
        raise DetachRefused(refusal)
    for session_id, settings in moves:
        store.replace_session_settings(session_id, settings)
    if not delete_settings_from_cli_config("custom_endpoints", [slug]):
        logger.warning(
            "Custom endpoint '%s' was detached but could not be deleted "
            "from config; it remains on disk.",
            slug,
        )
        raise RuntimeError(
            f"Could not delete custom endpoint '{slug}' from config; it "
            "remains on disk."
        )


def _family_normalized_url(family: str, base_url: str) -> str:
    """Return ``base_url`` family-normalized (registry loader mirror).

    Same rules as ``custom_endpoint_registry._normalize_base_url`` and the
    endpoint template modal: llama.cpp URLs go through
    ``normalize_llamacpp_base_url``; every other family strips whitespace and
    trailing slashes.

    Args:
        family: One of :data:`ENDPOINT_FAMILIES`.
        base_url: Raw candidate URL.

    Returns:
        The family-normalized URL string.
    """
    raw = str(base_url or "").strip()
    if family_normalizes_like_llama(family):
        return normalize_llamacpp_base_url(raw)
    return raw.rstrip("/")


def build_entry_edit_mutation(
    entry: CustomEndpointEntry,
    base_url: str,
    api_key_env: str,
    models_text: str,
) -> tuple[dict[str, dict[str, object]], dict[str, tuple[str, ...]] | None]:
    """Build the atomic save mutation for one endpoint edit (F9 Edit form).

    Family-normalizes the URL, validates the credential reference through
    the shared input-validation module, and parses the comma-separated model
    list (blanks and duplicates dropped). Because config saves merge
    supplied values into the existing table, clearing the credential
    reference must be requested explicitly: when the edited entry carries
    no ``api_key_env``, the returned ``delete_keys`` removes the key from
    the persisted section in the same atomic mutation.

    Args:
        entry: The currently loaded registry entry being edited.
        base_url: Raw Base URL form value (already ``validate_entry``-checked
            by the caller).
        api_key_env: Raw Env var form value; blank means "no credential
            reference".
        models_text: Raw comma-separated model ids form value.

    Returns:
        ``(mutation, delete_keys)`` for
        ``save_settings_to_cli_config(mutation, delete_keys=delete_keys)``;
        ``delete_keys`` is None when the key needs no removal.

    Raises:
        ValueError: The credential reference is non-blank but is not a
            well-formed environment-variable name.
    """
    env_var = str(api_key_env or "").strip()
    if env_var and not validate_env_var_reference(env_var):
        raise ValueError(ENV_VAR_NAME_RULE_COPY)
    models: list[str] = []
    for part in str(models_text or "").split(","):
        model_id = part.strip()
        if model_id and model_id not in models:
            models.append(model_id)
    updated = replace(
        entry,
        base_url=_family_normalized_url(entry.family, base_url),
        api_key_env=env_var or None,
        models=tuple(models),
    )
    delete_keys: dict[str, tuple[str, ...]] | None = None
    if updated.api_key_env is None:
        delete_keys = {f"custom_endpoints.{entry.slug}": ("api_key_env",)}
    return build_entry_mutation(updated), delete_keys


def convert_slot_to_named_endpoint(
    app_config: Mapping[str, object], slot_id: str
) -> str:
    """Create a registry entry from a built-in custom slot's config.

    The entry (family ``openai_compatible``, ``created_from`` = the slot id)
    is persisted through ``save_settings_to_cli_config``; the slot's own
    config is left untouched (ADR-343's one-way convert). Only the
    credential *reference* (``api_key_env``, a variable name) is carried
    over -- stored secrets are never duplicated into the registry.

    Args:
        app_config: The full CLI config mapping (slot settings source).
        slot_id: One of ``custom`` / ``custom_2``.

    Returns:
        The new entry's ``custom-ep:<slug>`` provider id.

    Raises:
        ValueError: Unknown slot id, no configured endpoint, or the slot's
            endpoint fails entry validation.
        RuntimeError: The config write failed.
    """
    if slot_id not in _CONVERTIBLE_SLOT_IDS:
        raise ValueError(
            f"Only the custom and custom_2 slots can be converted "
            f"(got '{slot_id}')."
        )
    slot_settings = _slot_provider_settings(app_config, slot_id)
    base_url = first_configured_endpoint(slot_settings)
    if not base_url:
        raise ValueError(
            f"Slot '{slot_id}' has no configured endpoint to convert."
        )
    base_url = base_url.rstrip("/")
    display_name = provider_display_name(slot_id)
    errors = validate_entry(display_name, "openai_compatible", base_url)
    if errors:
        raise ValueError(" ".join(errors))
    slug = derive_slug(slot_id, load_custom_endpoints(app_config).keys())
    entry = CustomEndpointEntry(
        slug=slug,
        display_name=display_name,
        family="openai_compatible",
        base_url=base_url,
        api_key_env=_optional_env_var(slot_settings.get("api_key_env")),
        models=_slot_models(slot_settings),
        created_from=slot_id,
    )
    if not save_settings_to_cli_config(build_entry_mutation(entry)):
        raise RuntimeError(
            f"Could not save the converted endpoint '{slug}' to config."
        )
    return f"{CUSTOM_ENDPOINT_ID_PREFIX}{slug}"


def _slot_provider_settings(
    app_config: Mapping[str, object], slot_id: str
) -> Mapping[str, object]:
    """Return the ``api_settings`` table whose key normalizes to ``slot_id``."""
    api_settings = app_config.get("api_settings", {})
    if not isinstance(api_settings, Mapping):
        return {}
    for configured_provider, configured_settings in api_settings.items():
        if (
            provider_config_key(str(configured_provider)) == slot_id
            and isinstance(configured_settings, Mapping)
        ):
            return configured_settings
    return {}


def _slot_models(slot_settings: Mapping[str, object]) -> tuple[str, ...]:
    """Keep the slot's configured model list (``models`` then ``model``)."""
    listed = slot_settings.get("models")
    if isinstance(listed, (list, tuple)):
        models = tuple(
            model.strip()
            for model in listed
            if isinstance(model, str) and model.strip()
        )
        if models:
            return models
    model = slot_settings.get("model")
    if isinstance(model, str) and model.strip():
        return (model.strip(),)
    return ()


def _optional_env_var(value: object) -> str | None:
    """Return a non-blank credential variable name, or None."""
    if not isinstance(value, str):
        return None
    text = value.strip()
    return text or None
