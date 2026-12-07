"""One Chat-owned producer for detached Console turn configuration."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from inspect import getattr_static
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired
from tldw_chatbook.Character_Chat.emote_directives import (
    CharacterEmoteAssetReference,
    CharacterEmoteRunSnapshot,
    project_character_emote_assets,
)
from tldw_chatbook.Library.library_tool_contract import LIBRARY_TOOL_DESCRIPTORS
from tldw_chatbook.model_capabilities import is_vision_capable

from .attachment_core import max_history_images
from .console_dispatch_checkpoint import ConsoleLibraryItemScopeSnapshot
from .console_turn_context import (
    ConsoleCharacterAuthoritySnapshot,
    ConsoleTurnConfigurationSnapshot,
    capture_change_review_metadata,
)

if TYPE_CHECKING:
    from .console_chat_models import ConsoleProviderSelection
    from .console_chat_store import ConsoleChatSession, ConsoleChatStore
    from .console_roleplay_identity import ConsolePresentationContext
    from .console_scratch_space import ConsoleScratchSnapshot
    from .console_turn_context import ConsoleProjectAuthoritySnapshot


# Console-composed builtin exclusions remain source-scoped; external/local
# profiles with these names keep their original permission-governed route.
CONSOLE_MCP_BUILTIN_RAW_NAME_EXCLUSIONS: frozenset = frozenset(
    tuple(LIBRARY_TOOL_DESCRIPTORS)
    + (
        "search_rag",
        "search_notes",
        "search_conversations",
        "get_conversation_history",
        "export_conversation",
    )
)


_UNSET_PLUGIN_SERVICE = object()


def _character_emote_snapshot_from_graph(
    actor_id: int | None,
    graph: Mapping[str, Any] | None,
    *,
    fallback_reason: str,
) -> CharacterEmoteRunSnapshot:
    """Project an active graph into a detached, bounded turn snapshot."""
    if graph is None:
        return CharacterEmoteRunSnapshot(
            actor_id=actor_id, fallback_reason=fallback_reason
        )
    try:
        pack_id = int(graph["pack"]["id"])
        pack_version_id = int(graph["version"]["id"])
        raw_assets = tuple(graph["assets"])
        if pack_id < 1 or pack_version_id < 1:
            raise ValueError
        # Preserve the newer single-pass projection while moving the result
        # into the detached turn snapshot used by custody and recovery.
        sources = project_character_emote_assets(raw_assets)
        assets: list[CharacterEmoteAssetReference] = []
        for state, source in sources.items():
            if not isinstance(source, Mapping):
                continue
            asset_id = source.get("id")
            expression_key = source.get("expression_key")
            if (
                isinstance(asset_id, bool)
                or not isinstance(asset_id, int)
                or asset_id < 1
                or not isinstance(expression_key, str)
            ):
                continue
            assets.append(
                CharacterEmoteAssetReference(
                    state=state,
                    expression_key=expression_key,
                    asset_id=asset_id,
                )
            )
        return CharacterEmoteRunSnapshot(
            actor_id=actor_id,
            pack_id=pack_id,
            pack_version_id=pack_version_id,
            states=tuple(asset.state for asset in assets),
            assets=tuple(assets),
        )
    except (KeyError, TypeError, ValueError, OverflowError):
        return CharacterEmoteRunSnapshot(
            actor_id=actor_id, fallback_reason="resolver_error"
        )


def capture_character_authority(
    session: ConsoleChatSession, repository: Any | None = None
) -> ConsoleCharacterAuthoritySnapshot | None:
    """Freeze the identity fence that may authorize emotes for this turn."""
    if session.assistant_kind != "character":
        return None
    local_character_id = session.local_character_id()
    graph = None
    fallback_reason = "no_active_pack"
    if local_character_id is not None and repository is not None:
        try:
            graph = repository.get_active_actor_pack("character", local_character_id)
        except Exception:  # noqa: BLE001 -- uncertainty freezes no emote grant
            fallback_reason = "resolver_error"
    return ConsoleCharacterAuthoritySnapshot(
        identity_revision=session.identity_revision,
        runtime_backend=session.runtime_backend,
        assistant_id=session.assistant_id,
        assistant_authority_id=session.assistant_authority_id,
        local_character_id=local_character_id,
        emote_snapshot=_character_emote_snapshot_from_graph(
            local_character_id, graph, fallback_reason=fallback_reason
        ),
    )


def _resolve_active_character_data(
    db: Any,
    session: ConsoleChatSession | None,
    conversation_id: str | None,
) -> dict[str, Any] | None:
    """Best-effort resolution of the active character card dict (never raises)."""
    if db is None:
        return None
    get_card = getattr(db, "get_character_card_by_id", None)
    if not callable(get_card):
        return None
    character_id: int | None = None
    if session is not None:
        local_id_fn = getattr(session, "local_character_id", None)
        if callable(local_id_fn):
            try:
                raw_id = local_id_fn()
                if isinstance(raw_id, int) and not isinstance(raw_id, bool) and raw_id > 0:
                    character_id = raw_id
            except Exception:  # noqa: BLE001 -- optional character lookup fails closed
                character_id = None
    if character_id is None and conversation_id:
        get_conv = getattr(db, "get_conversation_by_id", None)
        if callable(get_conv):
            try:
                conv = get_conv(conversation_id)
                raw_id = conv.get("character_id") if isinstance(conv, Mapping) else None
                if isinstance(raw_id, int) and not isinstance(raw_id, bool) and raw_id > 0:
                    character_id = raw_id
            except Exception:  # noqa: BLE001 -- optional character lookup fails closed
                character_id = None
    if character_id is None:
        return None
    try:
        card = get_card(character_id)
    except Exception:  # noqa: BLE001 -- optional character lookup fails closed
        return None
    return dict(card) if isinstance(card, Mapping) else None


def capture_prompt_transform_inputs(
    app: Any, session: ConsoleChatSession
) -> dict[str, Any]:
    """Capture bounded dictionary/world inputs without retaining a screen."""
    conversation_id = session.persisted_conversation_id
    db = getattr(app, "chachanotes_db", None)
    dictionary_entries: tuple[Any, ...] = ()
    dictionary_max_tokens: int | None = None
    dictionary_strategy: str | None = None
    world_books: tuple[Any, ...] = ()
    world_character_data: dict[str, Any] | None = None
    world_enabled = False
    char_data = _resolve_active_character_data(db, session, conversation_id)
    if db is not None and (conversation_id or char_data is not None):
        try:
            from tldw_chatbook.Character_Chat import Chat_Dictionary_Lib as cdl

            dictionary_entries = tuple(
                cdl.collect_active_chatdict_entries(db, conversation_id, char_data)
            )
            if dictionary_entries:
                (
                    dictionary_max_tokens,
                    dictionary_strategy,
                ) = cdl.resolve_active_chatdict_settings(
                    db, conversation_id, char_data
                )
        except Exception:  # noqa: BLE001 -- optional prompt context fails closed
            dictionary_entries = ()
            dictionary_max_tokens = None
            dictionary_strategy = None
        try:
            from tldw_chatbook.Character_Chat.world_info_resolver import (
                _collect_active_world_books,
            )
            from tldw_chatbook.config import get_cli_setting

            books, has_character_book = _collect_active_world_books(
                db, conversation_id, char_data
            )
            world_books = tuple(books)
            if has_character_book and char_data is not None:
                world_character_data = char_data
            world_enabled = bool(
                get_cli_setting("character_chat", "enable_world_info", True)
            )
        except Exception:  # noqa: BLE001 -- optional prompt context fails closed
            world_books = ()
            world_character_data = None
            world_enabled = False
    result: dict[str, Any] = {
        "conversation_id": conversation_id,
        "dictionary_entries": dictionary_entries,
        "world_books": world_books,
        "world_enabled": world_enabled,
    }
    if dictionary_max_tokens is not None:
        result["dictionary_max_tokens"] = dictionary_max_tokens
    if dictionary_strategy is not None:
        result["dictionary_strategy"] = dictionary_strategy
    if world_character_data is not None:
        result["world_character_data"] = world_character_data
    return result


def _empty_local_skill_context() -> dict[str, Any]:
    """Represent a completed local capture that granted no skill authority."""
    return {
        "backend": "local",
        "available_skills": (),
        "blocked_skills": (),
        "context_text": "",
    }


def capture_skill_context_maximum(
    app: Any,
    workspace_id: str | None = None,
    *,
    _plugin_service: Any = _UNSET_PLUGIN_SERVICE,
) -> dict[str, Any]:
    """Capture the currently eligible local-skill catalog synchronously."""
    scope = getattr(app, "skills_scope_service", None)
    local = getattr(scope, "local_service", None) or getattr(
        app, "local_skills_service", None
    )
    if local is None:
        return _empty_local_skill_context()
    try:
        records = local._visible_records()  # app-owned snapshot seam
        return _capture_skill_context_from_records(
            local, records, workspace_id, _plugin_service=_plugin_service
        )
    except RecoveryRequired:
        raise
    except Exception:  # noqa: BLE001 -- uncertainty freezes an empty maximum
        return _empty_local_skill_context()


def _capture_skill_context_from_records(
    local: Any,
    records: Mapping[str, Mapping[str, Any]],
    workspace_id: str | None,
    *,
    _plugin_service: Any = _UNSET_PLUGIN_SERVICE,
) -> dict[str, Any]:
    """Project one already-captured catalog without another native enumeration."""
    available: list[dict[str, Any]] = []
    blocked: list[dict[str, Any]] = []
    for _, record in sorted(records.items()):
        summary = local._summary_for_record(record)
        # A built-in never reads trust; with no definition_digest the
        # later digest gates skip it, and execute re-verifies its pins.
        is_builtin = record.get("source") == "builtin"
        trust = None if is_builtin else getattr(local, "trust_service", None)
        if not summary.get("trust_blocked") and trust is not None:
            summary["definition_digest"] = trust.current_fingerprint_digest(
                str(summary.get("name", ""))
            )
        (blocked if summary.get("trust_blocked") else available).append(summary)
    plugin_service = (
        getattr(local, "plugin_service", None)
        if _plugin_service is _UNSET_PLUGIN_SERVICE
        else _plugin_service
    )
    plugin_context = {}
    if plugin_service is not None:
        from tldw_chatbook.Plugins.admission import PluginUnavailable

        try:
            plugin_context = plugin_service.capture_maximum(workspace_id)
        except PluginUnavailable as error:
            if str(error) == "plugin_constraint_verification_failed":
                raise RecoveryRequired(
                    "plugin_constraint_verification_failed"
                ) from error
            raise
        names = {item.get("name") for item in available + blocked}
        available.extend(
            row
            for row in plugin_context["available_skills"]
            if row["name"] not in names
        )
    return {
        **(
            {
                "_plugin_requirement_ceiling": plugin_context[
                    "_plugin_requirement_ceiling"
                ]
            }
            if "_plugin_requirement_ceiling" in plugin_context
            else {}
        ),
        "plugin_run_id": "pending:" + str(uuid4()),
        "available_skills": available,
        "blocked_skills": blocked,
        "context_text": "\n".join(
            f"- {item['name']}" for item in available if item.get("name")
        ),
        "backend": "local",
    }


def capture_mcp_definition_maximum(app: Any) -> dict[str, str]:
    """Keep the existing hash-only synchronous metadata API."""
    return dict(_capture_mcp_definition_selection(app).definitions)


def _mcp_attachment_source(app, creator=None):
    """Read runtime attachment without invoking a property or constructing it."""
    source = (
        getattr_static(app, "console_runtime", None),
        getattr_static(creator, "_hooks_v2_runtime", None),
        getattr_static(creator, "_original_mcp_capture_runtime", None),
    )
    if source[2] is not None and source[1] is not source[2]:
        from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired

        raise RecoveryRequired("console_snapshot_owner_changed")
    return source


def _require_mcp_attachment_source(app, creator, source):
    if any(
        now is not before
        for now, before in zip(
            _mcp_attachment_source(app, creator), source, strict=True
        )
    ):
        from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired

        raise RecoveryRequired("console_snapshot_owner_changed")


def _has_managed_console_runtime(app, creator=None):
    return any(value is not None for value in _mcp_attachment_source(app, creator))


def _capture_mcp_definition_selection(
    app: Any, *, profile_id="default", persona_policy_rules=(), _admitted=False
):
    """Capture exact eligible MCP identities and definition hashes."""
    from types import MappingProxyType

    from tldw_chatbook.MCP.console_snapshot import (
        _DefinitionSelection,
        _project_definition_selection,
    )

    empty = _DefinitionSelection(MappingProxyType({}), ())
    service = getattr(app, "unified_mcp_service", None)
    if service is None:
        return empty
    from tldw_chatbook.MCP.console_snapshot import _capture_stays_pending

    if _capture_stays_pending(service, _admitted):
        return _DefinitionSelection(MappingProxyType({}), (), False, True)
    try:
        if service.get_kill_switch():
            return _DefinitionSelection(MappingProxyType({}), (), False)
        from tldw_chatbook.MCP.hub_tool_catalog import (
            builtin_tools_from_inventory,
            local_tools_from_record,
        )

        local_service = getattr(service, "local_service", None)
        tools: list[Any] = []
        if local_service is not None:
            for record in local_service.get_external_servers() or ():
                tools.extend(local_tools_from_record(record))
            inventory = local_service.get_inventory()
            if isinstance(inventory, Mapping):
                tools.extend(builtin_tools_from_inventory(inventory))
        effective = service.effective_tool_states(
            tools, **({"profile_id": profile_id} if profile_id != "default" else {})
        )
        selection = _project_definition_selection(
            tools,
            effective,
            CONSOLE_MCP_BUILTIN_RAW_NAME_EXCLUSIONS,
            persona_policy_rules,
        )
        return _DefinitionSelection(selection.definitions, selection.sources, False)

    except Exception:  # noqa: BLE001 -- uncertainty freezes an empty maximum
        return _DefinitionSelection(MappingProxyType({}), (), False)


_UNSET_SKILL_CONTEXT = object()
_UNSET_CAPTURED_DOMAIN = object()


def capture_console_turn_configuration(
    app: Any,
    store: ConsoleChatStore,
    session_id: str,
    *,
    provider_selection: ConsoleProviderSelection,
    scratch_space: ConsoleScratchSnapshot | None,
    presentation_context: ConsolePresentationContext | None,
    rag_defaults: Mapping[str, Any],
    tool_configuration: Mapping[str, Any],
    project_authority: ConsoleProjectAuthoritySnapshot | None,
    skill_workspace_id: str | None,
    character_repository: Any | None,
    tool_policy_profile_id: str | None,
    persona_policy_rules: Sequence[Mapping[str, Any]] | None,
    mcp_definition_maximum: Mapping[str, str] | None = None,
    disabled_tools: Collection[str] | None = None,
    _mcp_definition_sources: Sequence[Sequence[str]] = (),
    _mcp_definition_complete: bool = False,
    _mcp_capture_pending: bool = False,
    _change_review_capture_pending: bool = False,
    _skill_capture_pending: bool = False,
    _capture_creator=None,
    _require_current=None,
    _plugin_service: Any = _UNSET_PLUGIN_SERVICE,
    _skill_context_maximum: Any = _UNSET_SKILL_CONTEXT,
    _captured_change_review: Any = _UNSET_CAPTURED_DOMAIN,
    _captured_character_authority: Any = _UNSET_CAPTURED_DOMAIN,
    _captured_prompt_transform_inputs: Any = _UNSET_CAPTURED_DOMAIN,
    prompt_mixins=None,
) -> ConsoleTurnConfigurationSnapshot:
    """Capture common domain state using the adapters' explicit selected values.

    Args:
        app: Owning application services, never a Console screen.
        store: Owning session store.
        session_id: Selected session, independent of the foreground session.
        provider_selection: Detached provider selection from the existing adapter.
        scratch_space: Existing scratch snapshot for that session.
        presentation_context: Existing adapter's presentation snapshot.
        rag_defaults: Existing route's selected retrieval defaults.
        tool_configuration: Existing route's tool configuration and budget.
        project_authority: Existing adapter's project authority capture.
        skill_workspace_id: Existing route's skill workspace, including None.
        character_repository: App-owned character/emote repository, if available.
        tool_policy_profile_id: Explicit profile value; None keeps default semantics.
        persona_policy_rules: Explicit rules; None keeps the empty posture.
        mcp_definition_maximum: Prepared definitions, or None for fresh sync capture.

    Returns:
        The complete detached snapshot. It carries no execution permission and
        retains no screen, controller or adapter callback.
    """

    def checked(callback, *args, **kwargs):
        value = callback(*args, **kwargs)
        if _require_current is not None:
            _require_current()
        return value

    attachment = _mcp_attachment_source(app, _capture_creator)
    session = next(item for item in store.sessions() if item.id == session_id)
    session_overrides = getattr(session, "tool_overrides", None)
    if session_overrides is not None:
        if session_overrides.blocks_send:
            from .console_tool_overrides import tool_override_send_refusal_reason

            raise RuntimeError(
                tool_override_send_refusal_reason(session_overrides)
                or "Tool overrides prevent sending."
            )
        session_disabled_tools = frozenset(session_overrides.disabled_tools)
    else:
        session_disabled_tools = frozenset()
    effective_disabled_tools = (
        session_disabled_tools
        if disabled_tools is None
        else session_disabled_tools | frozenset(disabled_tools)
    )
    held_scope = session.rag_scope_holder.scope
    workspace_id = store.session_workspace_id(session_id)
    if _captured_change_review is _UNSET_CAPTURED_DOMAIN:
        from tldw_chatbook.Workspaces.change_review_consent import (
            _ordinary_metadata_sources,
        )

        consent = getattr_static(app, "change_review_consent_service", None)
        _change_review_capture_pending = (
            consent is not None and not _ordinary_metadata_sources(consent)[1]
        )
    roots, aliases, skipped = (
        checked(capture_change_review_metadata, app, workspace_id)
        if _captured_change_review is _UNSET_CAPTURED_DOMAIN
        else _captured_change_review
    )
    model = provider_selection.explicit_model or provider_selection.configured_model
    if mcp_definition_maximum is None:
        mcp = _capture_mcp_definition_selection(
            app,
            profile_id=tool_policy_profile_id or "default",
            persona_policy_rules=persona_policy_rules or (),
            _admitted=not _has_managed_console_runtime(app, _capture_creator),
        )
        _require_mcp_attachment_source(app, _capture_creator, attachment)
        mcp_definition_maximum = mcp.definitions
        _mcp_definition_sources = mcp.sources
        _mcp_definition_complete = mcp.complete
        _mcp_capture_pending = mcp.pending
    result = ConsoleTurnConfigurationSnapshot.capture(
        session_id=session_id,
        provider_selection=provider_selection,
        scratch_space=scratch_space,
        session_settings=store.effective_session_settings(session_id),
        workspace_roots=roots,
        change_review_root_aliases=aliases,
        change_review_skipped_roots=skipped,
        tool_policy_profile_id=tool_policy_profile_id,
        persona_policy_rules=persona_policy_rules,
        disabled_tools=effective_disabled_tools,
        presentation_context=presentation_context,
        library_policy_maximum=session.library_policy_holder.snapshot,
        library_scope_maximum=ConsoleLibraryItemScopeSnapshot(
            note_ids=(
                tuple(
                    str(item.source_id)
                    for item in held_scope.items
                    if item.source_type == "note"
                )
                if held_scope is not None
                else ()
            ),
            media_ids=(
                tuple(
                    str(item.source_id)
                    for item in held_scope.items
                    if item.source_type == "media"
                )
                if held_scope is not None
                else ()
            ),
            conversations_allowed=held_scope is None,
        ),
        project_authority=project_authority,
        character_authority=(
            checked(capture_character_authority, session, character_repository)
            if _captured_character_authority is _UNSET_CAPTURED_DOMAIN
            else _captured_character_authority
        ),
        **({} if prompt_mixins is None else {"prompt_mixins": prompt_mixins}),
        prompt_transform_inputs=(
            checked(capture_prompt_transform_inputs, app, session)
            if _captured_prompt_transform_inputs is _UNSET_CAPTURED_DOMAIN
            else _captured_prompt_transform_inputs
        ),
        skill_context_maximum=(
            checked(
                capture_skill_context_maximum,
                app,
                skill_workspace_id,
                **(
                    {}
                    if _plugin_service is _UNSET_PLUGIN_SERVICE
                    else {"_plugin_service": _plugin_service}
                ),
            )
            if _skill_context_maximum is _UNSET_SKILL_CONTEXT
            else _skill_context_maximum
        ),
        mcp_tool_maximum=mcp_definition_maximum,
        mcp_definition_maximum=mcp_definition_maximum,
        mcp_definition_sources=_mcp_definition_sources,
        mcp_definition_complete=_mcp_definition_complete,
        mcp_capture_pending=_mcp_capture_pending,
        change_review_capture_pending=_change_review_capture_pending,
        skill_capture_pending=_skill_capture_pending,
        capabilities={
            "vision": bool(model)
            and is_vision_capable(provider_selection.provider, model or ""),
            "max_history_images": max_history_images(
                provider_selection.provider, model
            ),
        },
        rag_defaults=rag_defaults,
        tool_configuration=tool_configuration,
        provider_payload_settings={
            "streaming": provider_selection.streaming,
            "temperature": provider_selection.temperature,
            "top_p": provider_selection.top_p,
            "min_p": provider_selection.min_p,
            "top_k": provider_selection.top_k,
            "max_tokens": provider_selection.max_tokens,
            "seed": provider_selection.seed,
            "presence_penalty": provider_selection.presence_penalty,
            "frequency_penalty": provider_selection.frequency_penalty,
            "reasoning_effort": provider_selection.reasoning_effort,
            "reasoning_summary": provider_selection.reasoning_summary,
            "verbosity": provider_selection.verbosity,
            "thinking_effort": provider_selection.thinking_effort,
            "thinking_budget_tokens": provider_selection.thinking_budget_tokens,
        },
    )
    _require_mcp_attachment_source(app, _capture_creator, attachment)
    return result
