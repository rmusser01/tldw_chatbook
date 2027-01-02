"""The application services bundle and its app-attribute aliases (ADR-250, TASK-36947.2).

``TldwCli.services`` is built once, after composition. The app attributes that
composition assigns stay in place as aliases of the bundle's fields until their
last reader migrates (ADR-250 section 4). Three things are pinned here:

* every alias still reaches the very object the bundle holds;
* every service name production code reads from an app-like receiver (the
  definition in ``test_app_string_lookup_census.py``) is a bundle field, reached
  through its alias, or is on the exclusion list below;
* the module imports only the standard library at module level (ADR-097).

Services the wiring builds with narrow callables (TASK-41051, TASK-43107) are
pinned here too: none of them receives, holds or returns the app.

The shared profile-storage factory is tested here too (ADR-250 section 6,
TASK-36947.7), with the Q2 census of ad hoc profile-database constructions. So
is the MCP server's use of it: the per-user notes handles come from its opener,
and shutdown closes every handle on the file (TASK-41045).

Only literal names are scanned: dynamic names such as ``getattr(app, name)`` are
out of reach by design (ADR-250 section 2).

The alias list and the exclusion list only shrink. A service added later goes
into the bundle with no alias; one built after composition may join the
exclusion list (ADR-250 section 2, Q3).
"""

from __future__ import annotations

import ast
import asyncio
import inspect
import re
import sqlite3
import subprocess
import sys
import threading
import time
from functools import partial
from pathlib import Path

import pytest

from Tests.private_profile import private_profile_test

PACKAGE = Path(__file__).resolve().parents[2] / "tldw_chatbook"
_RECEIVERS = {"app", "app_instance", "tldw_app", "_app", "_app_instance"}
_SERVICE_NAME = re.compile(
    r"_(service|db|provider|repository|store|owner|coordinator|controller"
    r"|manager|runtime|registry|enforcer)$"
)

# (app attribute, dotted path into ``app.services``). Shrink only.
ALIASES: tuple[tuple[str, str], ...] = (
    ("server_context_provider", "core.server_context_provider"),
    ("service_policy_enforcer", "core.service_policy_enforcer"),
    ("unified_mcp_target_store", "core.unified_mcp_target_store"),
    ("chachanotes_db", "storage.chachanotes"),
    ("media_db", "storage.media"),
    ("prompts_db", "storage.prompts"),
    ("local_workspace_db", "storage.workspaces"),
    ("local_chat_conversation_service", "chat.conversation.local"),
    ("server_chat_conversation_service", "chat.conversation.server"),
    ("chat_conversation_scope_service", "chat.conversation.scope"),
    ("local_chat_dictionary_service", "chat.dictionary.local"),
    ("server_chat_dictionary_service", "chat.dictionary.server"),
    ("chat_dictionary_scope_service", "chat.dictionary.scope"),
    ("local_chat_grammars_service", "chat.grammars.local"),
    ("server_chat_grammars_service", "chat.grammars.server"),
    ("chat_grammars_scope_service", "chat.grammars.scope"),
    ("conversation_local_marks_service", "chat.conversation_local_marks_service"),
    ("citation_trace_repository", "chat.citation_trace_repository"),
    ("citation_artifact_ownership_coordinator", "chat.citation_artifact_ownership_coordinator"),
    ("citation_legacy_migration_service", "chat.citation_legacy_migration_service"),
    ("notes_service", "notes.local"),
    ("server_notes_workspace_service", "notes.server"),
    ("notes_scope_service", "notes.scope"),
    ("file_notes_session_owner", "notes.file_notes_session_owner"),
    ("local_media_reading_service", "media.local"),
    ("server_media_reading_service", "media.server"),
    ("media_reading_scope_service", "media.scope"),
    ("workspace_registry_service", "workspace.workspace_registry_service"),
    ("change_review_consent_service", "workspace.change_review_consent_service"),
    ("unified_mcp_service", "mcp.unified_mcp_service"),
    ("server_unified_mcp_service", "mcp.server_unified_mcp_service"),
    ("local_mcp_control_service", "mcp.local_mcp_control_service"),
    ("local_mcp_store", "mcp.local_mcp_store"),
    ("unified_mcp_context_store", "mcp.unified_mcp_context_store"),
    ("server_mcp_governance_service", "mcp.governance.server"),
    ("mcp_governance_scope_service", "mcp.governance.scope"),
    ("server_sync_service", "sync.server_sync_service"),
    ("sync_scope_service", "sync.sync_scope_service"),
    ("local_first_sync_service", "sync.local_first_sync_service"),
    ("manual_sync_control_service", "sync.manual_sync_control_service"),
    ("sync_state_repository", "sync.sync_state_repository"),
    ("sync_restore_service", "sync.sync_restore_service"),
    ("local_watchlists_service", "watchlists.local"),
    ("server_watchlists_service", "watchlists.server"),
    ("watchlist_scope_service", "watchlists.scope"),
    ("subscriptions_db", "watchlists.subscriptions_db"),
    ("watchlist_bundle_service", "watchlists.watchlist_bundle_service"),
    ("local_quiz_service", "quiz.local"),
    ("server_quiz_service", "quiz.server"),
    ("study_quiz_scope_service", "quiz.scope"),
    ("local_chatbook_service", "chatbook.local"),
    ("server_chatbook_service", "chatbook.server"),
    ("prompt_chatbook_scope_service", "chatbook.scope"),
    ("server_runtime_service", "runtime.server"),
    ("server_runtime_scope_service", "runtime.scope"),
    ("active_server_capability_service", "runtime.active_server_capability_service"),
    ("local_research_service", "research.local"),
    ("server_research_service", "research.server"),
    ("research_scope_service", "research.scope"),
    ("research_paste_staging_store", "research.research_paste_staging_store"),
    ("research_source_association_coordinator", "research.research_source_association_coordinator"),
    ("research_source_operation_store", "research.research_source_operation_store"),
    ("research_source_readiness_coordinator", "research.research_source_readiness_coordinator"),
    ("server_notifications_service", "notifications.server"),
    ("notifications_scope_service", "notifications.scope"),
    ("client_notifications_db", "notifications.client_notifications_db"),
    ("client_notifications_service", "notifications.client_notifications_service"),
    ("notification_dispatch_service", "notifications.notification_dispatch_service"),
    ("local_library_collections_service", "library.local_library_collections_service"),
    ("library_collections_service", "library.library_collections_service"),
    ("library_rag_search_service", "library.library_rag_search_service"),
    ("actor_pack_repository", "actor_packs.actor_pack_repository"),
    ("actor_pack_creation_service", "actor_packs.actor_pack_creation_service"),
    ("actor_pack_export_service", "actor_packs.actor_pack_export_service"),
    ("actor_pack_export_controller", "actor_packs.actor_pack_export_controller"),
    ("actor_pack_import_service", "actor_packs.actor_pack_import_service"),
    ("actor_pack_activation_service", "actor_packs.actor_pack_activation_service"),
    ("actor_pack_import_controller", "actor_packs.actor_pack_import_controller"),
    ("persona_actor_pack_coordinator", "actor_packs.persona_actor_pack_coordinator"),
    ("acp_runtime_process_manager", "platform.acp_runtime_process_manager"),
    ("audio_cpp_model_install_owner", "platform.audio_cpp_model_install_owner"),
    ("tts_service", "platform.tts_service"),
    ("generated_video_store", "platform.generated_video_store"),
    ("model_catalog_disk_store", "platform.model_catalog_disk_store"),
    ("event_state_repository", "platform.event_state_repository"),
    ("scheduling_service", "platform.scheduling_service"),
    ("local_audio_services_service", "audio_services.local"),
    ("server_audio_services_service", "audio_services.server"),
    ("audio_services_scope_service", "audio_services.scope"),
    ("server_auth_account_service", "auth_account.server"),
    ("auth_account_scope_service", "auth_account.scope"),
    ("local_character_persona_service", "character_persona.local"),
    ("server_character_persona_service", "character_persona.server"),
    ("character_persona_scope_service", "character_persona.scope"),
    ("server_claims_service", "claims.server"),
    ("claims_scope_service", "claims.scope"),
    ("server_collections_feeds_service", "collections_feeds.server"),
    ("collections_feeds_scope_service", "collections_feeds.scope"),
    ("server_companion_service", "companion.server"),
    ("companion_scope_service", "companion.scope"),
    ("server_connectors_service", "connectors.server"),
    ("connectors_scope_service", "connectors.scope"),
    ("local_evaluation_service", "evaluation.local"),
    ("server_evaluation_service", "evaluation.server"),
    ("evaluation_scope_service", "evaluation.scope"),
    ("local_feedback_service", "feedback.local"),
    ("server_feedback_service", "feedback.server"),
    ("feedback_scope_service", "feedback.scope"),
    ("local_llm_provider_catalog_service", "llm_provider_catalog.local"),
    ("server_llm_provider_catalog_service", "llm_provider_catalog.server"),
    ("llm_provider_catalog_scope_service", "llm_provider_catalog.scope"),
    ("server_meetings_service", "meetings.server"),
    ("meetings_scope_service", "meetings.scope"),
    ("server_outputs_service", "outputs.server"),
    ("outputs_scope_service", "outputs.scope"),
    ("server_personalization_service", "personalization.server"),
    ("personalization_scope_service", "personalization.scope"),
    ("local_prompt_service", "prompts.local"),
    ("server_prompt_service", "prompts.server"),
    ("prompt_scope_service", "prompts.scope"),
    ("server_prompt_studio_service", "prompt_studio.server"),
    ("prompt_studio_scope_service", "prompt_studio.scope"),
    ("local_research_search_service", "research_search.local"),
    ("server_research_search_service", "research_search.server"),
    ("research_search_scope_service", "research_search.scope"),
    ("server_sharing_service", "sharing.server"),
    ("sharing_scope_service", "sharing.scope"),
    ("local_study_service", "study.local"),
    ("server_study_service", "study.server"),
    ("study_scope_service", "study.scope"),
    ("server_text2sql_service", "text2sql.server"),
    ("text2sql_scope_service", "text2sql.scope"),
    ("server_tools_service", "tools.server"),
    ("tools_scope_service", "tools.scope"),
    ("server_translation_service", "translation.server"),
    ("translation_scope_service", "translation.scope"),
    ("server_user_governance_service", "user_governance.server"),
    ("user_governance_scope_service", "user_governance.scope"),
    ("server_voice_assistant_service", "voice_assistant.server"),
    ("voice_assistant_scope_service", "voice_assistant.scope"),
    ("server_web_clipper_service", "web_clipper.server"),
    ("web_clipper_scope_service", "web_clipper.scope"),
    ("server_web_scraping_service", "web_scraping.server"),
    ("web_scraping_scope_service", "web_scraping.scope"),
    ("local_writing_service", "writing.local"),
    ("server_writing_service", "writing.server"),
    ("writing_scope_service", "writing.scope"),
)

# Service names read from the app that are NOT in the bundle, and why
# (ADR-250 section 2, rules 4 and 5). Shrinks as consumers migrate.
EXCLUDED: dict[str, str] = {
    **dict.fromkeys(
        (
            "console_runtime",
            "retired_console_runtime",
            "db_status_manager",
            "raw_cli_runtime",
            "screen_state_store",
            "console_settings_durability_owner",
            "console_chat_store",
            "_registry",
            "buddy_conversation_coordinator",
            "buddy_speech_coordinator",
            "library_skill_import_coordinator",
            "_rag_service",
            "_project_index_service",
            "_llamacpp_connection_owner",
            "_vllm_connection_owner",
        ),
        "rule 4: the app's own runtime, session state, or attached by a feature module after boot",
    ),
    **dict.fromkeys(
        (
            "artifact_share_controller",
            "calendar_scope_service",
            "daily_report_demo_service",
            "llamacpp_snapshot_service",
            "meeting_session_owner",
            "notes_sync_runtime_owner",
            "persona_buddy_controller",
            "plugin_source_service",
            "rag_admin_scope_service",
            "terminal_session_manager",
            "_terminal_session_manager",
            "_audio_cpp_artifact_lease_coordinator",
            "_local_stt_dispatch_coordinator",
            "_notes_sync_runtime_owner",
            "_parakeet_source_service",
            "_personal_context_service",
            "_tts_profile_repository",
            "_tts_profile_service",
            "_tts_voice_bundle_service",
            "_writing_helper_runtime",
        ),
        "rule 5: built on first access",
    ),
    **dict.fromkeys(
        ("tool_pack_service", "watchlists_command_service", "watchlists_operation_coordinator"),
        "rule 5: composed in on_mount or later",
    ),
    **dict.fromkeys(
        ("local_skill_trust_service", "local_skills_service", "skills_scope_service"),
        "rule 5: pinned in place (off-loop trust proof checks these exact slots)",
    ),
    **dict.fromkeys(
        ("dreams_db", "guardian_db"),
        "rule 5: opened on first use",
    ),
    **dict.fromkeys(
        (
            "collections_capture_repository",
            "collections_offline_store",
            "collections_capture_scope_service",
            "collections_legacy_recovery_service",
            "notes_organization_repository",
            "notes_organization_sync_service",
            "local_library_collections_db",
        ),
        "rule 5, replaced afterwards / reset and rebuilt: collections capture "
        "resets the repository and offline store to None before rebuilding them and "
        "reassigns local_library_collections_db when it is not a LibraryCollectionsDB "
        "(app_collections_wiring.py, `self.local_library_collections_db = database` in "
        "_wire_collections_capture_services); Notes-sync wiring re-runs on a source switch",
    ),
}


def _receiver(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _service_names_read_from_the_app() -> set[str]:
    names: set[str] = set()
    for path in PACKAGE.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            name = None
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.ctx, ast.Load)
                and _receiver(node.value) in _RECEIVERS
            ):
                name = node.attr
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in ("getattr", "hasattr")
                and len(node.args) > 1
                and isinstance(node.args[1], ast.Constant)
                and isinstance(node.args[1].value, str)
                and _receiver(node.args[0]) in _RECEIVERS
            ):
                name = node.args[1].value
            if name and _SERVICE_NAME.search(name):
                names.add(name)
    return names


def _is_method(cls: type, name: str) -> bool:
    return inspect.isfunction(inspect.getattr_static(cls, name, None))


@pytest.mark.unit
def test_the_bundle_exposes_every_service_that_consumers_look_up() -> None:
    from tldw_chatbook.app import TldwCli

    read = {n for n in _service_names_read_from_the_app() if not _is_method(TldwCli, n)}
    aliased = {attr for attr, _ in ALIASES}
    missing = sorted(read - aliased - set(EXCLUDED))
    assert not missing, (
        f"Service(s) {missing} are read from the app but are neither a bundle field "
        "nor excluded. Add a field in app_services.py and an ALIASES row, or "
        "add the name to EXCLUDED with the ADR-250 rule that keeps it out."
    )
    stale = sorted(set(EXCLUDED) - read)
    assert not stale, f"{stale} are no longer read from the app; remove them from EXCLUDED."
    both = sorted(aliased & set(EXCLUDED))
    assert not both, f"{both} are both a bundle field and excluded."


@pytest.mark.unit
def test_app_services_imports_only_the_standard_library_at_module_level() -> None:
    tree = ast.parse((PACKAGE / "app_services.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Import):
            roots = [a.name.split(".")[0] for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, f"relative import at module level: line {node.lineno}"
            roots = [(node.module or "").split(".")[0]]
        else:
            continue
        for root in roots:
            assert root == "__future__" or root in sys.stdlib_module_names, (
                f"app_services.py imports {root!r} at module level (ADR-097)"
            )


# Services the app's wiring builds with narrow callables, never the app itself
# (ADR-250 section 2, rule 5; TASK-41051, TASK-43107). Grows as more consumers
# migrate.
NARROWLY_BUILT = frozenset(
    {
        "LocalMediaReadingService",
        "LocalWatchlistsService",
        "LibraryLocalRagSearchService",
        "RuntimeServerContextProvider",
        "LocalStudyService",
        "LocalQuizService",
        "LocalResearchService",
        "DailyReportDemoService",
        "SchedulingService",
        "AutomationDefinitionHandler",
        "BriefingJobHandler",
        "ReminderHandler",
        "LogsViewService",
    }
)


def _hands_over_self(node: ast.AST) -> bool:
    """Whether ``node`` uses ``self`` as a value, or reads its ``app`` property.

    ``self.member`` and ``getattr(self, "member", ...)`` read one member; any
    other use (``self``, ``lambda: self``, ``partial(f, self)``) passes the app.
    """
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        return node.value.id == "self" and node.attr == "app"
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "getattr"
        and isinstance(node.args[0], ast.Name)
        and isinstance(node.args[1], ast.Constant)
    ):
        return node.args[1].value == "app" or any(
            _hands_over_self(arg) for arg in node.args[2:]
        )
    if isinstance(node, ast.Name):
        return node.id == "self"
    return any(_hands_over_self(child) for child in ast.iter_child_nodes(node))


def _is_self(node: ast.AST) -> bool:
    return isinstance(node, ast.Name) and node.id == "self"


def _stores_the_app(node: ast.AST) -> list[str]:
    """The targets on another object that ``node`` stores the app into.

    ``x.attr = <value>``, ``x.attr: T = <value>`` and ``setattr(x, "attr",
    <value>)`` where the value hands over ``self``; a store on the app itself
    (``self.attr = ...``) is composition, not a hand-off.
    """
    if isinstance(node, ast.Assign):
        targets, value = node.targets, node.value
    elif isinstance(node, ast.AnnAssign) and node.value is not None:
        targets, value = [node.target], node.value
    elif (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "setattr"
        and len(node.args) == 3
        and not _is_self(node.args[0])
        and _hands_over_self(node.args[2])
    ):
        return [ast.unparse(node)]
    else:
        return []
    if not _hands_over_self(value):
        return []
    return [
        f"{ast.unparse(target)} = {ast.unparse(value)}"
        for target in targets
        if isinstance(target, ast.Attribute) and not _is_self(target.value)
    ]


def _narrowly_built_class(call: ast.Call) -> str | None:
    """The listed class ``call`` builds: ``Cls(...)`` or ``Cls.from_app(...)``."""
    func = call.func
    if isinstance(func, ast.Attribute):
        func = func.value
    if isinstance(func, ast.Name) and func.id in NARROWLY_BUILT:
        return func.id
    return None


@pytest.mark.unit
def test_the_wiring_hands_the_app_to_none_of_its_narrowly_built_services() -> None:
    built: set[str] = set()
    handed: list[str] = []
    for path in sorted(PACKAGE.glob("app*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            # Nor is the app stored on another object after it is built
            # (``service.notification_app = self``, or through ``setattr``).
            handed += [f"{path.name}:{node.lineno} {store}" for store in _stores_the_app(node)]
            if not isinstance(node, ast.Call) or (name := _narrowly_built_class(node)) is None:
                continue
            built.add(name)
            for value in [*node.args, *(keyword.value for keyword in node.keywords)]:
                if _hands_over_self(value):
                    handed.append(
                        f"{path.name}:{value.lineno} {ast.unparse(node.func)}({ast.unparse(value)})"
                    )
    assert not handed, (
        f"{handed}: pass the members or bound callables the service uses, not the "
        "app (ADR-250 section 2, rule 5)."
    )
    assert built == NARROWLY_BUILT, f"not built in app*.py: {NARROWLY_BUILT - built}"


# ADR-250 Q2 (TASK-36947.7): constructions of the ProfileStorage database classes
# outside the shared factory's openers, per file. The standalone MCP server, the
# mobile service and the RAG backfill CLI have none; nor do the TUI's own opens or
# config.py, since TASK-36947.6. The counts only shrink: open a profile database
# through ``app_services.open_profile_storage`` or an opener.
_PROFILE_DB_CLASSES = frozenset(
    {"CharactersRAGDB", "MediaDatabase", "PromptsDatabase", "WorkspaceDB", "AgentRunsDB"}
)
_OPENERS = frozenset(
    {
        "open_chachanotes_db",
        "open_media_db",
        "open_prompts_db",
        "open_workspaces_db",
        "open_agent_runs_db",
    }
)
AD_HOC_PROFILE_DB_CONSTRUCTIONS = {
    "Chat/console_runtime.py": 1,
    "Chat/console_worktree_recovery.py": 1,
    "Chat/document_generator.py": 1,
    "Chatbooks/chatbook_creator.py": 8,
    "Chatbooks/chatbook_importer.py": 9,
    "Local_Ingestion/local_file_ingestion.py": 1,
    "Prompt_Management/Prompts_Interop.py": 1,
    "RAG_Search/pipeline_functions_simple.py": 1,
    "Subscriptions/site_config_manager.py": 1,
    "Tools/workspace_file_roots.py": 1,
    "Widgets/settings_agents_panel.py": 1,
    "Workspaces/change_retention.py": 1,
    "app_service_wiring.py": 1,
}


def _ad_hoc_profile_db_constructions() -> dict[str, int]:
    found: dict[str, int] = {}
    for path in sorted(PACKAGE.rglob("*.py")):
        rel = path.relative_to(PACKAGE).as_posix()
        source = path.read_text(encoding="utf-8")
        if not any(name in source for name in _PROFILE_DB_CLASSES):
            continue  # an aliased import still names the class
        tree = ast.parse(source)
        names = _PROFILE_DB_CLASSES | {
            alias.asname
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
            for alias in node.names
            if alias.name in _PROFILE_DB_CLASSES and alias.asname
        }
        allowed = {
            id(node)
            for fn in tree.body
            if rel == "app_services.py"
            and isinstance(fn, ast.FunctionDef)
            and fn.name in _OPENERS
            for node in ast.walk(fn)
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and id(node) not in allowed:
                func = node.func
                if _receiver(func) in names:
                    found[rel] = found.get(rel, 0) + 1
    return found


@pytest.mark.unit
def test_no_new_ad_hoc_profile_database_construction() -> None:
    found = _ad_hoc_profile_db_constructions()
    grown = {
        rel: count
        for rel, count in found.items()
        if count > AD_HOC_PROFILE_DB_CONSTRUCTIONS.get(rel, 0)
    }
    assert not grown, (
        f"New ad hoc profile-database construction(s) {grown} (pinned "
        f"{ {rel: AD_HOC_PROFILE_DB_CONSTRUCTIONS.get(rel, 0) for rel in grown} }). "
        "Open it through app_services.open_profile_storage or one of its openers "
        "(ADR-250 section 6, Q2)."
    )
    assert found == AD_HOC_PROFILE_DB_CONSTRUCTIONS, (
        f"Constructions were removed: now {found}. Lower or delete their rows in "
        "AD_HOC_PROFILE_DB_CONSTRUCTIONS; the census only shrinks."
    )


@pytest.mark.unit
def test_config_defines_no_database_instance_or_getter() -> None:
    """TASK-36947.6: config.py is no database service locator (report F9).

    No module-level ``*_db`` binding, no ``get_*_db_lazy`` getter and no
    ``initialize_all_databases``: entry points get their databases from the
    services bundle or the shared factory (ADR-250 section 6).
    """
    tree = ast.parse((PACKAGE / "config.py").read_text(encoding="utf-8"))
    bound = {
        target.id
        for node in tree.body
        if isinstance(node, (ast.Assign, ast.AnnAssign))
        for target in (node.targets if isinstance(node, ast.Assign) else [node.target])
        if isinstance(target, ast.Name)
    }
    functions = {
        node.name for node in tree.body if isinstance(node, ast.FunctionDef)
    }
    assert not {name for name in bound if name.endswith("_db")}
    assert not {
        name
        for name in functions
        if (name.startswith("get_") and name.endswith("_db_lazy"))
        or name == "initialize_all_databases"
    }


def _holds_connection(db) -> bool:
    local = getattr(db, "_local", None) or db._thread_local
    return getattr(local, "conn", None) is not None


@pytest.mark.unit
def test_open_profile_storage_opens_the_given_paths_and_closes_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tldw_chatbook.config as config
    from tldw_chatbook.app_services import open_profile_storage
    from tldw_chatbook.DB.console_execution_owner import ConsoleExecutionOwner

    seeded: list[object] = []
    monkeypatch.setattr(config, "seed_builtin_content", seeded.append)
    runs_path = tmp_path / "runs.db"
    with ConsoleExecutionOwner.acquire(runs_path) as owner:
        storage = open_profile_storage(
            client_id="factory-test",
            chachanotes=tmp_path / "chachanotes.db",
            media=tmp_path / "media.db",
            prompts=tmp_path / "prompts.db",
            workspaces=tmp_path / "workspaces.db",
            agent_runs=runs_path,
            agent_runs_execution_owner=owner,
        )
        databases = [
            storage.chachanotes,
            storage.media,
            storage.prompts,
            storage.workspaces,
            storage.agent_runs,
        ]
        try:
            assert seeded == []  # built-in content only when asked; only the TUI asks
            assert all(_holds_connection(db) for db in databases)
        finally:
            storage.close()
        assert not any(_holds_connection(db) for db in databases)
        owner.require_current(runs_path)

    only = open_profile_storage(
        client_id="factory-test",
        chachanotes=tmp_path / "chachanotes.db",
        seed_builtin_content=True,
    )
    assert seeded == [only.chachanotes]
    assert (only.media, only.prompts, only.workspaces, only.agent_runs) == (None,) * 4
    only.close()


@pytest.mark.unit
def test_open_profile_storage_requires_a_native_owner_for_run_store(tmp_path: Path) -> None:
    from tldw_chatbook.app_services import open_profile_storage
    from tldw_chatbook.DB.console_execution_owner import ConsoleExecutionUnavailable

    runs_path = tmp_path / "runs.db"
    with pytest.raises(ConsoleExecutionUnavailable, match="execution_owner_required"):
        open_profile_storage(client_id="factory-test", agent_runs=runs_path)
    assert not runs_path.exists()


@pytest.mark.unit
@pytest.mark.parametrize("check_integrity", [True, False])
def test_check_integrity_reaches_only_the_databases_that_have_the_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, check_integrity: bool
) -> None:
    import tldw_chatbook.config as config
    from tldw_chatbook.app_services import open_profile_storage

    seen: dict[str, object] = {}

    def recording(name: str) -> type:
        class Recording:
            def __init__(self, _path, **kwargs) -> None:
                seen[name] = kwargs.get("check_integrity_on_startup")

            def close(self) -> None:
                pass

        return Recording

    for module, name in (
        ("ChaChaNotes_DB", "CharactersRAGDB"),
        ("Client_Media_DB_v2", "MediaDatabase"),
        ("Prompts_DB", "PromptsDatabase"),
        ("Workspace_DB", "WorkspaceDB"),
        ("AgentRuns_DB", "AgentRunsDB"),
    ):
        monkeypatch.setattr(f"tldw_chatbook.DB.{module}.{name}", recording(name))
    monkeypatch.setattr(config, "load_console_library_migration_seed", lambda: None)

    open_profile_storage(
        client_id="factory-test",
        chachanotes=tmp_path / "c.db",
        media=tmp_path / "m.db",
        prompts=tmp_path / "p.db",
        workspaces=tmp_path / "w.db",
        agent_runs=tmp_path / "r.db",
        check_integrity=check_integrity,
    ).close()

    assert seen == {
        "CharactersRAGDB": check_integrity,
        "MediaDatabase": check_integrity,
        "PromptsDatabase": check_integrity,
        "WorkspaceDB": None,  # no startup integrity check to pass it to
        "AgentRunsDB": None,
    }


@pytest.mark.unit
def test_open_profile_storage_closes_what_it_opened_when_one_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tldw_chatbook import app_services

    opened: list[object] = []
    real_open = app_services.open_chachanotes_db

    def recording_open(*args, **kwargs):
        opened.append(real_open(*args, **kwargs))
        return opened[-1]

    def refuse(*_args, **_kwargs):
        raise RuntimeError("media refused")

    monkeypatch.setattr(app_services, "open_chachanotes_db", recording_open)
    monkeypatch.setattr(app_services, "open_media_db", refuse)
    with pytest.raises(RuntimeError, match="media refused"):
        app_services.open_profile_storage(
            client_id="factory-test",
            chachanotes=tmp_path / "chachanotes.db",
            media=tmp_path / "media.db",
        )
    assert len(opened) == 1
    assert not _holds_connection(opened[0])


@pytest.mark.unit
def test_profile_storage_close_logs_failures_by_type_and_never_raises(
    tmp_path: Path,
) -> None:
    from loguru import logger

    from tldw_chatbook.app_services import ProfileStorage, open_profile_storage

    class Broken:
        def close(self) -> None:
            raise OSError("secret-path")

    media = open_profile_storage(client_id="factory-test", media=tmp_path / "m.db").media
    messages: list[str] = []
    sink = logger.add(lambda message: messages.append(str(message)), level="WARNING")
    try:
        ProfileStorage(chachanotes=Broken(), media=media).close()
    finally:
        logger.remove(sink)
    assert not _holds_connection(media)  # one failure does not stop the others
    assert any("database=Broken error=OSError" in m for m in messages), messages
    assert not any("secret-path" in m for m in messages)


def _mcp_server_with_real_notes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """The real ``_init_databases()`` over temp paths, real notes service included.

    ``__new__`` skips ``__init__``, so this needs neither the ``mcp`` extra nor
    any configuration.
    """
    import tldw_chatbook.config as config
    from tldw_chatbook.MCP import server as mcp_server_module

    monkeypatch.setattr(config, "get_chachanotes_db_path", lambda: tmp_path / "c.db")
    monkeypatch.setattr(config, "get_media_db_path", lambda: tmp_path / "m.db")
    monkeypatch.setattr(config, "load_console_library_migration_seed", lambda: None)
    instance = mcp_server_module.TldwMCPServer.__new__(mcp_server_module.TldwMCPServer)
    instance._init_databases()
    return instance


def _mcp_main_serving(monkeypatch: pytest.MonkeyPatch, instance, serve):
    """The real ``main()``, with ``serve`` standing in for the stdio gateway."""
    from tldw_chatbook.MCP import server as mcp_server_module

    async def run(_transport: str) -> int:
        await serve()
        return 0

    monkeypatch.setattr(instance, "run", run)
    monkeypatch.setattr(mcp_server_module, "TldwMCPServer", lambda: instance)
    return mcp_server_module.main()


@pytest.mark.unit
def test_per_user_notes_handles_open_through_the_factory_opener(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """TASK-41045 AC#1: the MCP server's per-user notes handles come from the
    shared opener, with the user id as client id."""
    from tldw_chatbook import app_services

    instance = _mcp_server_with_real_notes(monkeypatch, tmp_path)
    opened: list[tuple[str, str]] = []
    real_open = app_services.open_chachanotes_db

    def recording_open(path, *, client_id, **kwargs):
        opened.append((str(path), client_id))
        return real_open(path, client_id=client_id, **kwargs)

    monkeypatch.setattr(app_services, "open_chachanotes_db", recording_open)
    try:
        instance.notes_service.notes_db("mcp-user")
    finally:
        instance.notes_service.close_all_user_connections()
        instance.storage.close()

    assert opened == [(instance.chachanotes_db.db_path_str, "mcp-user")]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_mcp_main_shutdown_leaves_no_notes_handle_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """TASK-41045 AC#2/#3: the note tools open their per-user handle on an
    ``asyncio.to_thread`` worker, out of reach of a calling-thread close.
    The real ``main()`` shutdown must still close every handle on the file."""
    instance = _mcp_server_with_real_notes(monkeypatch, tmp_path)
    database = instance.chachanotes_db
    handles: list[sqlite3.Connection] = []

    async def serve() -> None:
        # As the create_note tool does (MCP/server.py).
        await asyncio.to_thread(
            instance.notes_service.add_note,
            user_id="mcp-user",
            title="Shutdown",
            content="a per-user handle",
        )
        handles.extend(database._connection_quiescence._connections.values())

    assert await _mcp_main_serving(monkeypatch, instance, serve) == 0

    assert len(handles) >= 2  # the server's own handle and the per-user one
    assert database.registered_connection_count() == 0
    for handle in handles:  # native proof, not only registry bookkeeping
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            _ = handle.in_transaction


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("seconds", [0.5, 6.0], ids=["short", "past-the-quiesce"])
async def test_mcp_main_shutdown_waits_for_a_note_write_in_flight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seconds: float
) -> None:
    """TASK-41045 AC#2: asyncio cannot cancel a worker thread, so a note write
    still running when ``run()`` returns must not reopen a handle afterwards.

    Six seconds outlasts the 5 s quiesce: a drain that gave up sooner would
    refuse the write and lose the note.
    """
    instance = _mcp_server_with_real_notes(monkeypatch, tmp_path)
    writes: list[asyncio.Future] = []

    async def serve() -> None:
        started = threading.Event()

        def late_write():
            started.set()
            time.sleep(seconds)  # main() is past a close that does not wait by then
            return instance.notes_service.add_note(
                user_id="mcp-user", title="Late", content="in flight at shutdown"
            )

        writes.append(asyncio.get_running_loop().run_in_executor(None, late_write))
        await asyncio.to_thread(started.wait)

    assert await _mcp_main_serving(monkeypatch, instance, serve) == 0

    assert await writes[0]  # the write itself is not lost
    assert instance.chachanotes_db.registered_connection_count() == 0


@pytest.mark.unit
def test_mcp_main_shutdown_checkpoints_the_wal_beside_another_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """TASK-41045 AC#2: SQLite checkpoints on a close only when no other process
    has the file open, as a running TUI has, so the shutdown must do it itself."""
    instance = _mcp_server_with_real_notes(monkeypatch, tmp_path)
    wal = tmp_path / "c.db-wal"

    async def serve() -> None:
        await asyncio.to_thread(
            instance.notes_service.add_note,
            user_id="mcp-user",
            title="Checkpoint",
            content="in the WAL until a checkpoint",
        )
        assert wal.stat().st_size > 0

    # An idle connection, held until this process closes the pipe.
    hold_open = (
        "import sqlite3, sys; db = sqlite3.connect(sys.argv[1]);"
        "db.execute('SELECT COUNT(*) FROM notes').fetchall();"
        "print('open', flush=True); sys.stdin.read(); db.close()"
    )
    with subprocess.Popen(
        [sys.executable, "-I", "-c", hold_open, str(tmp_path / "c.db")],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as other_process:
        assert other_process.stdout.readline() == "open\n"
        assert asyncio.run(_mcp_main_serving(monkeypatch, instance, serve)) == 0
        assert other_process.poll() is None  # it held the file to the end
        assert wal.stat().st_size == 0


@pytest.mark.unit
def test_mcp_close_finishes_when_the_notes_file_does_not_quiesce(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """TASK-41045: a failed quiesce is logged by type, and this thread's handles
    close all the same."""
    from loguru import logger

    instance = _mcp_server_with_real_notes(monkeypatch, tmp_path)

    def refuse(**_kwargs):
        raise TimeoutError("secret-path")

    monkeypatch.setattr(instance.chachanotes_db, "quiesce_connections", refuse)
    messages: list[str] = []
    sink = logger.add(lambda message: messages.append(str(message)), level="WARNING")
    try:
        instance.close()
    finally:
        logger.remove(sink)

    assert not _holds_connection(instance.chachanotes_db)
    assert not _holds_connection(instance.media_db)
    assert any("did not quiesce: TimeoutError" in m for m in messages), messages
    assert not any("secret-path" in m for m in messages)


pytestmark = [pytest.mark.bootstrap_profile]


def _misaligned(app) -> list[str]:
    from tldw_chatbook.app_services import ApplicationServices

    assert isinstance(app.services, ApplicationServices)
    wrong = []
    for attr, path in ALIASES:
        field = app.services
        for part in path.split("."):
            field = getattr(field, part)
        if getattr(app, attr) is not field:
            wrong.append(f"app.{attr} is not services.{path}")
    return wrong


@private_profile_test
def test_every_alias_is_the_bundle_field_after_construction(request) -> None:
    from Tests.UI.app_factory import _build_test_app

    assert not _misaligned(_build_test_app())


@private_profile_test
def test_no_narrowly_built_service_holds_or_returns_the_app(request) -> None:
    from Tests.UI.app_factory import _build_test_app

    app = _build_test_app()
    app.chachanotes_db = object()  # the factory app opens none, so has no study/quiz
    app._wire_study_services()
    scheduling, handler = app.scheduling_service, app._get_automation_definition_handler()
    search, provider = app.library_rag_search_service, app.server_context_provider
    toasts = {  # service -> the attribute that holds its toast callable
        app.local_media_reading_service: "notify",
        app.local_watchlists_service: "notify",
        app.local_study_service: "notify",
        app.local_quiz_service: "notify",
        app.local_research_service: "notify",
        app.daily_report_demo_service: "_toast",
        handler: "notify",
        app._briefing_job_handler: "_notify",
        app.scheduler_loop.handlers["reminder"]: "notify",
    }
    logs = app.services.platform.logs_service
    services = [scheduling, search, provider, logs, *toasts]
    assert {type(service).__name__ for service in services} == NARROWLY_BUILT

    def holds(value) -> bool:
        if isinstance(value, partial):
            return any(holds(part) for part in (*value.args, *value.keywords.values()))
        return value is app

    offenders = {
        f"{type(service).__name__}.{name}"
        for service in services
        for name, value in vars(service).items()
        if holds(value)
        or (name.endswith("_getter") and value is not None and holds(value()))
    }
    assert not offenders, f"hold or return the app: {sorted(offenders)}"

    # What they receive instead still reaches the app's own members.
    from tldw_chatbook.Scheduling.automation_health import compute_local_health

    wrong = {
        type(service).__name__
        for service, name in toasts.items()
        if getattr(service, name) != app.notify
    }
    assert not wrong, f"their toast is not app.notify: {sorted(wrong)}"
    assert scheduling.local_health == app._local_automation_health
    row = {"family": "recurring_question", "config": {}}
    assert scheduling.local_health(row) == compute_local_health(app, row)
    assert scheduling.local_health(row) != compute_local_health(None, row)
    assert handler.rag_search_service_getter() is app.library_rag_search_service
    unread = [
        name
        for name in (
            "notes_user_id",
            "notes_scope_service",
            "media_reading_scope_service",
            "chachanotes_db",
            "prompt_scope_service",
        )
        if getattr(search, f"_{name}_getter")() is not getattr(app, name)
    ]
    assert not unread, f"the Library search getters do not read the app's {unread}"
    assert search._rag_cache_getter == app._cached_rag_service
    assert search._rag_cache_setter == app._cache_rag_service
    # The provider reads the app's lazily built store, the one the app hands out.
    assert provider._credential_store_factory() is app.server_credential_store
    # LogsViewService is wired at construction time (no splash hook required) and
    # reaches app's session buffer without holding app directly or transitively.
    assert logs._read_buffer_snapshot is not None
    assert logs._read_all_lines is not None
    app._logs_session_buffer.append("INFO", "test.probe", "bundle-wired-entry")
    assert logs.source_record_count() == 1
    assert "bundle-wired-entry" in logs.build_copy_all().text

    def _deep_holds_app(obj: object, seen: set[int]) -> bool:
        oid = id(obj)
        if oid in seen:
            return False
        seen.add(oid)
        if obj is app:
            return True
        if isinstance(obj, partial):
            return any(
                _deep_holds_app(part, seen)
                for part in (obj.func, *obj.args, *obj.keywords.values())
            )
        bound_self = getattr(obj, "__self__", None)
        if bound_self is not None and _deep_holds_app(bound_self, seen):
            return True
        closure = getattr(obj, "__closure__", None) or ()
        for cell in closure:
            try:
                if _deep_holds_app(cell.cell_contents, seen):
                    return True
            except ValueError:
                pass
        try:
            d = vars(obj)
        except TypeError:
            d = None
        if d:
            for val in d.values():
                if _deep_holds_app(val, seen):
                    return True
        return False

    assert not _deep_holds_app(logs, set()), (
        "LogsViewService must not hold app directly or transitively"
    )


@private_profile_test
@pytest.mark.asyncio
async def test_every_alias_is_still_the_bundle_field_after_mount(request) -> None:
    from Tests.UI.app_factory import _build_test_app

    app = _build_test_app()
    async with app.run_test(size=(180, 48)) as pilot:
        await pilot.pause()
        # After the deferred post-mount setup too, not just the first frame.
        deadline = asyncio.get_running_loop().time() + 60
        while not getattr(app, "_ui_ready", False):
            assert asyncio.get_running_loop().time() < deadline, "app never reached _ui_ready"
            await asyncio.sleep(0.05)
        assert not _misaligned(app)


@private_profile_test
def test_the_in_app_mcp_delegate_reads_the_bundle_storage(request) -> None:
    """TASK-36947.6: the TUI wiring hands the in-app MCP delegate the services
    bundle's storage; before the bundle exists it reports the DBs unavailable."""
    from Tests.UI.app_factory import _build_test_app

    app = _build_test_app()
    delegate = app.local_mcp_control_service.runtime_delegate
    assert delegate._storage_provider is not None
    assert delegate._storage_provider() is app.services.storage
    services = app.services
    del app.services  # as before ``_publish_application_services``
    try:
        with pytest.raises(RuntimeError, match="database is unavailable"):
            delegate._require_chachanotes_db()
    finally:
        app.services = services
