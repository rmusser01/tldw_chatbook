"""Modules a Console's first send imports lazily, warmed at idle (TASK-33620.15.5).

Measured live on origin/dev 4de437a5c5 (Anthropic haiku, 160x45, a probe
recording every module imported on the UI thread): between Enter and the
provider call, a Console's first send after launch imported 52 modules and
three packages on the UI loop, inside the send's own callbacks (56 imports in
all, one by the dictionary-summary sync tick): hook preparation and the hooks
v2 package, the response-rules package, the visual transcript with PIL, the
agent's tool providers (one defines pydantic models at import) and the
run-start catalog. They are lazy on purpose (each is kept off the ADR-097
UI-ready census), so the first send paid them while the user waited, in
run-start callbacks of 40-118 ms. After the provider call it imported nine
more, the canvas settlement's in one callback of 157 ms CPU.

The app's post-UI-ready pre-import pass (``TldwCli._preimport_heavy_screens``,
a daemon thread behind the same on/off switch, off in the census) imports them
after the speculative screen routes, paced like them, then parses the built-in
MCP manifest's source once (every send's configuration capture reads that
manifest). Its completion re-freezes the heap on the UI loop when the Console
is idle, so a first send finds these modules frozen; otherwise it requests
Console idle heap maintenance (ADR-198, TASK-33620.15.57). Nothing moves before
UI-ready.
TASK-33620.15.14: run first, the warm-up pushed every screen import back by
its own time, so a Library click one second after the Console's first frame
found Library cold in 8 of 8 launches (0 of 8 on origin/dev) and imported
about 200 modules on the UI loop; after the routes, a first navigation sees
origin/dev's timing.

The thread parks before each import while accepted Console work owns the
loop, so a send races the warm-up only when it arrives mid-import. A send that
needs the module being imported blocks on Python's per-module import lock no
longer than its own import would have taken; one that needs a different module
shares the GIL with that import instead.
``Tests/UI/test_console_first_send_import_cycles.py`` keeps the list free of
module-level import cycles, which two threads could otherwise deadlock on.

A step that has started runs to its end, so a navigation that arrives
mid-step shares the GIL with the rest of it. TASK-33620.15.18 measured that
live: imported whole, ``Canvas.native_authority`` was one 63-70 ms-CPU step
(it loaded aiohttp, html5lib and tinycss2), and a Library click sent as it
began drew Library's first frame a paired median +48.6 ms later than without
the warm-up.
So each third-party package the send path loads is its own step, listed
after its dependencies; the heaviest left is aiohttp (about 37 ms CPU).

ADR-097's row for this list (``MAX_FIRST_SEND_WARMUP_ADDED_MODULES``) was full
and the owner declined a raise on 2026-10-31; on 2026-11-21 the owner raised
it for TASK-40608's project-chat block at the end of the list (see ADR-097's
ledger). Outside that block the rule below still holds. TASK-33620.15.53 measured a
first send after the warm-up (origin/dev e8eeae7db9) still loading the review
service on the UI loop (``console_code_review`` with four
``Agents.code_review_*`` modules: median 19 ms at load1 ~20, 117 ms at load1
~120) and ``agent_lesson_promotion``. The latter took the row's last slot. An
ordinary turn no longer loads the review service at all (run start checks
``code_review_models.review_turn_possible`` first), and a review turn loads it
on its composition's worker thread. So a module the send needs that cannot be
listed must leave the send's UI-loop path some other way.

Keep the list to modules the send path really imports, in the order it does
(a package's dependencies first); ``Tests/UI/test_console_first_send_preimport.py``
checks that each is still lazy at UI-ready, that the harness's send imports
nothing lazy beyond it, and that no step loads a third-party package it does
not name.
"""

from __future__ import annotations

import importlib
import time
from collections.abc import Callable, Iterator
from typing import Any

from loguru import logger

from tldw_chatbook.Utils.ui_responsiveness import (
    INPUT_QUIET_SECONDS,
    seconds_since_navigation_input,
)

#: In first-send order. Before acceptance: the acknowledgement, the received
#: intent and admission. After it, run start: hook preparation, compaction
#: preflight, the durable commit, response rules, the agent's tool providers
#: and the run-start catalog; then the stream and the run's end.
FIRST_SEND_MODULES: tuple[str, ...] = (
    "tldw_chatbook.UI.Console_Modules.send_acknowledgement",
    "tldw_chatbook.UI.Console_Modules.sent_draft",
    "tldw_chatbook.Chat.console_received_intent",
    "tldw_chatbook.Chat.console_configuration_preparation",
    "tldw_chatbook.Chat.console_settings_persistence",
    "tldw_chatbook.Chat.console_preparation_reads",
    "tldw_chatbook.Chat.console_configuration_capture",
    "tldw_chatbook.UI.Console_Modules.turn_admission",
    "tldw_chatbook.MCP.console_snapshot",
    # TASK-33620.15.53: the capacity check's tool-surface preview (a durable
    # chat's first message) and run start's managed-skill gate import it.
    "tldw_chatbook.Agents.agent_lesson_promotion",
    "tldw_chatbook.Chat.console_send_start",  # TASK-36610: opened at acceptance.
    "tldw_chatbook.Chat.console_received_turn",
    "tldw_chatbook.Chat.console_saved_sessions",
    "tldw_chatbook.DB.mobile_consolidation_receipts",
    "tldw_chatbook.Agents.scratch_admission",
    "tldw_chatbook.Chat.console_send_diagnostics",
    "tldw_chatbook.Chat.console_automatic_submission",
    "tldw_chatbook.Chat.console_plugin_context",
    "tldw_chatbook.Chat.console_hook_preparation",
    "tldw_chatbook.Agents.hook_permissions",
    "tldw_chatbook.Agents.run_hooks",
    "tldw_chatbook.Agents.automatic_work_runtime",
    "tldw_chatbook.Chat.console_references",
    "tldw_chatbook.Agents.hooks_v2.lifecycle",
    "tldw_chatbook.Agents.hooks_v2.matching",
    "tldw_chatbook.Agents.hooks_v2.models",
    "tldw_chatbook.Agents.hooks_v2.validation",
    "tldw_chatbook.Agents.hooks_v2.checkpoints",
    "tldw_chatbook.Agents.hooks_v2.engine",
    "tldw_chatbook.Agents.hooks_v2.budgets",
    "tldw_chatbook.Agents.hooks_v2.command_executor",
    "tldw_chatbook.Agents.hooks_v2.ownership",
    "tldw_chatbook.Agents.hooks_v2.context",
    "tldw_chatbook.Chat.console_legacy_flat_roots",
    # The same module warms the bounded local template and tool metadata read.
    "tldw_chatbook.Chat.console_context_window",
    "tldw_chatbook.Chat.console_visual_transcript",
    "tldw_chatbook.Chat.console_predispatch_block",
    "tldw_chatbook.Chat.console_native_commit",
    "tldw_chatbook.Chat.console_prompt_mixin_service",
    "tldw_chatbook.DB.console_prompt_mixins",
    "tldw_chatbook.Chat.console_pre_provider_stop",
    # A plain first send also checks for saved continuation owners and
    # enters the shared stream lifecycle. The editor stays lazy.
    "tldw_chatbook.Chat.console_reasoning_prefill_controller",
    "tldw_chatbook.Chat.console_continuation_binding",
    "tldw_chatbook.Chat.console_trace_row_sources",
    "tldw_chatbook.Chat.response_rules.generation",
    "tldw_chatbook.Chat.response_rules.builder",
    "tldw_chatbook.Chat.response_rules.evaluator",
    "tldw_chatbook.Chat.response_rules.models",
    "tldw_chatbook.Chat.response_rules.repository",
    "tldw_chatbook.Chat.response_rules.resources",
    "tldw_chatbook.Chat.response_rules.runtime",
    "tldw_chatbook.Chat.response_rules.corrections",
    "tldw_chatbook.Chat.response_rules.evidence",
    "tldw_chatbook.Chat.response_rules.store",
    "tldw_chatbook.Chat.response_rules.resolution",
    "tldw_chatbook.Chat.response_rules.chat_state",
    "tldw_chatbook.UI.Console_Modules.response_rules",
    # Not app_served: TldwCli.on_mount imports it (_start_served_canvas_control).
    # Guardian wiring also completes before the deferred warm-up is scheduled.
    # TASK-41533: not textual_serve either. It was listed only as the served relay
    # publisher's dependency step, and no send imports it.
    "tldw_chatbook.Agents.local_tool_provider",
    "tldw_chatbook.Chat.console_run_start_tools",
    "tldw_chatbook.MCP.console_tool_preparation",
    "tldw_chatbook.Character_Chat.world_info_resolver",
    "tldw_chatbook.Agents.persona_policy",
    "tldw_chatbook.Tools.character_tool_service",
    "tldw_chatbook.Tools.git_tool_impls",
    "tldw_chatbook.Tools.web_tool_impls",
    "tldw_chatbook.Agents.ask_user_questions",
    "tldw_chatbook.Agents.fs_read_ledger",
    "tldw_chatbook.Chat.conversation_archive_actions",
    "tldw_chatbook.Agents.canvas_tool_provider",
    "tldw_chatbook.Chat.console_agent_reply",
    "tldw_chatbook.Chat.citation_key_first_use",
    "tldw_chatbook.Canvas.guide",
    "tldw_chatbook.Chat.console_stream_persistence",
    "tldw_chatbook.Chat.provider_rate_limits",
    # The run's end: canvas settlement (one UI-loop callback of 157 ms CPU on
    # a loaded host), remote sessions and citation counts. Its third-party
    # packages come first, each after its dependencies, then the canvas
    # modules leaves first: imported whole, native_authority was one step of
    # 63-70 ms CPU that a navigation could not park (TASK-33620.15.18).
    "webencodings",
    "six",
    "html5lib",
    "tinycss2",
    "multidict",
    "propcache",
    "yarl",
    "frozenlist",
    "aiosignal",
    "aiohappyeyeballs",
    "aiohttp",
    "tldw_chatbook.Canvas.capabilities",
    "tldw_chatbook.Canvas.control_protocol",
    "tldw_chatbook.Canvas.compiler",
    "tldw_chatbook.Canvas.gateway",
    "tldw_chatbook.Canvas.native_authority",
    "tldw_chatbook.Tools.remote_session_registry",
    "tldw_chatbook.UI.Console_Modules.citation_counts",
    # Reached by the send too; a live app has usually imported them already
    # (the sync tick, the scheduler, the composer's dictation-state sync), so
    # here they are dictionary hits.
    "tldw_chatbook.UI.Console_Modules.config_sync",
    "tldw_chatbook.emergency_stop",
    "tldw_chatbook.UI.Console_Modules.emergency_stop_hold",  # TASK-33620.1
    "tldw_chatbook.Chat.console_voice_input",
    # TASK-40608 (owner decision 2026-11-21, "Warm up after UI ready"): what a
    # first message in a PROJECT chat with local tools still imported after
    # every entry above: the remote-binding status read, the personal-context
    # service, the project-index service and the agent's local tool dispatch.
    # Measured on the TASK-40608 journey with the routes and the list above
    # already loaded. Third-party packages first, then the modules in reverse
    # start order, so each comes after what it loads.
    #
    # Not the whole of it. The warm-up's closing re-freeze books everything it
    # imported as runtime growth, which must stay under ADR-198's compaction
    # floor (50,000 objects; TASK-33620.15.57's test in
    # ``Tests/UI/test_console_first_send_preimport.py``). The list above books
    # 31,654; with every project-chat module it was 53,988. Left for the first
    # project message to import, about 0.2 s there: the plugin services
    # (``Plugins.*``), trace capture (``Chat.console_trace_*``), the profile
    # tool provider and ``anyio``. They cost the most objects per second of
    # import. TASK-47146: profile bootstrap now reads the restore marker
    # without recovery catalogs and resolves interviews only on demand.
    # Binding status uses the lightweight transport models. Measured
    # 2026-11-27 on dev c0a999302f: 44,271 booked with this block (44,322
    # and 44,305 in two later measurements).
    "cryptography",
    "tldw_chatbook.Agents.tool_disclosure_diagnostics",
    "tldw_chatbook.Agents.run_webhooks",
    "tldw_chatbook.Agents.local_tool_dispatch",
    "tldw_chatbook.Agents.tool_arg_coercion",
    "tldw_chatbook.UI.Console_Modules.approval_feedback",
    "tldw_chatbook.Chat.permission_summary_service",
    "tldw_chatbook.UI.Console_Modules.approval_controls",
    "tldw_chatbook.Agents.local_tool_authority",
    "tldw_chatbook.Chat.console_approval_feedback",
    "tldw_chatbook.Agents.tool_output",
    "tldw_chatbook.Chat.refused_stream",
    "tldw_chatbook.Agents.goal_storage_lifetime",
    "tldw_chatbook.Chat.stream_stall_watchdog",
    "tldw_chatbook.Chat.console_streaming_request",
    "tldw_chatbook.Agents.approval_observation",
    "tldw_chatbook.Agents.fallback_chain",
    "tldw_chatbook.Agents.agent_request_execution",
    "tldw_chatbook.Agents.agent_run_tools",
    "tldw_chatbook.Agents.agent_native_execution",
    "tldw_chatbook.Chat.console_tool_activity",
    "tldw_chatbook.Canvas.authoring",
    "tldw_chatbook.Agents.fleet_message_tools",
    "tldw_chatbook.DB.fleet_progress_repository",
    "tldw_chatbook.Agents.fleet_messages",
    "tldw_chatbook.Chat.console_agent_preparation",
    "tldw_chatbook.Agents.native_source_storage",
    "tldw_chatbook.Agents.archive_recovery_tool_provider",
    "tldw_chatbook.Personal_Context.proposal_service",
    "tldw_chatbook.Chat.console_personal_context",
    "tldw_chatbook.UI.Console_Modules.view_workers",
    "tldw_chatbook.Personal_Context.native_compatibility",
    "tldw_chatbook.Personal_Context.bootstrap",
    "tldw_chatbook.Personal_Context.paths",
    "tldw_chatbook.Personal_Context",
    "tldw_chatbook.Personal_Context.context_service",
    "tldw_chatbook.Personal_Context.service",
    "tldw_chatbook.Personal_Context.settings_provenance",
    "tldw_chatbook.Personal_Context.repository",
    "tldw_chatbook.Personal_Context.repository_models",
    "tldw_chatbook.Personal_Context.repository_keys",
    "tldw_chatbook.Personal_Context.key_protector",
    "tldw_chatbook.Personal_Context.runtime_policy",
    "tldw_chatbook.Personal_Context.lexical_match",
    "tldw_chatbook.Personal_Context.crypto",
    "tldw_chatbook.Agents.virtual_cli_provider",
    "tldw_chatbook.Tools.virtual_cli_impls",
    "tldw_chatbook.Chat.approval_presentation",
    "tldw_chatbook.Workspaces.project_index.runtime",
    "tldw_chatbook.Workspaces.project_index.service",
    "tldw_chatbook.Workspaces.project_index.scanner",
    "tldw_chatbook.Tools.project_index_scan_protocol",
    "tldw_chatbook.Utils.project_index_lifetime",
    "tldw_chatbook.DB.Workspace_Project_Index_DB",
    "tldw_chatbook.Workspaces.project_index.models",
    "tldw_chatbook.Workspaces.project_index",
    "tldw_chatbook.Chat.console_project_index_preparation",
    "tldw_chatbook.Chat.console_token_rate",
    "tldw_chatbook.Chat.console_provider_composition",
    "tldw_chatbook.Chat.console_project_dispatch",
    "tldw_chatbook.Chat.console_provider_request_preparation",
    "tldw_chatbook.Agents.first_request_schemas",
    "tldw_chatbook.Agents.first_request_window",
    "tldw_chatbook.Chat.console_change_review_read",
    "tldw_chatbook.Backup_Recovery.dictionary_source_job",
    "tldw_chatbook.RAG_Search.simplified.active_config",
    "tldw_chatbook.Tools.remote_binding_status",
    "tldw_chatbook.Agents.legacy_hook_ownership",
    "tldw_chatbook.Chat.console_skill_cost_report",
)


# The executor factory runs during agent send preparation. Keep its imports
# off the UI thread for profiles which actually have an SSH workspace.
SSH_FIRST_SEND_MODULES = (
    "tldw_chatbook.Tools.remote_workspace_transport",
    "tldw_chatbook.Tools.remote_workspace_executor",
    "tldw_chatbook.Tools.remote_session_frames",
    "tldw_chatbook.Tools.remote_worker_bundle",
    "tldw_chatbook.Tools.remote_binding_locator",
    "tldw_chatbook.Tools.build_remote_worker_bundle",
)


# TASK-33620.15.56/.58: additional cold imports observed on a real send.
# Keep these out of speculative boot (ADR-097). Only an actual send with
# accepted hook permissions pays for them, on its existing preparation worker.
SEND_PREPARATION_MODULES = (
    "tldw_chatbook.Chat.console_gateway_reasoning",
    "tldw_chatbook.Chat.console_compaction_native_prefill",
    "tldw_chatbook.Chat.console_tool_surface_preview",
    "tldw_chatbook.RAG_Search.scope_evidence",
    "tldw_chatbook.Chat.console_external_file_search",
    "tldw_chatbook.Chat.console_local_review_hook",
    "tldw_chatbook.Chat.console_agent_canvas",
)


def prepare_send_imports(provider: str) -> None:
    """Resolve send dependencies before returning from native preparation."""
    modules = SEND_PREPARATION_MODULES
    if provider.lower() in {
        "llama.cpp",
        "llama_cpp",
        "local_llamacpp",
        "llamafile",
        "local_llamafile",
    }:
        modules += ("tldw_chatbook.LLM_Management.llamacpp_connection",)
    for name in modules:
        try:
            importlib.import_module(name)
        except Exception:
            # As with idle warming, report an unavailable dependency only
            # when its actual feature is used.
            continue


def preimport_first_send_modules(app: Any, on_complete: Callable[[], None]) -> None:
    """Warm ordinary imports, optional SSH execution, then the MCP manifest.

    Runs on the pre-import daemon thread after the screen routes, and never
    raises: a fault anywhere in it, the app's own pacing and park included,
    ends the warm-up quietly. Paced like the routes: before each import the
    thread parks while a navigation or accepted Console work owns the loop
    (so a send that starts first imports what it needs itself, as before),
    then gives the UI loop a pause as long as the previous import took (the
    app's pre-import pacing). It also waits until no navigation input has arrived for
    ``INPUT_QUIET_SECONDS`` and parks again, so a click's navigation finds
    no new step started under it. A module that fails to import is left to fail
    again, identically, where the send imports it (a failed import is never
    cached). The completion is a step too: it is dispatched to the UI loop
    behind the same park and input wait, and there it re-freezes the heap
    when the Console is idle, or else requests the Console's idle maintenance
    (TASK-33620.15.57). Imports can overlap foreground work, so their
    additions use a runtime full collection and growth accounting rather than
    exempt boot freezes (TASK-33620.15.50).

    Args:
        app: The running ``TldwCli``. Its ``_shutting_down`` stops the
            warm-up; ``_screen_preimport_pacing()`` and
            ``_pause_between_preimports()`` pace it.
        on_complete: App-owned completion request, dispatched on the UI loop.
    """
    try:
        _warm_first_send(app, on_complete)
    except Exception as exc:  # noqa: BLE001 -- a speculative warm-up
        logger.debug("First-send warm-up stopped (error_type={})", type(exc).__name__)


def _is_shutting_down(app: Any) -> bool:
    try:
        return app._shutting_down
    except AttributeError:
        return False


def _pause(app: Any, gap: float) -> None:
    """The pass's gap and park, then wait out recent input and park again."""
    app._pause_between_preimports(gap)
    while True:
        if _is_shutting_down(app):
            return
        quiet = seconds_since_navigation_input()
        if quiet >= INPUT_QUIET_SECONDS:
            return
        time.sleep(INPUT_QUIET_SECONDS - quiet)
        app._pause_between_preimports(0.0)


def _warmup_modules(app: Any) -> Iterator[str]:
    """Check for saved bindings on the daemon after the ordinary pass."""
    yield from FIRST_SEND_MODULES
    try:
        db = app.local_workspace_db
    except AttributeError:
        return
    if db is None or _is_shutting_down(app):
        return
    _pause(app, 0.0)
    if _is_shutting_down(app):
        return
    try:
        # Retire the daemon's SQLite handle before backup maintenance can
        # wait on a lease owned by a thread that has already exited.
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker

        has_ssh = run_finite_local_worker(db.has_runtime_binding, ("ssh-filesystem",))
    except Exception as exc:  # A speculative read must not prevent completion.
        logger.debug("SSH warm-up skipped (error_type={})", type(exc).__name__)
        return
    if has_ssh:
        yield from SSH_FIRST_SEND_MODULES


def _warm_first_send(app: Any, on_complete: Callable[[], None]) -> None:
    ratio, cap = app._screen_preimport_pacing()
    previous = 0.0
    for name in _warmup_modules(app):
        _pause(app, min(previous * ratio, cap))
        if _is_shutting_down(app):
            return
        started = time.monotonic()
        try:
            importlib.import_module(name)
        except Exception as exc:  # noqa: BLE001 -- a speculative warm-up
            logger.debug(
                "First-send pre-import failed (module={}, error_type={})",
                name,
                type(exc).__name__,
            )
        previous = time.monotonic() - started
    _pause(app, min(previous * ratio, cap))
    if _is_shutting_down(app):
        return
    try:
        from tldw_chatbook.MCP.server import prime_local_manifest_source

        prime_local_manifest_source()
    except Exception as exc:  # noqa: BLE001 -- a speculative warm-up
        logger.debug(
            "First-send manifest warm-up failed (error_type={})", type(exc).__name__
        )
    _pause(app, 0.0)
    if _is_shutting_down(app):
        return
    app.call_from_thread(on_complete)
