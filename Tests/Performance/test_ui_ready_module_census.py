"""`sys.modules` census at `_ui_ready` (TASK-22213).

The import-weight guard (`test_app_import_weight.py`) and the closure guards
(`Tests/Packaging/test_*_closure.py`) all measure the IMPORT phase -- and the
2026-08-24 holistic perf review (finding 22213) showed warm boot-to-ready
regressing ~11% while every one of them stayed green, because the growth was
on the legs they cannot see: modules imported while the initial Chat screen
MOUNTS. A deferral that merely moves an import from module scope into a
mount-path function keeps every import guard green and the user waiting
exactly as long. This guard closes that class: it boots the real app
headless (Textual Pilot) against a scratch profile, waits for
``TldwCli._ui_ready`` -- the same flag the review's TTI probes measure to --
and censuses this repo's modules at that moment.

What it pins:

* ``MAX_TLDW_MODULES_AT_UI_READY`` -- the drift budget for the WARM boot:
  the profile is created by a throwaway first boot inside the test, and the
  census measures the second boot -- the recurring user experience, the
  same condition as the review's TTI metric. Measured 938-939 across
  consecutive warm boots, 2026-08-25, this branch (run-to-run wobble
  observed: +/-1). Budget 970: ~30 modules of headroom, mirroring the
  import-weight guard's just-above-reality philosophy. Re-measured 963 on
  2026-08-28 (dev b5eaa9cf64, TASK-23029): headroom is down to 7. Do NOT
  re-baseline against a fresh-profile boot: that measures ~975 and includes
  the first-boot residents below.
* The heavy deferred families stay off the whole first-paint window, not
  just off the import phase: ``Chunking``, ``RAG_Search.simplified``
  (TASK-21731's packages), and the trajectory family TASK-22213 deferred.

Known resident, deliberately NOT asserted absent: ``Internal_Prompts``
(10 modules). It is off the Chat IMPORT leg (see
``test_rag_boot_import_closure.py``), but the mount path still resolves it:
``chat_screen._ensure_console_agent_bridge`` imports
``Chat/console_agent_bridge.py``, whose module-scope catalog constants
(``CONSOLE_AGENT_OPERATING_PROMPT``, ``_KNOWN_SUBAGENT_PREFIXES``) need the
catalog. Measured marginal cost of the package with the app already
imported: **1.0-2.4 ms warm** -- not worth touching the security-relevant
``_is_subagent`` prefix-seeding mechanism for (the stability-over-quick-wins
ruling). If the bridge edge is ever made lazy, ADD the prefix to
``ABSENT_AT_READY_PREFIXES`` in the same commit.

RATCHET (TASK-23029 / ADR-097,
``backlog/decisions/097-boot-budget-ratchets.md``):
``MAX_TLDW_MODULES_AT_UI_READY`` never rises. On a breach, defer the new
mount-leg cost or shed equivalent cost elsewhere in the same PR; the only
other path is an explicit owner exception recorded in the ADR's exception
ledger. The breach message diffs the census against the pinned snapshot
(``boot_budget_snapshots/ui_ready_modules.txt``) so the new residents are
named; because a warm boot wobbles +/-1 module run-to-run, the snapshot is
diagnostic (it feeds the breach message and the headroom drift marker), not
a hard equality pin. Refresh it only via
``scripts/update_boot_budget_snapshots.py``. When a diet drops the measured
number well below the limit, LOWER the limit to measured + standard slack
(ADR-097's tightening convention) in that same PR.

First-boot residents (found by this guard's own first RED run, traced with
an ``__import__``-stack wrapper, 2026-08-25): a FRESH profile's very first
boot has the entire ``Chunking`` engine (34 modules) resident at ready,
via ``app.py _init_media_db -> Client_Media_DB_v2._initialize_schema ->
_apply_migration_v6_to_v7 -> Chunking._template_conversion``. That is
legitimate one-time migration work, so this guard warms the profile first
and censuses the SECOND boot -- which means first-boot/post-upgrade
residency is a documented blind spot of this census, not a covered case
(it is the 22200 post-upgrade-window family; a fix there should not need
this guard's permission).

Documented blind spots (be honest about what a census cannot see):

* It measures RESIDENCY, not time. Work moved into a function of an
  already-resident module still slows the mount invisibly; only a TTI probe
  (the review's interleaved method) sees that.
* The whole-registry screen pre-importer is pinned OFF here
  (``TLDW_SCREEN_PREIMPORT=0``): its payload lands seconds after ready on a
  daemon thread and would otherwise race the census nondeterministically.
  Pre-importer payload growth is finding 22214's territory, not this
  guard's.
* Deferred-startup timers (footer status, audio services, media cleanup;
  0.1-0.2 s) fire after the census moment: this is a first-paint snapshot,
  not a steady-state one. A module they import is invisible here.
* Only ``tldw_chatbook.*`` is budgeted. Third-party residency varies with
  installed extras, exactly as ``test_app_import_weight.py`` documents.
"""

from __future__ import annotations

import inspect
import json
import os
import subprocess
import sys
import types
import uuid
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

#: Drift budget for this repo's own modules resident at `_ui_ready` on a
#: WARM (second) boot. Measured 938-939 on 2026-08-25. RATCHET (ADR-097):
#: this constant never rises -- see the module docstring before touching it.
#: 970 -> 972 (2026-08-30, PR #2223): the network TLS trust policy
#: (task-21513) legitimately adds exactly one UI-ready resident
#: (``Utils.tls_trust`` -- imported eagerly for the settings category and
#: outbound-client policy); measured 969 macOS / 971 linux CI, so 972 keeps
#: the documented +/-1 wobble headroom. Snapshot refreshed via
#: ``scripts/update_boot_budget_snapshots.py --only ui-ready``.
#: 972 -> 973 (2026-09-07, PR #2480): per-conversation appearance adds
#: exactly one UI-ready resident -- ``Chat.console_appearance`` (the
#: metadata contract read by the browser merge). The picker modal and the
#: emoji catalog it re-awakens stay OFF the boot path via a deferred import
#: at open time, precisely so this ratchet does not grow for a modal used
#: a handful of times per session. Snapshot refreshed via
#: ``scripts/update_boot_budget_snapshots.py --only ui-ready``.
#: 973 -> 975 (2026-09-12, PR #2651, ADR-097 exception ledger): agent
#: provider routing adds exactly two UI-ready residents --
#: ``Agents.agent_routing`` and ``Chat.sampling_params`` -- pure,
#: dependency-free modules (375 / ~150 lines) riding the already-resident
#: AgentService import path. Deferring them would mean lazy-import surgery
#: across four resident core modules (agent_service, agent_models,
#: AgentRuns_DB, console_session_settings) for a microsecond-scale import
#: cost; the count grows for intentional feature surface, not drift.
#: Owner sign-off recorded in PR #2651. Snapshot refreshed via
#: ``scripts/update_boot_budget_snapshots.py --only ui-ready``.
#: 975 -> 1022 (2026-09-14, PR #2642, TASK-32562): owner-approved ADR-097
#: exception for backup startup admission/activation and registered storage
#: participants. Same-probe dev/current measurements: 975/1022 modules.
#: Preserve existing headroom; timing and absent-family guards are unchanged.
#: 1022 -> 1023 (2026-09-19, TASK-32851): the groq/openrouter handlers moved
#: out of LLM_API_Calls.py into focused provider-profile modules (groq.py,
#: openrouter.py) onto the hosted_chat engine. The code was already resident
#: inside LLM_API_Calls at first paint -- the split adds module objects, not
#: new mount work -- and app.py's provider map imports the names eagerly, so
#: lazy re-export surgery would buy nothing.
#: 1023 -> 1026 (2026-09-19, TASK-32852): deepseek.py + mistral.py provider
#: profiles and the shared legacy_line_stream.py shim join the same split;
#: same reasoning as the 1022 -> 1023 bump above.
#: 1026 -> 1027 (2026-09-21, inherited from TASK-32803.5, noted in PR #2766):
#: task-32803.5's utc_now_iso adoption (6888a05082) made Utils.timestamps
#: resident at _ui_ready via module-level imports in already-resident writers
#: (Chat.document_generator et al.). Same-probe dev/current measurement:
#: 1027/1027 -- pure origin/dev fails this census identically, so the +1 is
#: not PR #2766's cost (its modules ride the lazily-mounted evals screen and
#: are invisible to this census). Deferring it means lazy-import surgery
#: across another task's 53-writer sweep; attributed here instead.
#: Snapshot refreshed via ``scripts/update_boot_budget_snapshots.py --only ui-ready``.
# TASK-32856: Media_Generation core adds 2 ui-ready residents (measured
# 1030); limit = measured + the documented +/-1 warm-boot wobble.
# ADR-179 (PR #2828): tldw_chatbook.provider_registry is resident at boot
# (config.py needs CLOUD_PROVIDER_CONFIG_KEYS at import; stdlib-only leaf).
# hosted_provider_engine was deferred off this path in the same PR; dev
# measured 1031, this branch 1032. Owner-approved ADR-097 exception.
#: 1032 -> 1033 (2026-09-27, PR #2838, TASK-33009): owner-approved ADR-097
#: exception for Tools.remote_root_types, the SSH bindings' LocalRoot |
#: RemoteRoot descriptors (pure dataclasses; stdlib-only imports). Four
#: already-resident modules (console_chat_controller, tool_catalog,
#: workspace_file_roots, project_instruction_resolver/runtime) type-check
#: against it at ~50 sites, so deferring it is lazy-import surgery in hot
#: Console code for a microsecond-scale import -- the 1022 -> 1023 reasoning.
#: The SSH locator module WAS deferred off this path (registry_service).
# TASK-22504 (2026-10-11): `console_voice_input` (2,260 LOC) was deferred
# off the Chat first-paint leg (dictation/hands_free/realtime lazy-load it
# on first voice use; the composer's STATE_* constants and the app's
# speech-stack diagnostic load past ready). Measured 1033 -> 1031: the
# module itself plus `Utils.local_stt_providers`. Its heavier closure
# (STT coordinator/registry/routing, Backup_Recovery, config) was already
# resident through other boot legs, honestly attributed in the task notes.
#: 1031 -> 1037 (2026-11-05, TASK-38765; owner size waiver 2026-10-31): five
#: arch/p2 extractions merged red past this guard (the tour test failed first
#: and skipped the step). Each splits an already-resident module, so no new
#: code is resident: `DB.store_errors` (#3359, new exception bases),
#: `Chat.approval_formatting` (#3362, out of `chat_approval_card`),
#: `Chat.console_inspector_state` (#3363, out of `console_inspector_section`),
#: `Chat.console_capture_policy` and `Canvas.config_policy` (#3375, out of
#: `config.py`). Measured 1036 at dev 447628d08b; limit = measured + the
#: documented +/-1 warm-boot wobble, as TASK-32856 and PR #2223 pinned.
#: 1037 -> 1038 (2026-11-06, TASK-38951; owner size waiver 2026-10-31): the
#: Console control bar's compact Selects are `Widgets.prune_safe_select`'s
#: `PruneSafeSelect`, resident at ready. Measured 1037 alone; the bootbudget
#: step measured 1038 when `DB.character_conversation_search` also loaded
#: before ready (the +/-1 wobble). Limit = measured + 1, as above.
#: 1038 -> 1039 (2026-11-07, TASK-38987; owner size waiver): the shared
#: switch-interval owner `Utils.switch_interval` (ref-counted scopes for config
#: writes and Console preparation reads) is imported on first use, and a read
#: or write runs before ready. It is kept off the app-import path (687/688).
#: Limit = the 1038 measured + the documented +/-1 wobble, as above.
#: 1039 -> 1040 (2026-11-12, round-13 restack onto dev e0186fa10a (owner size
#: waiver): dev's own merges added `Agents.execution_capacity`,
#: `Agents.ordinary_tree`, `Agents.workflow_task_scope`,
#: `Chat.console_ordinary_tree` and `Workspaces.worktree_activity` (dev is at
#: 1040); measured.
#: 1040 -> 1042 (2026-11-22, TASK-40608; owner decision that day, ADR-097
#: ledger): two new modules are resident at ready.
#: `Backup_Recovery.held_connections` keeps the Console stores' SQLite
#: connections open between operations on Windows; `participants` binds it
#: when a store first takes a connection, which is before ready.
#: `Utils.textual_dispatch_fastpath` (cached handler lookup for Textual's
#: message pump) is installed when the app object is created, not at import
#: (the app-import row had no room: dev reads 687 of 688 there). Measured
#: 1042 on Windows, 1041 on Linux CI; limit = measured, as the row above.
#: 1042 -> 1041 (2026-12-03, TASK-41048): retiring the chat-sidebar RAG entry
#: points drops `RAG_Search.pipeline_builder_simple` from the Chat mount leg
#: (`chat_rag_events` no longer imports it). Same-probe macOS measurement:
#: 1039 at dev 6d60c2b7b1, 1038 here; the limit moves by that one module.
MAX_TLDW_MODULES_AT_UI_READY = 1041

#: Modules a thread other than the UI loop imports during boot, so whether
#: they are resident at ``_ui_ready`` depends on thread timing. They count on
#: every run, resident or not, so the census gives one number (TASK-41512).
#: Each maps to its reason.
TIMING_DEPENDENT_AT_READY = {
    # TASK-41512: the Console's character context reads its recent groups on
    # an executor thread (character_context._load_recent_sync builds a
    # CharacterConversationNavigation, whose __init__ imports it). Measured
    # 2026-11-18: resident in 5 of 18 warm boots, imported 0.13 s after
    # ready in a traced one. The 1037 -> 1038 raise above already counted it.
    "tldw_chatbook.DB.character_conversation_search": (
        "imported by the character context's recent-groups read on an executor thread"
    ),
}

#: Families that must not be resident anywhere in the first-paint window.
#: The two package prefixes are TASK-21731's; the exact module names are the
#: trajectory family TASK-22213 took off the Chat leg.
ABSENT_AT_READY_PREFIXES = (
    "tldw_chatbook.Chat.archive_recovery",
    # TASK-21239: the Kanban interop trio is a zero-consumer subsystem
    # built lazily on first property access; its import chain (including
    # the 76-model `tldw_api.kanban_schemas`, TASK-21107) must stay off the
    # whole first-paint window, not just the import phase.
    "tldw_chatbook.Kanban_Interop",
    # Resend execution is first-use work; pure row eligibility is already resident.
    "tldw_chatbook.Chat.console_turn_resend",
    "tldw_chatbook.Chunking",
    # Personal Context is user/setup/settings/send work. Its encrypted store,
    # interview coordinator, and agent tools must not delay the first frame.
    "tldw_chatbook.Personal_Context",
    "tldw_chatbook.RAG_Search.simplified",
    # TASK-29227 / ADR-107: portable Tool Pack policy composition and receipt
    # recovery are Tool Profiles interaction work, not first-paint work.
    "tldw_chatbook.Tool_Packs",
)
ABSENT_AT_READY_MODULES = (
    # Boot probes inspect configuration, not legacy migration roots.
    "tldw_chatbook.Notes.notes_sync_filesystem",
    # Prompt Browse/Mix-ins is an explicit composer action, not mount work.
    "tldw_chatbook.Widgets.Console.console_prompts_modal",
    "tldw_chatbook.Widgets.Console.console_prompt_mixins_view",
    "tldw_chatbook.Widgets.Prompts.prompt_mixin_editor",
    # Schema composition is first-send work; its frozen data type is already resident.
    "tldw_chatbook.Agents.first_request_schemas",
    # Local transcription failure attribution is first-failure work.
    "tldw_chatbook.STT.failure_diagnostics",
    # Empty Console has neither persisted markers nor assistant token rates.
    "tldw_chatbook.Chat.console_change_review_read",
    "tldw_chatbook.Chat.console_token_rate",
    "tldw_chatbook.Agents.archive_recovery_tool_provider",
    "tldw_chatbook.Chat.conversation_archive_actions",
    "tldw_chatbook.DB.conversation_archive_queries",
    "tldw_chatbook.UI.Console_Modules.archive_recovery",
    "tldw_chatbook.Widgets.Chat_Widgets.archive_recovery_cards",
    # TASK-22504: the 2,260-LOC voice-input module is first-voice-use work;
    # the three Console_Modules seams and the composer's STATE_* constants
    # lazy-load it, and the app's speech-stack diagnostic waits for ready.
    "tldw_chatbook.Chat.console_voice_input",
    # Compaction failure copy is needed only when a compaction fails. Shed
    # this interaction-only edge to cover the chat-start resident (ADR-097).
    "tldw_chatbook.Chat.console_compaction_failure",
    # Resend eligibility and dispatch load with transcript rows or an action,
    # never while mounting an empty Console (TASK-33803, ADR-097).
    "tldw_chatbook.Chat.console_turn_resend",
    # TASK-33628.2: message Delete/Undo and its receipt load at first use (a
    # Delete action, an armed or shown confirmation, or the Inspector's
    # pending-delete copy), never before first paint.
    "tldw_chatbook.Chat.console_message_delete",
    # TASK-33628.5: its plan/write/apply phases, imported by the first delete;
    # the registry app exit waits on, and the store teardown (app exit only).
    "tldw_chatbook.Chat.console_subtree_delete",
    "tldw_chatbook.Chat.console_durable_writes",
    "tldw_chatbook.Chat.console_store_teardown",
    "tldw_chatbook.UI.Console_Modules.message_delete",
    "tldw_chatbook.Widgets.Console.console_transcript_delete_confirmation",
    "tldw_chatbook.Widgets.Console.console_message_delete_receipt",
    # TASK-33011: process entry points; reached only via cli.py / `python -m`.
    "tldw_chatbook.app_entry",
    # TASK-33011: TldwCli's destination/handoff/Personal Context bodies; the
    # app stubs import it on first call, which is always post-ready.
    "tldw_chatbook.app_destinations",
    # TASK-33011: TldwCli's TTS/STTS handler, speech-owner and speech
    # admission bodies; first called by a speech event, the deferred audio
    # timer or shutdown, all after ready.
    "tldw_chatbook.app_speech",
    # Serving metadata discovery is first-use work; pure capacity defaults are not.
    "tldw_chatbook.Chat.console_context_window",
    # Parsing imported notes and assigning settings controls are first-use work.
    "tldw_chatbook.Notes.note_import_parsers",
    "tldw_chatbook.Widgets.select_values",
    # Task24/R107: explicit interaction helpers stay behind first use.
    "tldw_chatbook.Chat.console_generate_image",
    "tldw_chatbook.Chat.console_side_chat",
    # TASK-32507: run-hook commands and summaries are lifecycle-event work.
    "tldw_chatbook.Agents.run_hooks",
    # Speculative voice resources are first-voice work, never first paint.
    "tldw_chatbook.Audio.native_duplex_stream",
    "tldw_chatbook.Audio.voice_process_types",
    "tldw_chatbook.Chat.console_voice_controls",
    "tldw_chatbook.Chat.console_voice_promotion",
    "tldw_chatbook.Chat.console_voice_settings",
    "tldw_chatbook.Chat.console_voice_supervisor",
    "tldw_chatbook.Chat.console_voice_trace_gateway",
    "tldw_chatbook.Chat.console_voice_trace_promotion",
    "tldw_chatbook.Widgets.Console.console_voice_preview",
    # TASK-21247: the notes-sync runtime CONSTRUCTION chain. A zero-profile
    # boot must neither construct the owner nor import what constructing it
    # pulls in -- on_mount gates the lazy property read on the same
    # TASK-21112 start evidence start() uses. Deliberately NOT listed
    # (measured still resident, 2026-10-11): notes_sync_legacy (imported by
    # the gate predicate itself) + filesystem it pulls, and
    # conflicts/models/reconciler (module-level imports of the Library
    # notes-sync controller, pre-existing boot cost unrelated to
    # construction).
    "tldw_chatbook.Notes.notes_sync_authority",
    "tldw_chatbook.Notes.notes_sync_coordinator",
    "tldw_chatbook.Notes.notes_sync_executor",
    "tldw_chatbook.Notes.notes_sync_runtime",
    "tldw_chatbook.Notes.notes_sync_watcher",
    # TASK-21107: the 76-pydantic-model kanban schema module rides the
    # Kanban_Interop prefix above; named separately so a re-eagering that
    # bypasses the package (a direct `..tldw_api` import elsewhere) still
    # fails with this module named.
    "tldw_chatbook.tldw_api.kanban_schemas",
    # PCM wrapping belongs to requested playback, not Console first paint.
    "tldw_chatbook.TTS.pcm_playback",
    # Inspect's Environment implementation is first-open work, not closed-rail boot.
    "tldw_chatbook.Chat.console_environment_state",
    "tldw_chatbook.UI.Console_Modules.environment",
    "tldw_chatbook.Workspaces.environment_status",
    "tldw_chatbook.Workspaces.git_workspace",
    "tldw_chatbook.UI.Screens.trajectory_screen",
    "tldw_chatbook.Chat.trajectory_import",
    "tldw_chatbook.Chat.trajectory_export",
    "tldw_chatbook.UI.Widgets.trajectory_timeline",
    "tldw_chatbook.UI.Widgets.trace_filter_bar",
    # TASK-23023: the Research_Workspace facade is lazy (PEP 562), so the
    # screen-only members and the 26-model pydantic schema module
    # `server_adapter` used to drag in for one integer stay off the whole
    # first-paint window, not just off the import phase. NOT listed:
    # local_adapter/server_adapter/quick_notes/contracts -- `TldwCli.
    # __init__`'s `_wire_research_source_association` legitimately builds
    # readiness adapters at construction, so those stay resident at ready.
    "tldw_chatbook.Research_Workspace.controller",
    "tldw_chatbook.Research_Workspace.layout_state",
    "tldw_chatbook.Research_Workspace.overlay_store",
    "tldw_chatbook.tldw_api.notes_workspace_schemas",
    # TASK-24613 / ADR-097: lesson proposal and portable-organization owners
    # are interaction/sync work, not first-paint dependencies.  Keep their
    # implementation modules behind the post-ready or first-use seams.
    "tldw_chatbook.Agents.agent_lesson_promotion",
    "tldw_chatbook.Notes.agent_lessons",
    "tldw_chatbook.Notes.notes_organization_repository",
    "tldw_chatbook.Sync_Interop.domain_adapters.notes_organization",
    "tldw_chatbook.Sync_Interop.notes_organization",
    "tldw_chatbook.Sync_Interop.notes_organization_sync_service",
    "tldw_chatbook.Sync_Interop.notes_outbox_producer",
    # Terminal sessions are first-use work.  App-lifetime ownership must not
    # eagerly load their implementation before the Console is interactive.
    "tldw_chatbook.Terminal",
    "tldw_chatbook.Terminal.contracts",
    "tldw_chatbook.Terminal.session_manager",
    # ADR-332: the external-summary LLM graph is approval-time work.
    "tldw_chatbook.Chat.permission_summary_service",
    # Approval data and disclosures are first-request work, not first-paint work.
    "tldw_chatbook.Agents.approval_observation",
    "tldw_chatbook.Chat.approval_presentation",
    "tldw_chatbook.Chat.console_approval_feedback",
    "tldw_chatbook.UI.Console_Modules.approval_controls",
    "tldw_chatbook.UI.Console_Modules.approval_details",
    "tldw_chatbook.UI.Console_Modules.approval_feedback",
    # TASK-21351: durable receipt coordination is first switcher/settlement
    # work. The bridge keeps a lazy proxy so the implementation module does
    # not spend the first-interactive-frame budget.
    "tldw_chatbook.Chat.console_activity_receipts",
    "tldw_chatbook.Agents.profile_tool_provider",
    "tldw_chatbook.Sync_Interop.personal_context_adapter",
    # TASK-23113.7: normalization is idle maintenance. Its adapter and worker
    # import graph must stay outside the first-interactive-frame window even
    # on slow runners where mount settling continues after ``_ui_ready``.
    "tldw_chatbook.Chat.console_trace_legacy",
    "tldw_chatbook.Chat.console_trace_maintenance",
    # TASK-3605: Hub Test Tool admission is first-use work. Importing its
    # execution coordinator and preview registry during service construction
    # spends first-paint budget before an operator opens the MCP Hub.
    "tldw_chatbook.MCP.hub_test_execution",
    # TASK-26042: Workspace Files is an explicit Console interaction. Its
    # modal and descriptor-backed reader stay outside the first-paint graph.
    "tldw_chatbook.Widgets.Console.console_workspace_files_modal",
    "tldw_chatbook.Workspaces.file_inspector",
    # PR #2421 / ADR-097: closed-rail gatherers and vLLM setup validation
    # are interaction work, not dependencies of controller/intent creation.
    "tldw_chatbook.Workspaces.environment_status",
    "tldw_chatbook.Workspaces.git_workspace",
    "tldw_chatbook.UI.LLM_Management",
    "tldw_chatbook.UI.LLM_Management.vllm_setup",
    "tldw_chatbook.LLM_Calls.anthropic_subscription",
    "tldw_chatbook.Chat.console_trace_regex_worker",
    # PR #3517 CI (TASK-34100.2, ADR-097): a send's transport retry and a
    # 429's provider reason are send-time work (Tests/Packaging/
    # test_first_chat_boot_closure.py). `Provider_Contract.provider_setup_facts`
    # left this list on the 2026-11-19 rebase onto dev a6df4d8d48: dev's
    # TASK-40300 (40a1ca25ae) readiness checks every provider's endpoint at
    # compose (`endpoint_refusal -> _route_owning_presets`), so it is resident
    # at ready on dev itself. The branch's window ledger still interprets an
    # endpoint only when a window was recorded (test_first_chat_readiness.py).
    "tldw_chatbook.LLM_Calls.chat_transport_retry",
    "tldw_chatbook.LLM_Calls.provider_reason",
    # PR #3517's round-24 port (TASK-34100.2; owner decision 2026-11-23,
    # "lazy-load, no raises"): the env-key launch notice loads only once a
    # notice is held (app.py's `_env_key_notice`), and the Get started card's
    # offers only when a blocking card syncs or an offer is clicked
    # (chat_screen.py), never on a boot whose card is quiet.
    "tldw_chatbook.app_env_key_notice",
    "tldw_chatbook.UI.Console_Modules.setup_card_offers",
)

#: Anti-vacuity: if these are not resident, the boot did not actually mount
#: the Chat screen and the census is measuring nothing.
EXPECTED_AT_READY = (
    "tldw_chatbook.UI.Screens.chat_screen",
    "tldw_chatbook.Chat.console_chat_controller",
    # The native Console mounts its bridge before ready. Its import closure
    # must not be speculatively paid again in the first-send warm-up inventory.
    "tldw_chatbook.Chat.console_agent_bridge",
    # Served app wiring is also mounted before ready, not a lazy send cost.
    "tldw_chatbook.app_served",
    "tldw_chatbook.app",
)

#: Scratch profile mirroring the 2026-08-24 review's probe recipe: first-run
#: wizard completed, splash disabled (boot is serial under the splash), and a
#: valid-SHAPED key so the Console boots configured rather than into the
#: setup modal. The key is a nonsense literal -- nothing dials out.
_PROBE_CONFIG_TOML = """\
[first_run]
setup_completed = true

[splash_screen]
enabled = false

[api_settings.openai]
api_key = "sk-abcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKL"
"""


def install_flag_time_snapshot(app_class: type, sink: list) -> None:
    """Make ``app_class._ui_ready = True`` copy ``sys.modules`` into ``sink``.

    Copies AT THE INSTANT the flag flips, synchronously inside the
    assignment, not on the census's next poll tick. The app sets the flag
    and keeps running its mount path, which arms 0.1s timers
    (collections-capture wiring, audio service, workspace provisioning)
    that are deferred past ``_ui_ready`` on purpose; when the loop is
    starved after the flag on a slow runner the 5ms poll woke AFTER those
    timers and counted their imports (task-31281: PR #2373 measured 973,
    973, 977 on the same tree -- the 977 run carried five
    ``Library.collections_capture_*`` modules that dev's own run did not).
    A data descriptor on the class intercepts the instance assignment, so
    the count is exactly what ADR-097 pins: resident at ``_ui_ready``.

    Defined at module level so it has unit tests of its own; the census
    subprocess embeds its source via ``inspect.getsource``.

    Args:
        app_class: The class whose ``_ui_ready`` attribute to intercept.
        sink: Receives the module names once, on the first truthy set.
    """

    def _get(self):
        return self.__dict__.get("_ui_ready_flag", False)

    def _set(self, value):
        self.__dict__["_ui_ready_flag"] = value
        if value and not sink:
            sink.extend(sys.modules)

    app_class._ui_ready = property(_get, _set)


_CENSUS_SCRIPT = (
    """
import asyncio
import json
import sys


FLAG_TIME_MODULES: list = []


"""
    + inspect.getsource(install_flag_time_snapshot)
    + """

async def main() -> None:
    import tldw_chatbook.app

    install_flag_time_snapshot(tldw_chatbook.app.TldwCli, FLAG_TIME_MODULES)
    app = tldw_chatbook.app.TldwCli()
    deferred = app._schedule_deferred_startup_work
    startup_warmup_modules = None
    startup_warmup_prerequisites = (
        "tldw_chatbook.app_served",
        "tldw_chatbook.Guardian.settings",
    )

    def capture_startup_before_warmup():
        nonlocal startup_warmup_modules
        startup_warmup_modules = {
            name for name in startup_warmup_prerequisites if name in sys.modules
        }
        return deferred()

    app._schedule_deferred_startup_work = capture_startup_before_warmup
    async with app.run_test(size=(120, 40)):
        while not getattr(app, "_ui_ready", False):
            await asyncio.sleep(0.005)
        assert startup_warmup_modules is not None, (
            "deferred startup scheduling was not observed"
        )
        missing = set(startup_warmup_prerequisites) - startup_warmup_modules
        assert not missing, f"startup warm-up prerequisites missing: {missing}"
        # The copy taken by the setter is also the honest census: every
        # module in it existed at the same instant, and iterating the live
        # dict raised "dictionary changed size during iteration" (PR #2255,
        # 2026-08-31).
        mods = sorted(
            m
            for m in FLAG_TIME_MODULES
            if m.startswith("tldw_chatbook") and sys.modules.get(m) is not None
        )
        for m in mods:
            print("MOD:" + m, flush=True)
        print("CENSUS_JSON:" + json.dumps({"count": len(mods)}), flush=True)


asyncio.run(main())
"""
)


def _boot_and_census(tmp_path: Path) -> list[str]:
    """Boot to `_ui_ready` twice in subprocesses; return the WARM census.

    The first boot only exists to create the profile (DB files, migrations,
    seeding) so the second boot is the recurring warm case the budget is
    pinned against -- see the module docstring for the fresh-boot residents
    this deliberately excludes.
    """
    home = tmp_path / "home"
    data = tmp_path / "data"
    config_dir = tmp_path / "config"
    for directory in (home, data, config_dir):
        directory.mkdir(mode=0o700, exist_ok=True)
    (config_dir / "config.toml").write_text(_PROBE_CONFIG_TOML)

    env = {
        **os.environ,
        "HOME": str(home),
        "USERPROFILE": str(home),
        "XDG_DATA_HOME": str(data),
        "XDG_CONFIG_HOME": str(config_dir),
        "TLDW_CONFIG_PATH": str(config_dir / "config.toml"),
        "TLDW_TEST_MODE": "1",
        "PYTHONIOENCODING": "utf-8",
        # Pin the whole-registry pre-importer OFF: its daemon thread would
        # race the census nondeterministically (see module docstring).
        "TLDW_SCREEN_PREIMPORT": "0",
        "PYTHONPATH": os.pathsep.join(
            (str(REPO_ROOT), str(REPO_ROOT / "packages/tldw_profile_core/src"))
        ),
    }
    env.pop("PYTEST_CURRENT_TEST", None)

    result = subprocess.run(
        [sys.executable, "-c", _CENSUS_SCRIPT],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        encoding="utf-8",
        capture_output=True,
        check=False,
        timeout=300,
    )
    assert result.returncode == 0, (
        f"profile-warming first boot failed (rc={result.returncode}):\n"
        f"stdout={result.stdout[-2000:]}\nstderr={result.stderr[-4000:]}"
    )

    result = subprocess.run(
        [sys.executable, "-c", _CENSUS_SCRIPT],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        encoding="utf-8",
        capture_output=True,
        check=False,
        timeout=300,
    )
    assert result.returncode == 0, (
        f"warm headless boot to _ui_ready failed (rc={result.returncode}):\n"
        f"stdout={result.stdout[-2000:]}\nstderr={result.stderr[-4000:]}"
    )
    mods = [
        line[len("MOD:") :]
        for line in result.stdout.splitlines()
        if line.startswith("MOD:")
    ]
    payloads = [
        line[len("CENSUS_JSON:") :]
        for line in result.stdout.splitlines()
        if line.startswith("CENSUS_JSON:")
    ]
    assert payloads, f"census sentinel missing from stdout:\n{result.stdout[-2000:]}"
    assert json.loads(payloads[-1])["count"] == len(mods)
    return with_timing_dependent_modules(mods)


def with_timing_dependent_modules(mods: list[str]) -> list[str]:
    """Add ``TIMING_DEPENDENT_AT_READY`` to a flag-time census, sorted."""
    return sorted(set(mods) | TIMING_DEPENDENT_AT_READY.keys())


@pytest.mark.integration
def test_ui_ready_module_census_stays_at_the_pinned_size(
    tmp_path: Path, ratchet
) -> None:
    """Boot to `_ui_ready`; this repo's resident modules stay within budget.

    Args:
        tmp_path: pytest fixture; isolated dir for the subprocess's profile.
        ratchet: shared ratchet helper (see ``conftest.py``).
    """
    mods = _boot_and_census(tmp_path)

    missing = [m for m in EXPECTED_AT_READY if m not in mods]
    assert not missing, (
        f"census looks degenerate -- expected mount-leg members missing: {missing}"
    )

    assert len(mods) <= MAX_TLDW_MODULES_AT_UI_READY, (
        f"{len(mods)} tldw_chatbook modules resident at _ui_ready "
        f"(ratchet limit {MAX_TLDW_MODULES_AT_UI_READY}). Mount-leg growth "
        "is invisible to the import guards.\n"
        f"{ratchet.format_module_diff(mods, 'ui-ready-census')}\n"
        f"{ratchet.ratchet_policy('MAX_TLDW_MODULES_AT_UI_READY')}\n"
        f"Deliberate snapshot refresh: `{ratchet.SNAPSHOT_REFRESH}`"
    )
    ratchet.emit_headroom(
        ratchet.headroom_line(
            "ui-ready-census",
            [("modules", len(mods), MAX_TLDW_MODULES_AT_UI_READY)],
        )
        + ratchet.snapshot_drift_suffix(mods, "ui-ready-census")
    )

    on_leg = [
        m
        for m in mods
        if any(m == p or m.startswith(p + ".") for p in ABSENT_AT_READY_PREFIXES)
        or m in ABSENT_AT_READY_MODULES
    ]
    assert not on_leg, (
        f"deferred families resident at _ui_ready (the first-paint window): "
        f"{on_leg}. Something re-eagered them on the import OR mount leg -- "
        "the closure guards in Tests/Packaging name the intended seams."
    )


# -- unit coverage for the flag-time snapshot (task-31281) --------------------


def test_flag_time_snapshot_copies_modules_inside_the_assignment_and_only_once():
    """The copy happens synchronously when the flag flips True, not while
    it is False, and never again -- a later import or a second assignment
    cannot grow it (the race the census used to lose on slow runners)."""

    class _Dummy:
        def __init__(self) -> None:
            self._ui_ready = False

    sink: list[str] = []
    install_flag_time_snapshot(_Dummy, sink)
    app = _Dummy()
    assert app._ui_ready is False
    assert sink == [], "constructing with False must not snapshot"

    before = f"tldw_census_probe_before_{uuid.uuid4().hex}"
    after = f"tldw_census_probe_after_{uuid.uuid4().hex}"
    sys.modules[before] = types.ModuleType(before)
    try:
        app._ui_ready = True
        assert app._ui_ready is True
        assert before in sink, "snapshot taken inside the assignment"
        sys.modules[after] = types.ModuleType(after)
        app._ui_ready = True
        assert after not in sink, "a second True never re-snapshots"
        app._ui_ready = False
        app._ui_ready = True
        assert after not in sink, "nor does flipping back and forth"
    finally:
        sys.modules.pop(before, None)
        sys.modules.pop(after, None)


def test_flag_time_snapshot_is_per_instance_state_on_the_class():
    """Two instances keep their own flag; the sink is filled by whichever
    flips first (the census boots exactly one app, but the descriptor must
    not leak one instance's readiness into another)."""

    class _Dummy:
        pass

    sink: list[str] = []
    install_flag_time_snapshot(_Dummy, sink)
    first, second = _Dummy(), _Dummy()
    first._ui_ready = True
    assert first._ui_ready is True and second._ui_ready is False
    assert sink, "first instance's flip filled the sink"


def test_a_timing_dependent_module_counts_the_same_whether_or_not_it_loaded():
    """TASK-41512: a boot whose executor thread won the race to ``_ui_ready``
    and one whose thread lost give the same count, and each pinned module
    still exists and says why it is pinned."""
    assert TIMING_DEPENDENT_AT_READY
    core = ["tldw_chatbook.app", "tldw_chatbook.UI.Screens.chat_screen"]
    lost = with_timing_dependent_modules(core)
    won = with_timing_dependent_modules(core + list(TIMING_DEPENDENT_AT_READY))
    assert lost == won
    assert len(lost) == len(core) + len(TIMING_DEPENDENT_AT_READY)
    for name, reason in TIMING_DEPENDENT_AT_READY.items():
        assert reason.strip(), name
        assert (REPO_ROOT / (name.replace(".", "/") + ".py")).is_file(), name


def test_census_script_embeds_the_unit_tested_helper():
    """The subprocess runs the SAME function the unit tests cover, not a
    hand-copied variant that could drift."""
    assert "def install_flag_time_snapshot(" in _CENSUS_SCRIPT
    assert (
        "install_flag_time_snapshot(tldw_chatbook.app.TldwCli, FLAG_TIME_MODULES)"
        in _CENSUS_SCRIPT
    )
    compile(_CENSUS_SCRIPT, "<census>", "exec")


def test_console_interaction_helpers_load_only_on_first_use(tmp_path):
    """Cold Console import defers helpers; actual handlers keep canonical owners."""
    script = r"""
import Tests.conftest  # private profile/null keyring/network guard before product
import asyncio
import sys
from types import SimpleNamespace
from tldw_chatbook import app_served
native = SimpleNamespace(served_canvas_control=None, _served_canvas_mode=False,
    _served_canvas_control_start_task=None)
app_served._start_served_canvas_control(native, app_globals={})
served_names = ("tldw_chatbook.Web_Server", "tldw_chatbook.Web_Server.served_console_app")
assert all(name not in sys.modules for name in served_names), [n for n in served_names if n in sys.modules]
from tldw_chatbook.UI.Screens.chat_screen import ChatScreen
from tldw_chatbook.UI.Console_Modules.image import ConsoleImageController
from tldw_chatbook.Chat.console_dispatch_repository import ConsoleDispatchRepository
ConsoleDispatchRepository(SimpleNamespace())
names = (
    "tldw_chatbook.Chat.console_generate_image",
    "tldw_chatbook.Chat.console_side_chat",
    "tldw_chatbook.DB.mobile_consolidation_receipts",
    "tldw_chatbook.Backup_Recovery.mobile_identity_plan",
    "tldw_chatbook.Backup_Recovery.mobile_plan_manifest",
    "tldw_chatbook.Widgets.Console.console_edit_message_modal",
    "tldw_chatbook.Widgets.Console.console_save_as_modal",
    "tldw_chatbook.Widgets.Console.console_fork_chat_modal",
    "tldw_chatbook.Widgets.Console.console_workspace_switcher_modal",
    "tldw_chatbook.Widgets.Console.console_character_picker_modal",
    "tldw_chatbook.Widgets.Console.console_session_switcher_modal",
    "tldw_chatbook.Widgets.Console.console_scope_picker_modal",
    "tldw_chatbook.Chat.scope_picker_listers",
    "tldw_chatbook.Chat.console_local_review_hook",
    "tldw_chatbook.Chat.console_compaction_hooks",
    "tldw_chatbook.Utils.os_notifications",
    "tldw_chatbook.Widgets.Console.console_citation_sources_modal",
)
assert all(name not in sys.modules for name in names), [n for n in names if n in sys.modules]

class Composer:
    text = "/generate-image a dragon"
    def draft_text(self): return self.text
    def clear_draft(self): self.text = ""
    def insert_text_as_paste(self, value): self.text += value
composer = Composer()
assert ChatScreen._insert_console_style_token_into_composer(
    SimpleNamespace(query_one=lambda *args: composer), "style_anime")
from tldw_chatbook.Chat import console_generate_image as owner
assert composer.text == owner.insert_style_token_into_draft("/generate-image a dragon", "style_anime")
assert names[1] not in sys.modules
options = asyncio.run(ConsoleImageController._console_generate_image_llm_context_options(
    SimpleNamespace(), SimpleNamespace(context_llm_enabled=False, context_llm_turns=3, context_llm_timeout_seconds=2)))
assert type(options) is owner.LLMContextOptions
assert not options.enabled

from tldw_chatbook.Chat.console_chat_models import ConsoleProviderSelection
from tldw_chatbook.Widgets.Console.console_selection_menu import ConsoleSideChatRequested
pushed = []
gateway = object()
selection = ConsoleProviderSelection(provider="openai", explicit_model="test")
screen = SimpleNamespace(app=SimpleNamespace(push_screen=pushed.append),
    _ensure_console_provider_gateway=lambda: gateway,
    _build_console_provider_selection=lambda: selection)
ChatScreen._console_side_chat_requested(screen, ConsoleSideChatRequested(quote="selected text", mode="ask"))
from tldw_chatbook.Chat.console_side_chat import ConsoleSideChatService
assert len(pushed) == 1
assert type(pushed[0]._service) is ConsoleSideChatService
assert pushed[0]._service.gateway is gateway
assert pushed[0]._provider_selection is selection
assert pushed[0]._auto_send_prompt is None

# Resolve the same public exports that action handlers consume, then construct
# the real finite dialogs without mounting or starting provider/OS work.
import inspect
from tldw_chatbook.Widgets import Console as widgets
from tldw_chatbook.UI.Screens import chat_screen
from tldw_chatbook.UI.Console_Modules import character, message, session, workspace, retrieval

def canonical(module_name, name, *aliases):
    value = getattr(widgets, name)
    native = getattr(sys.modules[module_name], name)
    assert value is native
    for alias in aliases:
        assert getattr(alias, name) is native
        assert inspect.signature(getattr(alias, name)) == inspect.signature(native)
    return value

edit = canonical(names[5], "ConsoleEditMessageModal", message)(content="original")
assert type(edit) is sys.modules[names[5]].ConsoleEditMessageModal
thinking = canonical(names[5], "ConsoleEditThinkingModal", message)(text="reasoning")
assert type(thinking) is sys.modules[names[5]].ConsoleEditThinkingModal
save = canonical(names[6], "ConsoleSaveAsModal", message)(destinations=())
assert type(save) is sys.modules[names[6]].ConsoleSaveAsModal
summary_type = canonical(names[7], "ConsoleForkDialogSummary", session)
summary = summary_type(default_title="Fork", boundary_label="Through assistant 1",
    boundary_excerpt="Answer", message_count=1, response_variant=None,
    destination="Temporary chat", temporary=True, includes_attachments=False,
    includes_citations=False, contains_video=False)
fork = canonical(names[7], "ConsoleForkChatModal", session)(summary, on_submit=lambda result: None)
assert fork.summary is summary
switcher = canonical(names[8], "ConsoleWorkspaceSwitcherModal", workspace)(
    workspaces=(), active_workspace_id=None)
assert type(switcher) is sys.modules[names[8]].ConsoleWorkspaceSwitcherModal
picker = canonical(names[9], "ConsoleCharacterPickerModal", chat_screen)(options=())
assert type(picker) is sys.modules[names[9]].ConsoleCharacterPickerModal
canonical(names[9], "ConsoleCharacterOption", character)
choice = canonical(names[10], "ConsoleSwitcherChoice", session)
from tldw_chatbook.Widgets.Console.console_session_switcher_modal import ConsoleSessionSwitcherModal
assert type(ConsoleSessionSwitcherModal()) is sys.modules[names[10]].ConsoleSessionSwitcherModal
assert choice is sys.modules[names[10]].ConsoleSwitcherChoice

picker_services = SimpleNamespace(
    storage=SimpleNamespace(media=None, chachanotes=None),
    media=SimpleNamespace(scope=None),
    notes=SimpleNamespace(scope=None),
)
listers = retrieval.ConsoleRetrievalController._console_scope_picker_listers(
    SimpleNamespace(app_instance=SimpleNamespace(
        notes_user_id="first-use", services=picker_services)))
from tldw_chatbook.Chat import scope_picker_listers
assert listers[0].__class__ is scope_picker_listers._MediaSourceLister
assert listers[1].__class__ is scope_picker_listers._NotesSourceLister
for name in ("build_media_source_lister", "build_notes_source_lister", "build_keyword_tag_lister"):
    assert getattr(retrieval, name) is getattr(scope_picker_listers, name)
scope = canonical(names[11], "ConsoleScopePickerModal", chat_screen, workspace)(
    "Conversation", None, None, lambda value: None,
    media_lister=listers[0], notes_lister=listers[1], tag_lister=listers[2])
assert type(scope) is sys.modules[names[11]].ConsoleScopePickerModal
citation = canonical(names[16], "ConsoleCitationSourcesModal", chat_screen)(
    native_message_id="native", persisted_message_id="persisted", current_body="Answer",
    repository=None, request_is_current=lambda: True)
assert type(citation) is sys.modules[names[16]].ConsoleCitationSourcesModal

from tldw_chatbook.Chat import console_interrupt_rounds
from tldw_chatbook.Chat import console_local_review_hook, console_compaction_hooks
assert console_interrupt_rounds.build_local_review_hook is console_local_review_hook.build_local_review_hook
assert inspect.signature(console_interrupt_rounds.build_local_review_hook) == inspect.signature(console_local_review_hook.build_local_review_hook)
assert asyncio.run(console_compaction_hooks._finish_compaction_hooks(None)) is None
from tldw_chatbook.Utils import os_notifications
assert chat_screen.send_os_notification is os_notifications.send_os_notification
assert chat_screen.normalize_console_os_notifications is os_notifications.normalize_console_os_notifications
assert inspect.signature(chat_screen.send_os_notification) == inspect.signature(os_notifications.send_os_notification)
assert chat_screen.send_os_notification("run_finished", "Conversation",
    settings=os_notifications.normalize_console_os_notifications(None)) is False
print("FIRST_USE_IDENTITY_OK")
"""
    profile = tmp_path / "first-use-profile"
    profile.mkdir(mode=0o700)
    env = {
        key: os.environ[key]
        for key in ("PATH", "LANG", "LC_ALL", "SYSTEMROOT", "WINDIR")
        if key in os.environ
    }
    env.update(
        {
            "HOME": str(profile),
            "XDG_DATA_HOME": str(profile / "data"),
            "XDG_CONFIG_HOME": str(profile / "config"),
            "TLDW_CONFIG_PATH": str(profile / "config.toml"),
            "TLDW_TEST_MODE": "1",
            "PYTHONPATH": os.pathsep.join(
                (str(REPO_ROOT), str(REPO_ROOT / "packages/tldw_profile_core/src"))
            ),
            "PYTHONIOENCODING": "utf-8",
            "PYTHON_KEYRING_BACKEND": "keyring.backends.null.Keyring",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
        }
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        encoding="utf-8",
        capture_output=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "FIRST_USE_IDENTITY_OK" in result.stdout
