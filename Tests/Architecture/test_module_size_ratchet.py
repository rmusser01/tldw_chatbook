"""A size ratchet for the largest ungoverned modules — stop them growing.

**Why this test exists.** The core-runtime code review (2026-09-17,
`Docs/QA/core-code-review-2026-09-17/report.md`) found that several of the
repository's largest modules had no size ratchet row at all, across
directories that neither `test_screen_size_ratchet.py` (screens) nor
`test_library_modules_size_ratchet.py` (`Library_Modules/*_controller.py`)
covers. Without a row, nothing stops them growing — the same silent creep
those two files were written to catch, on the modules that need it most.

**This is a ratchet, not a limit.** Each budget below is pinned at the
module's exact current line count (`len(path.read_text().splitlines())`,
the expression `_measure` uses). The numbers may only ever go DOWN. When
you shrink one of these files, lower its row to the new measurement in the
same commit. If you are here because CI failed, the fix is to put your new
code somewhere else — a controller, a widget, a helper module — never to
raise the number, which re-opens the hole this test exists to close.

**Scope.** These are hand-picked god modules, not a directory family, so
(unlike the Library controller ratchet) there is no glob that auto-adds new
files. `settings_screen.py` joined on 2026-10-05 (TASK-33007.8, closing
task-31202), once the model-config redesign's Phase 7 had moved the
Providers & Models card into `UI/Settings_Modules/`; the rest of its split
is task-1378.

First recorded 2026-09-19 by core-review TASK-32809.2, each row at its exact
measured size as of `origin/dev`.

**Second pass, 2026-09-21 (tier-2 review, task-32901).** TASK-32809.2's
hand-picked list missed four modules LARGER than three of the seven rows it
did pick — the tier-2 review found them in four separate slices, each slice
independently reporting "god module with no ratchet row":

* `UI/Wizards/FirstRunSetupWizard.py` (10,404) — the largest module in the
  repo with no row at all (S21). `backlog/docs/size-decomposition-candidates-
  2026-09-18.md` says "Size ratchets now guard all of these" and does not
  list `UI/Wizards/` anywhere.
* `UI/Screens/watchlists_collections_screen.py` (14,319) — one class, 392
  methods, roughly double the method count of the biggest budgeted
  non-`chat`/`library` class (S18). Neither `test_screen_size_ratchet.py`
  (which holds only `chat_screen` and `library_screen`) nor this file had it.
* `UI/Screens/llm_screen.py` (5,180) and `UI/Screens/change_review_screen.py`
  (4,967) — the other two S18 named.

They are budgeted HERE rather than in `test_screen_size_ratchet.py` because
that file's rows also pin a method count per named class, which needs a
decomposition plan to be meaningful; `personas_screen.py` is the standing
precedent for a screen living in this file. No split is proposed by adding a
row — `backlog/docs/library-decomposition-recipe.md` governs any split.
"""

from __future__ import annotations

import ast
from functools import lru_cache
from pathlib import Path

import pytest

from .test_library_modules_size_ratchet import _BUDGETS as _LIBRARY_BUDGETS
from .test_screen_size_ratchet import _BUDGETS as _SCREEN_BUDGETS

_REPO_ROOT = Path(__file__).resolve().parents[2]

#: path -> max line count. LOWER these when a module shrinks. Never raise
#: them to silence a failure — see the module docstring.
# 2026-10-31: user waived size limits for the PR backlog. PR3148 rebase
# pins changed owners at measured sizes without extra size-only moves.
# 2026-10-31: user waived size limits for PR3156 backlog integration;
# its three touched owners are pinned at exact current measurements.
# 2026-10-31, PR #3162: the user explicitly waived size limits for this
# backlog rebase. Affected rows are pinned to exact measured values; see
# Docs/superpowers/qa/2026-10-31-pr3162-backlog-rebase.md.
# 2026-10-31 PR3166: exact final integration measurements under the user
# backlog size-limit waiver; no spare budget and no behavioral guard changes.
# 2026-10-31 PR3295: user-authorized backlog size waiver; only changed
# owners pinned to exact measured sizes, with no spare budget.
_BUDGETS: dict[str, int] = {
    # PR #3345 exact source measurements under ADR-097.
    "tldw_chatbook/Backup_Recovery/storage_admission.py": 4290,
    # PR3346: extracted owners retain exact ceilings; no size-pin increases.
    # 2026-11-05 (TASK-33620.15.53, owner decision 2026-10-04: raise the row
    # rather than squeeze unrelated code): 1156 -> 1165 (+9), run start's
    # ordinary-turn check before it imports the review composition.
    # 2026-11-14: re-measured after rebasing onto dev 14e13291aa (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 1165 -> 1164.
    # 2026-12-01, TASK-33621.209 (owner decision 14; growth only): 1164 ->
    # 1167 (+3), exact. A Retry response's dispatch write goes to the bridge.
    # 2026-12-03, TASK-33621.223 review round 1 (growth only): 1167 -> 1169
    # (+2), exact. A run without a Retry start clears the held turn's shared one.
    # 2026-12-05, TASK-33621.235 (growth only): 1169 -> 1197 (+28), exact. A
    # recovery Retry that fails before provider entry keeps its card.
    # 2026-12-07, TASK-38931 (PR #3736): 1197 -> 1199 (+2), exact. Fires
    # manual $skill use observer once agent provider dispatch starts.
    "tldw_chatbook/Chat/console_agent_reply.py": 1199,
    # 2026-12-03, TASK-43744 review (owner rule: raise by the change's own
    # lines; dev 6b4da075a2 measures exactly its row): the generation and
    # context writes run through run_owned_db_call, 788 + 4 = 792.
    # 2026-12-12, owner decision 2026-10-04 (expand limits): TASK-34100.16.1.5 +2: the mixin preference save runs through run_finite_local_worker
    # (792 -> 794, measured).
    "tldw_chatbook/Chat/console_settings_persistence.py": 794,
    "tldw_chatbook/Chat/console_memory_banner.py": 207,
    "tldw_chatbook/Chat/console_trace_maintenance_runtime.py": 185,
    "tldw_chatbook/DB/prompt_export.py": 241,
    # PR3346 pre-merge review: exact existing save and screen-derivation owners.
    "tldw_chatbook/UI/Library_Modules/prompt_save_ack.py": 197,
    "tldw_chatbook/UI/Library_Modules/prompt_save_request.py": 438,
    # 2026-11-20, TASK-42012 (owner rule: raise by the change's own lines):
    # 401 -> 403 (+2) -- the is-current helper is False past the exit fence.
    # 2026-12-07, TASK-40969/40970/40971 (PR #3610 rebased onto dev): 403 -> 445 (+42).
    "tldw_chatbook/UI/Library_Modules/screen_helpers.py": 445,
    "tldw_chatbook/UI/Console_Modules/command_handoff.py": 322,
    # 2026-11-19, TASK-41904 (owner rule: raise by the change's own lines):
    # 1567 -> 1571 (+4) -- a Send pressed during the first-send save waits.
    # 2026-11-12, TASK-33628.20 PR #3458 review (owner decision: a fix over a
    # size ratchet raises the row): /stop takes only its captured draft. 1567 -> 1571.
    # 2026-11-19: re-measured after rebasing onto dev a6df4d8d48 (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 1571 -> 1564.
    # 2026-11-20: re-measured after rebasing onto dev d85e90bc9e (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 1564 -> 1568.
    # 2026-12-03, TASK-43755 (owner rule: raise by the change's own lines):
    # 1568 -> 1571 (+3), a send the tools check outlasts says so by name.
    # 2026-12-07, TASK-33621.4 / TASK-33620.1 (PR #3739 rebased onto dev 6c52973283):
    # 1571 -> 1578 (+7), exact measurement.
    # 2026-12-12, dev red at eea35844d4 (measured): +53 -> 1,631.
    # Grew on #4071 (a merge on the light tier, which skips this file).
    # 2026-12-20, TASK-38934 (PR #4297, owner decision 2026-10-04: expand limits):
    # pass advisor_config=screen._provider_readiness_app_config to
    # ConsoleSideChatService (+3): 1,631 -> 1,634, exact.
    # 2026-12-09, TASK-33621.79 (PR #3610 rebased onto dev): 1631 -> 1632 (+1).
    # 2026-12-23 batch merge (PR #3610 joined after the rows above): 1,634 and 1,632 were each
    # raised from 1,631; the merged file measures 1,634 (sum of both changes 1,635).
    # 2026-12-22, TASK-48345 (owner rule: raise by the change's own lines):
    # 1631 -> 1632 (+1). An accepted send ends prompt recall.
    # 2026-12-23 batch merge (PR #4342 joined after the rows above): 1,634 and 1,632 were each
    # raised from 1,631; the merged file measures 1,635 (sum of both changes 1,635).
    "tldw_chatbook/UI/Console_Modules/composer_run_controls.py": 1635,
    # 2026-11-05, rebased onto dev 29592ecc9b: 1314 -> 1330 (polish-1b's
    # own +16; same owner decision: expand limits, don't contort code).
    # 2026-11-06, rebased onto dev 2684e5453f: 1314 -> 1330 (polish-1b's
    # own +16; same owner decision: expand limits, don't contort code).
    # 2026-12-04, TASK-45086 (owner rule: raise by the change's own lines):
    # `_sync_library_canvas` takes `then_composes`, so a follow-up that may
    # have nothing left to do joins a queued one instead of replacing it.
    # +8 (one parameter, four docstring lines, three comment lines): the
    # file measures 1324 -> 1332 and the row moves 1330 -> 1338.
    # 2026-12-12, TASK-34000.32 L-19 (ADR-067 amendment 2026-12-11; owner
    # rule: raise by the change's own lines): a Media row toggle patches the
    # count line to "N selected · M on this page", counting the rendered
    # page through ``is_selected`` (+14/-1). The row moves 1338 -> 1345.
    # 2026-12-12, TASK-34000.32 L-19 (pre-flight P2; owner rule: raise by
    # the change's own lines): a Media row toggle flips Keywords… in place
    # with Delete, Review and Analyze (pre-flight P1), +16 (two tooltip
    # imports, the by-query flip and its comment). The row moves 1345 -> 1361.
    "tldw_chatbook/UI/Library_Modules/canvas_sync.py": 1361,
    "tldw_chatbook/Notes/notes_sync_startup.py": 34,
    "tldw_chatbook/UI/Console_Modules/session_prompt_seed.py": 109,
    "tldw_chatbook/Widgets/Console/console_selection_geometry.py": 52,
    "tldw_chatbook/Widgets/Persona_Widgets/roleplay_item_list.py": 620,
    "tldw_chatbook/app_config_notifications.py": 56,
    "tldw_chatbook/app_idle_warmup.py": 25,
    # TASK-32695: existing owners receive pure moves; retain their measured ceilings.
    # 2026-11-30, TASK-42653 (owner rule: raise by the change's own lines):
    # 554 -> 596 (+42) -- fork children get the default SIGTERM/SIGINT back.
    # owner decision 2026-10-04 (expand limits): TASK-34100.44 +12
    # (596 -> 608) -- running_app_loop() lets the root console handler tell
    # the TUI's loop from a loop no app owns (`tldw-cli --serve`).
    # owner decision 2026-10-04 (expand limits): TASK-34100.44 code review
    # item 1 +19 (608 -> 627) -- registered_app_is_running(): Textual runs
    # on_unmount after leaving application mode, so registration alone is
    # not "a TUI is drawing" (reads is_running directly: the app string
    # lookup census forbids getattr by name).
    "tldw_chatbook/Utils/app_shutdown.py": 627,
    # 2026-12-07, PR #3742 (controlled audio ownership shutdown): +31 -> 256.
    "tldw_chatbook/app_shutdown.py": 256,
    # 2026-10-31: re-measured after rebasing onto dev 4d6764b132 (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 2873 -> 2899.
    # PR3301, 2026-10-31: user size waiver; exact integrated measurement.
    # 2026-11-17, TASK-41308 (owner rule: raise by the change's own lines):
    # 2875 -> 2884 (+9), the MCP row says off, and why, for an unbound store.
    # owner decision 2026-10-04 (expand limits): TASK-34100.2 +22
    # (rebased 2026-11-12 onto dev 4b90eb860b, measured 2,874 -> 2,896).
    # owner decision 2026-10-04 (expand limits): TASK-34100.2 +9 (review v5r2
    # G2C-R3-2: the capacity blocker opens no setup link; 2,896 -> 2,905).
    # owner decision 2026-10-04 (expand limits): TASK-34100.2 rebased
    # 2026-11-19 onto dev a6df4d8d48 (dev row 2,884): the row is the
    # exact measured size, 2,915 (+31 over dev's row).
    # 2026-11-23, PR #3517's port onto dev b31e3e9241 (round 24; owner decision
    # 2026-10-04, expand limits): dev measures 2,884, plus this branch's
    # +31, exact: 2,915.
    # 2026-11-21, TASK-33620.1 AC#3 (owner rule: raise by the change's own
    # lines): 2884 -> 2886 (+2), Send's "Held" label (owner decision 2026-11-20).
    # 2026-11-24 rebase onto dev 9fa2bf1b1d: dev's 2,915 plus this branch's +2, exact.
    # 2026-11-22, same task and rule: 2886 -> 2894 (+8), the Held Send's tooltip
    # says how to resume, and its reason names the stop over other blockers.
    # 2026-11-24 rebase onto dev 9fa2bf1b1d: exact measurement.
    # 2026-11-22, TASK-33621.4 (same rule): 2894 -> 2895 (+1), the Inspect
    # field carries the forecast note ("May pause to compact" / "won't fit").
    # 2026-11-24 rebase onto dev 9fa2bf1b1d: exact measurement.
    # 2026-12-08, PR #3839 (TASK-33621.195 rebased onto dev): 2926 -> 2933 (+7), exact.
    # 2026-12-20, rebased onto dev d926f130a7 (2,926 measured): the same +7, 2,933, exact.
    # 2026-12-21, PR #3839 rebased onto dev e5e4419746 (same rule): 2,926 measured, +7: 2,933.
    "tldw_chatbook/Chat/console_display_state.py": 2933,
    "tldw_chatbook/Widgets/Console/console_selection.py": 379,
    # PR #3361, 2026-11-07 (owner size waiver, 2026-11-02 audit TASK-38580..38613):
    # 244 -> 257 (+13), TASK-38585 renders labels literally, not as markup.
    # 2026-11-29 (TASK-33620.1.18.1.5; owner decision 2026-10-04, expand
    # limits): 257 -> 259 (+2, exact), the message_dom_token import that keeps
    # a non-identifier message id from crashing the card's widget ids.
    "tldw_chatbook/Widgets/Console/console_canvas_card.py": 259,
    "tldw_chatbook/UI/MCP_Modules/mcp_permissions_mode.py": 1680,
    "tldw_chatbook/tldw_api/exceptions.py": 139,
    "tldw_chatbook/tldw_api/utils.py": 175,
    "tldw_chatbook/UI/LLM_Management/vllm_setup_view.py": 1861,
    "tldw_chatbook/UI/Console_Modules/character_avatar_layout.py": 244,
    # TASK-33011 decomposition: lowered as each extraction PR lands
    # (entry tail -> app_entry.py: 21,234 measured -> 20,484; destinations
    # D/K2/K3 -> app_destinations.py: 20,484 -> 19,658; task-33081 on dev
    # +24 -> 19,682; dev growth (theme tail, Dreams wiring) +191 -> 19,873;
    # Library ingest queue -> app_ingest_queue.py: 19,873 -> 14,930; dev
    # growth (theme final wave, SSH sessions) +42 -> 14,972; service
    # composition C/E/O -> app_service_wiring.py: 14,972 -> 11,506; speech
    # N/U/U2 -> app_speech.py: 11,506 -> 10,601; lifecycle, shutdown and
    # quit flow -> app_lifecycle.py: 10,601 -> 8,524; screen navigation ->
    # app_navigation.py: 8,524 -> 7,467; command-palette providers ->
    # app_command_providers.py: 7,467 -> 6,403; per-feature glue ->
    # app_feature_glue.py: 6,403 -> 5,712).
    # 2026-10-19 (TASK-33620.15.5, owner decision: raise the row rather than
    # contort code): +4 lines for the idle pre-import of the Console's
    # first-send modules, which must run in the post-UI-ready pass itself.
    # Re-measured 2026-10-20 on origin/dev 0fef489ece (app.py 5,707 there):
    # 5,710 -> 5,711.
    # 2026-10-23, TASK-34000.71 fix round 1 (owner decision: a fix over a
    # size ratchet raises the row): 5711 -> 5712 (+1) -- the
    # ``_notes_sync_runtime_lazy_start_task`` slot beside the start-task
    # slot, so the Library's bounded settle wait can tell the task it
    # scheduled from boot's own (M-1).
    # 2026-11-03, TASK-36511 (size waiver: a fix over a size ratchet raises
    # the row): 5687 -> 5689 (+2) -- the subscriptions backfill starter checks
    # activation against the wired DB's path instead of a checked config read
    # on the UI loop.
    # 2026-11-03, TASK-36945.3: 5689 -> 5686 (-3) -- the eager-dependency flag
    # moved from on_mount to the entry points.
    # PR #3361, 2026-11-07 (owner size waiver, 2026-11-02 audit TASK-38580..38613):
    # 5686 -> 5687 (+1), TASK-38600 keeps a test-read import under noqa.
    # 2026-11-08, TASK-36947.2 (owner rule: a size ratchet raises the row with a
    # dated comment): 5687 -> 5688 (+1), composition publishes app.services once.
    # 2026-11-07, TASK-36947.6 (owner rule 2026-10-04: raise by the change's own lines):
    # the TUI opens ChaChaNotes and Media through the shared openers (+8).
    # the TUI opens ChaChaNotes and Media through the shared openers (+8);
    # review fix: a failed notes service reuses the startup-opened DB (+9).
    # 2026-11-15, TASK-41141 (owner rule: raise by the change's own lines): +2,
    # TldwCli.__init__ installs the stock Select exit gate.
    # 2026-11-18, TASK-41642 review (owner rule: raise by the change's own lines):
    # +4, TldwCli.__init__ registers the policy state provider it builds.
    # 2026-11-21, TASK-33620.15.57 (owner rule: raise by the change's own lines):
    # +9, TldwCli.screen_preimport_running, the public accessor the Console's
    # idle maintenance asks instead of reading the private pre-import threads
    # by name (the app string-lookup census freezes private names).
    # owner decision 2026-10-04 (expand limits): TASK-34100.5.3.2 +24 (the
    # one-time Full agent tools upgrade's boot-worker starter and body, which
    # hands the module the app's services explicitly, per the app-lookup
    # census); 2026-11-23, ported onto dev b31e3e9241 (round 24): dev's
    # 5,711 plus 24, exact measurement 5,735.
    # 2026-11-23, TASK-34100.13 port (round 24): -5, the launch splash decision
    # is Widgets.splash_screen.splash_options; 5,735 -> 5,730, exact measurement.
    # 2026-11-24, round-24 stack: TASK-34100.2's port, stacked on #3430, takes
    # a net 10 lines out of app.py; the row goes down to the measurement,
    # 5,739 -> 5,729.
    # 2026-11-29, TASK-43106 (owner rule: raise by the change's own lines): 5,729
    # -> 5,740 (+11), search_themes opens the stable palette, beside
    # action_command_palette.
    # 2026-12-03, TASK-43755 (owner rule: raise by the change's own lines):
    # +8 on dev's 5,739, the app hands the Console runtime the one-time tools
    # check's pending predicate (5,739 -> 5,747).
    # 2026-12-04, TASK-43755 review round 3 (growth only): 5747 -> 5757 (+10),
    # exact measurement; the hold also covers first paint to _ui_ready.
    # 2026-12-04, TASK-43755 review round 4 (growth only): 5757 -> 5761 (+4),
    # exact measurement; a failed no-splash setup ends the pre-ready hold.
    # 2026-12-11, TASK-46180 (owner rule: raise by the change's own lines):
    # dev's 5,751 plus 18, exact measurement 5,769 -- TldwCli.exit_started and
    # hold_console_tool_cost_load, the public accessors the Console's tool-cost
    # load asks instead of reading four app flags by name (app string-lookup
    # census, which freezes private names).
    # 2026-12-17, TASK-47318: 5,769 -> 5,764, exact measurement; the orphaned
    # TldwCli.update_db_sizes went once the start-up timer pointed at
    # DBStatusManager.start_update_task.
    # PR #4140 on dev b2b8d24ce4: exact size after integrating portable sync.
    # 2026-12-20, TASK-34000.33 L-33c (PR #4085 rebased onto dev a67d951e7c):
    # +2 -> 5,768, exact measurement.
    # 2026-12-23, TASK-34100.16.1.5 rebase onto dev acb876154a (owner decision
    # 2026-10-04, expand limits): +8 (dev 5,768 -> 5,776, measured).
    "tldw_chatbook/app.py": 5776,
    # TASK-34406.5: unchanged startup/footer wiring, born governed.
    # 2026-12-17, TASK-47318: 176 -> 175, the DB-size timer is one call.
    # PR #4140 on dev b2b8d24ce4: exact size after integrating portable sync.
    "tldw_chatbook/app_startup.py": 187,
    # TASK-34406.7: app-owned served control and relay bodies, born governed.
    "tldw_chatbook/app_served.py": 150,
    # TASK-33011: the Library ingest queue moved verbatim out of app.py. At
    # 4,999 lines it is larger than two rows below, so it is born governed.
    # 2026-10-03 (PR #2993): TASK-20973's provenance block added 16 lines;
    # the signature probe moved beside the poller's other pure helpers in
    # Library/server_ingest_reconcile.py: 5,015 -> 4,985.
    # 2026-10-31 backlog owner size waiver: explicit URL source handoff.
    # TASK-38714 Qodo fold, 2026-11-05 (same waiver): 5020 -> 5021 (+1). The
    # held-job scan's UI-thread note records its measured startup cost.
    # 2026-11-06, TASK-38954 (owner size waiver: a fix over a size ratchet
    # raises the row): 5021 -> 5057 (+36) -- the Research startup work is
    # queued from the asynchronous restore's completion, not before it.
    # 2026-11-23, TASK-42470 (raise by the change's own lines): 5057 -> 5072
    # (+15) -- parse-pool teardown kills workers that outlive the SIGTERM.
    # 2026-11-23, TASK-42470 review: the kill logs a warning with the pids:
    # 5072 -> 5081 (+9).
    # 2026-12-25, TASK-49037 (owner rule 2026-10-04: raise by the change's own
    # lines): 5081 -> 5107, measured; the startup research resume tries again after a slow open.
    "tldw_chatbook/app_ingest_queue.py": 5107,
    # TASK-33011: TldwCli's service composition moved verbatim out of app.py.
    # It was governed there; without its own row, wiring code could regrow in
    # the mixin unchecked.
    # 2026-10-23, TASK-34000.71 (owner decision: a fix over a size ratchet
    # raises the row, never contorts the code): 3573 -> 3633 (+60) --
    # ``ensure_notes_sync_runtime_started``, the Library side's one entry
    # for the lazy non-forced start through boot's own start-task
    # bookkeeping (its docstring carries the deadlock it breaks), plus the
    # done-callback's no-screen-stack guard and two imports.
    # 2026-10-23, TASK-34000.71 fix round 1 (same owner decision): 3633 ->
    # 3690 (+57) -- the entry point re-arms a failed or cancelled start
    # while the owner still reports "starting" (M-2), tolerates a sync or
    # Future-returning ``start`` (M-3), records the lazy task (M-1); three
    # module helpers carry those predicates.
    # 2026-11-07, TASK-36947.6 (owner rule 2026-10-04: raise by the change's own lines):
    # the local MCP control service gets a storage provider (+1), which
    # reports the DBs unavailable before the bundle is published (+1).
    # 2026-12-07, PR #3742 (controlled audio ownership service wiring): +19 -> 3,723.
    # 2026-12-11, TASK-21533: +11 for the lazy Notes import owner accessor.
    # PR #4140 on dev b2b8d24ce4: exact size after integrating portable sync.
    # 2026-12-13, ADR-383 (Kanban lazy wiring -> app_kanban_wiring.py): -72 -> 3,651.
    # 2026-12-16, rebased onto dev: 3,648 lines, exact measurement.
    # 2026-12-13, ADR-418 (Kanban lazy wiring -> app_kanban_wiring.py): -72 -> 3,651.
    # 2026-12-16, rebased onto dev: 3,648 lines, exact measurement.
    "tldw_chatbook/app_service_wiring.py": 3648,
    # TASK-33011: TldwCli's lifecycle, shutdown and quit flow moved verbatim
    # out of app.py (LifecycleMixin); governed there, so governed here.
    # TASK-33621.13: 2,140 -> 2,134 (keep-alive dead-pump handling moved
    # into app_keep_alive.py).
    # PR3303, 2026-10-31: explicit user size waiver; exact integrated measurement.
    # 2026-11-06, TASK-38955 (owner size waiver): 2147 -> 2189 (+42) -- quit
    # retires the ChaChaNotes and media handles; the retention pass retires its.
    # Review fix, same waiver: 2189 -> 2200 (+11) -- the quit close never
    # raises a barrier, skips a busy store, bounds its checkpoint wait.
    # 2026-11-06, TASK-39047 (owner size waiver): 2200 -> 2203 (+3) -- the
    # quit's idle close covers media, Dreams and Guardian too.
    # 2026-11-06, TASK-39117 (owner size waiver): 2203 -> 2207 (+4) -- the
    # quit's idle close also covers the Workspace, Library Collections and
    # notifications stores.
    # 2026-11-14, TASK-40716 (owner rule: exact measurement, dated note):
    # 2207 -> 2216 (+9) -- quit logs every app-owned shutdown failure it
    # does not raise, so a Console shutdown error is never dropped.
    # 2026-12-09, PR #4035 (controlled audio ownership shrunk lifecycle): 2,216 -> 2,167.
    # 2026-12-11, TASK-21533: fence/drain the existing import owner at exit.
    # PR #4140 on dev b2b8d24ce4: exact size after integrating portable sync.
    # 2026-12-12, owner decision 2026-10-04 (expand limits): TASK-34100.16.1.5 +4: the media cleanup worker runs
    # through run_finite_local_worker (rebased onto dev).
    # 2026-12-25, TASK-49037 (owner rule 2026-10-04: raise by the change's own
    # lines): 2184 -> 2202, measured; a worker's slow database open no longer ends the app.
    "tldw_chatbook/app_lifecycle.py": 2202,
    # TASK-33011: TldwCli's screen navigation moved verbatim out of app.py
    # (NavigationMixin); governed there, so governed here.
    # TASK-34000.27 (2026-10-09): 1110 -> 1195 (+85), owner decision
    # 2026-10-04 (raise the row to the measured value rather than move
    # unrelated code to fit): the one nav-bar rollback helper
    # (`_restore_nav_bar_highlight`, extracted from the crash path) is
    # now called from every refusing branch of the locked navigation
    # body, and a flush that accepts `destination` is told the clicked
    # destination's label (`_navigation_destination_label`,
    # `_flush_accepts_destination`). Review 1: 1195 -> 1208 (+13), the
    # admission-veto branch says the honest generic ("Couldn't leave this
    # screen yet; try again in a moment.") -- no admission hook speaks on
    # its own.
    # 2026-11-18, TASK-41500 (owner rule 2026-10-04, measured): 1208 -> 1219
    # (+11) -- a reused screen with no route context gets its landing through
    # ``apply_generic_reentry``, since reuse skips ``restore_state``.
    # 2026-12-24, TASK-48530 (measured): 1219 -> 1230 (+11) -- the Console route
    # may be owned by another window; its stand-in screen is built through one
    # deferred import, never cached, never counted as a Console departure, and
    # hands what it was asked to open to the next visit.
    "tldw_chatbook/app_navigation.py": 1230,
    # TASK-33011: the command-palette providers moved verbatim out of app.py;
    # governed there, so governed here.
    # PR #3361, 2026-11-07 (owner size waiver, 2026-11-02 audit TASK-38580..38613):
    # 1121 -> 1126 (+5), TASK-38600 imports quoted annotation names under TYPE_CHECKING.
    "tldw_chatbook/app_command_providers.py": 1098,
    # TASK-33011: TldwCli's per-feature glue moved verbatim out of app.py
    # (FeatureGlueMixin); governed there, so governed here.
    # 2026-11-04 (TASK-38462 regression fix): 742 -> 753 (+11) -- the
    # ChaChaNotes FTS backfill skips a profile with no database instead of
    # creating one in an uncancellable boot worker.
    # TASK-36947.6: the FTS backfill reads services.storage, no lazy getter (-8).
    # owner decision 2026-10-04 (expand limits): TASK-34100.10 +12 -- the
    # model-list consent asks only about providers with a key and, with none,
    # releases the held env-key notice instead (its copy and scope read live
    # in UI/Screens/model_catalog_consent.py).
    # owner decision 2026-10-04 (expand limits): TASK-34100.10 review r2 +7
    # (2026-11-28) -- with no keyed provider to ask about, the push also makes
    # the .SKILLS offer the launch held for the answer: 757 -> 764, exact.
    # owner decision 2026-10-04 (expand limits): TASK-34100.10 code review +5
    # (2026-11-28) -- a consent modal that cannot load releases the held
    # notice and offer too, through one release step: 764 -> 769, exact.
    # 2026-12-07, PR #3819 review: clear consent/held-offer flags consistently: +2 -> 771.
    # 2026-12-12, owner decision 2026-10-04 (expand limits): TASK-34100.16.1.5 +1: the FTS backfill docstring names its finite
    # worker
    # (771 -> 772, measured).
    "tldw_chatbook/app_feature_glue.py": 772,
    # TASK-35190: the rebaser's endpoint choice moved to
    # console_settings_apply.rebased_endpoint: 29,182 -> 29,150.
    # Rebased onto dev 0fef489ece, whose TASK-35444 Console refresh deferral is +1: 29,151.
    # TASK-35992: frozen Library preparation delegates to console_library_preparation.
    # 2026-10-22 (TASK-33621.20, owner decision 2026-10-04: raise the row
    # rather than squeeze unrelated code): +12. Rebased onto dev 7700c63a68
    # (29,043), the Library-pause fixes measure 29,055: dev's TASK-35992
    # extraction already moved out the Library preparation body that these
    # fixes used to shrink here, so their stop/shelf/card wiring now shows.
    # TASK-33621.51 (2026-10-29): the Library preparation record builders
    # moved to console_library_preparation (preparation_contribution,
    # bypass_contribution): 29,055 -> 29,038 on dev ed7481a30c.
    # TASK-35582 review fixes: review delivery, project-dispatch callbacks and
    # continuation binding moved to console_review_delivery/_project_dispatch/
    # _continuation_binding; rows below re-pinned at their measured sizes.
    # 2026-10-29 (TASK-33621.17, owner decision 2026-10-04: raise the row
    # rather than squeeze unrelated code): +5, Save & Send's promoted Library
    # identity in _capture_turn_library_authority; +6, a Temporary chat's
    # Capture Off default at both capture resolutions (owner decision
    # 2026-10-27).
    # 2026-10-27). Rebased 2026-10-30 onto dev 7536ac3b87 (29,038): 29,049.
    # 2026-10-31: re-measured after rebasing onto dev 198eca8b93 (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 29036 -> 29047.
    # 2026-10-31: re-measured after rebasing onto dev 4d6764b132 (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 29016 -> 29027.
    # PR3173 integration, 2026-10-31: explicit user size waiver; exact measured tree.
    # PR3295, 2026-10-31: user size waiver; exact integrated measurement.
    # PR3312 integration: explicit user size waiver; measured 2026-11-01.
    # 2026-11-07, TASK-39044 (owner size waiver): +7, an automatic turn drops
    # the chat's previous ordinary outcome id at acceptance.
    # 2026-11-07, TASK-39138 (owner size waiver): +3, a send to a closed chat
    # reaches its dispatch-gap result, and a close mid-stream reads "Session
    # closed." again instead of the ownership-changed result.
    # 2026-11-07, TASK-39138 review r12c-rev1 (owner size waiver): +1, the
    # custody-refusal comment moved onto its own line above the check.
    # 2026-11-07, TASK-39119 (owner size waiver): +2, a wake or goal iteration
    # takes no mix-in anchor from an earlier turn's USER row.
    # 2026-11-08, TASK-39119 review (owner size waiver): +3, an anchorless wake or goal iteration saves its reply row first.
    # 2026-11-09, round-12 restack onto dev 3a6498ae14 (owner size waiver):
    # dev's 29,167 plus TASK-39138's +4 and TASK-39119's +5.
    # 2026-11-10, TASK-39159 (owner size waiver): 29176 -> 29183 (+7, exact),
    # a wake or goal iteration whose chat moved during its reply save is refused.
    # 2026-11-12, restack onto dev e0186fa10a (owner size waiver): dev's
    # 28,734 plus TASK-39159's +8, measured.
    # 2026-11-10, TASK-39155 (owner size waiver): 29183 -> 29184 (+1, exact),
    # a session close in progress counts as an explicit cancellation.
    # Raised for TASK-40716 unproven-cleanup retention, 2026-11-14: 28743 ->
    # 28746 (+3, exact), each run's terminal row is remembered for Release.
    # 2026-11-06 (TASK-33621.80, owner rule: a fix over a size ratchet raises
    # the row by its exact growth): 29173 -> 29185 (+12) -- an agent wake
    # pauses before acceptance at the Ask trigger (+8), and the two
    # compaction routes lift that pause (+4); the logic lives in
    # console_compaction_gate.py and console_fleet_wake.py.
    # 2026-11-12: re-measured after rebasing onto dev 4b90eb860b (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 28743 -> 28755.
    # 2026-11-15: re-measured after rebasing onto dev 2ff0e9a5e5 (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 28746 -> 28753.
    # 2026-11-16: re-measured after rebasing onto dev 5e3c8b2bd4 (owner rule: dev's row + this branch's growth): 28753 -> 28757 (+4, TASK-41102 Partial tray status).
    # Raised for TASK-41307, 2026-11-17: +4 lines on 28,753, the accepted-turn
    # failure handler names a pre-run unproven cleanup just before each recovery
    # restore (Chat/console_unproven_cleanup.py).
    # 2026-11-18: rebased onto dev 45b1949ca3 (dev's row + this branch's growth, measured): 28761.
    # Raised for TASK-41507, 2026-11-18: +3 lines on 28,761, submit_draft builds
    # the skill trust a cold capture reads (Chat/console_configuration_preparation.py).
    # Raised for TASK-33621.46, 2026-11-22 (owner rule: exact measurement): dev's
    # 28,759 + this branch's own 14 lines = 28,773, the voice trace builder
    # applies the typed path's saved-media and unsaved-row rules
    # (Chat/console_trace_row_sources.py).
    # 2026-11-24: re-measured after rebasing onto dev 9fa2bf1b1d (owner rule:
    # exact measurement): dev measures 28,763 + the same 14 lines of TASK-33621.46
    # = 28,777 (28773 -> 28777).
    # 2026-11-24: re-measured after rebasing onto dev 75bac413f5 (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 28764 -> 28763.
    # 2026-11-24, TASK-33620.1.12 (owner ruling: run hooks are held by the emergency stop; owner rule: raise by the change's own lines): 28763 -> 28774 (+11), a manual send whose stop landed after the Console gate is refused before its UserPromptSubmit hooks.
    # 2026-11-25: re-measured after rebasing onto dev 692acb43dc (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 28777 -> 28788.
    # 2026-11-25 (TASK-33620.1.12 review round 5): a send cancelled during the stop re-read or the hook-v2 prompt input releases its echo, preparation and run state (owner rule: exact measurement): 28788 -> 28821.
    # 2026-11-26, TASK-42560 (owner decision 2026-11-26, the actions are traced;
    # same rule): 28,777 -> 28,804 (+27), exact measurement; ported onto dev 9926834bc8
    # (round 27): dev's 28,821 + 27 = 28,848. Each of Edit &
    # resend, Regenerate and Continue snapshots its saved rows, refuses a
    # temporary Capture-On chat and streams through
    # Chat/console_action_capture.py.
    # 2026-11-26, TASK-42560 review (same rule): 28,804 -> 28,810 (+6), exact
    # measurement. Continue passes its prefill and whether it continues an
    # earlier message to the refusal and the stream, which keep those Capture
    # Off; Regenerate and Edit pass their prefill to the refusal.
    # Round 27 port onto dev 9926834bc8: 28848 -> 28854, exact measurement.
    # 2026-11-26, TASK-42560 owner decision (refused action undone; same rule):
    # 28,810 -> 28,816 (+6), exact measurement. Regenerate and Edit pass the
    # branch's leaf before the action, and Regenerate stops after an undone
    # action.
    # Round 27 port onto dev 9926834bc8: 28854 -> 28860, exact measurement.
    # 2026-11-26, TASK-42560 review fix round (same rule): 28,860 -> 28,875
    # (+15), exact measurement. Each action keeps its skipped-skill notes'
    # ids and its leaf from before them for an undo; Regenerate and Edit &
    # resend clear the original-attempt previews, and Edit records its
    # "message edited" event, only once the action is not undone.
    # 2026-11-27, TASK-42560 review fix round 2 (same rule): 28,875 -> 28,881
    # (+6), exact measurement. Regenerate and Edit & resend take the
    # original-attempt previews before streaming and put them back after an
    # undo; Edit & resend records "message edited" in a finally.
    # 2026-11-25: re-measured after rebasing onto dev 2959b48314 (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 28777 -> 28780.
    # 2026-11-26: re-measured after rebasing onto dev 5dcba48401 (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 28780 -> 28789.
    # 2026-11-28: re-measured after rebasing onto dev 2df861ec7d (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 28881 -> 28923.
    # 2026-11-28: re-measured to the exact line count after the withheld hook context re-add was reversed (TASK-33620.1.18.1.6; owner rule: exact): 28923 -> 28899.
    # 2026-11-29, TASK-41040: the preview no longer gates the chat tools on view
    # hooks: -4.
    # 2026-11-29, TASK-33621.70: -6. What Retry can rebuild or resume moved to
    # console_dispatch_checkpoint.py and console_predispatch_block.py; another
    # -3: its request comparison replaced the withheld-hook-context flag.
    # 2026-11-29, TASK-33621.70/.83 (owner rule 2026-10-04: raise by the
    # change's own lines): +21. An Automatic Library send sets its evidence
    # aside for the Retry gate at both acceptance sites, Retry asks
    # console_library_preparation.py whether it searches again, and the store
    # learns which accepted requests it holds. Dev's 28,895 + 12 = 28,907,
    # exact measurement.
    # 2026-11-29, TASK-42555, TASK-33621.171 and .181 (owner-approved ADR-337
    # amendment; owner rule 2026-10-04: raise by the change's own lines): +19,
    # exact measurement. Retry and Retry anyway freeze their capture mode, refuse
    # what the trace cannot record, keep the saved rows they read, and stream
    # through Chat/console_retry_capture.py, whose refusal copy Retry anyway
    # reports; a resumed send and a Resend mark their turn as dispatched again.
    # 2026-11-30, TASK-33621.214 (owner decision 3, "Carry it, captured"; owner
    # rule 2026-10-04: raise by the change's own lines): +5. The captured
    # request is frozen with the character's Emote instruction.
    # 2026-11-30, TASK-33621.83 (same rule): +11. A dispatch-recovery Retry
    # keeps what its Library search sent and replaces the turn's record as its
    # request starts out (console_library_preparation.retry_record_writer).
    # Dev's 28,926 + 16 = 28,942, exact measurement.
    # 2026-11-30, TASK-33621.83 review A-M1 (same rule): +7. The record is
    # written when the gateway reports the Retry's request dispatched (its run
    # signals and the chained report), and the Retry waits for that write.
    # 28,942 + 7 = 28,949, exact measurement.
    # 2026-12-01, review A2-m1 (same rule): +2. Every exit of the Retry waits
    # for its record write, before its card comes back. 28,951, exact.
    # TASK-33621.93 and .100: +46 for pre-commit capacity admission
    # and freezing the same replay inputs through dispatch. 28,997, exact.
    # 2026-11-30, TASK-33621.213 (owner decision 11; owner rule 2026-10-04:
    # raise by the change's own lines): 28997 -> 29003 (+6), exact
    # measurement. A held Retry response's press marks its re-dispatch.
    # 2026-12-01, TASK-33621.213 review round 1 (same rule, growth only):
    # 29003 -> 29012 (+9), exact measurement. The held mark is cleared when
    # its press ends.
    # 2026-12-01, TASK-33621.209 (owner decision 14, ADR-079 amendment
    # 2026-11-30; growth only): 29012 -> 29031 (+19), exact measurement. A
    # Retry response rotates its attempt at the press; its move to
    # dispatch_started, then its Library record, run as its request goes
    # out; the Retry CAS check knows both writes.
    # 2026-12-03, TASK-33621.209 review round 1 (growth only): 29031 -> 29041
    # (+10), exact measurement. The Retry lines are hand-formatted to the
    # formatter's shape (review B-m2).
    # 2026-12-03, TASK-33621.209 review round 2 (growth only): 29041 -> 29046
    # (+5), exact measurement. Every exit of a Retry response's press marks its
    # start gate refused, so a late agent worker cannot send.
    # 2026-12-03, round 31 (growth only): 29046 -> 29075 (+29), exact
    # measurement. TASK-43742 +3: a failed queued acknowledgement keeps its
    # committed claim. TASK-43749 +4: a recovery Retry builds the skill trust
    # its capture reads. TASK-33621.223 +7: a held Retry response starts at
    # provider entry. TASK-33621.224 +9: a recovery card's turn refused before
    # dispatch fails closed, and its held press says why. TASK-33621.225 +6:
    # Retry anyway goes out through its press's gate.
    # 2026-12-03, round 31 review round 1 (growth only, rebased onto dev
    # bacc7da38f, whose row is 29046): 29075 -> 29110 (+35), exact. TASK-33621.224
    # +4: only the card's own reply fails closed. TASK-33621.223 +31: a held
    # press fences its start, keeps its card when cancelled before dispatch,
    # and a held start whose own write fails refuses itself.
    # 2026-12-04, TASK-33621.223 review round 2 (growth only): 29110 -> 29113
    # (+3), exact. A held press of a queued turn hands its trace refusal back.
    # 2026-12-04, review round 3: 29113 -> 29112 (-1), exact. A held press that
    # ends during its own start write drains it before restoring its card.
    # 2026-12-04, TASK-43755 review round 2 (growth only, rebased onto round 31's
    # dispatch-recovery branch, whose row is 29112): 29112 -> 29130
    # (+18), exact measurement. queue_prompt and submit_draft name the tools
    # check's refusal (9 lines each) instead of surfacing the raw exception.
    # 2026-12-06, TASK-33621.235 (growth only, rebased onto TASK-43755):
    # 29130 -> 29141 (+11), exact. The plain path's catch-all keeps a recovery
    # Retry's card before provider entry.
    # 2026-12-07, TASK-33620.1.1 (PR #3820 emergency stop holds automatic turns,
    # compaction, summaries, and rule judging + wake/goal preparation cleanup):
    # 29141 -> 29246 (+105), exact.
    # owner decision 2026-10-04 (expand limits): TASK-34100.35 +4, 2026-12-03:
    # 29046 -> 29050, exact measurement. Without the RAG extras a Retry's
    # automatic search falls back to keyword search, and its replaced Library
    # record keeps the "keyword" mark (one field, its read, its pass-through).
    # 2026-12-10, owner decision 2026-10-04 (expand limits): TASK-34100.35
    # rebased onto dev 2fc70869d4 -- dev measures 29239, this branch adds 4:
    # 29243, exact. It fits inside dev's row (29246), which is kept: never
    # lower dev's row.
    # 2026-12-12, dev red at eea35844d4 (measured): +1 -> 29,247.
    # Grew on #4079 (a merge on the light tier, which skips this file).
    # 2026-12-13, owner decision 2026-10-04 (expand limits): TASK-34100.28 +4
    # on dev 3a9adfec6a (29244 measured): the prompt-history exclusion (+1) and the probe's wire-row reducer (+3). 29248, exact.
    # 2026-12-13, owner decision 2026-10-04 (expand limits): TASK-34100.28 +1
    # (review round r1): a setup probe runs no Library retrieval. 29249, exact.
    # 2026-12-13, owner decision 2026-10-04 (expand limits): TASK-34100.28 +8
    # (code review, Minor 4): public signal_stop and provider_config wrappers
    # the setup probe uses instead of private members. 29257, exact.
    # 2026-12-14, rebased onto dev a687dcc72b (29,243 measured): TASK-34100.28's
    # +13 on top, 29,256, exact.
    # PR #4140 on dev b2b8d24ce4: exact size after integrating portable sync.
    # 2026-12-20, PR #3839 (TASK-33621.195) rebased onto dev d926f130a7 (owner rule:
    # raise by the change's own lines): dev measures 29,248; the device-local
    # checkpoint's held-elsewhere copy, branch refusals and settlement add 47: 29,295, exact.
    # 2026-12-20, PR #3839 review r1 (same rule): +5, a pending reply's save that
    # finds another window's owner refuses with that reason (the typed error's
    # import and its except clause): 29,300, exact.
    # 2026-12-20, PR #3839 review r2 (same rule): +8, a failed Regenerate stays on
    # its sibling while a dispatch checkpoint holds the chat: 29,308, exact.
    # 2026-12-21, PR #3839 review r3: -5, that re-home now tolerates the guards'
    # refusals instead of predicting them: 29,303, exact.
    # 2026-12-21, PR #3839 rebased onto dev e5e4419746 (same rule): 29,248 measured,
    # +55 (47 + 5 + 8 - 5): 29,303.
    # 2026-12-15, owner decision 2026-10-04 (expand limits): TASK-34100.16.1.5: trace privacy and emote actor-pack reads run through run_finite_local_worker.
    # 2026-12-23 batch merge (PR #4240 joined after the rows above): 29,303 and 29,258 were each
    # raised from 29,248; the merged file measured 29,314 at that merge. PR #3610 and
    # PR #4342 merged after it and the file measured 29,312; PR #4371 (merged from dev) takes 4 lines off: 29,308.
    # PR #3345 after extracting the shared runtime and integrating portable sync.
    # 2026-12-24, batch merge of dev 344aeac73f (PR #3345): both sides' changes, measured.
    # 2026-12-25, TASK-49213 (owner decision 2026-10-04, expand limits): +15, Cancel on a
    # trace-provenance pause tells the session its chat is saved and saves the edits
    # staged until then; both steps live in console_store_first_persistence: 28,995, exact.
    # 2026-12-27 (TASK-49401): the rest of a failed queued or agent-started turn's
    # closing moved to console_native_commit: 28,945, exact.
    # 2026-12-25, TASK-48402 review round 13 (owner rule 2026-10-04: raise by the
    # change's own lines), rebased 2026-12-28 onto dev 51c7766b23 (28,945): the run's
    # resolution reaching the stuck row's cut-off advice adds 2: 28,947, exact.
    # 2026-12-26, stream A1 on dev's app-lookup census (owner rule 2026-10-04): +2,
    # exact. The tool-surface map is read as an attribute, not by name: 28,949.
    "tldw_chatbook/Chat/console_chat_controller.py": 28949,
    # ADR-220: existing interrupt and compaction owners gain explicit coordination.
    # TASK-41637, 2026-11-18: +9, a round armed with no running app and no
    # answerable view fails closed instead of waiting forever (dev's row +
    # growth: 6298 -> 6307).
    # 2026-11-24, round-24 stack: dev measures 6,304 and TASK-41948 (the Console
    # harnesses run their apps on the host) is a net -3; the row goes down to
    # the measurement, 6,307 -> 6,301.
    # 2026-12-12, dev red at eea35844d4 (measured): +321 -> 6,622.
    # Grew on #4079 (a merge on the light tier, which skips this file).
    # 2026-12-13, owner decision 2026-10-04 (expand limits, never contort
    # code): TASK-46540 reads the served relay publisher through
    # app_services.read_served_relay_publisher instead of a by-name getattr
    # (the app-lookup census); its lazy import adds one line: 6,622 -> 6,623,
    # exact measurement.
    "tldw_chatbook/Chat/console_interrupt_rounds.py": 6623,
    # PR3295, 2026-10-31: explicit user size waiver; measured integrated owner.
    # 2026-10-31 PR3295 R1: user-waived cap; exact remembered-prompt-delta measurement.
    # TASK-46522 (dev 4b2bd65944 to 55bb23c284 measures 4,215): the Ask stop's
    # copy moved to console_context_budget_copy, 4,215 -> 4,214 lines; the row
    # is set to that measurement.
    "tldw_chatbook/Chat/console_context_compaction.py": 4214,
    # 2026-10-29 (TASK-33621.53 review follow-up, owner decision: a fix over
    # a size ratchet raises the row): 22338 -> 22346 (+8) -- the store owns
    # pause_unreserved_failed_commit, a thin method over its body in
    # console_native_commit.py, so the controller no longer reads the
    # store's private commit-owner maps.
    # PR3309 integration 2026-11-01: user size waiver; 22361 dev + 8 = 22369.
    # 2026-11-03 (TASK-37653 review rounds 1-4 and the PR #3352 review, owner
    # rule: raise the row by exactly the fix's own lines): dev 66155632ed pins
    # 22,317; this branch adds a net +128 -- close claims generation owners
    # before first persistence (an AB/BA deadlock with a continuation write)
    # and takes late-joining owners without waiting, the managed seal runs
    # outside the owner scope with a recheck (a purge mid-seal refuses), and
    # the owner-scope nesting order is documented: 22,445, the exact measurement.
    # 2026-11-07, TASK-39139 (owner size waiver): a prompt mix-in attempt that
    # creates the active leaf's row writes the durable cursor through; on the
    # round-12 restack that write lives in ``_adopt_saved_pending_assistant``
    # (TASK-39119), so it adds no lines of its own here.
    # 2026-11-08, TASK-39119 review (owner size waiver): +9, the store adopts a reply row saved before provider entry.
    # 2026-11-08, TASK-39119 review r12p-rev2 (owner size waiver): +10, the
    # adopted reply row writes the durable active-leaf cursor and legacy mix-in state.
    # 2026-11-08, TASK-36949.4: 22445 -> 22440 (-5), chat-sync reads go
    # through the Sync_Interop adapter instead of getattr method lookups.
    # owner decision 2026-10-04 (expand limits): TASK-34100.3 +11 -- the
    # continuation owner row is created under the stream flush's insert lock
    # with a re-check, kept inline so the semantic mutation census still sees
    # the ``create_assistant_with_continuation`` write (review v5r1 F1).
    # Rebased onto dev a6df4d8d48 (2026-11-19): dev's 22,231 + 11 = 22,242,
    # exact measurement (under dev's row of 22,244, so the row comes down).
    # 2026-11-23, port onto dev b31e3e9241: re-measured, dev's file is still
    # 22,231, so the row stays 22,242 (dev's 22,231 + the branch's 11).
    # 2026-11-24, TASK-33621.30 (owner decision 2026-11-23, expand limits):
    # +9, a new send's durable owner replaces an inert checkpoint-free owner
    # instead of failing after its commit. Exact measurement: 22,251.
    # 2026-11-28, owner decision 2026-10-04 (expand limits): TASK-34100.5.2.1
    # +5 -- has_live_reply_output counts only DisplayableThinkingBlock text (a
    # content-free proprietary block crashed the status sync); dev's 22,251 +
    # 5 = 22,256, the exact measurement.
    # 2026-11-29, TASK-33621.70 (owner rule 2026-10-04: raise by the change's
    # own lines): +9. The recovery card and the claim both offer Retry while the
    # accepted request is still held (console_predispatch_block.current_offer),
    # under the store's lock.
    # 2026-11-29, TASK-33621.83: +2. A temporary chat's recovery keeps "Send
    # once without Library".
    # 2026-11-29, TASK-33621.70 (review round 3): +3. The Retry offer asks the
    # store's current controller whether it holds the accepted request
    # (holds_accepted_request). Dev's 22,256 + 14 = 22,270, exact measurement.
    # 2026-11-29, TASK-33621.70: +8. A Retry anyway that stopped before its
    # reply keeps its saved attempt's marker when its recovery card comes back.
    # 2026-11-30, TASK-33621.83 (owner rule 2026-10-04): +2. A session's
    # process-local library_outcome_revision, which a Retry that replaced a
    # turn's Library record moves so the outcome lines read it again.
    # 2026-12-01, TASK-33621.209 (owner decision 14; growth only): 22,280 ->
    # 22,290 (+10), exact. The Retry transition takes the press's accepted
    # rotation, also for a temporary chat's in-memory owner.
    # 2026-12-03, TASK-33621.209 review round 1 (growth only): 22,290 ->
    # 22,309 (+19), exact. A Retry response's start keeps its own press's
    # attempt, and a temporary chat's owner takes the repository's rotation
    # guards (review A-I1, A-m2).
    # owner decision 2026-10-04 (expand limits): TASK-34100.5.3.2.2 +41
    # (code review M1, 2026-11-28): ``follows_saved_defaults`` moves here
    # from UI/Console_Modules/session.py (which re-exports it, -38 there) so
    # the phone companion and the desktop share one D1 predicate; dev's
    # 22,309 + 41 = 22,350, exact.
    # owner decision 2026-10-04 (expand limits): TASK-34100.5.3.2.2 +31
    # (code review I1, 2026-11-28): the phone's refused-drafts extension of
    # that predicate and its row rule; 22,350 + 31 = 22,381, exact.
    # 2026-12-08, TASK-33620.1.10 (PR #3739 rebased onto dev 4308b60ca6):
    # +27, a raw command anchors past unsaved System rows -> 22,408.
    # owner decision 2026-10-04 (expand limits), 2026-12-03: TASK-34100.3.1
    # code review item 4 +14: ``persisted_parents_for_session`` reads the
    # tree's persisted parents without copying a node, for resume marker
    # placement. 22,309 -> 22,323, exact measurement.
    # 2026-12-10, owner decision 2026-10-04 (expand limits): TASK-34100.3.1 rebased onto
    # dev 2fc70869d4 -- dev measures 22404, this branch adds 14: 22418, exact.
    # 2026-12-12, dev red at eea35844d4 (measured): +9 -> 22,427.
    # Grew on #4071 (a merge on the light tier, which skips this file).
    # 2026-12-11, TASK-21311 (owner rule 2026-10-04: raise by the change's own
    # lines): +1, restore_state also clears the TOOL-marker registry.
    # 2026-12-13, rebased onto dev 1d6794e3f4: 22,427 + 1 = 22,428, exact.
    # 2026-12-13, owner decision 2026-10-04 (expand limits): TASK-34100.28 +4
    # on dev 3a9adfec6a (22418 measured): the viewless stream-observer map (+1) and its call in append_stream_chunk (+3). 22422, exact.
    # 2026-12-14, rebased onto dev a687dcc72b (22,428 measured): TASK-34100.28's
    # +4 on top, 22,432, exact.
    # PR #4140 on dev b2b8d24ce4: exact size after integrating portable sync.
    # TASK-48053 shares receipt validation with the promotion owner.
    # 2026-12-20, PR #3839 (TASK-33621.195) rebased onto dev d926f130a7 (owner rule:
    # raise by the change's own lines): dev measures 22,428; the held-elsewhere
    # read, the liveness refresh and the lock release at each settlement add 54: 22,482, exact.
    # 2026-12-21, PR #3839 rebased onto dev e5e4419746 (same rule): 22,428 measured, +54: 22,482.
    # 2026-12-22, PR #3839 review r4 (same rule, on dev 6c94ae77cb, 22,428 measured):
    # +7, set_active_leaf's in-memory half is its own method, which the
    # adoption of another window's rows runs too: +61, 22,489, exact.
    # 2026-12-22, PR #3839 review r5 (same rule, on dev 6c94ae77cb, 22,428
    # measured): +3, a card press adopts the saved rows a failed poll read
    # missed: +64, 22,492, exact.
    # 2026-12-22, PR #3839 rebased onto dev ea7c6ad61f (same rule): 22,411 measured, +64: 22,475, exact.
    # 2026-12-15, owner decision 2026-10-04 (expand limits): TASK-34100.16.1.5: the roleplay projection write and the agent handoff draft write run through run_finite_local_worker.
    # 2026-12-23 batch merge (PR #4240 joined after the rows above): 22,475 and 22,417 were each
    # raised from 22,411; the merged file measures 22,479 (sum of both changes 22,481).
    # 2026-12-22, TASK-48345 (owner rule: raise by the change's own lines): a
    # chat holds its private history and its place in a recall. 22412, exact.
    # 2026-12-23 batch merge (PR #4342 joined after the rows above): 22,479 and 22,412 were each
    # raised from 22,411; the merged file measures 22,479 (sum of both changes 22,480).
    # 2026-12-28, TASK-49363 (owner rule: raise by the change's own lines): +6,
    # the claims on a shared saved-chat load and the chat a failed open left. 22,485, measured.
    # 2026-12-28 (TASK-49401): a message's trajectory rows are built in
    # console_native_commit: 22,401, exact.
    # 2026-12-28, TASK-47843 (owner rule: raise by the change's own lines): +2,
    # the settings-change hook that warms a chat's context window. 22,403, exact.
    "tldw_chatbook/Chat/console_chat_store.py": 22403,
    # TASK-33622.14: the aggregate Roleplay draft guard moved to
    # UI/Persona_Modules/roleplay_draft_guard.py (dev had grown to 16,533,
    # over this row; the move brings it to 16,397).
    # 2026-10-03 (PR #2993, owner decision): +128 is formatter reflow only
    # (TASK-26000 series, Ruff 0.15.22; the file is AST-identical to the
    # 16,397-line version), so the row is re-measured, not grown.
    # 2026-10-04 (TASK-34400, owner decision): +3 for the crash fix that stops
    # names shaped like markup from exiting the app (the escape_markup import,
    # its comment, and a wrapped _notify docstring line). The owner ruled to
    # raise the row rather than squeeze unrelated code to fit.
    # 2026-10-09 owner decision (TASK-33910.2, 'Raise it in B1'): dev's #3045
    # grew personas_screen.py from 16,528 to 16,567 lines; B1 brings it to
    # 16,564.
    # TASK-36097 extracts Persona completion without raising the ceiling.
    # Roleplay frame B2a (TASK-33910.3), owner decision 2026-10-19 ("expand
    # limits, never contort code"), applied 2026-10-22 and 2026-10-23: B2a
    # grows personas_screen.py from 16,561 lines (dev 7700c63a68) to 16,885;
    # the row rises in each commit that grows it.
    # TASK-36454..36458: narrow completion helpers lower the combined owner.
    # TASK-33910.34 fix round 1, same decision, applied 2026-10-24: a failed
    # or unstartable window read drops the End or load-through it was for
    # (one helper and five calls) and the replay moves into the list; +8
    # lines on the task's own net -3, so the row rises from dev's measured
    # 16,878 (dev 96cae7eec0) to 16,883.
    # TASK-36932 moves the bounded Lore save operation beside existing completions.
    # Rebased onto dev386 with the search/Save publication correction:
    # 16,870 combined, still 13 below current dev's 16,883 ceiling.
    # Historical B2b source growth below; integration keeps current dev ceiling.
    # Roleplay frame B2b (TASK-33910.4), each line one commit that grows it:
    # owner decision (expand limits, never contort code), TASK-33910.4, 2026-10-26.
    # T1, the Inspector's interim Duplicate: +10 (dev's 16,859 -> 16,869).
    # T2, the New chooser's worker, routing and own reentrancy flag: +90
    # (16,869 -> 16,959).
    # T2 fix round 1, the chooser holds its slot until its create ends: +3
    # (16,959 -> 16,962).
    # T4, the one Import picker (its worker, router and "Import as:" replace
    # four pickers; "Import as:" opens on the sniff's pick, owner decision D8;
    # an unreadable profile folder refuses only a Buddy pick): +37
    # (16,962 -> 16,999).
    # T5, the guarded import landing (_land_import, the intent serial and its
    # bumps, the literal landing toasts): +122 (16,999 -> 17,121).
    # T5 fix round 1, the landing decides again after its own awaits, and a
    # typed search, sort cycle or tag pick is a newer intent: +26
    # (17,121 -> 17,147).
    # T7, the one-row toolbar: the screen hands the pane sort keys and a tag
    # on/off instead of label text: -10, lowered to the measurement
    # (17,147 -> 17,137).
    # T9, search-aware empty, no-match, loading and failure states (the
    # recovery row's Retry, Escape's rung 8 and its import-intent bump, the
    # centre's no-match wording): +76 (17,137 -> 17,213).
    # T10, Also in (the counts worker, its fence, the per-kind counts and the
    # switch that carries the query): +142 (17,213 -> 17,355).
    # T10 fix round 1, the counts stop with the visit and count again on its
    # return, and a search change (typed or Escape's clear) stops them and
    # hides the targets counted for the old query: +40 (17,355 -> 17,395),
    # applied 2026-10-29.
    # Roleplay frame B2b: owner decision (expand limits, never contort code),
    # TASK-33910.4, 2026-10-26: B2b changes it by +646 lines (16,859 -> 17,505).
    # The row rises to the measurement, never squeezed code; applied
    # 2026-10-30 after the final fix wave (B2b rows).
    # 2026-11-07, TASK-36947.6 (owner rule 2026-10-04: raise by the change's own lines):
    # every CCP helper call passes the services bundle's character DB (+6).
    # 2026-11-05 owner decision (expand limits, never contort code; B2b
    # follow-up burn-down PR 3): TASK-33910.46's centre failure copy and
    # TASK-33910.37's per-server unfiltered total for a server search's
    # "N of M" title: +35 (dev 4b90eb860b's 16,834 -> 16,869, rebased
    # 2026-11-12).
    # 2026-11-05, same owner rule, PR #3427 review fix round 1: fixed failure
    # toasts with category-only logs (TASK-38228) and the full-page title
    # guard (TASK-33910.37): +9 (16,869 -> 16,878); set to
    # the measurement after the 2026-11-12 rebase.
    # 2026-11-14, TASK-40322 (owner size waiver): clearing the stale poll
    # gate (+1, 16,878 -> 16,879).
    # 2026-11-13, TASK-40304 (same rule): the storage-busy import copy
    # (+3, 16,879 -> 16,882).
    # 2026-11-16, TASK-41114 (same rule; owner decision "Clear the interrupted
    # import"): the stuck-import copy and the notice's import and two calls; the
    # notice itself lives in Persona_Widgets (+7, 16,882 -> 16,889).
    # 2026-11-16, TASK-41114 review r15ac-rev2 (same rule): a persona Actor Pack
    # creation refused by the stuck import names it and shows the notice (+3,
    # 16,889 -> 16,892).
    # 2026-11-23, TASK-42478 (same rule): the handoff poll reads the Claude
    # credential only while its provider uses the subscription (+4, 16,892 ->
    # 16,896).
    # 2026-11-06 owner decision (expand limits, never contort code; B2b
    # follow-up burn-down PR 4, stacked on #3427): TASK-33910.41's
    # `_switch_mode` and `_apply_mode`'s `await_read` (a user's kind switch
    # reads in the list's worker, off the caller's pump) and TASK-33910.39's
    # prevented Input.Changed on the search clear: +46.
    # 2026-11-12: rebased onto #3427's rebased head; row set to the
    # measurement at this head (16,878 + 46 = 16,924).
    # 2026-11-19: rebased onto dev a6df4d8d48 (#3427 merged, plus the
    # TASK-40322/40304/41114 rows above); row set to the measurement at this
    # head (16,892 + 46 = 16,938).
    # 2026-11-23: rebased onto dev b31e3e9241 (plus the TASK-42478 row above);
    # row set to the measurement at this head (16,896 + 46 = 16,942).
    # 2026-11-12 owner decision (expand limits, never contort code; B2b
    # follow-up burn-down PR 5, stacked on #3441), each line one commit:
    # TASK-33910.44, the lore and dictionary imports await one parse helper
    # in a thread: +3 (16,938 -> 16,941).
    # TASK-33910.51, a landing that then toasts restores the search, box and
    # sort it cleared: +79 (16,941 -> 17,020).
    # TASK-33910.48 interim, a lore Settings draft or save in flight holds the
    # import landing: +27 (17,020 -> 17,047).
    # PR 5 fix round 1, 2026-11-12, same owner rule: TASK-33910.51's restore
    # counts the user's list changes instead of comparing values: +5
    # (17,047 -> 17,052).
    # PR 5 fix round 2, 2026-11-12, same owner rule: the restore also needs
    # the kind the clear left (a deep link sets it uncounted): +6
    # (17,052 -> 17,058).
    # 2026-11-24: rebased onto dev d51f7b8482 (#3441 merged at 16,942, not the
    # 16,938 the lines above count from); row set to the measurement at this
    # head (16,942 + 120 = 17,062).
    # 2026-11-29, TASK-41036 (owner rule 2026-10-04: raise by the change's own
    # lines): the reference image class is imported where it is built, and the
    # pack load starts after the editor shows: +3 (17,062 -> 17,065).
    # 2026-11-29, TASK-41049 (same rule): the screen answers the backup check:
    # +13 (17,065 -> 17,078).
    # 2026-12-07, PR #3913 / TASK-44325 (full Personas dictionary paging): +113 -> 17,191.
    # 2026-12-16, TASK-47523 reviews r3/r4: the per-kind delete reload and the delete latch check move to
    # persona_row_refresh, and the row is pinned to the measurement: 17,191 -> 17,181 (dev measured
    # 17,190, one under its row).
    # 2026-12-14, TASK-47109: the three Actor Pack path/copy helpers move to
    # UI/Persona_Modules/character_avatar_helpers.py (-47), offsetting the
    # task's removal guards (+21): 17,191 -> 17,165.
    # TASK-47109 review r1: _write_text_file's body moves out (-18; since review
    # r3 it is character_avatar_helpers._write_text_to_chosen_path, not in
    # Utils/path_validation), offsetting the review's guards (+6): 17,165 -> 17,153.
    # TASK-47109 review r3: the bulk-delete toast reuses frame_state's nouns
    # instead of _BULK_NOUNS and reports once per path: -1 -> 17,152.
    # 2026-12-14, TASK-47123: the Import picker's title, filters and labels move
    # to character_avatar_helpers (-46), offsetting the task's removal guards
    # (+26): 17,152 -> 17,132.
    # TASK-47508: the character Duplicate's create payload moves to
    # character_avatar_helpers (-16), offsetting the task's removal check (+1):
    # 17,132 -> 17,117.
    # TASK-47508 review r1: the copy name moves into that helper too (-8),
    # offsetting the shielded Duplicate (+5): 17,117 -> 17,114.
    # TASK-47508 review r2: the single delete's inline shield becomes
    # _finish_shielded (-4); the Duplicate passes its failure copy (+2): 17,112.
    # 2026-12-17: 17,112 -> 17,111 after the rebase onto dev 5bc953255f, which
    # had already dropped an unused import from this file (measured).
    # 2026-12-17: 17,111 -> 17,102 after the rebase onto dev 54d02af728, whose
    # TASK-47523 moved the delete reload and latch check out (measured).
    # 2026-12-19, TASK-47842 (owner waiver, the TASK-41630 rule): 17,102 ->
    # 17,106 (+4, measured), the first-row auto-select skips a dialog on top.
    # 2026-12-12, owner decision 2026-10-04 (expand limits): TASK-34100.16.1.5 +126: each ChaChaNotes offload on the
    # Roleplay screen runs through run_finite_local_worker (rebased onto dev).
    "tldw_chatbook/UI/Screens/personas_screen.py": 17256,
    # Roleplay frame B1: recipient ceiling for the moved header code (spec 5.4).
    # Roleplay frame B1 (TASK-33910.2), owner decision 2026-10-04 ("expand the
    # limits"), applied 2026-10-09: the final-review fix that puts a name and a
    # server label on one header row adds 15 lines; the row rises 369 -> 384,
    # never squeezed code.
    # Roleplay frame B2a (TASK-33910.3), owner decision 2026-10-19 ("expand
    # limits, never contort code"), applied 2026-10-22: the items-list state
    # (prompt builder, density, count text, marks-bar and delete-modal copy,
    # window rules; spec 5.11's B2a row) adds +536 lines (384 -> 920); the
    # row rises with it, never squeezed code. B2a Task 5, same decision and
    # day: the marks bar's narrow forms (whole actions drop, none is cut)
    # add +8 (920 -> 928), and the Task 5 review's fix (the count yields
    # before Delete, so Delete never drops) adds +3 (928 -> 931).
    # TASK-33910.34, owner decision ("expand limits, never contort code", as
    # ruled for B2a on 2026-10-19), applied 2026-10-24: the items list's
    # window state gets one owner (ListWindowState, WindowIntent, same_list)
    # and adds +178 lines (931 -> 1,109). Its fix round 1 (same day) adds
    # ``read_failed``: +7 (1,109 -> 1,116). TASK-33910.35, same decision,
    # applied 2026-10-25: "land on the first match" is one more WindowIntent
    # reason (owe_first, landing_owed, take_first); +29 (1,116 -> 1,145).
    # Its fix round 1 (same day) adds landed_elsewhere (a landing owed on a
    # superseded non-character list is dropped); +16 (1,145 -> 1,161).
    # Historical B2b source growth below; integration keeps current dev ceiling.
    # Roleplay frame B2b (TASK-33910.4), each line one commit that grows it:
    # owner decision (expand limits, never contort code), TASK-33910.4, 2026-10-26.
    # T2, the New chooser's rows (NewChoice, new_chooser_options): +113
    # (855 -> 968).
    # T5, where an import lands (MODE_FOR_KIND, import_landing,
    # import_landed_toast; ListWindowState.moves lives in
    # roleplay_list_window_state.py since dev's ed82096930): +51 (968 -> 1,019).
    # T7, the one-row toolbar's fit (fit_items_toolbar, its labels, sort
    # labels and the search placeholder): +147 (1,019 -> 1,166).
    # T9, the empty, no-match and loading copy (no_match_view, empty_kind_text,
    # loading_text): +71 (1,166 -> 1,237).
    # T10, the Also in targets (AlsoInTarget, the counts in no_match_view):
    # +48 (1,237 -> 1,285).
    # Roleplay frame B2b: owner decision (expand limits, never contort code),
    # TASK-33910.4, 2026-10-26: B2b changes it by +463 lines (855 -> 1,318).
    # The row rises to the measurement, never squeezed code; applied
    # 2026-10-30 after the final fix wave (B2b rows).
    "tldw_chatbook/UI/Persona_Modules/roleplay_frame_state.py": 818,
    # Roleplay frame B2a (TASK-33910.3): recipient ceiling (spec 5.4 item 4,
    # 5.10) for the items list that replaced the ListView and its pager,
    # pinned at its measured size (727 on dev -> 1,223; owner decision
    # 2026-10-19, "expand limits, never contort code"; applied 2026-10-23).
    # The final review's fixes (same decision and day) raise it to 1,234.
    # TASK-33910.34, same decision, applied 2026-10-24: the list reads its
    # window state from the shared owner, and each cursor key or click forgets
    # an owed End or load-through; +44 lines (1,234 -> 1,278). Its fix round
    # 1 (same day): only a selection of another row or Enter is a newer move,
    # and the list asks again for a replayed move; +17 (1,278 -> 1,295).
    # TASK-33910.35, same decision, applied 2026-10-25: Enter on the list is
    # inert while the first-match landing is owed, and the pane takes the
    # landing (land_on_first); +12 (1,295 -> 1,307). Fix round 1 (same day)
    # deletes the unused focus_first_result helper: -8 (1,307 -> 1,299).
    # Historical B2b source growth below; integration keeps current dev ceiling.
    # Roleplay frame B2b (TASK-33910.4): Duplicate (T1), New Actor Pack (T2)
    # and Import Actor Pack (T4) leave the toolbar; T4 lowers the row to the
    # measurement (1,297 -> 1,246).
    # T5 fix round 1, End is a newer move before the window it owes: +3
    # (1,246 -> 1,249); owner decision (expand limits, never contort code),
    # TASK-33910.4, 2026-10-26.
    # T7, the one-row toolbar (the fit applier, the title-row Import, the
    # sort-key and tag-state setters, the harness fallback CSS) replaces the
    # stacking trigger, owner decision (expand limits, never contort code),
    # TASK-33910.4, 2026-10-26: +24 (1,249 -> 1,273).
    # T9, the no-match block composed once, the delayed loading line and the
    # recovery row's Retry (spec 1.5.4), same decision: +115 (1,273 -> 1,388).
    # T10, the Also in targets composed once, Enter and Down on an empty list
    # reaching them, same decision: +103 (1,388 -> 1,491).
    # T10 fix round 1, the targets hide when the search moves on and the pane
    # says whether its no-match message still owes its counts, same decision:
    # +24 (1,491 -> 1,515), applied 2026-10-29.
    # Roleplay frame B2b: owner decision (expand limits, never contort code),
    # TASK-33910.4, 2026-10-26: B2b changes it by +281 lines (1,297 -> 1,578).
    # The row rises to the measurement, never squeezed code; applied
    # 2026-10-30 after the final fix wave (1,573), then +5 the same day for
    # the wave's residual (a failed Retry refocuses only if the focus is
    # still where the blank left it) (B2b rows).
    "tldw_chatbook/Widgets/Persona_Widgets/personas_library_pane.py": 992,
    # TASK-33007.8 (closes task-31202): pinned at its measured size after
    # model-config Phase 7 moved the Providers & Models card out (34,179 at
    # the branch base 9b28ce1479 -> 33,607). task-1378 owns the rest of the
    # split; its new code goes in UI/Settings_Modules/, never in this row.
    # The Phase 7 final review's fixes, still inside the PR that adds this
    # row, re-pin it at the PR head's measured size (R4): 33,638. The
    # full-screen capture fixes (2026-10-09) put their new code in the card
    # module and re-pin it at 33,647. Moving the Endpoint guide there too
    # (2026-10-09, it says required as the row does) lowers it to 33,643.
    # Integrating the capture review's items 9-12 (Console Behavior's rows,
    # one-row Context window, its unknown help naming the assumed size)
    # re-pins it at the integrated head's measured 33,645; the checkpoint
    # review's result-line fix (SettingsResultLine) re-pins it at 33,661.
    # Rebased onto dev (2026-10-09), which added its quit-time session summary
    # helpers here (+80 on dev): re-pinned at the rebased head's 33,712, still
    # under dev's 34,598 for the file; the Provider list's prefix-first
    # highlight makes it 33,724; dev's #3056 session-summary deferrals add 8
    # (rebased again): 33,732. The review of #3057 (2026-10-11, every finding
    # fixed by owner ruling) re-pins it at the integrated head's 33,881: the
    # quit summary's single-writer save and its Inspector guide (C8), the
    # staged credential source behind the Key check row, the deep link's
    # first edit (C1) and Save selected's own worker group and lock (C9).
    # Fix round 1 of that review ends one line under it, at 33,880; fix
    # round 2 sets the quit summary's field to the duration a write sends
    # (+1): 33,881; a linked pair reads "edited *" only beside an edit Save
    # writes it with (+4): 33,885; the Test result blames the Env var field
    # only for a name typed there that is no name (+8): 33,893; fix round 3
    # compares a quit-summary change with the write in flight (+2): 33,895.
    # The capture fix wave (2026-10-12): a draft category at rest says "No
    # changes" in its State banner, not "Draft" (+4): 33,899; a revert's
    # one report is its toast, and the next edit clears a save's report
    # (+6): 33,905; discovery names the provider, and its empty state
    # is one line, not two (-5): 33,900; Clear's rule moves to the card
    # (-9): 33,891; Temperature's range is the provider's own in its
    # placeholder, its guide and Save (+8): 33,899; Providers & Models'
    # Inspector prints no "Owns" list of raw keys (+4): 33,903.
    # Capture fix A2 (2026-10-12): Catalog refresh keeps its receipt for a
    # write and says nothing at rest (+4): 33,907; its focus-help line skips
    # the nav bar's tooltips (+3): 33,910; Console Behavior's Status row and
    # Chat images become a Select and a Checkbox, the summary prompt's
    # button gets a labelled row (+2): 33,912. Capture fix round 1: those
    # two instant-apply rows' help leads with "Applies immediately." (+0).
    # Capture round 2 A1: the Inspector's Save row says how edits save,
    # never "staged" (+1): 33,913; the Inspector's draft line names the
    # unsaved fields, one list behind it and the count (+23): 33,936; the
    # provider list's "Enter provider ID" has no heading of its own, and
    # the guide calls it that, not "Manual" (+4): 33,940; a discovery's
    # one report is its toast, and its card line hides when empty (+1):
    # 33,941; the Inspector scrolls no further than a focused field's guide
    # needs and stops on a heading, after a revert and a resize too, and its
    # fold row says when the rest is above (-8): 33,933; the unsaved names
    # move from the pinned draft line to the note (-9): 33,924.
    # Capture fix A2 round 2 (2026-10-13): Console Behavior's Inspector
    # Scope row names the card's sections, not config sections (-1): 33,911;
    # Reasoning replay override hides its controls until Console names a
    # local model (+8): 33,919; its checkboxes say their state in the glyph,
    # a check or a blank (StateCheckbox, +1): 33,920; Permission summaries'
    # Provider is a list of providers, its options built in
    # settings_field_rows.py (+5): 33,925.
    # Capture fix 2, group C: quitting with a staged change asks first; the
    # prompt lives in Settings_Modules/settings_quit_guard.py (+5): 33,917.
    # Integrated capture fix 2 (2026-10-13): re-measured after the pick: 33,942.
    # Capture fix 2 round 1: a failed discovery's one report is its line,
    # not a toast too (+0): 33,942; Ctrl+Q asks about staged drafts before
    # the theme prompt, whose Discard undoes a Try (+0): 33,942.
    # Capture fix 3: Save selected's line names the provider and counts in
    # words, not "model(s) to <config key>" (+3): 33,945.
    # Capture fix 3, group C (ruling C-N1): the snapshot Settings leaves
    # names its unsaved categories, so a quit from another screen asks;
    # the stand-in lives in settings_quit_guard.py (+4): 33,949 with both.
    # Capture fix 3 round 1: save_state names them after every capture, the
    # raw editor's queued input included (+1): 33,950; and name only what
    # it keeps, not the snapshot preferences leaving drops (+1): 33,951;
    # Save selected reports once, its line or (after Discover or Clear) a
    # toast in the line's words (-1): 33,950.
    # Capture fix 3 round 2: a Save selected that saves nothing after
    # Discover or Clear says why in a warning toast, and a raised one is
    # logged first (+4): 33,954.
    # Capture fix 3 round 3: that toast names the provider the save was for
    # (a provider change takes the line too), and a raised save's next step
    # is one the dropped rows leave possible (+12): 33,966.
    # Capture fix 3 round 4: that step follows what is on screen (a failed
    # Clear keeps the checked rows; a provider change says to switch back)
    # (+13): 33,979.
    # Capture fix 3 round 5: a Clear still running when the save fails
    # counts as dropping the rows, so the step is never "Try Save again"
    # (+7): 33,986.
    # Rebased onto dev (2026-10-13): dev grew the file from 34,606 to 36,393 lines
    # since this PR's base (the Guardian rule editor and Personal Context
    # owners, among others), and this PR's net change is the same as before:
    # 35,771.
    # Round 4 after the rebase (ruling cf3r1-N1): leaving Settings keeps
    # unsaved snapshot preferences; the keep and restore live in
    # settings_quit_guard.py (+4): 35,775.
    # Post-rebase round 1: leaving Settings waits for a snapshot Save still
    # writing; the wait lives in settings_quit_guard.py (+3): 35,778.
    # Capture 13c: save_state starts from a fresh dict, so a kept snapshot
    # edit is forgotten once saved or reverted (+1): 35,779.
    # The Speech draft is kept and restored with replace(), so its pipeline
    # voice pair is no longer dropped (-13): 35,766.
    # Undoing an audio.cpp review merge copies the draft with replace() and
    # compares it on every field, so a pipeline voice edit survives (+1): 35,767.
    # Rebased onto dev 2026-10-15: dev's UI-perf waves (tasks 34913, 34934,
    # 34935-34937 and their review fixes) added 51 lines; this PR's own net
    # change is unchanged: 35,818.
    # Phase 9 Task 2, TASK-33002.9: an unlisted model leads the Test rows and
    # its toast warns (+3), offset by two reflowed statements (-8): 35,813.
    # TASK-33005.7: the Key block's identity row moves to
    # Settings_Modules/readiness_lines.py and gains its word (-4): 35,809.
    # TASK-33005.15: the Overview's Configuration row moves there too, and
    # its readiness poll keys on the evidence revision (-28): 35,781.
    # Its review round 1: the card's Key rows refresh writes the identity row
    # from the Key check row's verdict, so its own write here goes (-3): 35,778.
    # Phase 9 Task 7 (TASK-33002.10, .11, 33005.8, 33007.11): its lines are
    # offset by dropping three evidence lookups' None guards (evidence_for
    # refuses None itself) and the stale check's sentinel pair (net -1): 35,777.
    # Phase 9 Task 12, TASK-33005.10: the Test rows' model facet is the
    # snapshot's own model_facet, not a second copy (-5): 35,772.
    # TASK-33005.15's PR review: one write covers every Overview row (-1): 35,771.
    # Rebased onto dev 69771c1811, whose TASK-33008 keyless-403 hint is -1: 35,770.
    # Rebased onto dev 88fe3108e5, whose task-35150 Tools & MCP category is +1: 35,771.
    # TASK-35010: the saved lists are re-read from the file, not appended to in
    # memory, so the 20-line in-memory append goes (-4 net): 35,766.
    # Its review: Config reload's file re-read moves to the worker (-1): 35,765.
    # TASK-35011: Save selected's receipts, retry steps and empty-Model fill
    # move to Settings_Modules/saved_model_list.py with the new pick-joins-
    # on-s logic, and the duplicate capability line goes (-19): 35,746.
    # Rebased onto dev 1bbc145ffc, where #3169 merged at 35,771 (+1 over
    # S1's base of 35,770): 35,747.
    # TASK-35677/35678: bounded paste ownership and action support (-13).
    # TASK-35680: parallel-run origin handling removes one more line.
    # TASK-36098 retains dev decomposition and moves media completion out.
    # 2026-10-22, TASK-34000.27, owner decision ("expand the limits, don't modify
    # other code to make it fit", 2026-10-04): dev 7700c63a68's 35662 -> 35668
    # (+6) -- the audio_cpp fence's QueryError arm says why it refused a nav
    # switch instead of rolling back silently.
    # TASK-35647: the Tools & MCP badge branch (+2) folds two identical badge
    # branches (-2). TASK-35712: s names a model id the save refuses (+14);
    # two methods nothing calls go (-19): 35,663.
    # TASK-36361: staged completion delegates to the same-owner helper (-45).
    # TASK-36387: five badge branches read the category list's table (-3).
    # TASK-36388: the context-window suppress queue nothing wrote goes (-13).
    #: 2026-10-31, PR #3155 / TASK-18925: explicit user size-limit waiver.
    #: Keep canonical notification settings together; exact measured size,
    #: with no reflow/extraction solely to satisfy the old ceiling.
    # 2026-10-23, TASK-36381 (owner decision 2026-10-04: "expand the limits,
    # don't modify other code to make it fit"): Tools & MCP gets the
    # _INSPECTOR_GUIDANCE entry it shipped without (+14).
    # 2026-11-06, TASK-38964: 35,669 -> 35,654; the koboldcpp route refusal
    # wrapper is gone, the save reads Provider_Contract's rule directly.
    # 2026-11-07, TASK-39133 (owner waiver): +10, the llama.cpp default
    # handoff consumer is scheduled and claims its own channel. TASK-39135
    # (owner waiver): +21, real input withdraws a switch's pending focus.
    # TASK-39134 (owner waiver): +19, the detail pane holds its width
    # until the Scope Inspector has room.
    # 2026-11-07, review r12s-rev1 (owner waiver): +8, the swap checks focus
    # state instead of input events (TASK-39135) and the llama.cpp recovery
    # copy is composed from one helper (TASK-39133).
    # 2026-11-07, review r12s-rev2 (owner waiver): +28, the landing is also
    # checked after the rebuild, and moves into the rebuilt panes do not count.
    # 2026-11-07, review r12s-rev3 (owner waiver): +38, a focus that was in
    # the old panes keeps the landing; new detail-pane focus counts as a move.
    # 2026-11-06, TASK-1378.1: Network moved to its registered panel
    # (UI/Settings_Modules/category_panels.py); 2026-11-12 rebase onto dev
    # 4b90eb860b (round 13; dev 35,911): exact measurement 35,769.
    # 2026-11-07, TASK-1378.2: Providers & Models moved onto its registered panel;
    # measured after the rebase onto dev: 34,831. Review fix round 1 (coordinator
    # ruling: re-pin to the measured size): 34,839, `_revert_category` refuses a
    # registered category (+8), the Inspector pair's refresh asks the panel (+2),
    # a dead return and the fence's now-redundant call go (-2), the panel body
    # leads the Inspector chain (+0).
    # 2026-11-10: re-measured after rebasing over #3487 (TASK-1378.2).
    # 2026-11-12: re-measured after the rebase onto dev 4b90eb860b: 35,023.
    # 2026-11-12, TASK-40318: the archive receipt moved to
    # UI/Settings_Modules/workspace_archive.py (-3): 35,020.
    # TASK-34100.5.3.2 (2026-11-23, ported onto dev b31e3e9241, round 24):
    # +1 (the carried #3295 review fix: the Canvas switch's help says plain
    # chat needs Full agent tools); the file measures 34,990 (dev 34,989),
    # inside dev's own row, so dev's row is kept unchanged.
    # 2026-11-29, TASK-41049 (owner rule 2026-10-04: raise by the change's own
    # lines): settings_screen.py answers the backup check, and its regions keep
    # what a form opened with: +34 (34,992 -> 35,026). Review r1, same day: a
    # saved Dreams provider is its control's new baseline (+4), a saved Dreams
    # text field shows what was stored (+9) and a docstring says more (+2).
    # 2026-12-17, TASK-34100.4.1 (rebased onto dev 4b2bd65944): Switch Source /
    # Server never prefills a still-encrypted `[tldw_api] auth_token`, and a
    # blank field keeps it (+4); the file measures 35,022 (dev 35,018), inside
    # dev's own row, so dev's row is kept unchanged.
    # 2026-12-18, TASK-47560 rebase onto 8be92076be. TASK-47119 adds
    # eight lines for storage refusals to the prior 35,038.
    # PR #4140 on dev b2b8d24ce4: exact size after integrating portable sync.
    # 2026-12-21, TASK-1378.3 (PR #3569, on dev b62ea6090f): Speech & TTS panel
    # rendering, dirty/help policy, leave decisions and the search entry moved
    # to category_panels.py, and (review r5 I1, +1) DraftModified no longer
    # re-publishes a snapshot its announce published; dev's row 35,137 -> exact
    # measurement 34,939.
    # 2026-12-12, owner decision 2026-10-04 (expand limits): TASK-34100.16.1.5 +12: the RAG backfill and recovery
    # review workers run through run_finite_local_worker (rebased onto dev).
    # 2026-12-23 batch merge (PR #4240 joined after the rows above): 34,939 and 35,150 were each
    # raised from 35,137; the merged file measures 34,926 (sum of both changes 34,952).
    "tldw_chatbook/UI/Screens/settings_screen.py": 34926,  # 2026-11-05: +27, a save that writes a koboldcpp endpoint off /api/v1/generate is refused (TASK-36516, owner waiver); 2026-11-06: +74, the stale model, endpoint and provider echo checks (TASK-38975, +7) and one pane at a time at 70 columns and below, with "/" showing the rail (TASK-38953, +67) (owner waiver); 2026-11-10: +36 (exact measurement), a focus the user moves during a same-category pane rebuild or before a landing's deferred focus is kept (TASK-39169) (owner waiver); 2026-11-10: +17 (exact measurement), review r13p-rev1: Textual's focus reset is told from a user's move, and a removed control lands on its rail row (TASK-39169) (owner waiver); 2026-11-10: +5 (exact measurement), review r13p-rev2: a region removes inside its batch and a pane-opener origin counts (TASK-39169) (owner waiver); 2026-11-12, restack onto dev e0186fa10a: dev's 35,852 (+1) plus round 13's +59, measured (owner waiver)
    # TASK-33007.8: the two Settings region modules Phase 7 created, pinned
    # at birth so the split cannot regrow a god module there. New code for
    # either goes in a sibling module under UI/Settings_Modules/.
    # providers_models_card.py: the final review's ruff format (+2 reflow)
    # and fixes re-pin it at the PR head's measured 1,963; the full-screen
    # capture fixes (2026-10-09: the restored-connection row, the Applies-to
    # line, Sign in with's row copy) at 2,194; the Endpoint guide that says
    # required as its row does (2026-10-09) at 2,238; items 11-12 (one-row
    # Context window, -1; its assumed size, +1) leave it at 2,238 measured.
    # dev's markup-interpolation gate (TASK-1513) found two sites here, and
    # the test written for the first found a third: a model id holding "[/]"
    # raised MarkupError from the Custom ID roll-back toast and from the Key
    # block's readiness row (which crashed the card at mount, on dev too);
    # one tooltip interpolated bare. Three guards, +3. The review of #3057
    # found two more rows that print an endpoint or an error's text through
    # markup (the save result, the discovery status): +2. That review's
    # fixes (2026-10-11) re-pin it at the integrated head's 2,371: the API
    # key row follows an unsaved Env var edit and its sentences fit one line
    # (R1 #10, #11), with the Source words as named constants (C3, C4). Fix
    # round 1 lowers it to 2,367 (the custom-endpoint sentence is the
    # screen's own; the quit summary's controls read the screen's values).
    # Fix round 2: an Env var edit drops the "invalid" verdict only when the
    # saved name is what is invalid, read only then (+5): 2,372. The capture
    # fix wave (2026-10-12): the Inspector's unsaved-edits note is one row
    # and says why (+3): 2,375; the Saved model list's duplicate
    # empty-state line is gone (-8): 2,367; Clear shows only while there
    # is a key to clear, one rule for the card and the screen, and a
    # keyless provider's Env var reads optional (+39): 2,406. Capture fix
    # round 1: the API key help's width comment says what is measured (+0).
    # Capture round 2 A1: a filled Endpoint's help drops "required:" (+1):
    # 2,407; the Saved model list names the saved models it does not show,
    # and the discovery line hides when a find leaves it empty (+43): 2,450;
    # the unsaved-edits note names the unsaved fields (+17): 2,467.
    # Capture fix A2 round 2 (2026-10-13): its checkboxes say their state in
    # the glyph, a check or a blank (StateCheckbox, +1): 2,407.
    # Integrated capture fix 2 (2026-10-13): re-measured after the pick: 2,468.
    # TASK-35011: the Saved model list block and its title summaries move to
    # saved_model_list.py (-100): 2,365.
    # owner decision 2026-10-04 (expand limits): TASK-34100.6 +33.
    # 2026-10-20, TASK-34100.6 review v3r1 (R1-03), re-measured on dev
    # 2026-10-27: 2,365 -> 2,398. The Inspector's Key block says where to get
    # a key from the shared catalog (key_url_line, its compose and its
    # refresh), as first-run setup does.
    # 2026-11-05, TASK-36516 review (owner waiver): koboldcpp's Endpoint
    # guidance names its /api/v1/generate address (+3): 2,398 -> 2,401.
    # 2026-11-06, TASK-38964 (owner waiver): the Endpoint row says koboldcpp's
    # route refusal as it is typed (+4): 2,401 -> 2,405.
    # owner decision 2026-10-04 (expand limits): TASK-34100.2 +10 -- review
    # IV-2: the Key check row's untested word passes the Test path's reply
    # maximum, so it reads the one capacity blocker (rebased 2026-11-12 onto
    # dev 4b90eb860b, measured 2,405 -> 2,415).
    # owner decision 2026-10-04 (expand limits): TASK-34100.2 rebased
    # 2026-11-19 onto dev a6df4d8d48 (dev row 2,405): the row is the
    # exact measured size, 2,414 (+9 over dev's row).
    # 2026-11-23, PR #3517's port onto dev b31e3e9241 (round 24; owner decision
    # 2026-10-04, expand limits): dev measures 2,404, plus this branch's
    # +10, exact: 2,414.
    "tldw_chatbook/UI/Settings_Modules/providers_models_card.py": 2414,
    # settings_field_rows.py: the review of #3057 lowers it from 729 to 722
    # (two constants it had copied are imported; one number spelling, C6).
    # The capture fix wave (2026-10-12): Temperature's placeholder and
    # Validation line state the provider's own range (+38): 760. Capture fix
    # round 1: UNSET_FALLBACK_HELP's comment says 44 cells, not 45 (+0).
    # Capture fix A2 round 2 (2026-10-13): Permission summaries' Provider
    # list, holding a saved spelling or naming one it lacks (+34): 794.
    "tldw_chatbook/UI/Settings_Modules/settings_field_rows.py": 794,
    # TASK-35011 (S1 T2): the Saved model list block, its receipts and the
    # discovered pick that joins the list on s, pinned at birth (the
    # TASK-33007.8 precedent). No PR lane runs this row's node: NO-2 (b),
    # PR #3036 touches derived-artifacts.yml. Its review round 1: a pick the
    # combined save would refuse (a sample id, an unwritable saved id) saves
    # the default alone, and the lists refresh whenever a pick was pending:
    # 505. Round 2: a key the save would refuse is named in its receipt: 516.
    # Round 3: a model id it cannot write is named, not the key: 518.
    "tldw_chatbook/UI/Settings_Modules/saved_model_list.py": 518,
    # TASK-33621.51 (2026-10-29, owner rule 2026-10-04: a fix over a size
    # ratchet raises the row by its own lines, dated, never squeezes other
    # code): +27 for the Automatic Library outcome row under a USER turn
    # (setter, row plan, Static build, protected click class, and the row
    # kind Literal naming library-outcome and library-activity). Raised by this
    # branch's delta only: dev ed7481a30c already measures 8,821 against the
    # old 8,353, and that overrun is not this task's to absorb, so the row
    # stays red until it is decomposed or re-pinned by its owner.
    # PR3299, 2026-10-31: user size waiver; exact integrated measurement.
    # Raised for TASK-40716 unproven-cleanup retention, 2026-11-14: 8534 ->
    # 8556 (+22, exact), the Release tool slot row (row kind, two protected
    # click classes, setter, row plan, lazy widget hook).
    # 2026-11-29: re-measured after rebasing onto dev ad5ed69a57 (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 8556 -> 8537.
    # 2026-11-29: re-measured after rebasing onto dev 3b7af8cd64 (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 8537 -> 8541.
    # PR #4140 on dev b2b8d24ce4: exact size after integrating portable sync.
    # 2026-12-20, PR #3839 (TASK-33621.195) rebased onto dev d926f130a7 (owner rule:
    # raise by the change's own lines): dev measures 8,536; the
    # checkpoint-free row reads its card's first sentence (+4): 8,540, exact.
    # 2026-12-21, PR #3839 rebased onto dev e5e4419746 (same rule): dev measures 8,529
    # (7 under its row), +4: 8,533, exact.
    "tldw_chatbook/Widgets/Console/console_transcript.py": 8533,
    # TASK-33003 (Phase 3) ends at 7,764 measured, down from 7,802: .2 moved
    # the control-height rules to app CSS, .4/.5/.8 spent part of that.
    # TASK-33006.1 lowers it to 7,516: the Model view's field rows, Source
    # words and open focus moved to console_settings_field_row.py.
    # TASK-33006.2 lowers it to 7,466: the support sync moved there too, and
    # the modal's own support table and "no effect" copy are gone. Its
    # review fix lowers it to 7,445: the required check and the control
    # support reads moved there as well. TASK-33006.3 lowers it to 7,410:
    # the Request estimate and name disclosures are built there now.
    # TASK-33006.4 lowers it to 6,201: the provider picker, the model search
    # and their adapters, Custom model and Keep unverified are gone; the
    # model changes only through Switch model's pick mode. Its review fix
    # lowers it to 6,189: a created entry's landing moved to the field rows.
    # TASK-33006.5 lowers it to 6,156: the footer buttons lost their
    # compose-time geometry and Use saved defaults lives in
    # console_settings_saved_defaults.py. TASK-33006.6 lowers it to 6,143:
    # the label column's inline widths moved to app CSS, so the Context view
    # can widen it. TASK-33006.7 lowers it to 6,142: one handler switches
    # both views, which now open at their top. The Phase 6 final review fix
    # lowers it to 6,103: Save as model default shows on the saved-defaults
    # answer, so the persisted-table predicate is gone. (Counts above predate
    # PR #2993's ruff reflow of this file, +60 lines AST-identical; Phase 6
    # rebased onto it measures 6,193.) TASK-33003.11 lowers it to 6,178: one
    # loop sets both view tabs' label, class and tooltip. The loop alone
    # measures 6,169; the other nine lines are the same plan task's next two
    # riders, the single mount-time readiness build (TASK-33006.21) and the
    # Context view's unsaved-endpoint reason (TASK-33006.22). The plan task's
    # review fix lowers it to 6,177: the subscription poll's second
    # default-readiness sync is gone (TASK-33006.21). Then to 6,155: compose
    # yields the two view tabs unmarked and leaves the mark to that loop
    # (TASK-33003.11). Then 6,160: that loop's tooltip escapes the tab name,
    # as the markup-interpolation guard requires (escape_markup import).
    # Phase 9 Task 6 lowers it to 6,159: a listing is kept, with the endpoint
    # it listed, through the field rows' helper (TASK-33006.19).
    # TASK-33002.7 shrank it to 6,153 (2629dafe36, then 4f1110488e).
    # Rebased onto dev 69771c1811, whose TASK-33008 keyless-403 hint added 13: 6,166.
    # TASK-35578: 6,159; the dead _snapshot_model went, the saved-list note came.
    # Its review: 6,162; a named custom endpoint's listing gets its own note.
    # 2026-10-31 PR3295 R1: user-waived cap; exact remembered-overhead tooltip measurement.
    # TASK-36534, 2026-11-03: size waiver (owner rule: a fix over a size ratchet
    # raises the row with a dated comment); 6168 -> 6176, the suspended draft
    # carries the chat's values (unsaved_committed). Exact measurement.
    # 2026-11-06, TASK-38964 (owner waiver): 6176 -> 6191, a koboldcpp default
    # off its native route is refused with its copy before it is submitted.
    # owner decision 2026-10-04 (expand limits): TASK-34100.2 +1 (rebased
    # 2026-11-12 onto dev 4b90eb860b, measured 6,194 -> 6,195).
    # owner decision 2026-10-04 (expand limits): TASK-34100.2 rebased
    # 2026-11-19 onto dev a6df4d8d48 (dev row 6,194): the row is the
    # exact measured size, 6,195 (+1 over dev's row).
    # 2026-11-23, PR #3517's port onto dev b31e3e9241 (round 24; owner decision
    # 2026-10-04, expand limits): dev measures 6,194, plus this branch's
    # +1, exact: 6,195.
    "tldw_chatbook/Widgets/Console/console_settings_modal.py": 6195,  # 2026-11-06: +3, a schemeless loopback draft endpoint restores (TASK-39042 review C1, owner waiver)
    # PR3295, 2026-10-31: user size waiver; exact integrated measurement.
    # TASK-41630, 2026-11-18 (owner rule: a fix raises the row by its own
    # lines): 7010 -> 7012, the rail gets the Console's MCP off reason.
    # 2026-12-14, TASK-47110 review: 7012 -> 6996, the import summary helpers
    # moved to mcp_profile_form.py (paying for the recovery-review guards);
    # review 3: 6996 -> 6969, the external-server redaction helpers moved to
    # MCP/redaction.py (paying for the approval-failure toast).
    # 2026-12-17: 6969 -> 6967 after the rebase onto dev 5bc953255f, which
    # had already dropped two lines from this file (measured).
    "tldw_chatbook/UI/MCP_Modules/mcp_workbench.py": 6967,
    # Tier-2 review S03/S04: the two largest TTS modules had no row at all,
    # though both are larger in CLASS terms than every row above them
    # (TTSProfileRepository 4,880 lines / 118 methods; TTSService 2,825 / 93)
    # and profile_repository.py is within 456 file lines of the smallest
    # governed row. Pinned at their exact measurement, like every row here.
    # 2026-12-16, TASK-47519: 6304 -> 6297; the page validators moved to
    # profile_validation.py, offsetting the uncertain-close fixes. Round 2:
    # 6297 -> 6295; the expected revision/generation validators moved too.
    # 2026-12-17, TASK-47530: 6295 -> 6289; the backup temp sweep lives in
    # profile_backup_sweep.py (+2 here) and the unused _fsync_file went (-8).
    "tldw_chatbook/TTS/profile_repository.py": 6289,
    # 2026-11-29, TASK-41034 (owner rule: raise by the change's own lines):
    # 4046 -> 4090, a cancelled shutdown ends cancelled after every step, a join
    # beside it does not report that as a cleanup failure, and a response's own
    # failed close is still logged when the loop ends on its resource release.
    "tldw_chatbook/TTS/TTS_Generation.py": 4090,
    # Added by the tier-2 review (S06 P2 [D3]): the largest module in the
    # repo with no row -- 1,217 methods on one class, rank 8 repo-wide,
    # while rank 9 (`personas_screen.py`) was already pinned. The
    # hand-picked list above missed it. 1,086 of those methods are a single
    # `_request(...)` -> `Model.model_validate` shape, so the honest
    # decomposition is per-API-namespace delegates -- `MCPUnifiedClient` is
    # the precedent already in the package.
    # 2026-12-06 (dec02-batch-1): 16678 -> 16686 (+8 lines for scoped quiz
    # list params and conditional profile catalog 304 handling).
    # PR #4140 on dev b2b8d24ce4: exact size after integrating portable sync.
    "tldw_chatbook/tldw_api/client.py": 16654,
    # Added 2026-09-21 (task-32901), each at its exact measured size as of
    # `origin/dev` 9e33252708 — see the module docstring's second pass.
    # 2026-12-08, PR #4039 (bde492dccb, parked citation query key + failure
    # clear): +28 -> 14,311, exact measurement.
    # 2026-12-12 (TASK-46020): #4143 had taken it to 14,385; the centre header
    # moved to UI/Watchlists_Modules/watchlists_tab_strip.py.
    # 2026-12-13, owner decision 2026-10-04 (expand limits, never contort
    # code): PR #4152 (TASK-45981, mount the daily-report banner only onto an
    # attached screen) grew it 14,223 -> 14,227 (+4) and merged on a
    # light-tier run that did not run this file. Dev 5f89b829c1's exact
    # measurement.
    # 2026-12-19, TASK-47810: 14227 -> 14220, dev d0ba78b6bb's exact
    # measurement, unchanged by this task's scheduler-loop accessor.
    # 2026-12-12, owner decision 2026-10-04 (expand limits): TASK-34100.16.1.5 +3: two keep/character reads through
    # run_finite_local_worker (rebased onto dev).
    "tldw_chatbook/UI/Screens/watchlists_collections_screen.py": 14223,
    # TASK-33921: 10,854 on dev 2026-10-03 (over by 450); the Voice step moved
    # to UI/Wizards/first_run_voice_step.py. TASK-34100.1: every other step
    # moved to its own module (9,866 -> 3,149), then the busy line and the
    # worker helper's call sites landed (3,183); review round 1 moved the
    # fence's focus hold into first_run_step_guard.py (3,182); round 2 held the
    # fence through finishing (3,181); round 3 shared the discovery reuse rule
    # (3,179). The wizard keeps the container, progress, nav bar, dialog and
    # screen. TASK-34100.8: the Voice resume restore moved onto the step
    # (VoiceSetupStep.restore_checkpoint) -> 3,145; review round 1 moved the
    # refused-Next suffix onto SetupStep.refusal_message -> 3,144.
    # TASK-33008 (Phase 8) -> 3,136. TASK-34100.4 moved the tracker glyph and
    # the finish-later flow into helpers (3,123); its review round 1 moved
    # Skip setup's save into first_run_finish_later.skip_setup (3,119); its
    # review v5r1 dropped the resume's stale Protect status line (3,106).
    # 2026-10-31 user size waiver: preserve provider warning via shared tracker.
    # 2026-11-23, TASK-34100.13 port (round 24): -17, the draft restore drops the
    # Notes step, embedding model and card gallery; 3,107 -> 3,090, exact.
    # owner decision 2026-10-04 (expand limits): TASK-34100.7 +135 -- the
    # Model skip's credential-only save, its confirm and Review-to-Model
    # route, and TASK-34100.2.5's re-pick baseline live in the container's
    # provider commit (copy and Summary rows are in first_run_model_skip.py).
    # owner decision 2026-10-04 (expand limits): TASK-34100.7 review r1 +21 --
    # the skip's save armed on the write guard, a Claude sign-in with nothing
    # to write, the checkpoint rule and the skip confirm's own cancel focus;
    # 3,225 -> 3,246, exact.
    # owner decision 2026-10-04 (expand limits): TASK-34100.7 review r2 +22 --
    # a refused skip re-reads its listing precondition so a list pick can
    # save (r2-03); 3,246 -> 3,268, exact.
    # owner decision 2026-10-04 (expand limits): TASK-34100.7 code review +3 --
    # each provider save starts with no last result, so a refusal before the
    # write never repeats the attempt before it (item 3); 3,268 -> 3,271, exact.
    "tldw_chatbook/UI/Wizards/FirstRunSetupWizard.py": 3271,
    # TASK-34100.1: the step modules the split left at 1,000 lines or more
    # are pinned at their exact size, so the split cannot regrow a god module
    # a step at a time: Provider, Speech, Voice (moved out by TASK-33921) and
    # Model. New code for one of them goes in a helper module beside the step
    # (first_run_<step>_<topic>.py), never in a raised row. The smaller step
    # modules and helpers (Welcome, RAG, Tools, Notes, Appearance, Protect,
    # Summary, the shared widgets, the discovery helpers, the busy line and
    # the step guard) have no row: this file pins hand-picked god modules, and
    # a row on a small module would stop the next fix adding even one line.
    # Provider 2,461 -> 2,458: the Qodo round moved the handoff clear into
    # first_run_model_discovery.drop_unreusable_handoff. TASK-33008 review:
    # the Test-evidence line moved there too -> 2,456. Review round 2: the
    # failed-listing line and the key line went there as well -> 2,453.
    # Round 3: the key mark came back to the listing's call site, where a
    # reader sees it (that line stays pure) -> 2,454. TASK-34100.6: the
    # localhost detection, skip, key entry, provider list, connection test,
    # key check and status copy moved to first_run_provider_{detection,skip,
    # key_entry,list,check}.py (TASK-33008's listing and Test lines with
    # them); merged onto dev -> 1,665.
    # owner decision 2026-10-04 (expand limits): TASK-34100.6 +13.
    # 2026-10-20, TASK-34100.6 review v3r1: 1,665 -> 1,678. Skip always skips
    # and never outlives its press (R1-02, R1-07: commit's skip branch, the
    # advance fence, cleared on a provider change or key edit), and 'test
    # again' waits for Test to be enabled (G6-BV3-05). In place, in the
    # methods that own them.
    # 2026-10-31 PR3294 review repair: exact 1690 lines under user size waiver.
    # 2026-11-06, TASK-38964 (owner waiver): 1690 -> 1691, the route check
    # imports Provider_Contract's rule.
    # 2026-12-14, TASK-47110: 1691 -> 1674, the selected check's paint tail
    # moved to first_run_provider_check._paint_selected_discovery.
    "tldw_chatbook/UI/Wizards/first_run_provider_step.py": 1674,
    # owner decision 2026-10-04 (expand limits): TASK-34100.14 +60 -- the
    # download's cancel switch, its live status line and the cancelled
    # outcome are wired on the step (its @on handlers must stay on the
    # class); the copy itself lives in first_run_speech_step_state.py.
    # owner decision 2026-10-04 (expand limits): TASK-34100.14 +2 (review
    # F4) -- leaving setup abandons a Speech download still waiting in line;
    # then -4 (review F3), the use-from-disk VAD status copy moved to
    # first_run_speech_step_state.external_vad_install_status -> 1,766;
    # then +2 (review F5), a progress tick handled after the install's
    # result no longer rewrites the status line -> 1,768.
    # 2026-11-05, TASK-34100.13 rebase onto dev 29592ecc9b: 1,768 -> 1,713
    # (-55). The step's widget tree moved to first_run_speech_layout.py and
    # its engine choice to first_run_speech_engine.py; the keyboard-retention
    # and engine-chosen additions (+15 under the 2026-10-04 expand-limits
    # ruling on the branch) are inside this figure.
    # 2026-11-19, TASK-34100.13 rebase onto dev a6df4d8d48: 1,713 -> 1,712,
    # the exact measurement (the unused Vertical import was dropped).
    # owner decision 2026-10-04 (expand limits): TASK-34100.10 +5 -- a re-run
    # reads the saved [transcription] from the file (load_settings drops it)
    # and warns when the picked model would replace the saved default (the
    # copy lives in first_run_speech_step_state.speech_prefill_status).
    # 2026-11-28, TASK-34100.10 code review: the pick's label is built by
    # first_run_speech_step_state.parakeet_label, which names the saved
    # default too: 1,717 -> 1,714 (+2 over dev), exact measurement.
    # 2026-12-07, PR #3819 review: offer "Use as default" on Parakeet-to-Parakeet
    # selection changes via shared _selection_differs: +10 -> 1,724.
    "tldw_chatbook/UI/Wizards/first_run_speech_step.py": 1724,
    # TASK-34100.8: Voice 1,070 -> 1,014 -- its OmniVoice half moved to
    # first_run_voice_omnivoice.py and its Advanced fields to
    # first_run_voice_pickers.compose_voice_advanced while the step gained
    # the SF3 fixes, whose logic lives in first_run_voice_{prefill,status}.py.
    # Review round 1 -> 960: the OpenAI key lookup moved to
    # first_run_voice_credentials.py, and sample playback and the save-result
    # plumbing (shared by both halves) to OmniVoiceStepBase; the focus
    # hold/restore moved there too and the hint line became a property
    # -> 920. Review round 2 -> 892: the disabled-Test reason and the
    # replaced/kept copy moved to first_run_voice_{status,prefill}.py, and
    # the service table to first_run_voice_service_row.py.
    "tldw_chatbook/UI/Wizards/first_run_voice_step.py": 892,
    # TASK-33008 (Phase 8): 1,012 -> 994; its review's fixes -> 997.
    # TASK-35578: 990; the subtitle moved to first_run_model_discovery.
    # TASK-34100.6: Model's failed-discovery copy moved to
    # first_run_model_discovery.connection_failed_text and the evidence
    # category mapping there too; rebased onto dev -> 973.
    # owner decision 2026-10-04 (expand limits): TASK-34100.6 +2.
    # 2026-10-27, review v3r1 G6-BV3-03: Model keeps the rendered failure
    # category beside its rendered probe failure, so a 403 still marks
    # Provider '!' after Model hides -> 975.
    # 2026-11-24, round-24 stack: TASK-34100.2's port is a net -1 here; the
    # row goes down to the measurement, 975 -> 974.
    # owner decision 2026-10-04 (expand limits): TASK-34100.7 +5 -- the skip
    # confirm hook and the no-model commit (logic in first_run_model_skip.py).
    "tldw_chatbook/UI/Wizards/first_run_model_step.py": 979,
    # 2026-12-20, dev 25b29cdea8 after #4151 (+3): defer the management window import.
    # PR #4301 (5146 -> 5142): clarify the screen-owned status poll guard.
    "tldw_chatbook/UI/Screens/llm_screen.py": 5142,
    "tldw_chatbook/UI/Screens/change_review_screen.py": 4138,
    # TASK-36942.1 (architecture review 2026-10-25, F16): every module of
    # 4,000+ lines that had no row in any of the three size ratchets, each
    # pinned at its measured size on dev 2b296e60b3. The review filed 40
    # modules at dev 7a5e2513c5; the count held at 40 and five sizes drifted
    # upward (ChaChaNotes_DB 25,565 -> 25,693, Console_Modules/workspace
    # 8,522 -> 8,747, console_composer_bar 6,958 -> 7,024,
    # unified_control_plane_service 5,917 -> 5,920, library_notes_canvas
    # 4,463 -> 4,646). Later phases lower these rows;
    # `test_every_module_of_the_guard_size_has_a_row` keeps new gaps from opening.
    # TASK-37270: removed the dead local map shadowed by TOML-derived defaults.
    # 2026-10-29, TASK-33622.6 (owner decision: a fix over a size ratchet
    # raises the row with a dated comment; never squeeze code to fit):
    # 25693 -> 25705 (+12). The conversation search gains `title_only` (the
    # Console rail filter's count and page match titles, as a literal
    # substring), threaded through the shared filter and the page query.
    # 2026-10-30: re-measured after rebasing onto dev 134108dd84 (owner rule: the row is the exact measurement): 25693 -> 25705.
    # 2026-11-06, TASK-38972 (owner size waiver): 25854 -> 25861 (+7) --
    # close_connection forgets a handle quiescence already retired.
    # TASK-38955 review fix, same waiver: 25861 -> 25870 (+9) --
    # close_idle_connections for the quit close.
    # 2026-11-03, TASK-36949.5: +3 shared store-error import.
    # 2026-11-06, TASK-36949.2: 25870 -> 23519; the 63 learning methods moved
    # to DB/learning_repository.py.
    # 2026-11-06, TASK-36948.1 (owner rule: a size ratchet raises the row with a dated
    # comment): +2, the store's @declare_store backup-participant declaration and import.
    # 2026-11-06, TASK-36949.3: 25870 -> 25863 (-7), coordinator reached
    # through the DB-layer port.
    # 2026-11-08, TASK-36949.4: 25863 -> 24908 (-955), chat-sync methods moved
    # to Sync_Interop/chat_sync_source.py; tombstone hashing via the DB port; the
    # two validators and coordinate_semantic_mutation are documented public seams.
    # 2026-11-08, TASK-36949.6: 24908 -> 24903 (-5). The seven Chat imports
    # go; ConsoleLibraryMigrationSeed moves in beside the v47->v48 migration
    # that consumes it; the v52->v53 step names the trimming port's errors; the
    # internal call sites use the public seams and the three aliases are gone.
    # 2026-11-10: the deltas above were measured on different bases; with all
    # of them on dev e78b62f0e7 the file measures 22552.
    # 2026-11-17, TASK-41310: 22552 -> 22544 (-8). The v86->v87 child trace
    # segment step and the v85->v86 step share DB/chachanotes_sql_steps.py.
    # 2026-11-13, TASK-34100.16.1 pre-merge review (owner decision 2026-10-04,
    # expand limits): retire_finite_worker_connection, the close a finite
    # worker retires with, which skips the TRUNCATE checkpoint. Rebased onto
    # dev 2026-11-19: dev's close_connection already takes ``checkpoint``, so
    # the branch's private close helper is gone: 22544 -> 22566 (+22, the
    # store declaration and the method; measured, wc -l).
    # 2026-11-24, TASK-42517: 22566 -> 22573 (+7), the v87->v88 locator-index
    # step (through the shared DB/chachanotes_sql_steps.py) and its dispatch row.
    # 2026-11-26, TASK-42544: 22573 -> 22580 (+7), the v88->v89 step dropping
    # the superseded response-revision index, and its dispatch row.
    # 2026-11-05, rebased onto dev 29592ecc9b: 25854 -> 26086 (polish-1b's
    # own +232; same owner decision: expand limits, don't contort code).
    # 2026-11-06, rebased onto dev 2684e5453f: 25870 -> 26102 (polish-1b's
    # own +232; same owner decision: expand limits, don't contort code).
    # 2026-11-06, PR #3423 Qodo fixes (same owner decision): 26102 -> 26150
    # (measured): +12 the purge's and note-id lookups' error records name
    # the note or count the ids (Qodo 1), +36 a purge cancels the note's
    # pending Sync v2 link intents (Qodo 2).
    # 2026-11-07, PR #3423 re-review 3 fixes (same owner decision: expand
    # limits, don't contort code): 26150 -> 26171 (measured): +21 a purge
    # keeps the note's pending unlink of a link the server holds (I-1, m-1);
    # the log-key nit is line-neutral.
    # 2026-11-07, PR #3423 re-review 4 fixes (same owner decision: expand
    # limits, don't contort code): 26171 -> 26181 (measured): +10 a purge
    # keeps a pending unlink only when it is the link's latest intent and,
    # with no predecessor, has a bound base; a copied one is kept (I-A, m-A).
    # 2026-11-12, rebased onto dev 26b2e677dd: 22552 -> 22863 (polish-1b's
    # own +311; same owner decision: expand limits, don't contort code).
    # 2026-11-19, rebased onto dev a6df4d8d48: 22544 -> 22855 (polish-1b's
    # own +311; same owner decision: expand limits, don't contort code).
    # 2026-11-24, rebased onto dev 9fa2bf1b1d: 22855 -> 22877 (dev measures
    # 22566; polish-1b's own +311; same owner decision: expand limits,
    # don't contort code).
    # 2026-11-26, rebased onto dev 6e41919880: 22877 -> 22884 (dev measures
    # 22573 after TASK-42517; polish-1b's own +311; same owner decision:
    # expand limits, don't contort code).
    # 2026-11-28, rebased onto dev 2df861ec7d: 22884 -> 22891 (dev measures
    # 22580 after TASK-42544; polish-1b's own +311; same owner decision:
    # expand limits, don't contort code).
    # 2026-11-30, TASK-42857 (owner rule 2026-10-04: raise by the change's own
    # lines): +7, the v89->v90 step indexing provider-call chains by run_id, and
    # its dispatch row. Dev's 22,891 + 7 = 22,898, exact measurement.
    # 2026-12-05, dev ratchet catch-up (PR #3973, rebased onto dev
    # 93a831b28e): 22,898 -> 22,955, dev's exact measurement.
    # 2026-12-06, dec02-batch-2: 22,955 -> 22,982 (+27 lines for scalar
    # export counts and batched research note keyword queries).
    # 2026-12-07, PR #3890 (RAG keyword search snippet projection): +10 -> 22,992.
    # 2026-12-08, PR #3829 / TASK-42130 (schema v91 replacement lineage trigger): +7 -> 22,999.
    # 2026-12-08, PR #3913 / TASK-44325 (dictionary paging query): +3 -> 23,002.
    # TASK-45782 (2026-12-10): measured after integrating the portable sync owners.
    # PR #4140 on dev b2b8d24ce4: exact size after integrating portable sync.
    "tldw_chatbook/DB/ChaChaNotes_DB.py": 23055,
    # TASK-39147: the rebased report reader and workflow migrations cross 4000.
    # 2026-11-12, TASK-36948.1 (owner rule: a size ratchet raises the row with a dated
    # comment): +2, the store's @declare_store backup-participant declaration and import.
    # 2026-12-05, dev ratchet catch-up (PR #3973, rebased onto dev
    # 93a831b28e): 4,006 -> 4,077, dev's exact measurement.
    "tldw_chatbook/DB/AgentRuns_DB.py": 4006,
    #: 2026-10-31, PR #3155 / TASK-18925: explicit user size-limit waiver.
    #: The OS notification defaults add 12 lines; pin the exact measurement.
    # PR3304, 2026-11-01: user size waiver; exact integration measurement.
    # 2026-11-02: 12285 -> 9668; the default config template moved to Config_Files/default_config.toml (TASK-36945.1).
    # 2026-11-07: the DB singletons, lazy getters, initialize_all_databases
    # and its lazy-init log are gone (TASK-36947.6, -141); measured after the
    # 2026-11-08 rebase onto dev: 8983 -> 8842.
    # 2026-11-07, TASK-38987 (owner waiver): 8983 -> 8989; config writes
    # run inside the shared switch-interval scope.
    # 2026-11-07, TASK-38987 (owner waiver): 8983 -> 8990; config writes
    # run inside the shared switch-interval scope, lifted while waiting on
    # another process's lock (review r12s-rev1 M4).
    # 2026-11-09, round-12 restack onto dev 3a6498ae14 (owner size waiver):
    # dev's 8,983 plus TASK-38987's +20 (the write's scope, the lock wait's
    # release and the interval constant, with their comments).
    # 2026-11-10, restack onto dev e78b62f0e7 (owner size waiver): dev's 8,842
    # plus TASK-38987's +20; exact measurement.
    # 2026-11-10, TASK-36949.6: the migration seed moved from Chat to
    # DB/ChaChaNotes_DB, and config.py loads it lazily from there (types stay
    # under TYPE_CHECKING, per #3470); dev 4a9c4c1132 (#3480) shrank the file,
    # so this branch measures 8,837 (dev 8,835, +2); exact measurement.
    # 2026-11-20, TASK-42002 (owner decision "Migrate on load"): 8837 -> 8871
    # (+34) -- config migration 2 and the stamp-only no-rewrite check.
    # 2026-11-20, TASK-42007: 8871 -> 8875 (+4) -- the legacy key bridge
    # keeps a still-encrypted slot key instead of copying the legacy key over it.
    # 2026-11-20, review r18-rev1 of TASK-42002: 8875 -> 8884 (+9) -- the load
    # records per path that migration found nothing to persist, so the boot
    # step skips the lock; the migration's host pre-filter is gone.
    # 2026-11-20, review r18-rev2: 8884 -> 8883 (-1) -- the unused
    # RECORDS_BY_KEY import the pre-filter needed is gone.
    # 2026-11-21, round-18 hotfix of TASK-42002: 8883 -> 8895 (+12) -- config
    # migration 2 keeps its own frozen shape table instead of importing the
    # endpoint contract (kernel must not import domain; layer map).
    # 2026-11-21, its review rev1: 8895 -> 8901 (+6) -- a port a save kept on
    # the provider's own host matches too.
    # 2026-11-21, TASK-42153: 8901 -> 8913 (+12) -- config migration 3 reads
    # the v1-appended shapes on QwenCloud's China host and Cohere's old host.
    # 2026-11-21, TASK-42131: 8913 -> 8928 (+15) -- one helper runs every
    # load-time migration for the full load and both rebuilds from a raw mapping.
    # 2026-11-22, TASK-36946.3: 8928 -> 8929 (+1) -- the import of the engine
    # presets' registry-rendered [providers] lines.
    # 2026-11-23, its review round 1: 8929 -> 8932 (+3) -- that substitution
    # gets its own statement and comment instead of riding the splash one.
    # owner decision 2026-10-04 (expand limits): TASK-34100.5.3.2 +145 (the
    # one-line writer that keeps the user's comments and layout, runs at the
    # config-write switch interval, republishes through the full reload and
    # takes root-level dotted [tools] keys); 2026-11-23, ported onto dev
    # b31e3e9241 (round 24): dev's 8,932 plus 145, exact measurement 9,077.
    # 2026-11-12, TASK-34100.13 (owner decision 2026-10-04, expand limits):
    # +3, the three-line comment saying TLDW_REDUCE_MOTION / NO_MOTION apply
    # where motion is read, never in the saved table (review F5); 2026-11-23,
    # ported onto fu/r24-p3519 (round 24): its 9,077 plus 3, exact
    # measurement 9,080.
    # owner decision 2026-10-04 (expand limits): TASK-34100.2 +148 (rebased
    # 2026-11-12 onto dev 4b90eb860b, measured 8,835 -> 8,983).
    # owner decision 2026-10-04 (expand limits): TASK-34100.2 +32 (review v5r2
    # G2C-R3-3: MLX-LM's sample identity is its host/port; 8,983 -> 9,015).
    # owner decision 2026-10-04 (expand limits): TASK-34100.2 +1 (review v5r2
    # G2C-R3-1: why the Google default is the Flash-Lite alias; 9,015 -> 9,016).
    # Re-measured 2026-11-12 after the rebase onto dev 26b2e677dd (owner
    # decision 2026-10-04, expand limits): dev's 8,837 plus the branch's +181
    # (the rows above plus round v5r4's honest-wording comments), exact 9,018.
    # owner decision 2026-10-04 (expand limits): TASK-34100.2 rebased
    # 2026-11-19 onto dev a6df4d8d48 (dev row 8,837): the row is the
    # exact measured size, 9,018 (+181 over dev's row).
    # owner decision 2026-10-04 (expand limits): TASK-34100.2 scoped review
    # 2026-11-19, +2 (PRE_MARKER_TEMPLATE_SAMPLES' comment notes MLX-LM's
    # identity is its host/port since dev's TASK-41145; 9,018 -> 9,020).
    # 2026-11-23, PR #3517's port onto dev b31e3e9241 (round 24; owner decision
    # 2026-10-04, expand limits): dev measures 8,932, plus this branch's
    # +183, exact: 9,115.
    # Round-24 stack: over #3519's +145 and #3430's +3 (9,080), plus this
    # branch's +183, exact: 9,263.
    # owner decision 2026-10-04 (expand limits): TASK-34100.43/TASK-34700/
    # TASK-34943 +48 on dev 647f3e6484's measured 9,253 (no-key read warning,
    # the edit check's per-window verdict, mtime/size in the settings posture,
    # last good config across failed reads), exact: 9,301.
    # owner decision 2026-10-04 (expand limits): TASK-34700 review r1 +25 (an
    # unchanged broken file is parsed and logged once, not on every read),
    # exact: 9,326.
    # owner decision 2026-10-04 (expand limits): TASK-34700 review r2 +31 (an
    # external edit that does not parse keeps the running config installed),
    # exact: 9,357.
    # owner decision 2026-10-04 (expand limits): TASK-34700 review r2 +8 (the
    # config file is stamped before it is read), exact: 9,365.
    # owner decision 2026-10-04 (expand limits): TASK-34700 review r2 item 1b
    # +18 (an external edit cut inside a character, or holding no settings
    # yet, is refused like a parse failure), exact: 9,383.
    # owner decision 2026-10-04 (expand limits): TASK-34700 code review
    # Minors 3, 5 +18 (a refused external edit is said once in plain words
    # and makes no aside copy), exact: 9,401.
    # owner decision 2026-10-04 (expand limits): TASK-34700 code review
    # Important 1a +42 (an external edit that moves the profile's data is
    # refused until next launch), exact: 9,443.
    # owner decision 2026-10-04 (expand limits): TASK-34700 code review
    # Important 1b +15 (an external edit is taken only once it holds still),
    # exact: 9,458.
    # owner decision 2026-10-04 (expand limits): TASK-34700 code review
    # Minor 2 +6 (a reader queued on one edit takes the installed config),
    # exact: 9,464.
    # owner decision 2026-10-04 (expand limits): TASK-34700 code review
    # re-review +12 (the Workflows store and the vector store join the
    # profile-move comparison), exact: 9,476.
    # owner decision 2026-10-04 (expand limits): TASK-34700 code review
    # re-review +2 (a selection that cannot be looked at is refused),
    # exact: 9,478.
    # owner decision 2026-10-04 (expand limits): TASK-34700 code review
    # re-review +4 (the unsettled-read comment names the settings route),
    # exact: 9,482.
    # 2026-12-17 rebase onto dev 0416b4abdb (9,262, +9 over 647f3e6484): nine
    # of this branch's own comment lines were condensed; the row stays, exact: 9,482.
    # 2026-12-17 PR #4198 review r1 -8 (the two default-template creation
    # branches merged; every external-edit failure keeps the running config),
    # exact: 9,474.
    # 2026-12-18 rebase onto dev 9408f19d0d (dev's TASK-47119 config.py
    # change merged into this branch's version): exact: 9,475.
    # 2026-12-22, TASK-659 (owner rule 2026-10-04: raise by the change's own lines):
    # +71, the helper limits, turn/step capacity and workspace budget overrides. Exact: 9,546.
    # 2026-12-24, TASK-48853 (owner rule 2026-10-04: raise by the change's own lines):
    # +105, the source identity that a view-state save does not move. Exact: 9,632.
    "tldw_chatbook/config.py": 9632,
    # PR3295, 2026-10-31: user size waiver; exact integrated measurement.
    # PR3304, 2026-11-01: user size waiver; exact integration measurement.
    # 2026-11-07, TASK-36947.6 (owner rule 2026-10-04: raise by the change's own lines):
    # the storage provider reaches the per-run BuiltinToolProvider (+8 on 12,091).
    # 2026-11-17, TASK-41310 B review: 10084 -> 10111 (+27), exact measurement.
    # The factory verifies a child route names its spawning turn.
    # 2026-11-18, PR #3536 rebase: 10111 -> 10110; its +3 handle-retiring
    # lines are offset by a shorter subagent_counts docstring.
    # owner decision 2026-10-04 (expand limits): TASK-34100.2 +60 (rebased
    # 2026-11-12 onto dev 4b90eb860b, measured 10,042 -> 10,102).
    # owner decision 2026-10-04 (expand limits): TASK-34100.2 rebased
    # 2026-11-19 onto dev a6df4d8d48 (dev row 10,110): the row is the
    # exact measured size, 10,170 (+60 over dev's row).
    # 2026-11-23, PR #3517's port onto dev b31e3e9241 (round 24; owner decision
    # 2026-10-04, expand limits): dev measures 10,110, plus this branch's
    # +60, exact: 10,170.
    # 2026-11-24, TASK-42472 AC#9 (round-24 stack): `captured_run_budget` is
    # deleted, 10,170 -> 10,142, exact measurement.
    # 2026-11-25, TASK-42525 (round 26): `captured_fallback_providers` is
    # deleted (-25) and the streaming adapter keeps the run's configured
    # fallback list (+3), 10,142 -> 10,120, exact measurement.
    # 2026-11-26, TASK-42564: the streaming adapter takes a child run's
    # durable preset fallback state (+3), 10,120 -> 10,123.
    # 2026-11-26, TASK-42560 (owner decision 2026-11-26, the actions are
    # traced): +21; stacked on TASK-42564's 10,123: 10,123 -> 10,144, exact
    # measurement. The agent trace
    # request factory names the action the admitted request was frozen for.
    # 2026-11-29, TASK-41040 (owner rule 2026-10-04: raise by the change's own
    # lines): both previews ask whether the send binds a progress inbox, and the
    # request preview adds the reader the send adds late: +30 (10,144 -> 10,174).
    # 2026-11-29, TASK-33621.181 (owner rule 2026-10-04: raise by the change's
    # own lines): +3, exact measurement. That factory copies
    # the admitted request's re-dispatch mark.
    # 2026-12-07, PR #3919 (agent runtime ownership): 10177 -> 10189.
    # 2026-12-08, PR #3854 / TASK-33620.1.18.1.9 (hook context trace component): 10189 -> 10196.
    # owner decision 2026-10-04 (expand limits): TASK-34100.3.1 +45 (AC#4:
    # resume places a NULL-anchored run in its own turn, and empty blocks
    # still claim their reply), 10,177 -> 10,222, exact measurement.
    # owner decision 2026-10-04 (expand limits): TASK-34100.3.1 review r1 +75
    # (AC#4: a NULL run beside an off-path run is hidden, local commands
    # neither claim nor bound a reply, placement is one pass each way),
    # 10,222 -> 10,297, exact measurement.
    # owner decision 2026-10-04 (expand limits): TASK-34100.3.1 review r2 +153
    # (AC#4: an off-path run's branch point bounds a NULL run's window, an
    # unanchored finished run stays with the attempt it answered, and the
    # block groups carry those runs' positions), 10,297 -> 10,450, exact
    # measurement.
    # owner decision 2026-10-04 (expand limits), 2026-12-03: TASK-34100.3.1
    # code review item 1 +19 (AC#4: a NULL attempt passes over a finished
    # reply no run claims, a plain-path reply), 10,450 -> 10,469, exact
    # measurement.
    # owner decision 2026-10-04 (expand limits), 2026-12-03: TASK-34100.3.1
    # code review item 2 +11 (AC#4: an unanchored answer pairs with its
    # attempt on a chat's first turn), 10,469 -> 10,480, exact measurement.
    # owner decision 2026-10-04 (expand limits), 2026-12-03: TASK-34100.3.1
    # code review item 3 +5 (the docstring records why empty legacy runs
    # hold their ordinal slot), 10,480 -> 10,485, exact measurement.
    # owner decision 2026-10-04 (expand limits), 2026-12-03: TASK-34100.3.1
    # re-review item 1 +6 (AC#4: a finished NULL run is not an attempt),
    # 10,485 -> 10,491, exact measurement.
    # 2026-12-10, owner decision 2026-10-04 (expand limits): TASK-34100.3.1 rebased onto
    # dev 2fc70869d4 -- dev measures 10189, this branch adds 314: 10503, exact.
    # owner decision 2026-10-04 (expand limits), 2026-12-11: TASK-34100.5.3.1 +15
    # (full mode's light rung: its planner inputs, the rung's own workspace
    # note, its run config, no fleet), 10,503 -> 10,518, exact measurement.
    # owner decision 2026-10-04 (expand limits), 2026-12-13: TASK-34100.5.3.1
    # code review item 1 +5 (the fleet view keeps the conversation's fleet
    # during a rung reply), 10,518 -> 10,523, exact measurement.
    # owner decision 2026-10-04 (expand limits), 2026-12-13: TASK-34100.5.3.1
    # re-review item 1 +7 (a kill-switch turn prunes the kept coordinator's
    # finished children), 10,523 -> 10,530, exact measurement.
    # TASK-38931: the extracted skill runner leaves the bridge at 10,374 lines.
    # 2026-12-22, TASK-659 (owner rule 2026-10-04: raise by the change's own lines):
    # +6, the workspace run budget and offered-tool observer; dev measured 10,349. Exact: 10,380.
    # 2026-12-22, #3345 on top of #4318: this branch's 10,305 plus the calendar
    # provider's own +25 from dev, exact measurement (dev's row is 10,374).
    # 2026-12-24, batch merge of dev 344aeac73f (PR #3345): both sides' changes, measured.
    # 2026-12-25, TASK-47845 rebased onto dev b1fa51f79b (owner rule 2026-10-04: raise by
    # the change's own lines): dev measures 10,361; the tool-call progress item that keeps a
    # long streamed tool call alive adds 25 (+28/-3): 10,386, exact.
    # 2026-12-26, PR #4319 review fixes (owner rule 2026-10-04): +4, exact. The
    # live status sizes the named tool call and still counts every call's bytes.
    # 2026-12-25, stream A1 (TASK-47849, TASK-47904, TASK-48402; same rule): the
    # unoffered-call answer on fenced runs, the Tools chip selection and the cut-off
    # step marker add 10 (+15/-5), exact.
    # 2026-12-26, PR #4418 review fixes (same rule): +2, exact. The streamed
    # response declares its synthetic_text flag.
    "tldw_chatbook/Chat/console_agent_bridge.py": 10402,
    # 2026-12-05, TASK-43260 (owner rule 2026-10-04: raise by the change's own
    # lines; dev 1337f4e2fb measures exactly its row): +4, exact measurement.
    # The service finds git with Utils.path_programs, never in the current
    # directory, which shutil.which searches first on Windows.
    # 2026-12-03, TASK-34000.30 N-36 (owner decision: expand limits, don't
    # contort code; rebased onto dev 9fc2b5ae5b): the read-only Session Git
    # diff admission and runner (start_diff, _run_diff, _read_session_diff,
    # the stdout_limit seam on _run_status_command): 11404 -> 11622 (measured).
    # 2026-12-03, TASK-34000.30 N-36 security review fix round 1 (owner
    # decision: expand limits, don't contort code): stderr cap and extra
    # environment on _run_status_command, any non-zero exit an error, stdout
    # vs stderr overflow, Git-missing check: 11622 -> 11658 (measured).
    # 2026-12-03, TASK-34000.30 N-36 (UI) (owner decision: expand limits,
    # don't contort code): escaping and bounding the diff run off the event
    # loop: 11658 -> 11660 (measured).
    "tldw_chatbook/Notes/file_notes_git_service.py": 11660,
    # PR3295, 2026-10-31: user size waiver; exact integrated measurement.
    # TASK-36944.2, 2026-11-03: +6 for the public `setting` Console reads.
    # TASK-36950.3/.4, 2026-11-13: _run_one's fleet and run-log tool closures
    # moved to agent_run_tools.py.
    # 2026-11-15, TASK-40716 rebased onto dev ecad404bd4 (owner rule: raise by
    # the change's own lines): 7677 -> 7686 (+9) -- the unproven-cleanup
    # retention and immediate return in the tool-call wait.
    # 2026-11-17, TASK-41312 review: the consent decision moved to
    # project_instruction_runtime.consent_decision; 7686 -> 7680.
    # 2026-11-18, TASK-41651: a spawned child's native continuation is
    # ephemeral, owned by its run, and kept off the host's persistence and
    # trace custody; 7680 -> 7696 (+16, incl. the child owner key and its
    # constructor check).
    # owner decision 2026-10-04 (expand limits): TASK-34100.5.3.2 +2 (the
    # carried #3295 review fix: a light plan never reaches the compact
    # find/load fallback); 2026-11-23, ported onto dev b31e3e9241 (round
    # 24): dev's 7,696 plus 2, exact measurement 7,698.
    # 2026-11-23, TASK-33620.1.12 (owner decision: the emergency stop holds an
    # in-flight run's tool calls; owner rule: raise by the change's own
    # lines): 7698 -> 7744 (+46) -- the run's fail-safe stop probe, its
    # path cache and its LoopDeps wiring.
    # 2026-11-24, TASK-33620.1.12 review 2 (same rule): 7744 -> 7745 (+1), the
    # unreadable-stop hold reports through the shared fail-safe notifier.
    # 2026-11-26, TASK-42556: under Capture On a spawned child's preset
    # fallback alternates are visible skips (preset_fallback_refusal);
    # 7698 -> 7705 (+7); 2026-11-26, ported onto dev 9926834bc8 (round 27):
    # dev's 7,745 plus 7, exact measurement 7,752.
    # 2026-11-26, TASK-42564: the captured skip applies only to a ready
    # alternate that keeps the child's target (+9), 7752 -> 7761.
    # 2026-11-29, TASK-41040: the late progress reader moves to
    # fleet_message_tools.py, shared with the preview: -10 (7,761 -> 7,751).
    # 2026-12-05, dev ratchet catch-up (PR #3973, rebased onto dev
    # 93a831b28e): 7,751 -> 7,753, dev's exact measurement.
    # 2026-12-07, PR #3919 (agent runtime ownership): 7753 -> 7783.
    # 2026-12-08, TASK-33620.1.1 (PR #3820): 7,783 -> 7,777 (-6), exact.
    # 2026-12-12, dev red at eea35844d4 (measured): +12 -> 7,789.
    # Grew on #4079 (a merge on the light tier, which skips this file).
    # owner decision 2026-10-04 (expand limits), 2026-12-11: TASK-34100.5.3.1
    # +39 (the planner's light rung after compact discovery). Re-measured
    # 2026-12-13 after rebasing onto dev 82fb2072c4: 7,789 -> 7,828, exact.
    # 2026-12-20, TASK-47846 review: the request-budget fit moved to
    # Agents/request_budget_fit.py: 7,828 -> 7,806 (-22). Not exact: the file
    # measured 7,799 at PR #4319's head.
    # 2026-12-26, PR #4319 review fixes (owner rule 2026-10-04): +6, exact. The
    # outcome keeps the overflow's facts, not the exception, and the refusal
    # helper is typed: 7,799 -> 7,805.
    # 2026-12-28, PR #4319 review round 3 (same rule): +3, exact. A context-budget
    # refusal's failure record is a warning (and the logging import): 7,808.
    # 2026-12-26, PR #4418 review round 2 (owner rule 2026-10-04): +6, exact. A
    # native tool call cut off by Max tokens ends the run as REPLY_CUT_OFF.
    "tldw_chatbook/Agents/agent_service.py": 7814,
    # 2026-10-31, PR #3259: explicit user size-limit waiver. Pin the
    # actual current-base N-32 file-body F6 integration at 9,541 lines.
    # TASK-36513, 2026-11-03 (size waiver per the burn-down brief: re-pin at
    # the measurement): 9541 -> 9568 (+27). The pairing review shows only
    # while a pairing awaits it, and the folder row fits its state words whole.
    # TASK-36531, 2026-11-03 (same waiver): 9568 -> 9582 (+14). An owned
    # replica opens and closes on one owner thread, so quit really closes it.
    # TASK-36513 review round, 2026-11-03 (same waiver): 9582 -> 9593 (+11).
    # "Review…" drops Button's 16-cell floor; Offline alone fits 40 columns.
    # TASK-38710, 2026-11-04 (same waiver): 9593 -> 9599 (+6). One-row
    # action buttons truncate instead of wrapping, so no width can raise.
    # TASK-38711, 2026-11-04 (same waiver): 9599 -> 9615 (+16). Direct
    # replica reads share the owner thread, so quit's close queues behind.
    # TASK-38700, 2026-11-04 (same waiver): 9615 -> 9640 (+25). Attention
    # only the workspace knows survives a rehydrate; a cancelled observer
    # publishes nothing.
    # TASK-38710 fold, 2026-11-04 (same waiver): 9640 -> 9663 (+23). The
    # folder-row status fits again when layout changes its width.
    # TASK-38710 review fold, 2026-11-04 (same waiver): 9663 -> 9670
    # (+7). The unlinked width is recorded, and a relabelled
    # folder-row button lays out again.
    # TASK-38700 review fold, 2026-11-04 (same waiver): 9670 -> 9676 (+6).
    # A rehydrate after Back from a failed observer attaches a new one.
    # TASK-38715 review, 2026-11-05: 9676 -> 9674 (-2). The app tier owns the
    # Save failed fill; the widget rule keeps only its bold.
    # TASK-38757, 2026-11-05 (same waiver): 9674 -> 9706 (+32). The narrow
    # navigator hides a work-pane sliver, and New fits its header row.
    # TASK-38757 review, 2026-11-05 (same waiver): 9706 -> 9730 (+24). Narrow
    # view switches re-resolve the screen-owned shell too, and a failure,
    # refusal or New brings the hidden work pane forward.
    # TASK-38757 re-review, 2026-11-05 (same waiver): 9730 -> 9779 (+49). A
    # cancelled New returns to the navigator and focuses New, and a standing
    # failure keeps the work pane in view through a resize.
    # TASK-38757 rev3, 2026-11-05 (same waiver): 9779 -> 9802 (+23). An
    # explicit navigator choice (Back, the Files grip) wins over a failure.
    # TASK-38983, 2026-11-06 (same waiver): 9802 -> 9835 (+33). A refused
    # folder change says why, offline drafts name a step that works, and a
    # failed save offers Retry save.
    # TASK-38982, 2026-11-06 (same waiver): 9835 -> 9873 (+38). ‹ Files keeps
    # focus, the narrow navigator offers Manage, and a failed refresh shows
    # on the authority line.
    # 2026-11-05, rebased onto dev 29592ecc9b: 9674 -> 9714 (polish-1b's
    # own +40; same owner decision: expand limits, don't contort code).
    # 2026-11-06, rebased onto dev 2684e5453f: 9873 -> 9913 (polish-1b's
    # own +40; same owner decision: expand limits, don't contort code).
    # 2026-11-30, TASK-41049 (same waiver; rebased onto dev 6b2d71de7a): 9913 ->
    # 9925 (+12). The workspace answers the backup check from its live editor.
    # 2026-12-03, TASK-34000.30 N-36 (UI) (owner decision: expand limits,
    # don't contort code): View diff, its dialog seam and the staged-diff
    # disclosure: 9925 -> 10086 (measured). Review fix round 1 (same
    # decision): View diff says it is loading and drops a read the index
    # moved under; the review disclosure never sticks on Loading: 10086 ->
    # 10124 (measured).
    # 2026-12-03, TASK-34000.30 N-37 (owner approval 2026-12-03, scope A;
    # owner decision: expand limits, don't contort code): the unlinked Folder
    # files empty state and rail budget -- the centred empty state, the rows
    # it hides, the re-resolve on link and the folder row's refit after a
    # hide: 10124 -> 10261 (measured).
    # 2026-12-10, TASK-34000.30 N-37 review fix round 1 (same owner decision):
    # focus never lands in the hidden folder row before a link -- the wait's
    # way out, then the empty state's Choose folder…, take it (review I-1):
    # 10261 -> 10335 (measured).
    # 2026-12-10, TASK-34000.30 final review (same owner decision): Use
    # <folder> hands focus back like Choose folder… (N-1), and View diff
    # refuses while a Stage/Unstage is admitted (M6): 10335 -> 10354 (measured).
    "tldw_chatbook/Widgets/Library/library_file_notes_workspace.py": 10354,
    # 2026-11-02: +3 shared store-error import (TASK-36949.5).
    # TASK-38714 re-review, 2026-11-05: 9429 -> 9436 (+7). A failed
    # connection build closes the connection it opened instead of leaking it.
    # 2026-11-06, TASK-39047 (owner size waiver): 9436 -> 9453 (+17) -- every
    # thread's handle joins the file's registry, closed idle at quit.
    # PR #3361, 2026-11-07 (owner size waiver, 2026-11-02 audit TASK-38580..38613):
    # 9453 -> 9534 (+81), TASK-38588 purges stale FTS tokens on a media overwrite.
    # 2026-11-06, TASK-39118 (owner size waiver): 9453 -> 9475 (+22) -- media
    # cursors and execute_query hold a registry use, so the quit's idle close
    # skips a bare read in flight.
    # 2026-11-09, round-12 restack onto dev 3a6498ae14 (owner size waiver):
    # dev's 9,534 plus TASK-39118's +22.
    # 2026-11-06, TASK-36948.1 (owner rule: a size ratchet raises the row with a dated
    # comment): +2, the store's @declare_store backup-participant declaration and import.
    # 2026-12-07, PR #3890 (RAG keyword bounded page excerpt subquery): +19 -> 9,605.
    # TASK-45782 (2026-12-10): measured after integrating the portable sync owners.
    "tldw_chatbook/DB/Client_Media_DB_v2.py": 9606,
    # TASK-37270: bounded template reads moved to local_reasoning_metadata.
    # 2026-10-29, TASK-33622.6 (owner decision: raise with a dated comment):
    # 8747 -> 8763 (+16). The flat Conversations lane filters its rows and
    # asks storage for its count by title only (owner decision 2026-10-27),
    # so the two can no longer disagree.
    # 2026-10-30: re-measured after rebasing onto dev 134108dd84 (owner rule: the row is the exact measurement): 8747 -> 8763.
    # 2026-10-31, PR #3173: user size-limit waiver; exact current-base measurement.
    # TASK-36511.2 review, 2026-11-05: size waiver (owner waiver 2026-10-31).
    # Three scope docstrings name the control-bar syncs as openers (+7 lines).
    # TASK-36511.2 Qodo fold, 2026-11-05 (same waiver): 8942 -> 8961 (+19).
    # The control-bar syncs' shared build reads the registry live.
    # TASK-42382 review, 2026-11-22: 8961 -> 8958 (-3), the reconcile
    # docstring no longer claims only a cross-screen change writes the
    # registry alone.
    # TASK-36571.1, 2026-11-05: same waiver (owner rule: a fix over a size
    # ratchet raises the row by the branch's growth with a dated comment).
    # A poll tick reuses its predecessor's unchanged build once, and the
    # projection reads the workspace label alone: 8961 -> 9050 (+89).
    # A poll tick reuses its predecessor's unchanged build once (keyed on the
    # run markers it shows), the projection reads the workspace label alone,
    # and an unchanged folder-availability re-read no longer pushes a
    # rebuild: 8961 -> 9100 (+139).
    # A run tick reuses its predecessor's unchanged build once (keyed on the
    # run markers it shows), the workspace state builder is reused while the
    # registry view's reads are unmoved, the projection reads the workspace
    # label alone, and an unchanged folder-availability re-read no longer
    # pushes a rebuild: 8961 -> 9147 (+186).
    # pushes a rebuild: 8961 -> 9149 (+188).
    # pushes a rebuild: 8961 -> 9160 (+199).
    # TASK-36571.1 review fix, 2026-11-06: same waiver (owner rule: a fix
    # over a size ratchet raises the row by the branch's growth with a dated
    # comment). The label and open-flag reads ask for the TTL-gated re-reads
    # (folder availability, saved rows, sub-agent counts) the idle builds
    # they replaced asked for, and two stale docstrings are corrected:
    # 9160 -> 9231 (+71).
    # TASK-36571.1, 2026-11-12: re-measured after rebasing onto dev
    # 4b90eb860b (owner rule: exact; dev measures 8953): 9231 -> 9223.
    # 2026-11-19: re-measured after rebasing onto dev a6df4d8d48 (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 9223 -> 9231.
    # 2026-11-19: re-measured after rebasing onto dev a6df4d8d48 (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 9231 -> 9230.
    # 2026-11-20: re-measured after rebasing onto dev d85e90bc9e (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 9230 -> 9233.
    # 2026-11-22: re-measured after rebasing onto dev 2f7790873a (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 8958 -> 9230.
    # 2026-12-12, owner decision 2026-10-04 (expand limits): TASK-34100.16.1.5 +8: the conversation rename, state and unread
    # writes and reads and the browser's local list run through run_finite_local_worker
    # (9,230 -> 9,238, measured).
    # 2026-12-24, batch merge of dev 344aeac73f (PR #3345): both sides' changes, measured.
    # 2026-12-24, TASK-48790 +17 (owner rule 2026-10-04: a fix over a size ratchet
    # raises the row): a character return that used the composer moves focus once.
    # 2026-12-26, TASK-49363: 9212 -> 9202, measured. The agent markers and live
    # names of a resumed chat moved to workspace_activation.py.
    "tldw_chatbook/UI/Console_Modules/workspace.py": 9202,
    # 2026-11-29, TASK-42655 (owner rule 2026-10-04: a fix over a size ratchet
    # raises the row): crosses 4000 at 4000 (+21: dev 3979), exact measurement.
    # The ordinary send route captures the chat's mix-ins and their revision
    # (its one capture is here), and refused selection feedback goes to
    # sent_draft.py.
    # 2026-12-03, TASK-43746/43748 (owner rule: raise by the change's own
    # lines): 4000 -> 4007 (+7). A Send's draft mirror records the visible
    # revision, and a chat closed before preparation refuses as closed.
    # 2026-12-07, TASK-33620.1 (PR #3739 rebased onto dev 6c52973283):
    # 4007 -> 4008 (+1), exact measurement.
    # 2026-12-09, PR #4035 (controlled audio ownership console wiring): +41 -> 4,049.
    # TASK-38931 adds the skill report callback (+2).
    "tldw_chatbook/UI/Console_Modules/wiring.py": 4062,
    # 2026-10-31, PR #3293: explicit user size-limit waiver; final review entry
    # credential/readiness repair, exact integrated measurement (8181 -> 8183).
    # PR3304, 2026-11-01: user size waiver; exact integration measurement.
    # PR3312 integration: explicit user size waiver; measured 2026-11-01.
    # 2026-11-06: +6, QwenCloud reads a schemeless loopback session endpoint as http:// (TASK-39042 review C1) and aphrodite, koboldcpp, oobabooga and tabbyapi get the pinned base (review r11g-rev2) (owner waiver)
    # TASK-37762, 2026-11-12: +8, a named custom endpoint's empty or
    # unreadable stream is retried without streaming; exact measurement after
    # rebasing onto dev 4b90eb860b (8337 -> 8345, inside dev's 8364 row).
    # 2026-11-16: re-measured after rebasing onto dev 1a1f00c052 (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 8345 -> 8371.
    # TASK-41636, 2026-11-18: +5, a generic reply that arrived whole keeps its
    # usage when a stop interrupts the wait for its worker (8371 -> 8376).
    # owner decision 2026-10-04 (expand limits): TASK-34100.2 +53 (rebased
    # 2026-11-12 onto dev 4b90eb860b, measured 8,337 -> 8,390).
    # owner decision 2026-10-04 (expand limits): TASK-34100.2 rebased
    # 2026-11-19 onto dev a6df4d8d48 (dev row 8,376): the row is the
    # exact measured size, 8,429 (+53 over dev's row).
    # 2026-11-23, PR #3517's port onto dev b31e3e9241 (round 24; owner decision
    # 2026-10-04, expand limits): dev measures 8,376, plus this branch's
    # +53, exact: 8,429.
    # 2026-11-26, TASK-42560 (owner decision 2026-11-26): 8,429 -> 8,432
    # (+3), exact measurement. The route check ignores the action marker.
    # 2026-11-29, TASK-42555 (owner rule 2026-10-04: raise by the change's own
    # lines): 8,432 -> 8,440 (+8), exact measurement. A run's signals report
    # that its request goes out; a replay's chat changes wait for that.
    # 2026-11-29, TASK-33621.26 (owner decision 2026-10-04, expand limits):
    # 8,432 -> 8,445 (+13), exact measurement. A background run's card names
    # the sent tool the provider refused (the kept name reaches the copy).
    # 2026-11-29: re-measured after rebasing onto dev 67b6e77e57 (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 8440 -> 8453.
    # 2026-12-01, TASK-33621.209 (owner decision 14; growth only): 8,453 ->
    # 8,458 (+5), exact. The run signals carry a Retry response's dispatch
    # write to the agent bridge.
    # 2026-12-05, dev ratchet catch-up (PR #3973, rebased onto dev
    # 93a831b28e): 8,458 -> 8,459, dev's exact measurement.
    # 2026-12-12, dev red at eea35844d4 (measured): +12 -> 8,471.
    # Grew on #4071 and #4079 (merges on the light tier, which skips this file).
    # 2026-12-13, TASK-45922 (owner rule 2026-10-04: raise by the change's own
    # lines): 8,471 -> 8,473 (+2), exact. A refused reservation carries how
    # many messages its request's safety window left out, so the card names it
    # (the attribution lives in console_trace_errors.trimmed_history).
    # 2026-12-14, TASK-38931 (PR #3736 rebased onto dev):
    # 8473 -> 8434 (-39), exact. Moves trace-binding helper to
    # console_trace_provenance.py and adds prepared/skill observers.
    # 2026-12-13, owner decision 2026-10-04 (expand limits): TASK-34100.28 +9
    # (the scope-module name (+3), the dispatched-request observation (+2) and
    # the probe-only-400 readiness skip (+4)), +4 (review round r1: the
    # probe's first-answer observation, once per call until its first
    # non-blank item), and +4 (code review, Minor 4: a public is_reachable
    # wrapper for the setup probe): 8434 -> 8451, exact.
    # 2026-12-25, TASK-49707 (owner rule 2026-10-04: raise by the change's own
    # lines): 8451 -> 8458 (+7), exact. A failed provider call logs its error's
    # type and raise site before the queue drops the error.
    # 2026-12-19, TASK-47845: 8458 -> 8346 (-112), exact (rebased onto
    # TASK-49707's +7). The native tool-call accumulator moved to
    # console_tool_call_stream.py with the progress item that keeps a long
    # streamed tool call alive.
    # 2026-12-19, TASK-47844 (owner rule 2026-10-04: raise by the change's own
    # lines): 8346 -> 8358 (+12), exact. A llama.cpp reply that spent the whole
    # Max tokens budget thinking stops with the max-tokens copy on the direct
    # stream and completion paths, and the generic route keeps that sentence.
    # 2026-12-21, TASK-47845 review round 2 (same rule): 8358 -> 8359 (+1),
    # exact: the import that lets the generic route keep the tool-call cap's
    # own sentence.
    # 2026-12-26, PR #4319 review fixes (owner rule 2026-10-04): +25, exact. The
    # context-window warm's two public seams, in place of four privates.
    # 2026-12-27, PR #4319 review round 2 (owner rule 2026-10-04): +15, exact.
    # Google-style Args/Returns sections on those two seams.
    # 2026-12-21, TASK-47849 (same rule): +28, exact. The agent
    # seam's accept_tool_calls flag reaches both llama.cpp paths and the
    # generic route, so a call to a tool the request never offered is yielded
    # instead of dropped.
    # 2026-12-22, TASK-47849 review round 1 (same rule): +10,
    # exact. No fallback copy beside a collected unoffered call (+2), the
    # Inspector records that call (+2), and the direct llama.cpp completion
    # decodes its body once, so a non-JSON body is no reply there too (+6).
    # 2026-12-27, PR #4418 review round 2 (owner rule 2026-10-04): +6, exact. A
    # native call cut off by Max tokens keeps its type and whole sentence, and
    # settles automatic work on the reported usage.
    # 2026-12-28, PR #4418 review round 3 (same rule): +2, exact. The direct
    # llama.cpp routes name their provider on a cut-off call: 8,445.
    "tldw_chatbook/Chat/console_provider_gateway.py": 8445,
    # 2026-10-27, TASK-33620.15.22 (owner decision: a fix over a size ratchet
    # raises the row with a dated comment; never squeeze code to fit):
    # 7024 -> 7043 (+19). Send's readiness gets one owner,
    # ConsoleComposerBar.has_sendable_payload, read by both sync sites and
    # the Workbench, fed by the screen's send-gate attachment predicate.
    # PR3299, 2026-10-31: user size waiver; exact integrated measurement.
    # TASK-37620: document the live workspace-alignment seam rather than
    # historical extraction call counts, retaining activation notifications.
    # 2026-10-31, PR #3173: user size-limit waiver; exact current-base measurement.
    #: Raised 7024 -> 7039 on 2026-10-27 by TASK-33620.2, owner rule (a fix
    #: Raised 7043 -> 7058 on 2026-10-29 by TASK-33620.2, owner rule (a fix
    #: over a size ratchet raises the row with a dated comment; never move or
    #: reflow code to make it fit): the vision block gets its own typed
    #: `attachment_block` slot in `sync_action_state` (signature, docstring,
    #: replay, Send tooltip, disabled reason) instead of riding the setup slot
    #: into "choose a model" and the first-run wizard link. The row and its
    #: actions live in Console_Modules/composer_run_controls.py. Dev
    #: f9baac8706 measures 7024; with the fix, 7039, the exact measurement.
    #: d36affec9b measures 7043; with the fix, 7058, the exact measurement.
    # 2026-10-29: re-measured after rebasing onto dev ed7481a30c (owner rule: the row is the exact measurement): 7043 -> 7058.
    # PR3301, 2026-10-31: user size waiver; exact integrated measurement.
    # PR3310, 2026-11-01: user size waiver; exact integrated measurement.
    # TASK-36511.2, 2026-11-05: size waiver (owner waiver 2026-10-31; a fix over
    # a size ratchet raises the row with a dated comment). The bar's focus
    # watcher restyles the bar and its draft text, not its subtree: +9 lines.
    # TASK-36511.2 Qodo fold, 2026-11-05 (same waiver): 7198 -> 7202 (+4).
    # The focus watcher's docstring gains its Args section.
    # TASK-39156, 2026-11-10 (same waiver): 7202 -> 7213 (+11), exact
    # measurement. The focus watcher drops the other descendants' cached
    # visual style when the bar's background moves.
    # TASK-34100.2 review v5r4 (G2C-R4-3), 2026-11-12, owner decision
    # 2026-10-04 (expand limits): 7213 -> 7248 (+35), exact measurement. The
    # capacity Send strip opens Chat settings on Max tokens (TASK-21145).
    # owner decision 2026-10-04 (expand limits): TASK-34100.2 rebased
    # 2026-11-19 onto dev a6df4d8d48 (dev row 7,213): the row is the
    # exact measured size, 7,243 (+30 over dev's row).
    # 2026-11-23, PR #3517's port onto dev b31e3e9241 (round 24; owner decision
    # 2026-10-04, expand limits): dev measures 7,208, plus this branch's
    # +35, exact: 7,243.
    # 2026-11-22, TASK-33620.1 (owner rule: raise by the change's own lines):
    # 7213 -> 7214, a Held Send's tooltip and setup link follow the stop (+6
    # lines over dev's 7208, 5 of them inside the row's existing headroom).
    # 2026-11-24 rebase onto dev 9fa2bf1b1d: exact measurement.
    # 2026-11-23, TASK-33620.1 (owner rule: raise by the change's own lines):
    # 7214 -> 7217 (+3), the stop holds raw CLI drafts too (owner decision).
    # 2026-11-24 rebase onto dev 9fa2bf1b1d: exact measurement.
    # 2026-12-14, TASK-34000.35 L-26 (owner rule: raise by the change's own
    # lines): a prompt insert under the cap stays literal (`literal=` on the
    # two paste entry points), and the paste reports whether it collapsed (the
    # receipt says where the placeholders are): 7253 -> 7269 (+16), exact
    # measurement.
    # 2026-12-20, PR #3839 (TASK-33621.195) rebased onto dev d926f130a7 (owner rule:
    # raise by the change's own lines): dev measures 7,269; the other-window
    # send-blocked copy adds 13: 7,282, exact.
    # 2026-12-21, PR #3839 rebased onto dev e5e4419746 (same rule): 7,269 measured, +13: 7,282.
    # 2026-12-22, TASK-48345 (owner rule: raise by the change's own lines):
    # 7269 -> 7358 (+89). The recall position and the draft behind it are banked
    # per chat, also when dictation ends in a hidden chat, and private recalled
    # text is counted for the chat switch. Text typed during a recall is kept.
    # 2026-12-23 batch merge (PR #4342 joined after the rows above): 7,282 and 7,358 were each
    # raised from 7,269; the merged file measures 7,369 (sum of both changes 7,371: the batch
    # side's file was 7,280, 2 under its 7,282 row).
    "tldw_chatbook/Widgets/Console/console_composer_bar.py": 7369,
    # TASK-33628.1 moves tab-close loss projection/copy into shared loss_inventory.
    # PR3303, 2026-10-31: explicit user size waiver; exact integrated measurement.
    # PR3312 integration: explicit user size waiver; measured 2026-11-01.
    # 2026-10-29, TASK-36941.1 (owner decision: a fix over a size ratchet
    # raises the row with a dated comment; never squeeze code to fit):
    # 6987 -> 6993 (+6). transaction() rolls back on BaseException, and its
    # docstring says so.
    # 2026-10-29, TASK-33621.18 (owner decision 2026-10-04: raise the row
    # rather than squeeze unrelated code): 6990 -> 6994. A card action that
    # sends a paused turn clears the answered prompt from the composer.
    # TASK-33621.18: the card-owned refusal check moved to console_unsent_turn.
    # 2026-10-29, TASK-33621.18 pre-merge review (same owner decision):
    # 6994 -> 7001. The card's lifecycle for a capture pause's kept unsent
    # turn: accepted drops it, Cancel gives back the text and attachments.
    # 2026-10-29, TASK-33621.18 pre-merge review (owner decision 2026-10-04:
    # raise the row rather than squeeze unrelated code): 6686 -> 6701. A
    # capture pause's unsent turn is recorded held off the shelf (the refusal
    # carries card_held) instead of dropped, so Cancel loses no attachment.
    # 2026-10-31: re-measured after rebasing onto dev 198eca8b93 (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 6990 -> 7001.
    # 2026-10-31: re-measured after rebasing onto dev 198eca8b93 (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 6686 -> 6701.
    # TASK-36534, 2026-11-03: size waiver (owner rule: a fix over a size ratchet
    # raises the row with a dated comment); 6973 -> 7009, settings_revision_held
    # and the convergence span it reads. Exact measurement.
    # 2026-11-06, TASK-36948.1 (owner rule: a size ratchet raises the row with a dated
    # comment): +3, the store's @declare_store backup-participant declaration (wrapped) and import.
    # TASK-33621.59 review, 2026-11-06: size waiver (owner rule: a fix over a
    # size ratchet raises the row by exactly the branch's growth, dated):
    # 7009 -> 7014. A card action whose Stop won over its failed save settles
    # like the card's Cancel, so the turn and attachments return to the draft.
    # 2026-11-12: re-measured after rebasing onto dev 4b90eb860b (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 7014 -> 7008.
    # 2026-11-12: re-measured after rebasing onto dev 26b2e677dd (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 7009 -> 7008.
    # 2026-11-19: re-measured after rebasing onto dev a6df4d8d48 (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 7008 -> 7012.
    # 2026-12-03, TASK-43744 review (same owner rule; dev 6b4da075a2 measures
    # exactly its row): "Save this chat" runs its promotion through
    # run_owned_db_call so the worker handle retires: 7012 + 6 = 7018.
    # 2026-12-22, TASK-48345 (owner rule: raise by the change's own lines):
    # 6980 -> 7059 (+79). A Temporary Chat's recalled prompts are not carried
    # into the chat a switch opens, a failed open drops its draft snapshot, and
    # each chat keeps its place in a recall for a rebuilt Console and when its
    # hidden draft is written.
    # 2026-12-23 batch merge (PR #4342 joined after the rows above): 6,984 and 7,059 were each
    # raised from 6,980; the merged file measures 7,069 (sum of both changes 7,063: the
    # merge-base file was 6,974, and both sides used the 6 lines the 6,980 row had over it).
    "tldw_chatbook/UI/Console_Modules/session.py": 7069,
    # 2026-12-19, TASK-47810: 6996 -> 6992, measured; the lost-claim refusal is
    # the Scheduling claim's own `refuse()`, not an upward import.
    "tldw_chatbook/DB/Subscriptions_DB.py": 6992,
    # 2026-12-07, PR #3890 (RAG keyword evidence plumbing): +10 -> 6,849.
    # 2026-12-12, TASK-34000.32 L-19 fix round 1 (owner decision: expand
    # limits, don't contort code): trashing an item already in Trash says
    # so (``already_trashed``), so a bulk Delete never counts or restores
    # another writer's trash (+7/-5): 6849 -> 6851 (measured).
    # 2026-12-12, TASK-34000.32 L-19 review fix round 1 (same owner
    # decision): a keyword change that changes nothing is not a write and
    # answers ``unchanged`` (+8): 6851 -> 6859 (measured).
    # 2026-12-13, same task, re-review N-1 (same owner decision): the no-op
    # branch still raises for a missing or deleted item (+6): 6859 -> 6865
    # (measured).
    # 2026-12-14, PR #4187 review fix (same owner decision): handle concurrent
    # trash/delete TOCTOU after mark_as_trash returns False (+5): 6865 -> 6870.
    # PR #4140 on dev b2b8d24ce4: exact size after integrating portable sync.
    "tldw_chatbook/Media/local_media_reading_service.py": 6865,
    # 2026-10-31: re-measured after rebasing onto dev 198eca8b93 (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 6686 -> 6701.
    # 2026-10-31: re-measured after rebasing onto dev 4d6764b132 (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 6751 -> 6766.
    # PR3295, 2026-10-31: user size waiver; exact integrated measurement.
    # 2026-11-07, TASK-36947.6 (owner rule 2026-10-04: raise by the change's own lines):
    # the agent bridge gets the services bundle's storage (+1).
    # 2026-11-07, TASK-39117 (owner size waiver): 7069 -> 7072 (+3) -- the
    # runtime's dispose closes every thread's idle AgentRunsDB handle.
    # 2026-11-09, round-12 restack onto dev 3a6498ae14 (owner size waiver):
    # dev's 7,046 plus TASK-39117's +3.
    # 2026-11-10, restack onto dev e78b62f0e7 (owner size waiver): dev's 7,040
    # plus TASK-39117's +3; exact measurement.
    # 2026-11-15, TASK-40717 (owner rule: raise by the change's own lines):
    # 7043 -> 7047 (+4) -- startup skips workflow recovery with no workflow
    # history.
    # 2026-11-14, TASK-40716 (owner rule: raise by the change's own lines):
    # 7043 -> 7048 (+5) -- dispose closes the other owners when a workflow
    # run is held only by an unproven tool cleanup, then reports it.
    # 2026-11-15, stacked on TASK-40717 and rebased onto dev e36c4953b1 (dev
    # 7043): TASK-40717's +4 and TASK-40716's +20, so 7067 -- exact measurement.
    # 2026-11-15, TASK-40325 (owner size waiver): the bounded app exit on a
    # hung rule helper, +11 over dev 2ff0e9a5e5's 7,067; exact measurement.
    # 2026-11-20, TASK-42028 (owner rule: raise by the change's own lines):
    # 7078 -> 7083 (+5) -- dispose joins the cancelled wake deliveries before
    # it retires AgentRuns.
    # 2026-11-19, TASK-41903 (owner rule: raise by the change's own lines):
    # 7083 -> 7087 (+4) -- a goal iteration builds the cold skill trust
    # before its synchronous capture.
    # 2026-11-20, TASK-42074 (owner rule: raise by the change's own lines):
    # 7087 -> 7089 (+2) -- dispose also joins the wake deliveries a session
    # close cancelled.
    # 2026-11-22, TASK-42342 (owner rule: raise by the change's own lines):
    # 7089 -> 7091 (+2) -- a session close also drains the controller's own
    # preparation reads, which finalize checks.
    # 2026-11-22, TASK-42342 review (owner rule: raise by the change's own
    # lines): 7091 -> 7093 (+2) -- the close drains the controller's reads
    # again right before finalize, for reads that started meanwhile.
    # 2026-11-22, TASK-42342 review 2 (owner rule: raise by the change's own
    # lines): 7093 -> 7095 (+2) -- that drain call is wrapped under 100 columns.
    # TASK-33621.59, 2026-11-06 (restacked 2026-11-12 onto dev 4b90eb860b):
    # +9 -- a refused turn whose Stop won over a failed save carries its
    # restored draft revision, and its attachments return to the draft. The
    # refusal itself moved to console_received_dispatch.py on dev; dev's row
    # already covers the growth.
    # 2026-11-12: re-measured after rebasing onto dev 4b90eb860b (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 7043 -> 7037.
    # 2026-11-13: re-measured after rebasing onto dev 531acb8cdc (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 7037 -> 7052.
    # 2026-11-15: re-measured after rebasing onto dev 2ff0e9a5e5 (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 7067 -> 7076.
    # 2026-11-15: re-measured after rebasing onto dev cc6006fcf5 (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 7078 -> 7087.
    # 2026-11-20: re-measured after rebasing onto dev d85e90bc9e (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 7087 -> 7096.
    # 2026-11-21: re-measured after rebasing onto dev dc371f0842 (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 7089 -> 7098.
    # 2026-11-22: re-measured after rebasing onto dev 2f7790873a (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 7095 -> 7104.
    # 2026-11-25 (TASK-42551): dev 692acb43dc measures 7,103; +5 to make
    # ConsoleRuntime's two received-dispatch methods lazy again, so that
    # module and console_preparation_reads leave the boot path: 7,108.
    # 2026-11-06, TASK-33620.8.3 (owner rule "expand limits, don't contort
    # code"): +9, both capture seams note an unrecorded Library reply with the
    # turn's own session for the one-time records question; rebased onto dev
    # (measured 7,028): exact measurement 7,037.
    # 2026-11-15: re-measured after rebasing onto dev 2ff0e9a5e5 (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 7067 -> 7076.
    # 2026-11-15: re-measured after rebasing onto dev cc6006fcf5 (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 7078 -> 7087.
    # 2026-11-20: re-measured after rebasing onto dev d85e90bc9e (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 7087 -> 7096.
    # 2026-11-21: re-measured after rebasing onto dev dc371f0842 (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 7089 -> 7098.
    # 2026-11-22: re-measured after rebasing onto dev 2f7790873a (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 7095 -> 7104.
    # 2026-11-22: re-measured after rebasing onto dev fe8c87e3e2 (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 7104 -> 7113.
    # 2026-11-25: re-measured after rebasing onto dev 692acb43dc (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 7113 -> 7112.
    # 2026-11-25: re-measured after rebasing onto dev 6e41919880 (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 7108 -> 7117.
    # 2026-11-29, TASK-41040: a view hook's note says observer, not gate: -1
    # (7,117 -> 7,116).
    # 2026-11-29, TASK-33628.4 AC#3 (owner rule "expand limits, don't contort
    # code"): +6, the store's construction site says why no Sync v2 producer
    # is wired (7,116 -> 7,122).
    # 2026-11-29, TASK-41049: ConsoleRuntime answers for the app's attachment
    # stash: +26; re-measured on dev 68984c789c (7,122 -> 7,148).
    # Review r1, same day: the stash's name moved here from its two writers: +16.
    # 2026-12-03, TASK-43755 (owner rule: raise by the change's own lines):
    # +5, a Console send waits for the one-time tools check, on a predicate
    # the app passes in (7,164 -> 7,169).
    # 2026-12-04, TASK-43755 review round 2 (growth only): 7169 -> 7180 (+11),
    # exact measurement. hold_for_tools_check is the one hold every route calls.
    # 2026-12-04, TASK-43755 review round 3 (growth only): 7180 -> 7182 (+2),
    # exact measurement; the scope's backstop comment (its copy= param went).
    # 2026-12-04, TASK-43755 review round 4 (growth only): 7182 -> 7205 (+23),
    # exact measurement; automatic work (goal) holds for the tools check.
    # 2026-12-04, TASK-43755 review round 5 (growth only): 7205 -> 7207 (+2),
    # exact measurement; the wake submitter is bound with the check hold.
    # 2026-12-06, TASK-45330 (growth only): 7207 -> 7211 (+4), exact
    # measurement; the two holds return before importing when nothing is pending.
    # 2026-12-07, PR #3919 (agent runtime ownership): 7211 -> 7212.
    # 2026-12-09, TASK-45341 (growth only): 7212 -> 7214 (+2), exact
    # measurement; disposal's bounded drain joins progress intakes too.
    # 2026-12-09, TASK-45340 (growth only): 7214 -> 7223 (+9), exact
    # measurement; the AgentRuns retirement fence and the refusal's owners.
    # 2026-12-09, TASK-45341 (shrink): 7223 -> 7222 (-1), exact measurement;
    # AgentRuns is not retired while a fleet-wake call is still registered.
    # 2026-12-13, owner decision 2026-10-04 (expand limits): TASK-34100.28 +3
    # on dev 3a9adfec6a (7222 measured): the scope-module name (+1) and the hidden-turn attention filter (+2). 7225, exact.
    # 2026-12-13, owner decision 2026-10-04 (expand limits): TASK-34100.28 +4
    # (code review, Minor 4): a public console_local_marks_service wrapper
    # for the setup probe. 7229, exact.
    # PR #4140 on dev b2b8d24ce4: exact size after integrating portable sync.
    "tldw_chatbook/Chat/console_runtime.py": 7222,
    # 2026-10-27 (TASK-33621.29 / TASK-33621.7, owner decision 2026-10-19,
    # "expand limits, never contort code"): +56 for the rewritten-tail
    # transition (ADR-337 amendment 2026-10-27). The proof itself lives in
    # console_trace_rewritten_tail.py; these lines thread its witness through
    # the planner, dispatch binding and child capability, as the tool-turn
    # witness already is.
    # 2026-10-29 (same owner decision; TASK-33621.29 review fix): +4 so the
    # planner bounds a rewritten tail by its stored sequence span, not by its
    # live row count (dead sequences inside the range count too).
    # 2026-10-31, PR3298 user size waiver: +31 to select the completed proof
    # by exact descriptors and its permitted start before full validation.
    # 2026-11-07, TASK-39123 (owner size waiver): 6587 -> 6600 (+13) -- the
    # replay and surface-prefix comparisons accept a turn stored under an
    # older readable credential projection (review r12b-rev2).
    # 2026-11-12, TASK-38298 (owner rule 2026-10-04: a fix over a size
    # ratchet raises the row; never squeeze code to fit): 6600 -> 6739
    # (+139), exact measurement. The owner-approved chained replacement
    # (ADR-337 amendment 2026-11-06): the planner cuts a rewritten tail into
    # links, and the writer validates and writes each link in dispatch binding.
    # 2026-11-20, TASK-40577 (owner rule 2026-10-04: raise by the change's own
    # lines): 6739 -> 6747 (+8) -- dispatch binding refuses a chain link that
    # holds no live row, before it writes anything. Exact measurement.
    # owner decision 2026-10-04 (expand limits): TASK-34100.3 +24 -- the
    # planner hook for the per-domain append (rule in
    # console_trace_domain_append.py) and its non-contiguous admitted delta.
    # owner decision 2026-10-04 (expand limits), applied 2026-11-13:
    # TASK-34100.3 pre-merge review +2 -- the hook hands the rule the flat
    # prefix and the retained values it restores after a refused probe; +1,
    # the delta's tool-loop overlay is read from the admitted indices.
    # Rebased onto dev a6df4d8d48 (2026-11-19): 6739 -> 6766, exact measurement.
    # 2026-11-23, port onto dev b31e3e9241: re-measured, dev's file is still
    # 6,739, so the row stays 6,766 (dev's 6,739 + the branch's 27).
    # 2026-11-24, TASK-42532 (owner rule 2026-10-04: raise by the change's own
    # lines): 6774 -> 6809 (+35), exact measurement. A streamed in-place retry
    # after a failed in-chain stream resend is compared with the streamed
    # call that resend repeated.
    # 2026-11-24, TASK-42534 review (same rule): 6809 -> 6829 (+20), exact
    # measurement. A llama.cpp resend is compared with the failed call it
    # repeats (literal envelope modulo the verified stream flip).
    # 2026-11-24, TASK-42534 re-review: 6829 -> 6826 (-3), exact measurement;
    # the header-part comparison moved into one pairwise helper.
    # 2026-11-25, TASK-42525 (owner decision 2026-11-24, a fallback chain's
    # first call may rewrite the run's tail; same rule): 6826 -> 6926 (+100),
    # exact measurement. The rewrite's planning and recheck live in
    # console_trace_fallback_rewrite.py; here, its threading through the
    # delta, the binding recheck, the removal marker and its projection.
    # 2026-11-25, TASK-42525 review finding I2 (same rule): 6926 -> 6938
    # (+12), exact measurement. A completed-turn range starts over the run's
    # dead rows (helper in console_trace_fallback_rewrite.py).
    # 2026-11-25, TASK-42525 (owner decision 2026-11-25, a new turn's first
    # call may put the system slot back; same rule): 6938 -> 7004 (+66),
    # exact measurement. Planning and the binding write live in
    # console_trace_slot_restore.py; here, the planner's slot-first
    # projection, the slot-first write and roots, and the projection rule
    # that puts a rendered-system node first.
    # 2026-11-25, TASK-42525 round-4 re-review (findings 1 and 2; same
    # rule): 7004 -> 7042 (+38), exact measurement. A rewritten tail's links
    # skip a restored slot (planner, binding check, roots by stored ranges),
    # and slots move first after the replacements.
    # 2026-11-25, TASK-42525 round 5 (same rule): 7042 -> 7037 (-5), exact
    # measurement; the single-range shim in _without_ranges is gone (the one
    # test that built a bare range now passes stored ranges).
    # 2026-11-26, TASK-42550 (owner decision 2026-11-26, a new turn's first
    # call may drop the system slot; same rule): 7037 -> 7056 (+19), exact
    # measurement. Planning, the binding recheck and the write live in
    # console_trace_slot_restore.py; here, the planner hook and the binding's
    # removal-first write.
    # 2026-11-26, TASK-42550 review (Important 1; same rule): 7056 -> 7059
    # (+3), exact measurement. The dispatch read-back checks each replacement
    # row against the node written before its own, so a drop's or restore's
    # first write reads back as durable.
    # 2026-11-26, TASK-42564: dispatch binding rechecks a spawned child's
    # fallback chain (+4); stacked on TASK-42550's 7059: 7059 -> 7063, exact
    # measurement.
    # 2026-11-26, TASK-42560 (owner decision 2026-11-26, the actions are
    # traced; same rule): +36; stacked on 7063: 7063 -> 7099, exact
    # measurement. The planner
    # caps an action's prefix at its user row, skips the suffix and append
    # rules for it, requires its rewritten-tail proof, and passes the send
    # after an action's run to that proof (console_trace_action_calls.py).
    # 2026-11-28, TASK-33621.6 (rebased onto dev on 2026-11-29; owner rule
    # 2026-10-04: raise by the change's own lines): 7099 -> 7109 (+10), exact
    # measurement. The replacement proof accepts the binding a Retry's
    # re-dispatch keeps (DB/console_prompt_mixins.redispatches_bound_call).
    # 2026-11-29, TASK-42555 (owner-approved ADR-337 amendment; same rule):
    # 7109 -> 7135 (+26), exact measurement. The planner asks
    # console_trace_redispatch.py whether a Retry removes only its turn's rows,
    # and lets an unchanged Retry over provider continuations append nothing.
    # 2026-11-30, TASK-33621.212 (same rule): 7135 -> 7150 (+15), exact
    # measurement. The failed-turn proof reads the current user's history
    # parent (console_trace_rewritten_tail.history_parents).
    # 2026-11-30, TASK-33621.217 (same rule): 7150 -> 7162 (+12), exact
    # measurement. The current turn's transformed row is never an unchanged
    # suffix.
    # 2026-12-01, TASK-33621.216 review fix round 1 (same rule): 7162 -> 7174
    # (+12), exact measurement. A refused plan that may still be re-recorded
    # keeps its refusal's record for the caller.
    # 2026-11-30, TASK-33621.208 (owner decision 9; same rule): 7174 -> 7179
    # (+5), exact measurement. The turn's context rows are never an unchanged
    # suffix.
    # 2026-11-30, TASK-33621.215 (owner decision 10; same rule, growth only):
    # 7179 -> 7181 (+2), exact measurement. The rewritten tail gets the
    # request's values to prove saved generated images' rows.
    # 2026-12-01, TASK-33621.215 review round 1 (same rule, growth only):
    # 7181 -> 7190 (+9), exact measurement. Binding hands the kept image rows'
    # bound values to the rewritten-tail recheck.
    # 2026-12-03, TASK-33621.222 (same rule): 7190 -> 7187 (-3), exact
    # measurement. A one-item replacement over a cold parent builds its
    # parent like the other replacements; its refusal is gone.
    # 2026-12-03, TASK-33621.222 review round 1 (same rule): 7187 -> 7184
    # (-3), exact measurement. A live parent of another policy is set aside
    # instead of refused, as a restarted factory plans it.
    # 2026-12-07, PR #3854 / TASK-33620.1.18.1.9 (hook context trace component): 7184 -> 7191.
    "tldw_chatbook/Chat/console_trace_service.py": 7015,
    # 2026-11-17, TASK-41310 (owner rule 2026-10-04: a fix over a size ratchet
    # raises the row): crosses 4000 at 4017, exact measurement. The owner-
    # approved child trace segments (ADR-337 amendment 2026-11-17): create and
    # read a child run's segment, and its owner resolution.
    # 2026-11-17, TASK-41310 B: 4017 -> 4021 (+4), exact measurement. A
    # child's open calls never block the parent's turn.
    # 2026-11-18, TASK-41650: 4021 -> 4040 (+19), exact measurement. The
    # owner-requested Trace view read of spawned children's calls.
    # 2026-11-27, TASK-42560 review fix round: 4040 -> 4055 (+15), exact
    # measurement. The latest call boundary that passes over a call settled
    # not dispatched before it bound a row (ADR-337 amendment 2026-11-26).
    # 2026-11-27, TASK-42560 review fix round 2: 4055 -> 4075 (+20), exact
    # measurement. One shared never-sent predicate, a correlated NOT EXISTS
    # for the latest sent boundary (no scan of console_trace_calls), and the
    # per-call check the send-after rule uses.
    # 2026-11-29, TASK-33621.171 (owner-approved ADR-337 amendment; same rule):
    # 4075 -> 4089 (+14), exact measurement. A call from before its turn's
    # re-dispatch record no longer counts as unresolved.
    "tldw_chatbook/Chat/console_trace_repository.py": 4180,
    # owner decision 2026-10-04 (expand limits), applied 2026-11-19 on the
    # rebase onto dev a6df4d8d48: TASK-34100.3 crosses 4000 at 4,069, exact
    # measurement (dev's 3,961 + 108). Each continuation-error exit names its
    # reason code, a failed persist logs the store's precondition as a code
    # (``acknowledge_failed`` after the commit), and an unwritten optional
    # reasoning checkpoint keeps the delivered reply (AC#2, AC#3).
    # 2026-11-23, port onto dev b31e3e9241: re-measured, dev's file is still
    # 3,961, so the row stays 4,069 (dev's 3,961 + the branch's 108).
    # 2026-11-23, TASK-33620.1.12 (owner decision: the emergency stop holds an
    # in-flight run's tool calls; owner rule: raise by the change's own
    # lines): 4069 -> 4172 (+103), exact measurement. The loop's stop probe,
    # its batch hold before review, its per-call hold at dispatch, the
    # held-turn breaker that ends a run the stop keeps holding, and the goal
    # runs' emergency-stop termination reason.
    # 2026-11-24, TASK-33620.1.12 review 2 (same rule): 4172 -> 4175 (+3), the
    # raising-probe hold reports through the shared fail-safe notifier.
    # 2026-11-26, TASK-42564: a ready preset alternate the fallback runtime's
    # refuse hook declines is skipped visibly, like an unready one (+3),
    # 4175 -> 4178 (round 27, on dev 9926834bc8).
    # owner decision 2026-10-04 (expand limits): TASK-34100.5.2 +6,
    # 4178 -> 4184, exact measurement. The unreadable-reply class is terminal
    # for retry, so the ADR-110/ADR-200 fallback predicate names it (dev's 502
    # reached the chain once its retries ran out).
    # 2026-12-07, PR #3854 / TASK-33620.1.18.1.9 (hook context trace component): 4184 -> 4187.
    # 2026-12-12, dev red at eea35844d4 (measured): +23 -> 4,210.
    # Grew on #4079 (a merge on the light tier, which skips this file).
    # 2026-12-21, TASK-47848 (owner rule: raise by the change's own lines):
    # measured 4,207 on cea07dab0e; the load_tools batch refusal now says
    # what to resend (+4) -> 4,211, exact measurement.
    # 2026-12-21, TASK-47849 (same rule): 4211 -> 4248 (+37), exact. A call on
    # a request that offered no tools is answered as unavailable, and a second
    # such turn ends the run with copy that names the tool.
    # 2026-12-21, TASK-47849 review fix (same rule): 4248 -> 4257 (+9), exact.
    # A tool the run never allowed keeps its "Tool not permitted" refusal.
    # 2026-12-22, TASK-47849 review round 1 (same rule): 4257 -> 4282 (+25),
    # exact. The stop names every tool of the streak, an empty turn restarts
    # it, a request offering neither the tool nor load_tools answers "Tool not
    # available", and the TASK-47848 copy no longer says the other calls ran.
    # 2026-12-22, TASK-47849 review round 2 (same rule): 4282 -> 4293 (+11),
    # exact. The prose beside answered calls outlives a stop or fallback copy,
    # an empty reply no longer restarts the streak, and a fence is no rationale.
    # 2026-12-22, TASK-47849 review round 3 (same rule): 4293 -> 4314 (+21),
    # exact. Steering drops the kept answer, only a call that ran clears it,
    # every stuck ending carries it, and the text after a fence survives.
    # 2026-12-22, TASK-47849 review round 4 (same rule): 4314 -> 4315 (+1),
    # exact. The kept answer is taken before the batch runs, so a stop mid-batch
    # ends on that batch's prose, and a call that ran clears it at once.
    # 2026-12-22, TASK-48402 (same rule): 4315 -> 4317 (+2), exact. The budget
    # wrap-up's closing text drops any tool fence, and every fence is cut.
    # 2026-12-23, TASK-48402 review round 7 (same rule): 4317 -> 4323 (+6),
    # exact. Fences are cut in one linear loop instead of one recursion per
    # fence, and a wrap-up reply cut off inside a fence drops the fragment.
    # 2026-12-23, TASK-48402 review round 8 (same rule): 4323 -> 4326 (+3),
    # exact. The fence cut checks a tag's line before searching for its close,
    # and a padded tag line counts as a cut-off fence (import re for both).
    # 2026-12-23, TASK-48413 (same rule): 4326 -> 4332 (+6), exact. The split
    # of a fenced reply shares that bounded scan, so fences that do not parse
    # no longer cost quadratic time (the shared generator and its docstring).
    # 2026-12-23, TASK-48402 review round 9 (same rule): 4332 -> 4333 (+1),
    # exact. The tag-padding rule StreamGate shares with the cut-off fence.
    # 2026-12-23, TASK-48402 review round 10 (same rule): 4333 -> 4355 (+22),
    # exact. A reply ending in a call it never finished ends without it in
    # its final text, history row and final checkpoint round alike.
    # 2026-12-23, TASK-48402 review round 11 (same rule): 4355 -> 4357 (+2),
    # exact. A reply that was only a cut-off call is an empty turn, and its
    # retry diagnostic says it ended inside an unfinished tool call.
    # 2026-12-23, TASK-48402 review round 12 (same rule): 4357 -> 4381 (+24),
    # exact. A run stopped on cut-off calls says so, and names the output
    # limit and Max tokens, instead of calling the replies empty.
    # 2026-12-24, TASK-48402 review round 13: 4381 -> 4356 (-25), exact. A
    # reply cut off inside a call stops the run at once, so the round 10-12
    # cut-and-retry code and its streak copy went; the advice moved to the
    # Console (Chat/console_reply_cut_off.py).
    # 2026-12-24, TASK-48402 review round 14: +3, exact. The stop summaries'
    # user-only tails are imported from agent_models (+2), and the cut-off
    # error step is marked so the Console shows one explanation (+1).
    # 2026-12-24, TASK-48402 review round 15: +4, exact. The cut-off stop
    # writes its error to the run log, as the other stops do.
    # 2026-12-25, stream A1 on dev's mypy ratchet (ADR-429; owner rule 2026-10-04): +2,
    # exact. The settle and record phases narrow the model turn before reading it.
    # 2026-12-26, PR #4418 review fixes (owner rule 2026-10-04): +35, exact. A
    # fence closes only after its JSON, so ``` inside a string argument neither
    # ends a call nor hides a cut-off one, and the cut scans forward (4,400).
    # 2026-12-28, rebased onto dev 51c7766b23: dev's own 3 lines filled the
    # headroom it had (4,207 -> 4,210 measured), so the stack's file is 4,403, exact.
    "tldw_chatbook/Agents/agent_runtime.py": 4403,
    # 2026-11-20, TASK-42014 (owner rule: raise by the change's own lines):
    # 6108 -> 6110 (+2) -- the credential buttons carry the class their
    # press handler selects, so a press a recompose forwards still runs it.
    # 2026-11-30, TASK-41049 review r2: the panel's unsaved comparison is the
    # count line's own, so its copy went: 6110 -> 6078.
    # owner decision 2026-10-04 (expand limits): TASK-34100.4.1 +9
    # (6078 -> 6087) -- the credential row names a still-encrypted saved key,
    # (review r1) the inspector no longer calls it a shadowed fallback, and
    # (code review, 2026-12-13, +2) the inspector branches on an explicit
    # local_encrypted flag and shares readiness's still-encrypted sentence.
    # 2026-12-14, TASK-45821 (owner rule: raise by the change's own lines):
    # 6078 -> 6080 (+2, exact measurement) -- escape_markup import and comments
    # on custom Speech option labels (PR #4099).
    # 2026-12-16, rebased onto dev: 6,089 lines, exact measurement.
    # 2026-12-21, TASK-1378.3 (PR #3569, on dev b62ea6090f): the Speech & TTS
    # ownership move nets -7 here, and (review r5 I1, +3) DraftModified says
    # whether its announce already published the snapshot: dev's row 6,087 ->
    # exact measurement 6,083.
    # 2026-12-23 batch merge (PR #3569 joined after the rows above): 6,089 and 6,083 were each
    # raised from 6,087; the merged file measures 6,085 (sum of both changes 6,085).
    "tldw_chatbook/Widgets/Settings_Widgets/speech_tts_settings_panel.py": 6085,
    # 2026-12-11, TASK-34794 (owner rule: raise by the change's own lines):
    # 6007 -> 6066 (+59), measured on dev 82280a724f. A completed entry whose
    # write never landed is retried under a derived id, not reported done.
    # Review r1, same day: a failed database read while deciding holds the
    # folder instead of answering completed: 6066 -> 6090 (+24).
    "tldw_chatbook/Notes/notes_sync_executor.py": 6090,
    # 2026-12-22, TASK-659 (owner rule 2026-10-04: raise by the change's own lines):
    # +5, the timeout shared with Settings. Exact: 6,054.
    "tldw_chatbook/MCP/unified_control_plane_service.py": 6054,
    # PR3295, 2026-10-31: user size waiver; exact integrated measurement.
    # 2026-11-02, TASK-37655 (owner rule: a fix over a size ratchet raises the
    # row with a dated comment): dev 88af9f9379's 5,851 + 3 = 5,854. The remote
    # preflight mirror folds Unicode normalization like the worker.
    # 2026-12-12, dev red at eea35844d4 (measured): +100 -> 5,658.
    # Grew on #4079 (a merge on the light tier, which skips this file).
    # 2026-12-18, dev red at e171617dd6 (measured): +15 -> 5,673. #4271's
    # external-search tool copy (description text only), merged on the light
    # tier, which skips this file.
    "tldw_chatbook/Agents/local_tool_provider.py": 5673,
    # 2026-11-02, TASK-37655 (owner rule: a fix over a size ratchet raises the
    # row with a dated comment): dev 88af9f9379's bundle measures 5,705 (its row says
    # 5,706); this branch's fold changes -- the bundled fold_path_part, git
    # exclusion pathspecs in both spellings, grep's ``re`` at module scope --
    # add 17: 5,722, the exact measurement of a fresh build.
    # 2026-11-03, TASK-38463 (same owner rule): dev 335f984bd2's bundle is
    # fresh at 5,722; the bundled git exclusion check (folded matcher over
    # stored non-ASCII names, byte-exact pathspecs, status filter) adds 73:
    # 5,795, the exact measurement of a fresh build.
    # 2026-11-03, TASK-38463 PR review round (same owner rule): the bundled
    # git exclusion fixes (stored-byte brackets, one neutral refusal, a
    # scope-limited scan, one rule snapshot per call) measure 5,810, the exact
    # measurement of a fresh build.
    # PR #3361, 2026-11-07 (owner size waiver, 2026-11-02 audit TASK-38580..38613):
    # 5810 -> 5859 (+49), the exact measurement of a fresh build over TASK-38610's
    # hooks fixes.
    # 2026-11-17, TASK-41564 (standing fix-over-ratchet rule above):
    # pinned safe-alias reads add eight generated lines; fresh build is 5,860.
    # 2026-11-06 owner decision ("expand limits, never contort code"), TASK-38227:
    # 5810 -> 5814, the generated bundle re-emitted after the vendored
    # `validate_path_simple` docstring grew by four lines (its shell-metacharacter
    # default is now opt-in). Measured, not padded.
    # 2026-11-19 rebase onto dev a6df4d8d48: fresh build measured 5,864 (dev 5,860 +4).
    # 2026-12-05, TASK-43260 (owner rule 2026-10-04: raise by the change's own
    # lines): dev 1337f4e2fb's bundle is fresh at 5,862; git_tool_impls' lookup of
    # git on PATH without the current directory (`_git_on_path`, whose import is
    # the builder's ImportError raise in the bundle) adds 13: 5,875, the exact
    # measurement of a fresh build.
    "tldw_chatbook/Tools/remote_worker_bundle.py": 5875,
    # TASK-41501, 2026-11-18 (owner rule 2026-10-04): 5530 -> 5544 (+14), measured;
    # liveness checks before late worker and mount queries on a removed screen.
    # 2026-11-19 rebase onto dev 8be7babc14: measured 5544.
    # 2026-12-19, TASK-47810 (owner rule 2026-10-04: raise by the change's own
    # lines): 5544 -> 5547, measured; the scheduler-loop accessor the briefing
    # summary shares with Run now, in place of two by-name app lookups.
    # 2026-12-19, TASK-47840, dev red at 9913858eb3 (measured): 5547 -> 5636 (+89).
    # Grew on #4287 (light tier, which skips this file): markup=False on its notify()
    # calls, the _QueueTable repaint subclass. Expand the limit, not the code.
    # 2026-12-25, TASK-49037 (owner rule 2026-10-04: raise by the change's own
    # lines): 5636 -> 5720, measured; the status strip is read off the UI thread and retried.
    "tldw_chatbook/UI/Screens/scheduling/schedules_workbench.py": 5720,
    # PR #3361, 2026-11-07 (owner size waiver, 2026-11-02 audit TASK-38580..38613):
    # 5167 -> 5189 (+22), TASK-38589 decodes legacy SSE streams as UTF-8 at four sites.
    # 2026-11-18, TASK-41522 (owner rule: raise by the change's own lines): +13,
    # OpenAI, Anthropic, Cohere, Google and Hugging Face check their base URL.
    # owner decision 2026-10-04 (expand limits): TASK-34100.2 +26 (rebased
    # 2026-11-12 onto dev 4b90eb860b, measured 5,189 -> 5,215).
    # 2026-11-12, TASK-34100.2 pre-merge review I-1: lowered to the
    # measurement, 5,215 -> 5,206 (OpenAI's non-streaming retry mount removed).
    # owner decision 2026-10-04 (expand limits): TASK-34100.2 +16 (PR #3517 CI,
    # ADR-097: the transport retry and 429 reason helpers are imported in the
    # eight handler sites that use them, off the boot path; 5,206 -> 5,222).
    # owner decision 2026-10-04 (expand limits): TASK-34100.2 rebased
    # 2026-11-19 onto dev a6df4d8d48 (dev row 5,202): the row is the
    # exact measured size, 5,235 (+33 over dev's row).
    # 2026-11-23, PR #3517's port onto dev b31e3e9241 (round 24; owner decision
    # 2026-10-04, expand limits): dev measures 5,199, plus this branch's
    # +33, exact: 5,232.
    # 2026-11-24, TASK-42529 (owner decision 2026-10-04, expand limits): +7,
    # OpenAI's stream generator classifies its status error, 5,232 -> 5,239.
    # 2026-11-25: re-measured after rebasing onto dev 692acb43dc, whose
    # #3763 removed one line here: 5,239 -> 5,238, exact.
    # 2026-12-05, dev ratchet catch-up (PR #3973, rebased onto dev
    # 93a831b28e): 5,238 -> 5,244, dev's exact measurement.
    "tldw_chatbook/LLM_Calls/LLM_API_Calls.py": 5244,
    # 2026-11-05, rebased onto dev 29592ecc9b: 5167 -> 5220 (polish-1b's
    # own +53; same owner decision: expand limits, don't contort code).
    # 2026-11-06, rebased onto dev 2684e5453f: 5167 -> 5220 (polish-1b's
    # own +53; same owner decision: expand limits, don't contort code).
    # 2026-11-12, rebased onto dev 4b90eb860b: 5167 -> 5220 (polish-1b's
    # own +53; same owner decision: expand limits, don't contort code).
    # 2026-11-19, rebased onto dev a6df4d8d48: 5167 -> 5220 (polish-1b's
    # own +53; same owner decision: expand limits, don't contort code).
    # 2026-12-03, dev ratchet catch-up after 1765b512b2 (+33): 5,220 -> 5,253.
    # 2026-12-12, owner decision 2026-10-04 (expand limits): TASK-34100.16.1.5 +4: the runtime adapter's note reads run through run_finite_local_worker
    # (5,253 -> 5,257, measured).
    # 2026-12-07, TASK-41605 (PR #3610 extracts notes_sync_models.py): 5,253 -> 5,119.
    # 2026-12-23 batch merge (PR #3610 joined after the rows above): 5,257 and 5,119 were each
    # raised from 5,253; the merged file measures 5,123 (sum of both changes 5,123).
    "tldw_chatbook/Notes/notes_sync_runtime.py": 5123,
    # 2026-12-03, dev ratchet catch-up after 4d53af8742 (+6): 4,997 -> 5,003.
    "tldw_chatbook/Personal_Context/repository.py": 5003,
    # owner decision 2026-11-06 (expand limits, never contort code): TASK-39040
    # fix rounds 2 and 3, 4968 -> 5138 (+170) -- a clip handed to the default
    # app is kept for the hand-off bound instead of deleted on Stop (the
    # retention path in `_cleanup_audio_file`, its live check, the owned
    # runner's hand-off capture), the stop helper reports the player's real
    # result, a Stop during the ShellExecute window leaves the file to the
    # runner, and a regenerated clip waits out the replaced clip's retention.
    # 2026-12-07, PR #3742 (controlled audio ownership shrunk tts_events): 5,138 -> 4,943.
    "tldw_chatbook/Event_Handlers/TTS_Events/tts_events.py": 4943,
    # owner decision 2026-10-04 (expand limits): TASK-34100.14 +43 -- the
    # cancelled download's stage discard (_discard_download_stage_for, run
    # while the session lease is still held) and its provision-continuation
    # allowlist entry; dev pinned this row while the branch was in flight.
    # owner decision 2026-10-04 (expand limits): 2026-11-29 TASK-33621.110.1
    # +2 -- ArtifactFormat gains MLX and NEMO for managed speech models.
    # 2026-12-20, dev 25b29cdea8 after #4151 (+394): lease managed models and projectors for local launches.
    # PR #4301 (5292 -> 4648): move immutable descriptor validation to descriptors.py.
    "tldw_chatbook/Model_Artifacts/service.py": 4648,
    # TASK-36947.6: the config-getter default DB is gone (-15).
    # 2026-11-05, TASK-38226: the Markdown card regexes moved to
    # Character_Chat/card_markdown_scan.py as linear scans; 4,760 -> 4,758
    # (set to the measurement, rebased 2026-11-12).
    # 2026-11-06 owner decision ("expand limits, never contort code"), TASK-38227:
    # 4775 -> 4776, one comment line at the character-card import boundary saying
    # shell metacharacters pass since the validator's default flipped. Measured.
    # 2026-11-19 rebase onto dev a6df4d8d48: measured 4,759 (dev 4,758 +1).
    "tldw_chatbook/Character_Chat/Character_Chat_Lib.py": 4759,
    # 2026-11-04, TASK-38686 (owner size waiver 2026-10-31): +1, the comment
    # on update_prompt_by_id's IMMEDIATE transaction.
    # 2026-11-06, TASK-36948.1 (owner rule: a size ratchet raises the row with a dated
    # comment): +2, the store's @declare_store backup-participant declaration and import.
    # 2026-12-13, PR #4140 rebase onto dev 823e885c35 (owner rule: expand limits,
    # exact measurement): 4,682 -> 4,686 (portable prompt artifact sync hooks).
    "tldw_chatbook/DB/Prompts_DB.py": 4686,  # 2026-11-03: +3 shared store-error import (TASK-36949.5)
    # 2026-11-06, TASK-33620.8.3 (owner rule "expand limits, don't contort
    # code"): 4717 -> 4724 (+7), set_canonical_writes_enabled applies the
    # one-time citation-records answer to the live policy.
    # TASK-48348 (shrink): 4724 -> 4705, the "is the key in use" query moved to
    # DB/citation_fingerprint_policy.py, where the backup can ask it too.
    "tldw_chatbook/Chat/citation_trace_repository.py": 4705,
    # 2026-10-29, TASK-34000.28/.40 polish-1a (PR #3259), rebased onto dev
    # 38c9d2edcf: 4,646 -> 4,736 (+90: the filter fast path, kept draft and
    # one-hop link-back on the Notes canvas). Owner rule "expand limits,
    # don't contort code".
    # 2026-10-31 PR3259: exact integrated measurement under the user size-limit waiver.
    # TASK-38981 re-review 3, 2026-11-06 (owner size waiver): 4738 -> 4742
    # (+4). The list's resize reshape keeps the user's focused control.
    # 2026-11-05, rebased onto dev 29592ecc9b: 4738 -> 5313 (polish-1b's
    # own +575; same owner decision: expand limits, don't contort code).
    # 2026-11-06, rebased onto dev 2684e5453f: 4742 -> 5317 (polish-1b's
    # own +575; same owner decision: expand limits, don't contort code).
    # 2026-11-21, PR #3423: 5317 -> 5322 (+5). TASK-34000.29 N-14's list-mode
    # refocus yields to TASK-41128's armed list entry. Owner decision: expand
    # limits, don't contort code.
    # PR #4140 on dev b2b8d24ce4: exact size after integrating portable sync.
    "tldw_chatbook/Widgets/Library/library_notes_canvas.py": 5361,
    # owner decision 2026-10-04 (expand limits): TASK-34100.4.1 +15
    # (4611 -> 4626) -- initialize_config() blanks a still-encrypted `enc:`
    # value and Tavily refuses a missing key instead of sending `Bearer `.
    "tldw_chatbook/Web_Scraping/WebSearch_APIs.py": 4626,
    # 2026-11-03 TASK-36945.3: +9, [rag.service] constants read when used.
    # PR #3361, 2026-11-07 (owner size waiver, 2026-11-02 audit TASK-38580..38613):
    # 4516 -> 4605 (+89), TASK-38591 stops caching swallowed store errors; TASK-38580's
    # query_embedding refusal.
    # 2026-11-28 TASK-38727: 4605 -> 4599 (-6), six [rag.service] rows nothing read.
    # TASK-45782 (2026-12-10): measured after integrating the portable sync owners.
    "tldw_chatbook/RAG_Search/simplified/rag_service.py": 4663,
    # owner decision 2026-10-04 (expand limits): TASK-34100.4 +2 (remote
    # Whisper never sends an enc: key).
    # owner decision 2026-10-04 (expand limits): TASK-34100.13 +42 -- remote
    # Whisper reuses the OpenAI provider key for api.openai.com over https,
    # resolved by provider_readiness (measured on the rebase onto 29592ecc9b).
    # owner decision 2026-10-04 (expand limits): TASK-34100.13 +3 -- pre-merge
    # review 2026-11-12: the OpenAI provider's key is withheld when its own
    # endpoint is another host (a gateway key never reaches api.openai.com).
    # owner decision 2026-10-04 (expand limits): 2026-11-29 TASK-33621.110.1
    # +88 -- one managed-first parakeet-mlx loader for the file, buffer and
    # stream sites (local-branch load, resident artifact lease, the voice
    # child's parent-resolved directory) and its release in cleanup().
    # owner decision 2026-10-04 (expand limits): 2026-11-30 TASK-33621.110.1
    # review I1 +29 -- weights materialized at load, and the resident holder
    # Backup's pause asks to drop its model and lease.
    # owner decision 2026-10-04 (expand limits): 2026-11-30 TASK-33621.110.1
    # review round 2 +65 -- Backup drops only an idle model (in-flight count,
    # capture claims, register-before-lease), each site transcribes on its
    # own model reference, and a library-loaded model is materialized on its
    # loading thread (MLX streams are per thread).
    # owner decision 2026-10-04 (expand limits): 2026-11-30 TASK-33621.110.1
    # PR review +71 -- a replaced model's lease waits until no call or claim
    # can use it, and a returned streaming transcriber claims its managed
    # model until close() or collection.
    # 2026-12-03, TASK-33621.110.1 review fixes: +15, retain failed lease close in retired list, fail closed on unclosed retired leases, guard BaseException/lock in create_streaming_transcriber.
    "tldw_chatbook/Local_Ingestion/transcription_service.py": 4809,
    # 2026-10-29 (TASK-33620.3, owner decision: a fix over a size ratchet
    # raises the row): 4263 -> 4272 (+9) -- the durable turn commit writes
    # a legacy/imported chat's missing Library-policy row (the safe
    # Never/Blocked default its turn ran under) instead of refusing it.
    # 2026-11-08, TASK-39119 review (owner size waiver): +19, the pending reply row save without a mix-in attempt.
    # 2026-11-06 (TASK-33621.80, owner rule: a fix over a size ratchet raises
    # the row by its exact growth): +4 -- the mix-in attempt save's docstring
    # says why it starts BEGIN IMMEDIATE (dev 591a723c0d made the same switch;
    # a deferred start refused a turn with "database is locked").
    # 2026-11-12: re-measured after rebasing onto dev 4b90eb860b (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 4258 -> 4262.
    # 2026-11-12 (TASK-33621.80, owner rule: a fix over a size ratchet raises
    # the row by its exact growth): 4262 -> 4265 (+3) -- save_pending_assistant,
    # the anchorless reply-row save a resumed wake takes since TASK-39119, also
    # starts BEGIN IMMEDIATE, so a concurrent writer no longer fails it.
    # 2026-11-24, TASK-42517 review: 4265 -> 4266 (+1), v86's mix-in result
    # revision classified as a forbidden voice-promotion revision locator.
    # PR #4140 on dev b2b8d24ce4: exact size after integrating portable sync.
    # TASK-48053 shares the exact pair checks for citation-aware recovery.
    # 2026-12-20, PR #3839 (TASK-33621.195) rebased onto dev d926f130a7 (owner rule:
    # raise by the change's own lines): dev measures 4,229; the pending
    # reply row's checkpoint save adds 19: 4,248, exact.
    # 2026-12-21, PR #3839 rebased onto dev e5e4419746 (same rule): 4,229 measured, +19: 4,248.
    # 2026-12-22, PR #3839 rebased onto dev ea7c6ad61f (same rule): 4,227 measured, +19: 4,246, exact.
    "tldw_chatbook/Chat/chat_persistence_service.py": 4246,
    "tldw_chatbook/UI/Screens/evals_screen.py": 4211,
    # 2026-11-02, TASK-37655 review (owner rule: a fix over a size ratchet
    # raises the row with a dated comment): dev 88af9f9379's 4,304 + 1 = 4,305. The
    # exclusion dedupe/remove import the shared fold_path_part.
    # 2026-12-12, dev red at eea35844d4 (measured): +130 -> 4,490.
    # Grew on #4079 (a merge on the light tier, which skips this file).
    # 2026-12-07, TASK-40969 (PR #3610 rebased onto dev): 4,490 -> 4,541 (+51) for batched item membership reads.
    "tldw_chatbook/Workspaces/registry_service.py": 4541,
    # 2026-11-03, TASK-36527 review round 3, under the owner's 2026-10-31 size
    # waiver: each workspace-reachable entry point and call_after_refresh
    # target opens with the two-line `_going_away()` guard: 4207 -> 4253.
    # Round 4, same waiver: each guard records its phase first: 4253 -> 4259.
    # TASK-38710 review fold, 2026-11-04 (same waiver): 4259 -> 4265 (+6).
    # One-row Session Git buttons truncate instead of wrapping at width 0.
    # TASK-38755, 2026-11-05 (same waiver): 4265 -> 4278 (+13). Fixed-region
    # lines refit on their own Resize when a child scrollbar narrows them.
    # 2026-12-03, TASK-34000.30 N-36 (UI) (owner decision: expand limits,
    # don't contort code): View diff, its dialog seam and the staged-diff
    # disclosure: 4278 -> 4424 (measured). Review fix round 1 (same
    # decision): View diff waits while the index updates and names the row
    # state it was asked for: 4424 -> 4434 (measured).
    "tldw_chatbook/Widgets/Library/library_file_notes_git_panel.py": 4434,
    # 2026-11-29, TASK-41049 review r1 (owner rule 2026-10-04: raise by the
    # change's own lines): the inspector answers for its Advanced payload: +8.
    # 2026-12-14, TASK-47110 review: 4182 -> 4173, finding_remediation moved
    # to mcp_audit_mode.py (paying for the removal guards).
    "tldw_chatbook/UI/MCP_Modules/mcp_inspector.py": 4173,
    "tldw_chatbook/Dreams/track_service.py": 4061,
    # 2026-11-12, restack onto dev e0186fa10a (owner size waiver): dev's
    # 4,030 plus TASK-40132's +5 (the plugin registry owner), measured.
    # owner decision 2026-10-04 (expand limits): TASK-34100.5.3.2 +6 (the
    # light-surface upgrade's read-only runs-database owner, inventory C104);
    # 2026-11-23, ported onto dev b31e3e9241 (round 24): dev's 4,035 plus 6,
    # exact measurement 4,041. TASK-43480 -2 (the shared preparation helper
    # lives in private_sqlite_process.py; the call here got shorter). 2026-12-08,
    # queue rebase onto dev c27cd47e67, whose 61f5116ec7 measures 4,041: 4,039.
    # 2026-12-13, Calendar PR #3019: dev's 4,039 plus +11 (calendar.local and
    # recovery.operations.calendar entries in _SQLITE_OWNER_POLICIES, which
    # test_backup_owner_inventory AST-parses inline), measured.
    "tldw_chatbook/DB/private_sqlite.py": 4050,
    # owner decision 2026-10-04 (expand limits): TASK-34100.2 +755 -- its
    # first-chat readiness (capacity blocker, send-outcome ledger, template
    # samples, per-model words) takes the module from 3,440 on dev 29592ecc9b
    # past the 4,000-line guard: born governed at its measured size, 4,195.
    # owner decision 2026-10-04 (expand limits): TASK-34100.2 +7 -- the
    # owner's 2026-11-05 "Values decide" ruling (AC#9): the template-sample
    # helpers' docstrings say a marked table is a sample only while it still
    # holds the shipped endpoint and model: 4,202.
    # owner decision 2026-10-04 (expand limits): TASK-34100.2 +762 in all
    # (rebased 2026-11-12 onto dev 4b90eb860b, measured 3,502 -> 4,264).
    # owner decision 2026-10-04 (expand limits): TASK-34100.2 +2 (review v5r2
    # G2C-R3-3: the section reaches the sample identity; 4,264 -> 4,266).
    # owner decision 2026-10-04 (expand limits): TASK-34100.2 +2 (PR #3517
    # CI, ADR-097: window_for reads the endpoint only for a recorded window,
    # keeping the setup facts off first paint; 4,266 -> 4,268).
    # owner decision 2026-10-04 (expand limits): TASK-34100.2 rebased
    # 2026-11-19 onto dev a6df4d8d48 (dev measures 3,499, no row): the
    # row is the exact measured size, 4,265.
    # 2026-11-23, PR #3517's port onto dev b31e3e9241 (round 24; owner decision
    # 2026-10-04, expand limits): dev measures 3,499 (no row), plus this branch's
    # +766, exact: 4,265.
    # owner decision 2026-10-04 (expand limits): TASK-34100.3.2 / TASK-34100.5 +83
    # (the 'no reply' send outcome and its blocker, +63; review round r1's
    # accepts_new_chats and the 404 hand-off, +14; review r2's default-save
    # gate reading accepts_new_chats, +2; code review item 3's send_again
    # recovery action, +4; dev 9fc2b5ae5b measures 4,265, exact: 4,348).
    "tldw_chatbook/Chat/console_session_settings.py": 4355,
    # 2026-12-14, PR #4162 rebased onto dev 1f43e1a5a6 (after PR #4160 merged
    # item-id containment into chatbook_importer.py): combined archive-extraction
    # anchor guards + item-id containment cross the 4,000-line guard at exact
    # measured size 4,063.
    # 2026-12-14, PR #4116 rebase onto dev c78dd88242 (owner rule: expand
    # limits, exact measurement): #4162 (4,063) + #4116 (+132) = 4,195.
    # PR #4103 shares the conversation projection with Chatbook export.
    # Removing redundant and content-bearing import logs reduced it to 4,167.
    "tldw_chatbook/Chatbooks/chatbook_importer.py": 4167,
    # 2026-12-13, PR #4140 (owner rule: expand limits, exact measurement):
    # sync_state_repository.py crossed the 4,000-line guard with seven-family
    # portable sync state; pinned at exact measured size (4,172).
    "tldw_chatbook/Sync_Interop/sync_state_repository.py": 4172,
}

#: Same tolerance as the Library controller ratchet: loose enough that
#: ordinary in-file edits do not fail CI, tight enough that a real shrink
#: which forgot to lower its row is still caught.
_SLACK_TOLERANCE_LINES = 50


@lru_cache(maxsize=None)
def _measure(rel_path: str) -> int:
    """Line count of a module via ``str.splitlines()``.

    Cached because both tests below parametrize over the same paths.

    Raises:
        AssertionError: If the module is missing — the budget entry is
            stale and must be updated deliberately, not silently skipped.
    """
    path = _REPO_ROOT / rel_path
    assert path.exists(), f"{rel_path} not found; the budget entry is stale."
    return len(path.read_text(encoding="utf-8").splitlines())


@pytest.mark.unit
@pytest.mark.parametrize("rel_path", sorted(_BUDGETS))
def test_module_does_not_grow_past_its_budget(rel_path: str) -> None:
    """The ceiling itself: a budgeted module may not exceed its pin."""
    max_lines = _BUDGETS[rel_path]
    lines = _measure(rel_path)

    assert lines <= max_lines, (
        f"{rel_path} grew to {lines} lines (budget {max_lines}, "
        f"+{lines - max_lines}).\n\n"
        f"{rel_path} is under a size ratchet "
        f"(Tests/Architecture/test_module_size_ratchet.py). Put new code in "
        f"a controller/widget/helper module — do NOT raise the budget to "
        f"make this pass. Lower it when the file shrinks."
    )


@pytest.mark.unit
@pytest.mark.parametrize("rel_path", sorted(_BUDGETS))
def test_budget_is_not_left_slack(rel_path: str) -> None:
    """The recorded budget should track reality, not drift above it."""
    max_lines = _BUDGETS[rel_path]
    lines = _measure(rel_path)

    assert max_lines - lines <= _SLACK_TOLERANCE_LINES, (
        f"{rel_path} is {max_lines - lines} lines under its budget "
        f"({lines} vs {max_lines}). Set it to {lines} so the real "
        f"measurement is what's pinned."
    )


#: A module this long needs a row in one of the three size ratchets.
_ROW_REQUIRED_AT_LINES = 4000


@pytest.mark.unit
def test_every_module_of_the_guard_size_has_a_row() -> None:
    """No tldw_chatbook module reaches 4,000 lines without a budget row."""
    rowed = set(_BUDGETS) | set(_SCREEN_BUDGETS) | set(_LIBRARY_BUDGETS)
    package = _REPO_ROOT / "tldw_chatbook"
    unbudgeted = sorted(
        rel
        for path in package.rglob("*.py")
        if (rel := path.relative_to(_REPO_ROOT).as_posix()) not in rowed
        and len(path.read_text(encoding="utf-8").splitlines()) >= _ROW_REQUIRED_AT_LINES
    )
    assert not unbudgeted, (
        f"Module(s) of {_ROW_REQUIRED_AT_LINES}+ lines with no size ratchet "
        f"row: {unbudgeted}. Add a row to _BUDGETS in "
        f"Tests/Architecture/test_module_size_ratchet.py pinned at the "
        f"measured size, or split the module below the line."
    )


#: TASK-1378.1: category comparisons in SettingsScreen (the if/elif chains
#: the panel registry replaces): SettingsCategoryId references inside a
#: comparison, `case` arms naming a category, and category ids compared as
#: strings ("network"). A category moved onto
#: `Settings_Modules/category_panels.py::CATEGORY_PANELS` removes its arms;
#: lower this when one moves, never raise it -- new category behaviour goes in
#: a registered panel. Base (dev 5ca7ec6a03): 245; Network 240; Speech's
#: save, revert, render and scope arms through its adapter 236; TASK-1378.2,
#: Providers & Models' save, revert, unsaved, render and scope arms 230, then
#: its every other arm through the panels' optional members (plus Speech's
#: unsaved count and Overview's share of the subscription poll) 202.
_SETTINGS_CATEGORY_COMPARISON_CEILING = 194


@lru_cache(maxsize=1)
def _settings_category_ids() -> frozenset[str]:
    """SettingsCategoryId's string values, read from its source."""
    tree = ast.parse(
        (_REPO_ROOT / "tldw_chatbook/state/settings_config_models.py").read_text()
    )
    enum = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "SettingsCategoryId"
    )
    return frozenset(
        stmt.value.value
        for stmt in enum.body
        if isinstance(stmt, ast.Assign)
        and isinstance(stmt.value, ast.Constant)
        and isinstance(stmt.value.value, str)
    )


def _count_category_comparisons(
    tree: ast.AST, *, member: str | None = None, value: str | None = None
) -> int:
    """Count category references in comparisons; ``member``/``value`` narrow
    it to one category (its enum member name and its string id)."""
    ids = _settings_category_ids() if value is None else {value}

    def names_a_category(node: ast.AST) -> bool:
        if isinstance(node, ast.Attribute):
            return (
                isinstance(node.value, ast.Name)
                and node.value.id == "SettingsCategoryId"
                and (member is None or node.attr == member)
            )
        return (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and node.value in ids
        )

    return sum(
        names_a_category(sub)
        for node in ast.walk(tree)
        if isinstance(node, (ast.Compare, ast.MatchValue))
        for sub in ast.walk(node)
    )


def _settings_category_comparisons() -> int:
    return _count_category_comparisons(
        ast.parse(
            (_REPO_ROOT / "tldw_chatbook/UI/Screens/settings_screen.py").read_text()
        )
    )


def test_category_comparison_count_sees_every_arm_shape() -> None:
    """An enum member in a comparison or a tuple, a `case` arm, and an id
    compared as a string all count (review M1: the last two did not)."""
    source = (
        "if c is SettingsCategoryId.NETWORK: pass\n"
        "if c in (SettingsCategoryId.HOOKS, SettingsCategoryId.THEME): pass\n"
        "if self.active_category == 'network': pass\n"
        "match c:\n"
        "    case SettingsCategoryId.NETWORK: pass\n"
        "    case 'hooks' | 'theme': pass\n"
        "if mode == 'off': pass\n"
    )
    assert _count_category_comparisons(ast.parse(source)) == 7


@pytest.mark.parametrize(
    ("member", "value"),
    [("NETWORK", "network"), ("PROVIDERS_MODELS", "providers-models")],
)
def test_categories_served_by_their_panels_have_no_comparison_left(
    member: str, value: str
) -> None:
    """Network (TASK-1378.1) and Providers & Models (TASK-1378.2) are served
    wholly by their registered panels: no comparison in settings_screen.py
    names either, as an enum member or as its string id."""
    assert value in _settings_category_ids()
    tree = ast.parse(
        (_REPO_ROOT / "tldw_chatbook/UI/Screens/settings_screen.py").read_text()
    )
    count = _count_category_comparisons(tree, member=member, value=value)
    assert count == 0, (
        f"settings_screen.py compares SettingsCategoryId.{member} {count} times; "
        "ask its panel in UI/Settings_Modules/category_panels.py instead."
    )


def test_settings_screen_category_comparisons_do_not_rise() -> None:
    count = _settings_category_comparisons()
    assert count <= _SETTINGS_CATEGORY_COMPARISON_CEILING, (
        f"settings_screen.py compares SettingsCategoryId {count} times "
        f"(ceiling {_SETTINGS_CATEGORY_COMPARISON_CEILING}). Serve the category "
        "from a registered panel in UI/Settings_Modules/category_panels.py "
        "instead of adding an arm; do not raise the ceiling."
    )
    assert _SETTINGS_CATEGORY_COMPARISON_CEILING - count <= 0, (
        f"Only {count} comparisons remain: lower the ceiling to {count}."
    )
