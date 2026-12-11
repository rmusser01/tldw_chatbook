# 097 — The four boot budgets are ratchets: they never rise

Date: 2026-08-28
Status: Accepted (owner decision, TASK-23029)
Source: `Docs/Design/2026-08-27-holistic-perf-review.md` (the structural
finding), TASK-23029.

## Context — the consumption history that forced this

Four guards budget what the app pays before and just after first paint. All
four were pinned on 2026-08-25 "just above reality". Two days later, the
2026-08-27 holistic review (dev `c6218918d1`) measured every one within 2–4%
of breach:

| guard | constant(s) | limit | 08-27 review | 08-28 (this ADR's base, `b5eaa9cf64`) |
|---|---|---|---|---|
| boot import weight (`Tests/Performance/test_app_import_weight.py`) | `MAX_TLDW_MODULE_COUNT` | 660 | 657 (headroom 3) | **666 — BREACHED** |
| `_ui_ready` census (`Tests/Performance/test_ui_ready_module_census.py`) | `MAX_TLDW_MODULES_AT_UI_READY` | 970 | ~950 | 963 (headroom 7) |
| boot CSS bytes (`Tests/Performance/test_boot_css_byte_budget.py`) | `MAX_BOOT_PARSED_CSS_BYTES` | 860,000 | 842,236 | 854,720 (headroom 5,280) |
| screen pre-import payload (`Tests/Performance/test_screen_preimport_payload_budget.py`) | `MAX_PASS_ADDED_MODULES` / `MAX_PASS_ADDED_LOC` / `MAX_SINGLE_ROUTE_ADDED_LOC` | 500 / 380,000 / 145,000 | 481 / 368,814 | 488 / 374,697 / 137,494 |

**The `limit` column above is as of adoption (2026-08-28) and is not
maintained in place.** `MAX_TLDW_MODULES_AT_UI_READY` has since moved to
**972**; every change to a limit is recorded in the exception ledger below,
which is the authoritative record. The other four limits are unchanged.

The import-weight breach in that last column was repaid by TASK-23112 (646,
headroom 14) — see "Standing breach at adoption" below. Measured on dev
`473e7c9298` at the same time, the other three read 968/970 (headroom **2**),
854,943/860,000 and 488/500 + 375,925/380,000 + 137,783/145,000: the `_ui_ready`
census consumed 5 of its 7 remaining modules in three commits, which is the same
consumption pattern this ADR was written about.

Three holistic reviews in six days (2026-08-22, 08-24, 08-27) each bought
headroom that ordinary merge traffic consumed within days. The sharpest
instance: the guards forbidding `Chat.trajectory_export` on the first-paint
path were written 2026-08-25 and breached within ~24 hours by a PR that
touched neither guard file (TASK-23020). A budget with 0.5% headroom converts
the next ordinary feature into a red build, which trains people to raise the
budget — and between the 08-27 review and this ADR's base, the import-weight
budget was in fact breached (see the ledger below).

## Decision

The constants named in the table above are **ratchets, not budgets: they
never rise.** When one of these guards fails, the legitimate responses are,
in order of preference:

1. **Defer the cost** — take the new import/CSS/payload off the guarded path
   (lazy import, facade, trimmed sheet), in the same PR that would have
   breached.
2. **Shed the cost elsewhere** — if the new cost genuinely must ride the
   guarded path, remove at least as much existing cost from the same path in
   the same PR.
3. **An explicit owner exception** — recorded as a row in the exception
   ledger below, in the same commit that changes the constant. This is loud
   and auditable by construction: a raised constant with no ledger row is a
   defect, and reviewers should reject the PR.

Raising a constant is **not** an option the failure message offers, and every
one of these guards' failure messages says so.

Not covered by this ADR (deliberately): the same files' hang tripwires and
slack catch-alls (`MAX_IMPORT_SECONDS`, `MAX_MODULE_COUNT`) and the
anti-vacuity floors (`MIN_BOOT_PARSED_CSS_BYTES`, the pre-import degeneracy
checks). Those exist to keep the measurements honest, not to price them.

## The tightening convention (re-establishing tension)

A ratchet only ratchets downward. When a PR materially reduces a measured
value — by more than the guard's standard slack below — that PR should also
**lower the constant to `measured + standard slack`**, so the freed headroom
is banked instead of silently re-consumed (the 08-22 → 08-27 history is
three cycles of exactly that silent re-consumption).

| guard | standard slack |
|---|---|
| boot import weight | 30 modules |
| `_ui_ready` census | 30 modules (warm boots wobble ±1) |
| boot CSS bytes | 25,000 bytes |
| pre-import payload | 20 modules / 15,000 LOC / 10,000 single-route LOC |

No automatic tightener is implemented; the per-PR headroom lines (below) make
the opportunity visible, and review applies the convention.

## Instrumentation that makes the policy livable

* **Breaches name the culprit.** Each guard diffs its measurement against a
  pinned snapshot in `Tests/Performance/boot_budget_snapshots/` and prints
  directional `+`/`-` lists (module names, CSS segments, pre-import routes)
  in the failure message — the trace that used to take an import tracer and
  an hour is now the assertion output.
* **Headroom is visible before the breach.** On PASS, each guard emits one
  stable line (e.g. `boot-import-weight: 650/660 modules (headroom 10)`),
  printed and raised as a `UserWarning` so it appears in pytest's warnings
  summary in CI logs.
* **Snapshots are deliberate.** They are written ONLY by
  `.venv/bin/python scripts/update_boot_budget_snapshots.py` (optionally
  `--only import-weight|ui-ready|css|preimport|first-send`); the guards never write
  them. The script refuses to pin an over-budget measurement (that would
  hide the culprits behind a blessed baseline) unless `--force` is passed to
  capture breach evidence.

## Exception ledger (append-only)

Every raise of a ratchet constant requires a row here, added in the same
commit, with the owner's explicit sign-off recorded in the PR.

| date | guard | constant | old → new | named cause | owner sign-off |
|---|---|---|---|---|---|
| 2026-08-29 | `_ui_ready` census | `MAX_TLDW_MODULES_AT_UI_READY` | 970 → 972 | `tls_trust` | Owner commit `6fac5dbf95`, "perf: raise ui-ready census ratchet 970->972 for tls_trust (PR #2223, ADR-097 deliberate refresh)" |
| 2026-09-12 | `_ui_ready` census | `MAX_TLDW_MODULES_AT_UI_READY` | 973 → 975 | agent provider routing (`Agents.agent_routing` + `Chat.sampling_params`, pure modules on the already-resident AgentService import path) | Owner directive on PR #2651 ("address all issues... approved for all of it"); commit "perf: raise ui-ready census ratchet 973->975 for agent provider routing (PR #2651, ADR-097 exception)" |
| 2026-09-14 | boot import weight | `MAX_TLDW_MODULE_COUNT` | 660 → 686 | Python backup startup admission/activation: dev `4631b60f8d` measured 643 modules; PR #2642 `9e5914fca1` measured 669 (+26). Preserves dev's existing headroom. | Owner answered "approved" to the explicit 660→686 and 975→1022 exception request in the PR #2642 work session (TASK-32562). Timing limits and backup safety checks remain unchanged. |
| 2026-09-14 | `_ui_ready` census | `MAX_TLDW_MODULES_AT_UI_READY` | 975 → 1022 | Python backup startup admission/activation and registered storage participants: same-probe dev/current warm boot measured 975/1022 (+47). Preserves dev's existing headroom. | Same explicit owner approval for PR #2642 (TASK-32562); optional recovery UI/archive services remain deferred. |
| 2026-09-26 | `_ui_ready` census | `MAX_TLDW_MODULES_AT_UI_READY` | 1031 → 1032 | `provider_registry` (ADR-179 identity + preset records; stdlib-only leaf that `config.py` imports at module scope for `CLOUD_PROVIDER_CONFIG_KEYS`). Same-probe measurement: `origin/dev` 1031, PR #2828 1032; the PR's other new resident, `LLM_Calls.hosted_provider_engine`, was deferred off the path in the same PR rather than budgeted. | Owner chose "Approve exception" when asked explicitly for the 1031→1032 raise in the PR #2828 work session; commit "perf: raise ui-ready census ratchet 1031->1032 for provider_registry (PR #2828, ADR-097 exception)" |
| 2026-09-28 | screen pre-import payload | `MAX_PASS_ADDED_MODULES` / `MAX_PASS_ADDED_LOC` / `MAX_SINGLE_ROUTE_ADDED_LOC` | 500 → 556 / 378,740 → 425,347 / 123,319 → 135,111 | Not one cause: the guard was never in `perf-guard.yml`, so ordinary merges took it red unseen (`9cd9aad65f`: 554 modules, 410,347 LOC, library 125,111 LOC; the audit read 554 / 409,566 at dev `840ed2ca58`; the refreshed snapshot names the routes). Modules pinned at the measurement, LOC at measurement + standard slack, so the guard can run as a PR gate. Paydown owned by TASK-33276 (PERF-17), which lowers all three again. | Directed by the 2026-09-27 perf audit plan (TASK-33260 AC#2: "re-pinned at the measured value with a follow-up task named in the pin"); Owner approved the re-pin in the PR #2888 work session on 2026-09-29 ("2888 approved"), then approved 556 over 554 the same day after the rebase onto dev 6423c4fbd1 measured 556: dev had added `Widgets.Settings_Widgets` and `speech_tts_panel_types` to the Settings route after the first measurement. |
| 2026-09-30 | screen pre-import payload; Console visit storage census | `MAX_PASS_ADDED_MODULES`; `MAX_VISIT_STORAGE_UNITS` (config / storage admissions, os.open calls) | 556 → 557; 39 / 112 / 35,351 → 43 / 134 / 44,712 | PR #2922 (Console hooks) merged to dev before PERF-01's guards could: `settings_screen` imports `settings_hooks` at module level (Settings route 45 → 46 modules), and every Console visit refreshes hook-permission state from disk (four runs at dev `75c06af39a`: 43 config; 127-133 storage, pinned max + 1; 42,830-44,712 opens). Paydown owned by TASK-33642, which lowers all of them again. | Owner chose "re-pin now, fix after" in the PR #2888 work session on 2026-09-30, so the guards land and gate dev from here on. |
| 2026-10-03 | screen pre-import payload; Console visit storage census | `MAX_PASS_ADDED_MODULES`; `MAX_VISIT_STORAGE_UNITS` (config / storage admissions, os.open calls) | 557 → 556; 43 / 134 / 44,712 → 39 / 112 / 35,351 | Paydown of the 2026-09-30 row (TASK-33642): `settings_hooks` is imported only when the Hooks category opens, and a Console visit reuses the hook-permission snapshot while the config file, the permission store and the in-memory sealing state are unchanged. Same-probe census, macOS: visit 8 / 56 / 9 / ~2,160 (dev `2612fc56b2`: 8 / 59–60 / 8–9 / ~2,530); Settings pre-import back within 556. | A lowering needs no sign-off; it meets the condition attached to the owner's 2026-09-30 approval. |
| 2026-10-03 | screen pre-import payload | `MAX_PASS_ADDED_MODULES` | 556 → 557 | Roleplay frame B0 (TASK-33910.1), the shared adaptive-pane-shell ADR (ADR-212): new shared module `tldw_chatbook.Widgets.adaptive_pane_shell`, imported at module scope by `Widgets/Library/library_adaptive_reader_shell.py` (thin subclasses) and `Widgets/Library/library_rail.py` (re-exported input), so the Library route adds it. Same-session paired arms (base `f87153b799`): pass 556 modules / 411,958 LOC -> 557 / 412,492; library route 176 / 125,112 -> 177 / 125,646. Defer is impossible (a base class and a re-export cannot be lazy); nothing can be shed in B0 (`library_emergency_return.py` is reserved for the post-#2862 shed, which pays this back, R17). | Owner, verbatim: "Owner sign-off (2026-10-02, via the controller's question in the Claude Code session): Question: "B0 adds one module (tldw_chatbook.Widgets.adaptive_pane_shell) to the startup import census, plus about +540 lines on the Library route. Deferring it isn't possible, because the Library subclasses it at import time, and the planned offset (folding library_emergency_return.py in) waits for PR #2862. May I raise exactly the ADR-097 limits B0 exceeds, to the values measured on paired arms, with one ledger row quoting them, as long as growth stays within +1 module and +1,000 lines? Anything beyond that comes back to you." Owner answer: "Yes, within those bounds (Rec.)" — Approve raising exactly the exceeded limits (today: MAX_PASS_ADDED_MODULES 557 → 558; if #2862 lands first, the line-count limit instead), with an ADR-097 ledger row quoting the measured numbers." |
| 2026-10-04 | screen pre-import payload | `MAX_PASS_ADDED_MODULES` | 557 → 558 | Roleplay frame B1 (TASK-33910.2): new pure module `tldw_chatbook.UI.Persona_Modules.roleplay_frame_state` (the header state, spec section 5.11), imported at module scope by `UI/Screens/personas_screen.py`, so the Roleplay (`ccp`) route adds it. Same-session paired arms (base `70d5e29954`): pass 557 modules / 417,438 LOC -> 558 / 417,832; ccp route 62 / 54,854 -> 63 / 55,248. Defer was ruled out by the owner (spec Q10: a lazy import moves the cost onto the first Ctrl+4); nothing on the Roleplay route folds into it in B1. | Owner, 2026-10-04, asked whether the expanded limits also cover B1's one new module (`roleplay_frame_state`); answer, verbatim: "Expand it (Rec.)" |
| 2026-10-20 | screen pre-import payload (first-send warm-up) | `MAX_FIRST_SEND_WARMUP_ADDED_MODULES` (new row) | — → 94 | Not a raise. Since TASK-33620.15.5 the pass also imports the Console's first-send modules (`Chat/console_first_send_modules.py`) on its daemon thread, after the last screen route (TASK-33620.15.14), and the route walk never counted them (TASK-33620.15.13). Measured from the same start as the route walk (app + chat), then the list in order: 94 modules / 61,281 LOC at dev `2d071d6d71` plus the list (re-pinned 2026-10-22 on dev `7700c63a68`, unchanged on `e2cffbed60`: still 94 modules, 61,609 LOC because dev grew `local_tool_provider`; LOC is informational, the count is the row). That is an upper bound on what the warm-up adds: once the routes have run, the modules they already imported cost it nothing. Pinned exactly, no slack; no LOC row, because a LOC pin with no slack would fail any edit adding a line to one of these Console modules. The same test fails if the warm-up newly imports a `HEAVY_MODULES` dependency. Snapshot `first_send_warmup.json` (`--only first-send`). | Owner decision "Measure, then merge" (2026-10-20, relayed in the TASK-33620.15.5 work session): count the warm-up's modules; never raise an existing limit; a genuinely new budget row carries a dated owner-decision comment. |
| 2026-10-26 | screen pre-import payload | `MAX_PASS_ADDED_LOC` | 425,347 → 426,199 | TASK-34000.28 / TASK-34000.40 (polish-1a Task 5): the Notes filter's Down/Enter fast path with the ruling T5-a hand-off, the one-hop `‹ <title>` link-back control, the shared typing-field footer transform applied to the Notes tiers, and the kept filter draft, plus its fix round 1 (ruling T5-b's withheld "after esc:" keys, the withdrawable Down hand-off, the emptied-box landing, `link_origin` cleared on every plain open) -- straightforward code in modules the Library route already pre-imports (`UI/Screens/library_screen.py` +212, `Widgets/Library/library_notes_canvas.py` +67, `UI/Library_Modules/library_notes_state.py` +7, `Widgets/Library/library_rail.py` +5); no new module and no module-level import. Same-session paired arms (base `5e746fe393`, a scratch export, vs head): pass 558 modules / 425,345 LOC -> 558 / 425,636; library route 177 / 131,482 -> 177 / 131,773, under `MAX_SINGLE_ROUTE_ADDED_LOC` (135,111). `MAX_PASS_ADDED_MODULES` and `MAX_TLDW_MODULES_AT_UI_READY` (1030/1031) unchanged. Not moved out of the pre-imported modules to fit (owner rule "expand limits, don't contort code"; controller ruling T5-adr097); the paydown stays with TASK-33276. Re-measured after the rebase onto dev `38623632e9` and Task 5 fix round 2 (every input the screen sees withdraws the Down hand-off; an empty box's Down lands on the tree's first row -- `library_screen.py` only): same-session paired arms, an `origin/dev` `38623632e9` export vs head: dev 558 modules / 424,643 LOC -> head 558 / 425,752, so the branch's whole delta over dev is +1,109 LOC (polish-1a Tasks 1-5 together); library route 177 / 130,690 -> 177 / 131,799, under 135,111; ui-ready 1030/1031 unchanged. Re-measured after the batch's final review round (TASK-34000.31 I-2's provenance rule and M-11's 64 KiB block cap in `Notes/note_import_parsers.py` +36, M-10's picker focus withdraw in `Widgets/Library/library_note_folder_dialog.py` +9, M-4's vault-off copy in `Library/library_note_import_state.py` +3, M-2's class default in `UI/Screens/library_screen.py` +2 -- all modules the Library route already pre-imports; no new module and no module-level import): same-session paired arms, an `origin/dev` `38623632e9` export vs head: dev 558 modules / 424,643 LOC -> head 558 / 425,802, so the branch's whole delta over dev is +1,159 LOC (polish-1a Tasks 1-5 and the final round); library route 177 / 130,690 -> 177 / 131,849, under 135,111; ui-ready 1030/1031 unchanged. Re-measured after PR #3259 CI fix round 1 (Back's pending row hand-off withdrawn by the user's own input, and the T5-a Down landing focusing the painted result at once, in `UI/Screens/library_screen.py` +29 -- a module the Library route already pre-imports; no new module and no module-level import): same-session paired arms, an `origin/dev` `38623632e9` export vs head: dev 558 modules / 424,643 LOC -> head 558 / 425,831, so the branch's whole delta over dev is +1,188 LOC; library route 177 / 130,690 -> 177 / 131,878, under 135,111; ui-ready 1030/1031 unchanged. Re-measured after the rebase onto dev `38c9d2edcf` (2026-10-29; no code change, only dev's own growth under its unchanged limit): same-session paired arms, an `origin/dev` `38c9d2edcf` export vs head: dev 558 modules / 425,011 LOC -> head 558 / 426,199, so the branch's whole delta over dev is still +1,188 LOC; library route 177 / 131,297 -> 177 / 132,485, under 135,111. The constant is set to the measured 426,199. | Owner, verbatim (2026-10-29, via the controller's question in the Claude Code session): Question: "Startup budget (ADR-097): PR #3259 (polish-1a) raises the startup budget to 425,831, which is 1,188 over dev. Approve that, or tell me to cut it back first." Owner answer: "1 approved". The approval is recorded as covering the PR's +1,188 LOC over dev; after the rebase that delta lands at 426,199 because dev itself grew 368 LOC within its own 425,347 limit. |
| 2026-10-29 | screen pre-import payload | `MAX_PASS_ADDED_LOC` | 425,347 → 440,410 | Roleplay frame B2b (TASK-33910.4): the one-row items toolbar, the New chooser, the one Import picker and the search-aware empty states. Paired arms (base `38c9d2edcf`, both measured 2026-10-29 with the isolated profile): pass 558 modules / 425,011 LOC -> 558 / 425,410 (+399) at B2b's Task 5, its first commit over the ceiling (dev's own growth to `38c9d2edcf` moved the first breach from the plan's Task 10 to Task 5, so the re-pin lands there: controller ruling, 2026-10-29); Roleplay (`ccp`) route 66 / 57,676 -> 66 / 58,076, Settings 63 / 82,444 -> 63 / 82,443. The growth is glue in already-resident modules (`personas_screen`, `roleplay_frame_state`, `roleplay_list_window_state`, `personas_inspector_pane`; `personas_library_pane` and `enhanced_file_picker` shrink); B2b's two new modules (`roleplay_import_sniff`, `roleplay_choice_modal`) are imported lazily from workers, so modules stay +0. Pinned at the measurement plus ADR-097's standard 15,000-line slack, as the TASK-33260 re-pins did; the rest of the slice (the plan projects about +780 more lines) stays inside it. | Owner decision D6, 2026-10-26 (AskUserQuestion answer recorded verbatim in the B2b evidence): "Pre-authorise LOC (Rec.)" = if the final measurement breaches, re-pin the LOC ceiling to the measured head value with a dated owner-decision comment and an ADR-097 ledger row; a new pre-imported module is still a STOP. Owner decision D6a, 2026-10-29 (plan review, recorded verbatim the same way): "Pin + 15,000 slack (Rec.)" = pin MAX_PASS_ADDED_LOC at the measured head value plus 15,000 (ADR-097's TASK-33260 convention); modules stay pinned at 558, a new pre-imported module is still a STOP. |
| 2026-11-01 | `_ui_ready` census, PR #3331 backlog clearance only | `MAX_TLDW_MODULES_AT_UI_READY` | 1031 → 1031 (unchanged; measured 1034, numeric result WAIVED) | Current integration at d9d130c57e completed both headless boots and required-members checks; observed residency exceeds the retained limit by 3. Attribution to this PR is unproven; the old diagnostic snapshot delta is not a current-base delta. No snapshot rewrite, residency-budget increase, source/authority relaxation, or new performance qualification. | User authorization, verbatim: "Ignore size limits" for this backlog clearance; coordinator ruling 2026-11-01 explicitly applies it only to this numeric residency failure. This row records a scoped owner exception, not a passing check or future permanent increase. Content-free receipt: `.superpowers/sdd/2026-11-01-pr3331-backlog-integration/green-main-receipt.json`. |
| 2026-11-05 | app import weight | `MAX_TLDW_MODULE_COUNT` | 686 → 688 | TASK-38765: two arch/p2 extractions merged while Perf Guard's latency step failed first and skipped this step. `DB.store_errors` (#3359, 19 lines of exception bases the four stores derive from, needed at class definition) and `Chat.console_capture_policy` (#3375, moved out of the resident `config.py`). Measured 687 at dev `447628d08b`. No new code on the path. | Owner size waiver 2026-10-31, applied to TASK-38765 by the coordinator 2026-11-05 |
| 2026-11-05 | `_ui_ready` census | `MAX_TLDW_MODULES_AT_UI_READY` | 1031 → 1037 | TASK-38765: five arch/p2 extractions, each split out of an already-resident module. `DB.store_errors` (#3359), `Chat.approval_formatting` (#3362, from `chat_approval_card`), `Chat.console_inspector_state` (#3363, from `console_inspector_section`), and `Chat.console_capture_policy` and `Canvas.config_policy` (#3375, from `config.py`). Measured 1036 at dev `447628d08b`; the limit is measured + the documented ±1 warm-boot wobble, as TASK-32856 and PR #2223 pinned. | Owner size waiver 2026-10-31, applied to TASK-38765 by the coordinator 2026-11-05 |
| 2026-11-05 | screen pre-import payload | `MAX_PASS_ADDED_LOC` | 426,199 → 426,512 | TASK-38765: a LOC-only re-pin at the measurement, with modules 557 of 558. The growth is #3368 +4, #3369 +21 and #3375 +316. In #3375, `Canvas.config_policy` (312 lines) moved out of `config.py`, which the census counts as baseline, into a module `settings_screen` imports. | Owner size waiver 2026-10-31, applied to TASK-38765 by the coordinator 2026-11-05 |
| 2026-11-06 | `_ui_ready` census | `MAX_TLDW_MODULES_AT_UI_READY` | 1037 → 1038 | TASK-38951 (review fold-in): the Console control bar's compact provider and model Selects are now `PruneSafeSelect`, because a runtime identity flip removes the cached ChatScreen and a quit can prune a new one mid-compose. So `Widgets.prune_safe_select`, a stock `Select` subclass, is resident at ready. Measured 1037 alone (base e8eeae7db9: 1036). The bootbudget step measured 1038 when `DB.character_conversation_search` also loaded before ready, which is the documented +/-1 wobble. Limit = measured + 1, as the 2026-11-05 row set it. | Owner size waiver 2026-10-31, applied by the round-10 follow-up brief. |
| 2026-11-06 | screen pre-import payload | `MAX_PASS_ADDED_LOC` | 426,467 → 426,575 | TASK-39040 (PR #3426), rebased on dev `8b762b52fa`: paired arms measured dev 426,467 (headroom 0) → head 426,575, +108, a LOC-only re-pin at the measurement, modules 556 of 558, no new pre-imported module. The growth is in two already-resident modules: `TTS/audio_player.py` (the `HANDED_OFF` state and `HAND_OFF_RETENTION_SECONDS`) and `UI/Speech/speech_playback_mixin.py` (a clip handed to the default app is kept for the bound instead of deleted on Stop, and its progress polling ends). | Owner decision 2026-11-05, "Re-pin per PR (Rec.)" |
| 2026-11-12 | `_ui_ready` census | `MAX_TLDW_MODULES_AT_UI_READY` | 1039 → 1040 | Round-13 restack onto dev `e0186fa10a`: dev's own merges added `Agents.execution_capacity`, `Agents.ordinary_tree`, `Agents.workflow_task_scope`, `Chat.console_ordinary_tree` and `Workspaces.worktree_activity` (sheds: `Chat.console_compaction_hooks`, `DB.private_sqlite_files`, `Widgets.Console.console_library_search_modal`, `Widgets.Console.console_rag_settings_modal`). Dev itself measures 1040; limit = measured. | Owner size waiver, applied by the round-13 restack brief. |
| 2026-11-07 | `_ui_ready` census | `MAX_TLDW_MODULES_AT_UI_READY` | 1038 → 1039 | TASK-38987 (fb610006fe, merged with PR #3487 on 2026-11-10): the shared switch-interval owner `Utils.switch_interval` (ref-counted scopes for config writes and Console preparation reads) is imported on first use, and a config write or preparation read runs before ready, so it is resident at ready; it stays off the app-import path (687/688). Limit = the 1038 measured + the documented +/-1 wobble. Row added retroactively on 2026-11-12 (round-13 closeout): the raise merged without one. | Owner size waiver 2026-10-31, applied by the round-12 follow-up brief. |
| 2026-11-18 | screen pre-import payload (first-send warm-up) | `MAX_FIRST_SEND_WARMUP_ADDED_MODULES` | 94 → 90 (lowered; census 90, live warm-up 78 against 77 accepted) | TASK-41533, after #3627 (TASK-41800). The census went 5 over: TASK-41319 moved `Chat.console_ordinary_tree`, `Agents.ordinary_tree`, `Agents.execution_capacity` and `Workspaces.worktree_activity` from boot into the warm-up, and the collision added `RAG_Search.scope_evidence`'s slot. #3627 (e5f0484644) removed five modules from the census only, 99 → 94: `app_served`, `Canvas.compilation`, `Canvas.profiles`, `Canvas.runtime_assets` and `Workspaces.worktree_activity`. A booted Console already holds all five. #3533 (395d2e8b91, 59365c0a36) then removed four, 94 → 90: it unlisted `served_relay_publisher`, which a native warm-up no longer loads, and `Guardian.settings`, which startup already holds, and each took its package (`Web_Server`, `Guardian`) out of the census; it reads 90 on dev 8be7babc14. TASK-41533 also unlisted `textual_serve` (third-party) and lowers the limit 94 → 90 under the tightening convention. The row was pinned exactly with no slack, so its freed headroom is banked rather than silently re-consumed. Live, the warm-up loads 78 modules (3 of 3 runs on this branch and on dev 8be7babc14; 80 on ffdf0c5472, which is dev d0486978dd plus round-16 waves 1 and 2 without TASK-41533), against 77 at the last in-budget trees, a94c4aec67 and 5d1fc43130 (warm boot, 3 s settle, route walk, then the list). The +1 is the last-slot collision: #3471 listed `RAG_Search.scope_evidence` and #3446 listed `Agents.agent_lesson_promotion`, and each passed alone. It still exists after #3627. It ends when #3571 unlists `scope_evidence`: re-measure then, lower the limit to 89, and the owner's "Accept until #3571" closes. | Owner ruling 2026-11-18, "Accept until #3571", relayed by the round-16 coordinator for TASK-41533. |
| 2026-11-21 | screen pre-import payload (first-send warm-up) | `MAX_FIRST_SEND_WARMUP_ADDED_MODULES` | 90 → 224 (raised) | TASK-40608. Measured on the Windows project-chat journey with the screen routes and the whole list already loaded: the first message still imported 102 application modules plus `sniffio`, `anyio` and `cryptography` inside the send (about 0.5-0.7 s of imports): the remote-binding status read (`Tools.remote_*`, 133 ms), the personal-context service (110 ms), trace capture (about 100 ms), the plugin service (65 ms), the project-index service and the agent's local tool dispatch. They are now the last block of `Chat/console_first_send_modules.py`, third-party packages first, then the modules in reverse start order. The census, counted from app + chat, reads 224: the 105 new entries bring 134 modules there because it starts before the screen routes; live the block adds the 102 application modules it lists. Start-up to first paint is unchanged (the pass runs after UI-ready, paced and parked as before); the pass itself has about 0.5-0.7 s more work. The journey that measured it cannot show the gain: the pass is off under pytest. The row stays pinned exactly, no slack, and the 2026-10-31 refusal still stands for anything outside this block. Snapshot `first_send_warmup.json` refreshed (`--only first-send`). | Owner decision 2026-11-21, "Warm up after UI ready", given in the TASK-40608 work session in answer to: "The first message of a session loads modules and builds the personal-context service on first use ... ADR-097's warm-up budget was declined on 2026-10-31. May this load in the background right after the UI is ready?" |
| 2026-11-22 | `_ui_ready` census | `MAX_TLDW_MODULES_AT_UI_READY` | 1040 → 1042 | TASK-40608: two new modules are resident at ready. `Backup_Recovery.held_connections` keeps the Console stores' SQLite connections open between operations on Windows; `Backup_Recovery.participants` binds it when a store first takes a connection, which is before ready. `Utils.textual_dispatch_fastpath` (cached handler lookup and callback arity for Textual's message pump) is imported and installed at start (since 2026-11-27 when the app object is created, not at `import tldw_chatbook.app`, and since 2026-11-28 through `textual_css_fastpath.install_dispatch_fastpath_guarded`, which `TldwCli.__init__` calls: on dev c0a999302f the app-import row reads 687 of 688, and a module-level import made it 688 on Linux CI and on Windows). Neither can be deferred past ready: both act on work that happens before it. The alternative offered was to fold each into an existing module, which keeps the count and hides the code. Measured 1042 on Windows (dev measures 1040); limit = measured, no slack there. Linux CI read 1041 on 2026-11-27 (`Utils.windows_files` is absent there), so the limit has one of slack on Linux. Snapshot `ui_ready_modules.txt` refreshed (`--only ui-ready`): it was pinned at 1038 and now also lists `DB.character_conversation_search` and `Utils.windows_files`, which dev already loads; the refresh also picked up dev's own drift (`Chat.console_action_capture` added, `Backup_Recovery.service_storage` gone). The fast path replaces three Textual internals: the handler lookup, the callback arity count and `Widget._check_refresh`. | Owner decision 2026-11-22, "Go with your recommendations on all three", given in the TASK-40608 work session in answer to: "Module count at UI-ready, 1,042 against 1,040: raise the limit by 2 with a ledger entry (my recommendation), or fold the two new modules into existing ones." |
| 2026-11-27 | screen pre-import payload (first-send warm-up) | `MAX_FIRST_SEND_WARMUP_ADDED_MODULES` | 224 → 203 (lowered) | TASK-40608, on rebasing its branch onto dev c0a999302f. Not a raise. TASK-33620.15.57 (ADR-198, 2026-11-06 amendment) had since made the warm-up's closing re-freeze book everything it imported as runtime growth, which must stay under the compaction floor of 50,000 objects (`test_the_warm_ups_end_freezes_its_modules_below_the_compaction_floor`). dev's own list books 31,654; with the whole 2026-11-21 project-chat block it booked 53,988. Twenty-one entries left the block: the plugin services (eleven entries: `Plugins`, its nine service modules and `Plugins.host_references`), trace capture (four `Chat.console_trace_*` and two `Chat.console_voice_trace_*` modules), `Skills_Interop.skill_script_runner`, the profile tool provider and `anyio`/`sniffio`, chosen because they cost the most objects per second of import. 84 of the 105 entries remain. The first project message imports them itself (about 0.2 s there, measured alone); the two slow imports stay listed (`Personal_Context.recovery` 0.57 s, `Tools.remote_binding_status` 0.13 s; each imported alone, which is not the measurement of the 2026-11-21 row, where the personal-context service took 110 ms inside a send that had most of its imports loaded). The warm-up now books about 44,300 objects (44,271, 44,322 and 44,305 in three measurements) and the census reads 203, pinned exactly. | Not a raise: lowered under the tightening convention on the branch's own rebase; no owner sign-off needed. |
| 2026-12-07 | screen pre-import payload (first-send warm-up) | `MAX_FIRST_SEND_WARMUP_ADDED_MODULES` | 203 → 202 (lowered) | TASK-41037 / PR #3571: unlisted `tldw_chatbook.RAG_Search.scope_evidence` from `FIRST_SEND_MODULES`, moved `RequestScopeSession`/`request_scope_session_for` into `Chat/rag_scope.py`, and offloaded cold `scope_evidence` import to a worker thread. Closes the 2026-11-18 "Accept until #3571" collision note; snapshot `first_send_warmup.json` refreshed (`--only first-send`). | Not a raise: lowered under the tightening convention; closes the 2026-11-18 temporary acceptance. |
| 2026-11-05 | screen pre-import payload | `MAX_PASS_ADDED_LOC` | 427,830 (unchanged) | TASK-34000.29 / TASK-34000.40 / TASK-34000.82 (polish-1b, built on polish-1a, whose signed +1,188 merged as PR #3259): the Notes editor feedback and focus-return rules (Task 6, +123 LOC); select mode's one count, Space and the Actions… bulk Move/keyword seams (Task 7, +526); Recently deleted's exact total, pager and paged reload (Task 8a, +240); one Ctrl+S rule across the six Library editors with its footer chip (Task 9, +406); Escape leaving a running import and F1 reading the painted footer (Task 10, +52); Delete forever behind a confirm, with the purge's refusals, liveness-filtered semantic search and the Trash settling rules (Task 8b, +199); the final review's fix wave (the Sync v2 send-time existence check, one mutation release, the fenced-`x` focus owe, +27); and the re-review's residuals (a Restore refused under an import says "Restore waits…" and keeps its row, +2). Each step was measured with same-session paired arms against its own task base (the per-commit `#:` lines in `Tests/Performance/test_screen_preimport_payload_budget.py` carry each base sha). The counted code sits in modules the Library route already pre-imports: `UI/Screens/library_screen.py`, `Widgets/Library/library_notes_canvas.py`, the Notes state/constant modules, and `UI/Library_Modules/library_media_controller.py` (and, before the rebase, `Widgets/Library/library_note_folder_dialog.py`). `UI/Library_Modules/library_notes_controller.py`, where much of polish-1b's Notes code lives, is imported lazily inside `library_screen.py` and is outside the walk, so its growth is not in this number (it is held by its own size row). There is no new module and no module-level import; RAG modules import lazily inside the purge worker. Before the rebase, the stack measured +1,575 LOC over polish-1a's head (425,831 → 427,406 on dev `38623632e9`). Re-measured after the rebase onto dev `29592ecc9b` (polish-1a merged): same-session paired arms, an `origin/dev` `29592ecc9b` export vs head: dev 557 modules / 426,512 LOC → head 557 / 428,054 (+1,542), then 428,061 (+1,549) after the PR #3423 review fixes, whose +7 is m-6's read-only Ctrl+S refusal in `UI/Screens/library_screen.py`; library route 132,480 → 134,022, then 134,029, under `MAX_SINGLE_ROUTE_ADDED_LOC` (135,111). The +1,542 is the same +1,575 less `Widgets/Library/library_note_folder_dialog.py`'s +33: dev `ab43a0303b` made the Library screen's import of that module lazy, so it left the pre-import walk; every changed module's line delta is otherwise identical before and after the rebase. `MAX_PASS_ADDED_MODULES` 558 is unchanged (557 on both arms). ui-ready reads 1037 of 1037 (1036 at the review-fix re-measure), first-send 93 of 94 and boot import 687 of 688 on BOTH arms, and none of them moves. Nothing was moved out of the pre-imported modules to fit (owner rule "expand limits, don't contort code"); the paydown stays with TASK-33276. Re-measured 2026-11-06 after the second rebase, onto dev `2684e5453f`, with the PR #3423 re-review fix (Notes controller only, outside the walk): same-session paired arms, a `git archive 2684e5453f` export vs head: dev 556 modules / 426,388 LOC → head 556 / 427,937 (+1,549, the same delta as on dev `29592ecc9b`); library route 132,530 → 134,079 of 135,111; modules 556 of 558, first-send 93 of 94 and boot import 687 of 688 on both arms, and ui-ready 1037-1038 of 1038 on both arms across two paired runs (the documented ±1 wobble). Re-measured 2026-11-19 after the eighth rebase, onto dev `a6df4d8d48` (which keeps the PR #3361 constant 427,830 while dev itself now measures 423,403: TASK-36952.3 moved the Media bodies out of `UI/Screens/library_screen.py` into the lazily imported `UI/Library_Modules/library_media_controller.py`, off the walk), with polish-1b's Task 9 lines in those bodies ported to the controller: same-session paired arms, a `git archive a6df4d8d48` export vs head: 558 / 423,403 → 558 / 424,932, +1,529 (rebase 7's +1,548 less the 19 ported lines, which left the walk with the bodies), which fits under dev's own constant 427,830 (2,898 LOC to spare), so the constant is not changed: the approval permits polish-1b's +1,549 over dev, and lowering dev's constant to dev's measured size + 1,549 (424,952) would take away headroom other open PRs may already use; library route 127,195 → 128,724 of 135,111. | Owner, verbatim (2026-11-06, via the controller's question in the Claude Code session): Question: "Startup budget (ADR-097): PR #3423 (polish-1b) adds +1,549 lines over dev to the code loaded at startup, measured against dev 29592ecc9b (426,512 → 428,061). The Library screen's startup imports then sit at 134,022 against their 135,111 cap, leaving about 1,100 lines. As with polish-1a, the limit would follow dev's own growth whenever I rebase, while the PR's own +1,549 stays fixed. Approve?" Owner answer: "Approve +1,549 (Rec.)". The approval covers the PR's +1,549 LOC over dev; the constant is dev's measured size + 1,549 at each rebase, raised only when that exceeds dev's own constant (rebase 8, 2026-11-19: it does not). |
| 2026-12-10 | `_ui_ready` census | `MAX_TLDW_MODULES_AT_UI_READY` | 1041 → 1042 | TASK-45800. PR #3919 (f52ab740b3, commit 3b739eda72, "Reuse idle agent workers and retain exact trace and SQLite ownership") made `Agents.tool_workers` and `Chat.console_model_workers` resident at ready: `ConsoleAgentBridge.__init__`, which the Console mount runs, builds the runtime's persistent `ModelWorkers` and `DaemonToolWorkers` pools. Perf Guard on dev read 1040 of 1041 at 4cf7d4dd0b and 1042 on all 24 dev pushes from f52ab740b3 through a891ce4427. Before that, between TASK-41048's lowering to 1041 and #3919, dev used up its headroom: `TTS.local_speech` (#4000), `Utils.path_programs` (#3834), `Provider_Contract.provider_setup_facts` shed (#3572); `Agents.execution_capacity` was already resident on Linux (1039 at 330dc068b3) but missing from the macOS-pinned snapshot. #4035 adds no resident (macOS census identical at dd2ef076d9 and after it). Deferring the two pools means building them lazily and thread-safely in an owner whose close and fence paths #3919 designed around eager construction. That is a lifetime change, not a small fix, so the limit is set to the Linux CI measurement, with no slack. Snapshot `ui_ready_modules.txt` refreshed (`--only ui-ready`). | Owner sign-off 2026-12-10, given in the coordinator's Claude Code session for TASK-45800: asked to raise 1041 → 1042 (#3919) and the two #3513 module ratchets by 1 each if no small cut was found, the owner chose "Approve all three" (no cut was found; TASK-45800 notes). Question and answer are quoted in the PR body |
| 2026-12-10 | screen pre-import payload | `MAX_PASS_ADDED_MODULES` | 558 → 559 | TASK-45800. PR #3513 (merge 7a7211c807, commit 729a512a21, "feat(local-files): add folder-bound semantic project indexing and Local Files search") registers the new `local_files` screen route. The pre-importer walks every registered route, and that route adds exactly one module, `UI.Screens.local_files_screen` (794 lines; its imports are already resident). Linux Perf Guard read 558 of 558 at 34d40417b5 and 559 on every dev push from 7a7211c807 through a891ce4427. macOS same-probe measurement: 558 before #3513, 559 after it and on dev 2fc70869d4 (#4035 swapped `TTS.audio_player` for `UI.file_output_attempt`, net 0). `MAX_PASS_ADDED_LOC` is unchanged (426,133 of 427,830). Paydown rejected: there is no per-route opt-out from the pre-import walk, and adding one would change the pre-importer's policy (a cold first visit) for one new screen. The route pulls in nothing else that could be shed. Snapshot `preimport_payload.json` refreshed (`--only preimport`). | Owner sign-off 2026-12-10, given in the coordinator's Claude Code session for TASK-45800: asked to raise 1041 → 1042 (#3919) and the two #3513 module ratchets by 1 each if no small cut was found, the owner chose "Approve all three" (no cut was found; TASK-45800 notes). Question and answer are quoted in the PR body |
| 2026-12-10 | screen pre-import payload (first-send warm-up) | `MAX_FIRST_SEND_WARMUP_ADDED_MODULES` | 202 → 203 | TASK-45800. PR #3513 (merge 7a7211c807, commit 729a512a21) made the listed entry `Workspaces.project_index.runtime` load two new modules at module scope: `DB.project_index_allocation` (via `DB/Workspace_Project_Index_DB.py` and `project_index/service.py`) and `Utils.project_index_lifetime` (via `project_index/lifetime.py`). Linux Perf Guard read 201 of 202 at 34d40417b5 and 203 on every dev push from 7a7211c807 through a891ce4427. macOS same-probe measurement: 201 before #3513, 203 after it and on dev 2fc70869d4. Paydown rejected: these are the project-index binding lifetime (`BindingLifetime`/`LifetimeBusy`, a spawn lock, close) and the allocation gate that the index DB admits every connection through, imported at module scope by the DB and the runtime. Making them lazy is thread, close and lifetime surgery. It would also move their import into the first project send, which is the cost this warm-up exists to pre-pay. Snapshot `first_send_warmup.json` refreshed (`--only first-send`). | Owner sign-off 2026-12-10, given in the coordinator's Claude Code session for TASK-45800: asked to raise 1041 → 1042 (#3919) and the two #3513 module ratchets by 1 each if no small cut was found, the owner chose "Approve all three" (no cut was found; TASK-45800 notes). Question and answer are quoted in the PR body |
| 2026-12-10 | screen pre-import payload | `MAX_PASS_ADDED_LOC` | 427,830 → 427,831 | Roleplay frame B3 (TASK-33910.5, PR #3981), rebased on dev `2fc70869d4`: a LOC-only re-pin at the measurement. Paired arms (same session, isolated profile; CI Linux reads the same numbers): dev 559 modules / 426,133 LOC → head 559 / 427,831, +1,698, all on the Roleplay (`ccp`) route (70 modules on both arms, 60,308 → 62,006): the keyboard layer in modules the route already pre-imports (`roleplay_frame_state` +1,145, `personas_screen` +532, `personas_conversations_controller` +9, `personas_library_pane` +8, `persona_profile_editor_widget` +4). No new pre-imported module; the module count is dev's own 559 over its 558 row, on both arms, and B3 does not fix it (dev's PR #4065 raises that row). B3's plan measured its head at 425,435 on dev `d7bab8ee25` (423,788), 2,395 under the pin; dev's growth to 426,133 left 1,697, one line short of B3's delta, and the `MAX_PASS_ADDED_MODULES` failure, which asserts first, masked the breach. Boot CSS (609,424 B), ui-ready and first-send counts are identical on both arms. | Owner decision 2026-11-05, "Re-pin per PR (Rec.)" (the TASK-39040 row above), which B3's plan applies as its rule R17, and the owner's standing rule "expand limits, never contort code" (B3's plan, rule 1); a new pre-imported module would have been a STOP. |
| 2026-12-11 | screen pre-import payload | `MAX_PASS_ADDED_LOC` | 427,831 → 427,855 | Roleplay B3 follow-ups, focus and guard (TASK-33910.54, .55, .57, .61, .64), stacked on B3 `101509dc77` (PR #3981, on dev `4d35801ee9`): a LOC-only re-pin at the measurement. Paired arms (same session, isolated profile): B3 `101509dc77` 559 modules / 427,831 LOC (headroom 0) → head 559 / 427,855, +24, all in `personas_screen`, a module the Roleplay (`ccp`) route already pre-imports (70 modules on both arms, 62,006 → 62,030): typing, the conversations search and text areas end the stray Ctrl+S chip (.54, +22), the header paint re-lands focus off the hidden blocked chip (.57, +3), the focus-steal check reads Roleplay's own focus (.61, +2), the unsaved-editor report reads the shared visual identity (.64, +1), and Save and continue's save worker reads the shown Saves through Ctrl+S's table (.55, -4). No new pre-imported module; `MAX_PASS_ADDED_MODULES` 559 unchanged. | Owner decision 2026-11-05, "Re-pin per PR (Rec.)" (the TASK-39040 row above), and the owner's standing rule "expand limits, never contort code" (applied 2026-12-11); a new pre-imported module would have been a STOP. |
| 2026-12-11 | screen pre-import payload | `MAX_PASS_ADDED_LOC` | 427,855 → 427,891 | Roleplay B3 follow-ups, Resume chat and footer (TASK-33910.60, .62), stacked on the focus and guard follow-ups (the row above) over B3 `101509dc77`: a LOC-only re-pin at the measurement. Paired arms (same session, isolated profile): base `a2803f352f` 559 modules / 427,855 LOC (headroom 0) → head 559 / 427,891, +36, all in `personas_conversations_controller`, a module the Roleplay (`ccp`) route already pre-imports (70 modules on both arms, 62,030 → 62,066): Resume chat moves focus onto the transcript before it disables itself, so Textual's reset no longer hands focus to "Send transcript to Console draft" (.60, `_move_focus_off_resume`), and both edges of the opening phase re-project the footer so `esc cancel` shows at once (.62, `_refresh_key_projection`). No new pre-imported module; `MAX_PASS_ADDED_MODULES` 559 unchanged. | Owner decision 2026-11-05, "Re-pin per PR (Rec.)" (the TASK-39040 row above), and the owner's standing rule "expand limits, never contort code" (applied 2026-12-11); a new pre-imported module would have been a STOP. |

Row added retroactively on 2026-08-31 (TASK-25813), found while taking the
ratchet baseline for the 2026-08-30 holistic review. **The decision was the
owner's and was made deliberately** — the commit names the cause and cites
this ADR. What was missing is only the row this ADR requires in the same
commit, so the ledger read *"(none granted yet)"* while a raise had in fact
occurred. It is transcribed from the commit, not re-decided here.

The other four constants were audited at the same time and are unchanged
from this ADR's table: `MAX_TLDW_MODULE_COUNT` 660,
`MAX_BOOT_PARSED_CSS_BYTES` 860,000, `MAX_PASS_ADDED_MODULES` 500,
`MAX_PASS_ADDED_LOC` 380,000, `MAX_SINGLE_ROUTE_ADDED_LOC` 145,000.

## Standing breach at adoption (not an exception — a debt) — REPAID

**Repaid 2026-08-28 by TASK-23112: 666 → 646 own modules, ratchet still 660,
no ledger row.** Two deferrals, each re-measured with an import-parent tracer
rather than inferred from the diff:

* `Chat/Chat_Functions.py` now imports `ChatPersistenceService` inside
  `save_chat_history_to_db_wrapper` (its only construction site, never reached
  at import or during `TldwCli.__init__`): **−18 modules** — every module below
  that only the persistence service reached (`attachment_core`,
  `console_chat_fork` + `Event_Handlers.Chat_Events` + `chat_image_events`,
  `video_metadata` + `video_formats` + the package, the console
  context/dispatch/library-policy repositories, `Utils.file_handlers`, …).
* `Chat/console_raw_cli.py` reaches `Tools.raw_cli_executor` through a lazy
  `_raw_cli_executor()` accessor, and builds the default `RawShellExecutor` on
  first `execute()` rather than in `RawCliRuntime.__init__` (which `app.py`
  calls during construction): **−2 modules**.

Two of the traced items below did **not** survive measurement, and the
attribution is why: the import-parent tracer records only the FIRST importer,
so an edge can look load-bearing while a second boot-path importer keeps the
module resident regardless. `Chat.thinking_blocks` is imported at module scope
by `Chat/Chat_Functions.py` as well as by `console_runtime`, so deferring the
`console_runtime` edge buys **0**; `Chat.library_activity` (with
`Chat.trajectory` and `Utils.log_sanitizer`) is also imported by
`Agents/library_tool_provider.py`, reached via the pre-existing
`app -> UI.Tools_Settings_Window -> Agents.local_tool_provider ->
Agents.tool_catalog -> Agents.library_rag_tool_provider` chain, so those three
stayed. `Widgets.pausable_progress` and `Utils.tiktoken_runtime` were verified
genuine, as the trace predicted.

The tightening convention does not fire: the reduction (20) is under the
30-module standard slack, and `646 + 30 = 676` is above 660, so lowering the
constant would be raising it. Per-edge guards:
`Tests/Packaging/test_chat_persistence_import_closure.py`,
`Tests/Packaging/test_raw_cli_import_closure.py`.

The original debt, for the record:

At this ADR's adoption, dev (`b5eaa9cf64`) already breaches the import-weight
ratchet: **666 own modules against 660**. The constant was NOT raised. Vs the
last in-budget state (`c6218918d1`, 657 modules), 17 modules were added and 8
removed (TASK-23023's Research_Workspace diet). The added edges, traced:

* `Chat/chat_persistence_service.py` (+912 lines since the pin) gained
  module-scope imports pulling ~12 modules onto the boot path:
  `Chat.attachment_core` (→ `Utils.file_handlers`), `Chat.console_chat_fork`
  (→ `Event_Handlers.Chat_Events` pkg + `chat_image_events`),
  `Chat.library_activity` (→ `Chat.trajectory`, `Utils.log_sanitizer`), and
  `Video_Generation.video_metadata` (→ `video_formats` + the package).
* `app.py` gained a module-scope `Chat.console_raw_cli` edge
  (→ `Tools.raw_cli_executor` → `Agents.run_log`): 3 modules.
* `Chat.console_runtime` → `Chat.thinking_blocks`: 1 module.
* `Widgets.splash_screen` → `Widgets.pausable_progress` (TASK-23022) and
  `tldw_chatbook/__init__` → `Utils.tiktoken_runtime` (ADR-335): 1 module
  each; both look like genuine boot-path needs.

Under this ADR the debt is repaid by deferral/shedding, not by raising 660.
The `boot_import_modules.txt` snapshot was pinned at the `c6218918d1` set so
the guard's failure message kept naming exactly these modules until the debt
was cleared; it is now re-pinned at the post-repayment 646-module set. The
repayment is **TASK-23112** (see above).

## Component-pattern migration paydown — 2026-09-14

TASK-32596's resumed tree measured 841,903 boot CSS bytes against the 768,000
limit. Generated module payloads now omit authoring comments while editable
sources retain their rationale and generated MODULE markers retain provenance.
Quoted strings, token values and selector whitespace are covered by regressions.
The initial census was **609,050 B**, tightening the limit to **634,050 B**
(measured + 25,000 B standard slack). Completing the active Statistics source
migration brings the final census to **609,446 B**; the tightened limit stays
unchanged with 24,604 B headroom. The snapshot was refreshed by
`scripts/update_boot_budget_snapshots.py --only css`. No exception or budget
increase was used. This pays the CSS-byte debt; it does not claim a measured
startup-time improvement or complete TASK-31500's separate modal deferrals.

## PR3332 numeric-size exception — 2026-11-01

The integration's targeted UI-ready census completed both boots and measured
1034 own modules against the unchanged 1031 cap. This numeric failure is WAIVED
under the user's explicit "Ignore size limits" instruction for this integration.
The test, cap and pinned snapshot remain intact. No base rerun or attribution of
the excess to this branch is claimed. This waiver does not waive functional,
privacy, custody, source-selection or ownership checks.


## PR3334 integration qualification (2026-11-01)

The B2b rows above retain the source-era approvals and measurements as history.
This integration preserves current dev limits rather than applying the source
branch's increases: pre-import LOC stays 426,199, and module ceilings stay
16,859 (personas_screen), 855 (roleplay_frame_state), and 1,297
(personas_library_pane). The targeted module checks measured 17,505, 1,322 and
1,579 lines respectively: +646, +467 and +282. These three numeric failures are
**WAIVED**, not PASS, under the user's explicit numeric-size waiver relayed by
the integration owner. No threshold is raised and no runtime/security gate is
waived. No current pre-import or full size sweep is claimed. The legitimate
CSS tightening from 270 to 268 remains.

Integration plan: `Docs/superpowers/plans/2026-11-01-pr3334-backlog-integration.md`.
The original B2b pre-import limit of 440,410 is historical, not the active cap.


PR3334 final-review fix wave: the pane's separate query/tag hint projection
adds three lines, so its final static measurement is 1,582 against the retained
1,297 cap (+285). Screen/state remain 17,505/16,859 and 1,322/855. The original
three numeric test failures remain explicitly WAIVED; this is a refreshed static
line count, not a new numeric/performance sweep. No cap is changed.
