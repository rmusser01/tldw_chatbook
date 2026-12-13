# TASK-34000.36 polish-4b: Library Skills and Collections Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A built-in skill's Enabled control and its list row say on or off in words; Customize says what it will do before it copies, then opens the copy, whose pane offers "Reset to built-in…"; and anything kept for later is found in one named place, Media ▸ Sets ▸ "Review read-later (N)". Read later's confirmation names that place, and Home's count opens it (TASK-32910 folded in).

**Architecture:** Each change goes in the module that already owns the behaviour. The built-in skills controller (`UI/Library_Modules/library_skills_builtin_controller.py`) owns Enabled, Customize and the new Reset. The Skills canvas and work pane (`Widgets/Library/library_skills_canvas.py`, `library_skill_work_pane.py`) only compose what the state says, through pure label helpers a test can call without an app. The Media controller owns the Read later confirmation and the one read-later counter, which the screen's Sets picker worker also calls. Library gives Home's existing navigation key a reader. No new product module is added. Copy that two surfaces must agree on lives in one pure module (`Library/review_set_state.py`, which is lazily imported, so ADR-097 does not count it).

**Tech Stack:** Python 3.12 venv, Textual 8.2.8 (Pilot, `_compositor.render_strips()`), real SQLite (`MediaDatabase` + `LocalMediaReadingService`, `LibraryCollectionsDB` review sets), real `LocalSkillsService` + `SkillsScopeService` (and a real `SkillTrustService` for the trust arm), pytest + pytest-asyncio (`asyncio_mode = "auto"`) + pytest-timeout.

**Spec:** `backlog/tasks/task-34000.36 - Library-Skills-and-Collections-visible-Enabled-state-Customize-warns-first-one-findable.md` (the authority) and `backlog/tasks/task-32910 - Homes-read-it-later-deep-link-is-silently-dropped.md` (folded in as Task 3). Current causes with file:line on this exact tree (dev 5f89b829c1): `.superpowers/sdd/2026-12-13-task-34000-polish-4/scratch/reverify-36.md` (the "dossier"). Rulings: the polish-4 ledger, `/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.worktrees/task-34000-polish-4/.superpowers/sdd/2026-12-13-task-34000-polish-4/progress.md` (OWNER ANSWERS and controller rulings lines). Read the task file, the dossier row for your finding, and the lesson entries this plan cites before your task.

**AC map.** AC#1, #2 → Task 5. AC#3 → Task 7. AC#4 → Task 6 (row term, Reset) and Task 7 (copy opens, no stale ›). AC#5 → Task 1. AC#6 → Task 1 (empty state) and Task 2 (confirmation, count). AC#7 → Task 3 (TASK-32910) then Task 4 (the check). AC#8 → every task's REDs. AC#9 (live; the brief calls it AC#10) → final checklist.

---

## Global Constraints

Every task's requirements include this section.

**Worktree and read-only rules**
- Work only in `/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.worktrees/task-34000-polish-4b` (branch `fix/task-34000-polish-4b`, base 5f89b829c1).
- `backlog/docs/lessons-testing-evidence.md` is about 27k lines. Find an entry with `grep -n "^## <title words>"`.
- Never open `*-api-key.txt`. Never `git stash`. Never `git add -A` or `git add .`: stage the exact paths each task lists. **Implementers never push**; the coordinator pushes.
- Commits use conventional style (`fix(library-skills): …`, `fix(library-media): …`, `test(…)`, `docs(…)`). The body names the finding (`TASK-34000.36 L-11`). The last line is exactly `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Mutations are applied and restored with Edit, never with `git checkout HEAD --`.
- Date ratchet comments with `date -u +%F` at commit time; never guess the date.

**Files this PR must NOT edit** (they conflict on every dev merge; the final checklist files their changes as follow-up PRs):
- `scripts/ui_pr_gate_census.txt`
- `scripts/check_ui_pr_gate_census.py`
- `backlog/docs/lessons-*.md`

The census cannot change here, so **never rename or delete a test the census names by node**. Before renaming or deleting a test, run `grep -n "<test name>" scripts/ui_pr_gate_census.txt`. The files this plan edits are listed whole-file (`test_library_skills_builtin_rows.py` :409, `test_review_set_picker_dialog.py` :1276), per node (`test_review_set_walker.py`: never rename one of its nodes), or not at all (`test_library_crit10_pagers.py`).

**Test-file budget** (dev-light cap: ≤ 20 changed test files, 40-minute job). The plan uses 8 and aims for ≤ 12. Every task reports `tcount` in its report. If a task would pass 12, STOP and report before committing.

| Task | Files (new **bold**) |
|---|---|
| 1 | `Tests/UI/test_library_crit10_pagers.py` |
| 2 | `Tests/UI/test_review_set_picker_dialog.py`, `Tests/UI/test_review_set_walker.py`, **`Tests/UI/test_library_read_later_findable.py`**, `Tests/Architecture/test_library_modules_size_ratchet.py`, `Tests/Architecture/test_screen_size_ratchet.py` |
| 3, 4 | none new (findable, walker and the two ratchets are already counted) |
| 5 | `Tests/UI/test_library_skills_builtin_rows.py`, **`Tests/UI/test_library_skills_builtin_journeys.py`** |
| 6, 7 | none new |
| final | `Tests/Performance/test_screen_preimport_payload_budget.py`, only if `adr` fails after a rebase (LOC-only re-pin, pre-authorised) |

**Do not edit** `Tests/UI/test_library_collections_capture_reader.py` (editing it pulls it and its two characterization importers into the light job: 18 RecoveryRequired reds), `Tests/UI/test_library_skills_canvas.py` (6 importers, one of them red), or `Tests/UI/test_home_screen.py` (85 s plus 9 importers; ruling R1 keeps its pin valid).

**Bootstrap markers.** Add `pytest.mark.bootstrap_profile` only to (a) the two new files, at file level, and (b) an edited existing file proven red CI-shaped on dev. All four edited existing files are green on dev (dossier §3), so none of them gets a marker. Real-Library Pilots go in the two new files.

**Test commands.** Paste this block into each zsh before running anything. `PYTHONPATH` must carry this worktree: the shared venv's editable install points at another worktree (dossier "Run hygiene").

```zsh
W=/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.worktrees/task-34000-polish-4b
WB=/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.worktrees/task-34000-polish-4b-base   # detached base
S=$W/.superpowers/sdd/2026-12-13-task-34000-polish-4/scratch/gates-4b                      # logs only
CI=/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.worktrees/.polish4b-ci               # HOME/XDG/basetemp, OUTSIDE the worktree
PY=/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.venv/bin/python
HARN=/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.worktrees/.nlrev-harness
BASE=5f89b829c1
mkdir -p $S $CI/home $CI/xc $CI/xd $CI/xcache
[ -d $WB ] || git -C $W worktree add --detach $WB $BASE
ENVS=(HOME=$CI/home XDG_CONFIG_HOME=$CI/xc XDG_DATA_HOME=$CI/xd XDG_CACHE_HOME=$CI/xcache PYTHONDONTWRITEBYTECODE=1 PYTHON_KEYRING_BACKEND=keyring.backends.null.Keyring)
# t: CI shape -- TLDW_CONFIG_PATH unset, scratch HOME/XDG outside the worktree, null keyring,
# no helper plugin, serial. The ONLY run that may call a new or edited test green.
t()  { (cd $W && env -u TLDW_CONFIG_PATH $ENVS PYTHONPATH=$W:$W/packages/tldw_profile_core/src $PY -m pytest "$@" -q -rfE -p no:cacheprovider -p no:xdist --timeout=600 --rootdir=$W --basetemp=$CI/bt-$$-$RANDOM) }
# tn: the same with 4 workers, for whole large files.
tn() { (cd $W && env -u TLDW_CONFIG_PATH $ENVS PYTHONPATH=$W:$W/packages/tldw_profile_core/src $PY -m pytest "$@" -q -rfE -p no:cacheprovider -n 4 --timeout=600 --rootdir=$W --basetemp=$CI/bt-$$-$RANDOM) }
# tb: the CI-shaped run against the detached BASE tree (to prove a red is shared with dev).
tb() { (cd $WB && env -u TLDW_CONFIG_PATH $ENVS PYTHONPATH=$WB:$WB/packages/tldw_profile_core/src $PY -m pytest "$@" -q -rfE -p no:cacheprovider -n 4 --timeout=600 --rootdir=$WB --basetemp=$CI/bt-$$-$RANDOM) }
# tw: comparison aid ONLY, for an existing Tests/UI file that dies at setup with
# RecoveryRequired: raw_source_selection_changed. Never use it to call a test green.
tw() { (cd $W && env -u TLDW_CONFIG_PATH $ENVS PYTHONPATH=$HARN/ptplug:$W:$W/packages/tldw_profile_core/src $PY -m pytest "$@" -q -rfE -p w1b_bootstrap_plugin -p no:cacheprovider -n 4 --timeout=600 --rootdir=$W --basetemp=$CI/bt-$$-$RANDOM) }
# adr / adrb: the ADR-097 pre-import payload budget on HEAD / on BASE. Run both, quote both census lines.
_adr() { (cd $1 && env -u TLDW_CONFIG_PATH $ENVS PYTHONPATH=$HARN/ptplug_all:$1:$1/packages/tldw_profile_core/src $PY -m pytest Tests/Performance/test_screen_preimport_payload_budget.py::test_preimport_pass_payload_stays_within_budget -s -q -p all_bootstrap_plugin -p no:cacheprovider -p no:xdist --timeout=600 --rootdir=$1 --basetemp=$CI/bt-adr-$RANDOM 2>&1 | grep -E "PREIMPORT PAYLOAD CENSUS|passed|failed|Error" | tail -4) }
adr()  { _adr $W; }
adrb() { _adr $WB; }
# rat: size ratchets and the Skills and Media wiring censuses.
rat() { t Tests/Architecture/test_library_modules_size_ratchet.py Tests/Architecture/test_screen_size_ratchet.py Tests/Architecture/test_module_size_ratchet.py Tests/Architecture/test_library_skills_wiring.py Tests/Architecture/test_library_media_wiring.py Tests/Architecture/test_worker_exclusive_group_inventory.py; }
# css: only if a .tcss source changed (none is planned): rebuild, then the governance and boot-bytes gates.
css() { (cd $W && $PY tldw_chatbook/css/build_css.py) && t Tests/UI/test_component_pattern_governance.py Tests/UI/test_design_token_governance.py Tests/Performance/test_boot_css_byte_budget.py; }
# tcount: changed test files so far (tracked edits + new untracked), against the cap.
tcount() { (cd $W && { git diff --name-only $BASE -- Tests; git ls-files --others --exclude-standard -- Tests; } | sort -u | wc -l) }
# mk: markup-interpolation guard (TASK-1513).
mk() { (cd $W && $PY scripts/check_markup_interpolation.py) }
```

**Evidence rules**
- **A RED is real only when it fails on the code before your change, for the stated reason.** Run each new test before the fix, read the assertion message, and quote it in your report. A fixture error, a timeout on an unrelated wait, or an `ImportError` of something that already exists is not a RED; fix the test until it fails for the stated reason.
- **Capability-absent REDs count** when the failure names the missing capability (an `ImportError` for `skill_list_row_label`, a `TypeError` for `read_later_count=`). Put every such import **inside the test body**, never at module top, so each node fails alone and the file still collects. The same goes for shared fakes: a fake that reaches a new name does so at call time, so the file's old nodes stay green on the old code.
- A test labelled **guard** passes on the old code on purpose. Guards never count toward AC#8.
- "no tests ran", "0 passed" or no count is a **failure**. Pass only on a nonzero count you read.
- **Focus claims** record every `set_focus` write (`monkeypatch.setattr(screen, "set_focus", recorder)`), not only where focus ends (lesson "A focus test that checks only where focus ends passes a moment on a hidden control", TASK-41601).
- **User input is driven as input.** The press a claim is about is a key on a focused control: focus it, wait until `screen.focused is widget`, then `pilot.press("enter")`. A programmatic `.press()` is not the user's move (lesson "Pilot clicks can bind a widget that recomposition removes before hit-testing", TASK-24403). Setup steps (opening the Skills or Media row) may use the existing helpers. No test in this plan clicks; if one must, post it terminal-shaped (MouseDown then MouseUp through the driver) as polish-3a's `_terminal_click` does.
- After a press whose handler starts a worker, wait for the worker's outcome (state, painted text, a recorded write) with `_wait_for_condition`. Never a bare `pilot.pause()` or a sleep as proof (lesson "A check made right after pressing a dialog's confirm races the worker its callback starts", TASK-41513).
- Painted claims read `_compositor.render_strips()` with the app stylesheet loaded (`LibraryProductionCSSHarness`, or `ConsolidatedCSSApp` with `APP_STYLESHEETS` for a bare widget) at the size the claim names (lesson "A long button label passed every headless test and was cut off at 80x24", TASK-34100.7).
- Every behaviour change has a **mutation control**: break the fix with Edit, show the named test red, restore with Edit, show it green. Quote both runs.

**Which existing test files to run before committing**
- Every **edited existing test file**, whole, with `t`/`tn`. The light tier runs each changed test file whole plus every file that imports it, and a red shared with dev still fails the PR (lesson "Under the light tier, a red shared with dev still fails your PR…", TASK-33621.197). For a red you did not cause, run the same node with `tb`. If it is red on base too, stop and report it; do not fix unrelated reds here.
- Known dev reds you will meet (shared with base; report, do not fix): `Tests/Skills/test_builtin_skills.py::test_app_wires_loader_to_in_memory_config` (stale double), `Tests/Library/test_library_skills_state.py::test_shadow_name_set_stays_in_sync_with_real_sources` (#4051 carries the fix), and every node of `Tests/UI/test_library_skills_reader.py` (RecoveryRequired; read it with `tw` only).
- `Tests/UI/test_library_shell.py` is a HEAVY file (`scripts/ci/tier_policy.py:113`): no PR lane runs it whole. Whenever a task changes `library_screen.py`, run the `-k` subset the task names with `t` on the branch **and** `tb` on base, and compare node by node.

**Size ratchets** (owner standing ruling: "expand limits, don't contort code")
- When a task grows a ratcheted file past its row, raise that row to the measured size in the same commit, under a dated comment in the file's existing style, for example
  `# <date -u +%F>, TASK-34000.36 L-11 (owner decision: expand limits, don't contort code): <what grew>: 256 -> <N> (measured).`
  Measure with the ratchet test's own failure message, never by hand.
- The rows are ceilings, and how far below the row a file may sit varies:
  - `test_library_modules_size_ratchet.py` allows a file up to 50 lines under its row (`_SLACK_TOLERANCE_LINES`).
  - The screen row allows 200 lines and 10 methods under it (`test_screen_size_ratchet.py:1887-1907`), so Task 5's −1 line needs no re-pin.
  - `test_module_size_ratchet.py` allows none.
  - Any growth past a row fails at once. The built-in controller and `library_unavailable_navigation.py` rows are at 0 slack, and the screen row is at 0/0, so every task that grows them raises them by the measured growth.
- Rows at base:

  | File | Row (file at base) | Where |
  |---|---|---|
  | `UI/Library_Modules/library_skills_builtin_controller.py` | 256 (256: **0 slack**) | `Tests/Architecture/test_library_modules_size_ratchet.py:1353` (append a new `_BUDGETS[...] = N` line after it) |
  | `UI/Library_Modules/library_skills_controller.py` | 3171 (3165: 6 slack) | same file `:1279` (raise only if measured > 3171) |
  | `UI/Library_Modules/library_media_controller.py` | 11260 (11257: 3 slack) | same file `:634` |
  | `UI/Library_Modules/library_unavailable_navigation.py` | 841 (841: 0 slack) | same file `:1308` |
  | `UI/Screens/library_screen.py` | `("LibraryScreen", 33648, 1318)` (**0 / 0**) | `Tests/Architecture/test_screen_size_ratchet.py:1795` |

- `_LIBRARY_UNBOUND_TEST_CALLS = 541` (`test_screen_size_ratchet.py:2023`) counts unbound `LibraryScreen` calls and bindings under `Tests/`, per syntactic occurrence. This plan adds none: it adds names to existing `for name in (...)` loops (one node each), binds `LibraryMediaController` (not counted), or drives a mounted screen. If `rat` reports a change, you added one: remove it rather than raising the pin.
- No row exists for `library_skills_canvas.py`, `library_skill_work_pane.py`, `library_collections_capture_reader.py`, `library_review_set_picker.py`, `Library/library_skills_state.py`, `UI/Library_Modules/library_skills_state.py`, `Library/review_set_state.py` or `Constants.py`. Check with `grep -n "<file name>" Tests/Architecture/test_*size_ratchet.py` before relying on that.

**ADR-097 (pre-import payload).** Measured on this base (dossier §4): modules **559/559 (headroom 0)**, pass LOC 425,383/427,830 (headroom 2,447), the `library` route 129,443/135,111.
- **A new pre-imported module is a STOP.** This plan adds no product module. `Library/review_set_state.py` and `Widgets/Library/library_review_set_picker.py` are imported only inside functions; keep it that way (import them inside the function that uses them).
- Task 1 records `adrb` once. Every task runs `adr` once its code is in and quotes the census line. Stop only if `adr` fails. Implementers never raise a budget constant.
- After a rebase, a **LOC-only** re-pin of `MAX_PASS_ADDED_LOC` (dev's measured size plus this PR's measured growth) is pre-authorised by the owner decision of 2026-11-05. It goes in the same commit as a ledger row in `backlog/decisions/097-boot-budget-ratchets.md` (the final checklist, step 1). Expect it: #4187, #4184 and #4085 each add about 1–1.5k lines to Library's closure ahead of this PR. `MAX_PASS_ADDED_MODULES` is never raised here; a module failure after a rebase belongs to whichever PR added the module.

**CSS.** No `.tcss` change is planned: the new lines use the existing `destination-purpose` class, the `w-auto`/`h-auto` utilities and the `ds-toolbar`/`library-canvas-action` classes. If a task finds it needs a rule: put it in `tldw_chatbook/css/features/_library_panels.tcss`, use only ADR-161 `$ds-*` tokens, run `css`, and make sure boot CSS bytes do not grow (every selector token Library-owned, `.library-…`/`#library-…`). Never hand-edit a generated sheet.

**Markup (CLAUDE.md, TASK-1513).** A `notify()` that interpolates runtime text (a skill name, a count) passes `markup=False`. A Button label that interpolates runtime text is a `rich.text.Text(...)` or wraps the value in `escape_markup(...)`. A `Static` with runtime text passes `markup=False`. Run `mk` in every task.

**Workers.** Every `run_worker(..., exclusive=True)` names its `group=` (`Tests/Architecture/test_worker_exclusive_group_inventory.py`). Groups this plan uses: `library_skill_builtin_enabled` (existing), `library_skill_builtin_customize` (existing), `library_skill_reset_builtin` (new), `library_review_set` (existing).

**Open PRs that overlap** (keep hunks minimal there; each task repeats its own rebase note)
- **#4026** (another session; TASK-45400 P1; base dev, BEHIND). `library_skills_builtin_controller.py` `_customize_library_skill_builtin` (adds an open-the-copy call after the refresh) and the preview toolbar in `library_skill_work_pane.py` (adds `‹ Back`, `#library-skill-builtin-back`, before Customize). Task 7 is the only task that text-conflicts with it and comes last. Its review-set picker hunk only widens the dialog CSS.
- **#4028** (stacked on #4026, CLEAN). Adds a `.form-label` "Note (optional)" Static above the Quick Capture note box (Task 1 adds the TextArea placeholder with the identical string and nothing else), makes the picker's Close `compact=True` (`library_review_set_picker.py:126`, the line after Task 2's hunk), reorders the Skills trust-reset Cancel/Reset, and adds an ASCII glyph map that `library_disabled_action_label` routes through.
- **#4145** (another session, BEHIND). Gives `collections_empty_state_copy` a `capture_enabled` branch right above the line Task 1 changes, and renames the heading.
- **#4145** also adds its own crit10 node, `test_unknown_capture_capability_explains_disabled_action_without_inviting_it`, which pins `== "No saved captures yet."` (Task 1's rebase note).
- **#4051** (skill authoring, BLOCKED) inserts at the same lines as Tasks 3 and 6:
  - `library_skill_work_pane.py` at `:132` and `:213`;
  - `on_mount` `:9665`;
  - `_apply_navigation_context_after_source_admission`, where it wraps the `_arm_library_row_entry_focus` line (`:11703`) in an `if/else`;
  - `_apply_navigation_context_state`;
  - the `SkillEditorState` tail `:728` and `build_skill_editor_state`;
  - the `LibrarySkillsState` tail `:342`;
  - the canvas `__init__`/`sync_state` after `builtin_preview`;
  - `_library_skills_canvas_kwargs` after `"detail_retryable"`;
  - `_reset_library_skill_editor_state` `:23860`.

  It also re-pins `library_unavailable_navigation.py` 841 → 853 and the screen row → (33723, 1324).
- **Ours:** #4187 (polish-3a) re-pins the `library_media_controller.py` row (to 12452) and the screen row (33666, 1319). It also edits `Docs/User_Guide/library/media-and-conversations.md:499`, next to Task 2's `:500`, and appends at the walker file's tail (`:1641+`), where Tasks 2 and 3 append. #4184 (33658) and #4085 (33675) re-pin the screen row.
- Every ratchet collision resolves the same way: dev's value plus this PR's measured growth.

**User Guide.** Update the page a task names where behaviour changed. No "Verified against" paragraphs (dev's CLAUDE.md forbids them); what was verified goes in the task's Implementation Notes.

**Rulings this plan carries**
- **Owner, 2026-12-13 (binding), L-34:** Media ▸ Sets ▸ "Review read-later (N)" is the canonical place later items are found. Read later's confirmation names it, and Home's count opens it. TASK-32910 is folded in so Home's count opens Media and builds the same Read later set.
- **Controller, L-28 Q1 (a):** warn first, then open the copy (Trust when it is blocked, otherwise Edit). Trust-at-creation would change the trust model: out of scope, listed as a follow-up.
- **Controller, L-28 Q2 (a):** the row says "· replaces built-in"; "Reset to built-in…" lives in the open copy's work pane as an inline confirm, Cancel left, Reset right (TASK-45400.27); Reset deletes the copy and its edits. Themes keep "overrides"; that inconsistency is accepted.
- **Controller, dossier decisions:** Enabled label `library_toggle_label("Enabled", ("on", "off"), …)`, painted "Enabled: ✓ on ⇄ off" / "Enabled: on ⇄ ✓ off". A disabled built-in row drops its glyph but keeps a blank one-cell slot, and "Disabled" moves before "Built-in". A zero count is disabled with "○" plus a reason line.
- **Planner R1 (TASK-32910 AC#3; controller-confirmed 2026-12-13):** `MEDIA_NAV_CONTEXT_BROWSE_SUBVIEW` gets a reader in Library instead of being deleted. Home's emission and its pin (`test_home_read_it_later_primary_lands_on_queue_subview`, `Tests/UI/test_home_screen.py:2325`) stay as they are. The context Library really receives is the merged one: `app_navigation.py:1011` lays the `media` alias default `{mode: "media"}` (`UI/Navigation/shell_destinations.py:349`) under Home's key, giving `{"mode": "media", "browse_subview": "read-it-later"}`. The app applies it **before** `switch_screen` (`:1048` vs `:1088`), so a reused Library receives it while suspended. Today that lands on the Media list and opens nothing; the mode half already picks the row, and Library reads only the `browse_subview` half. The stale comment in `Constants.py:82-85` is corrected.
- **Planner R2:** the "needs review" half of the Customize warning follows the skills service's own rule: a new copy is runnable only when there is no trust service and the `allow_untrusted_without_trust_service` escape hatch is on. It is decided off the event loop when the preview loads, and any doubt shows the sentence (over-warning beats under-warning).
- **Planner R3:** Reset to built-in toggles its confirm row in place (no recompose), so focus is deterministic: arm → Cancel, Cancel → "Reset to built-in…", success → Customize on the built-in's preview. Reset is offered whether or not the copy has unsaved edits, and its confirm sentence says unsaved changes go too.
- **Planner R4:** Read later confirms a save only; "Remove later" stays silent, as today. The count comes from `MediaDatabase.count_read_it_later_media`, the counter Home uses, through one Media-controller helper the picker worker also calls. A count of 0 right after a successful save means the counter reads another store (a test double), so the notice drops the number instead of saying "(0)".
- **Planner R5 (AC#4 wording):** "its list row … offers a way to reset" is met per Q2 (a): the row says "· replaces built-in" and opens the copy, whose pane offers Reset one press away. The coordinator pre-step amends AC#4's text to say so.
- **Planner R6 (AC#8 base):** the REDs are taken on this PR's base 5f89b829c1, not 2d34cbf80d, because the harness these tests use postdates 2d34cbf80d (dossier §2 #8). The coordinator pre-step amends AC#8's text to say so.
- **Planner R7:** Customize's toast keeps today's text ("Copied to your skills — edit your copy." plus the review sentence when blocked).

**Pre-flight rulings 2026-12-13** (controller, from `scratch/preflight-4b.md`; binding, and the tasks below already carry them)
- **P1 (Tasks 3, 4; D4).** Every test that lands Home's link applies the **real merged context**, `{**LEGACY_ROUTE_NAV_CONTEXTS[TAB_MEDIA], **_home_primary_action_context(action)}`. Task 3 has three arms: Library mounted, Library not yet mounted, and a reused Library that receives the context while suspended (push a plain screen over it, apply, pop back, as `app_navigation.py:1048` → `:1088` does). The STOP condition covers the before-mount and suspended arms alike: the first Media page or `on_screen_resume` moving the Reader, or a `pending_request` that never settles.
- **P2 (Task 3; D5).** `_pending_library_read_later_review` is assigned after the `mutation_in_flight` guard and **before** the character-admission branch of `_apply_navigation_context_state`, so a character navigation cannot leave a stale flag.
- **P3 (Task 2; D1).** `ModalHarness` uses a sentinel default (`_UNSET = object()`) and passes `read_later_count` only when given one, so the 8 existing dialog nodes stay green on base.
- **P4 (Task 4; D2).** Task 4's mutation targets the count helper (`_library_read_later_count` with `include_trash=True`). Titles come from a trash-filtered `search_media`, so a lister mutation cannot surface a trashed id.
- **P5 (Task 2; D3).** "Remove later stays silent" is asserted only after the toggle worker has finished. The toggle worker gets the name `library_media_read_later_toggle` so a test can wait for it.
- **P6 (Tasks 2, 4; D14, D15).** No single-pause focus or result check: poll with a condition. Sets is pressed only after the Media page has applied (`screen._library_media_browse_controller.applied_result is not None`).
- **P7 (Task 6; D9, D10).** The confirm-order test mounts an **editor** host (`_StyledEditorApp`), not the preview app. Reset and Cancel are **never disabled** while the delete runs: disabling a focused button blurs it and Textual writes focus to a neighbour. The handler's in-flight guard is enough.
- **P8 (Tasks 5, 7; D8).** `_ready_trust` keeps the marker inside the trust store directory (`trust/marker.json` with `store_dir=trust`), the only layout `FileSkillTrustGenerationMarkerStore`'s docstring supports.
- **P9 (AC wording; D12).** AC#4 and AC#8 are amended by the coordinator pre-step below, through the backlog CLI, keeping their numbers.
- **P10 (ADR-097).** A LOC-only re-pin after a rebase is pre-authorised (owner, 2026-11-05) and lands with its ledger row in `backlog/decisions/097-boot-budget-ratchets.md`. A new pre-imported module is still a STOP.
- **P11 (rebase notes; D6, D7).** #4051 (Tasks 3 and 6 insertion lines; rows 853 and (33723, 1324)), #4187 (guide `:499`, walker tail) and #4145's crit10 pin are in the overlap list above and in each task's rebase note.
- **P12 (Task 5; D11).** The screen row tolerates slack (200 lines / 10 methods), so Task 5's −1 line needs no re-pin. Skills.md's "always shows ✓" is reworded too.

## Coordinator pre-step (before dispatching Task 1)

Amend AC#4 and AC#8 so they say what the rulings build (P9).
- The backlog CLI cannot replace one criterion in place: `--remove-ac` + `--ac` appends at the end and renumbers. Repeated `--acceptance-criteria` also appends, and in a scratch probe it dropped a value.
- So remove #9 down to #4 and re-add #4–#9 in order: the numbers hold, and commas survive in `--ac` (probed 2026-12-13 on a scratch copy).
- Nothing is ticked yet, so no check state is lost.

```zsh
cd $W && T="backlog/tasks/task-34000.36 - Library-Skills-and-Collections-visible-Enabled-state-Customize-warns-first-one-findable.md"
backlog task edit TASK-34000.36 \
  --remove-ac 9 --remove-ac 8 --remove-ac 7 --remove-ac 6 --remove-ac 5 --remove-ac 4 \
  --ac "(L-28) After Customize, the new copy is open in the work pane instead of 'Select a skill to inspect it here.'. Its list row says it replaces the built-in, and opening it offers 'Reset to built-in…' one press away (controller ruling Q2 (a), 2026-12-13). No stale › marker remains on any row." \
  --ac "(L-34) The Quick Capture note box has a visible label or placeholder, such as 'Note (optional)'." \
  --ac "(L-34) After Read later, the confirmation names where the item can be found. That entry point shows the read-later count. The Collections empty state explains that captures are web pages saved by URL and points to Read later for Library files." \
  --ac "(L-34) Home's read-it-later count and the view it opens count the same store and show the same items. The deep-link repair itself is TASK-32910's, and this is checked once it lands." \
  --ac "Regression tests (Pilot or unit) fail on the PR's base (5f89b829c1; the 2d34cbf80d base predates the harness these tests use, controller ruling 2026-12-13) and pass after the fix. They pin: the Enabled state text and row marker (L-11), the Customize warning and the post-copy selection (L-28), and the Quick Capture label and the Read later confirmation (L-34)." \
  --ac "Verified live at 80x24, 120x36 and 160x45 in an isolated profile, with captures attached to the task notes."
git status --short backlog/tasks
```

- The CLI renames the file on disk (in the probe, to `…-findable-keep-for-later.md`). The new name is untracked and the tracked path shows as deleted, so move it back with `mv "<new name>" "$T"`; `git mv` only applies to a staged rename.
- The CLI also refolds the front matter and adds `updated_date`; that churn is expected.
- Check: `sed -n '/AC:BEGIN/,/AC:END/p' "$T"` shows #1–#9, with only #4 and #8 reworded.
- Then commit: `git add "$T" && git commit -m "docs(backlog): TASK-34000.36 AC#4 and AC#8 say what the rulings build"`, with the co-author line.

## Review Focus

Inputs and conditions the spec implies but no AC names, most likely to bite first. Each has a test in its owning task.

1. **Nothing saved for later yet** (Task 2). Sets shows "○ Review read-later (0)", disabled, with a reason line under it ("Review read-later unavailable — nothing is saved for later. Press Read later on an open Media item."). It never opens an empty set.
2. **Remove later** (Task 2). Pressing the toggle on a saved item removes it and says nothing about where it went: no second "Saved for later" toast, and the read-later count drops back to 0.
3. **Reset to built-in on a copy with unsaved edits** (Task 6). The confirm line says unsaved changes go too, and Cancel keeps the typed text and the dirty state.
4. **Two quick Enter presses on Enabled** (Task 5). The control ends where it started, and the config on disk and the label agree.
5. **Customize that copies nothing** (integrity failure, or a same-name folder; Task 7). The built-in's preview stays open with its warning line, no editor opens, and the toast says why.

---

## Task 1: L-34 Collections — the Quick Capture note box says what it is, and the empty state points Library files to Read later (AC#5, AC#6c)

Dossier §1 rows AC#5 and AC#6c. The note `TextArea` has no label or placeholder (`library_collections_capture_reader.py:547-550`). The empty state covers "by URL" but never mentions Read later (`:450`).

**Files:**
- Modify: `tldw_chatbook/Widgets/Library/library_collections_capture_reader.py` (a module constant near the other module-level copy; the last `return` of `collections_empty_state_copy`, `:450`; the note `TextArea`, `:547-550`)
- Modify: `Docs/User_Guide/library/collections.md` (`:89`, `:165`, `:210`)
- Test: `Tests/UI/test_library_crit10_pagers.py`

**Interfaces:**
- Produces: `COLLECTIONS_READ_LATER_POINTER: str = "To keep a Library file for later, use Read later in Media."` (module constant; #4145's disabled branch appends it on rebase). The unnarrowed empty-state sentence becomes exactly
  `"No saved captures yet · captures are web pages saved by URL: press Quick Capture above to save one. " + COLLECTIONS_READ_LATER_POINTER`.
- The note `TextArea` gets `placeholder="Note (optional)"`, the same string #4028's label uses.

- [ ] **Step 1: Write the REDs** in `Tests/UI/test_library_crit10_pagers.py`

  Re-pin the sentence the file deliberately writes out (`:49-51`):

  ```python
  _EMPTY_NOTHING_SAVED = (
      "No saved captures yet · captures are web pages saved by URL: press Quick "
      "Capture above to save one. To keep a Library file for later, use Read "
      "later in Media."
  )
  ```

  Add `TextArea` to the `textual.widgets` import, then append:

  ```python
  # --- TASK-34000.36 (L-34): Quick Capture's note box, and the Read later pointer


  def _painted(app, region) -> str:
      strips = list(app.screen._compositor.render_strips())
      return "\n".join(
          strips[y].crop(region.x, region.right).text.rstrip()
          for y in range(region.y, min(region.bottom, len(strips)))
      )


  def _quick_capture_app() -> _ItemsApp:
      request = CapturePageRequest(AUTHORITY)
      state = CollectionsCaptureControllerState(
          authority_key=AUTHORITY,
          requested_scope=request,
          applied_scope=request,
          page=CapturePage(request, (), 0),
      )
      return _ItemsApp(
          CollectionsCaptureReaderPresentation(
              state=state,
              capabilities=_capabilities("browse", "capture"),
              quick_capture_open=True,
          )
      )


  @pytest.mark.asyncio
  async def test_quick_capture_note_box_says_what_it_is():
      """AC#5: the 4-row note box under Title and Tags had no label and no
      placeholder, so an empty box said nothing at all.

      RED on 5f89b829c1: the placeholder is "" and nothing paints in the box.
      """
      app = _quick_capture_app()
      async with app.run_test(size=(80, 24)) as pilot:
          await pilot.pause()
          note = app.query_one("#library-collections-capture-note", TextArea)
          assert str(note.placeholder) == "Note (optional)"
          note.scroll_visible(animate=False)
          await pilot.pause()
          assert "Note (optional)" in _painted(app, note.region)


  @pytest.mark.asyncio
  async def test_collections_empty_state_points_library_files_to_read_later():
      """AC#6c, painted at 80x24: captures are web pages saved by URL, and a
      Library file is kept with Read later in Media.

      RED on 5f89b829c1: the sentence ends at "save a page by URL."
      """
      app = _collections_app(total=0)
      async with app.run_test(size=(80, 24)) as pilot:
          await pilot.pause()
          empty = app.query_one("#library-collections-items-empty", Static)
          painted = " ".join(_painted(app, empty.region).split())
          assert "captures are web pages saved by URL" in painted
          assert "use Read later in Media" in painted
  ```

- [ ] **Step 2: Run the REDs and read the reasons**

  ```zsh
  t Tests/UI/test_library_crit10_pagers.py -k "note_box or read_later or empty_state"
  ```

  Expected on the code before the change: `test_quick_capture_note_box_says_what_it_is` fails `assert '' == 'Note (optional)'`; `…points_library_files_to_read_later` fails on the first substring; `test_collections_empty_state_never_blames_an_unset_filter` and the empty-dict case of `test_collections_empty_state_copy_rule` fail on the re-pinned sentence. All other selected nodes pass.

- [ ] **Step 3: Implement** in `library_collections_capture_reader.py`
  - Add `COLLECTIONS_READ_LATER_POINTER` with a comment naming TASK-34000.36 L-34 and the owner ruling (Read later in Media is where a Library file is kept for later).
  - Change only the last `return` of `collections_empty_state_copy` to the sentence above, built with the constant.
  - Add `placeholder="Note (optional)",` to the note `TextArea(...)` call. Change nothing else in that form (#4028 adds the labels).

- [ ] **Step 4: Run green, whole file**

  ```zsh
  t Tests/UI/test_library_crit10_pagers.py
  ```

  Expected: 29 passed (27 + 2 new).

- [ ] **Step 5: Mutation controls.** (a) Delete the `placeholder=` argument: the note-box test fails. (b) Return the old sentence: the three empty-state pins fail. Restore both with Edit and re-run green. Quote both red runs.

- [ ] **Step 6: User Guide** `Docs/User_Guide/library/collections.md`: the empty-state bullet (`:89`) quotes the new sentence; the Quick Capture row (`:165`) names the note box "Note (optional)"; "Save a page to read later" (`:210`) says it saves a web page by URL and that a Library file is kept with **Read later** in Media, found again in Media ▸ Sets ▸ **Review read-later**.

- [ ] **Step 7: Guards.** `adrb` (record the base census line for later tasks), `adr`, `mk`, `tcount` (expected 1).

- [ ] **Step 8: Commit**

  ```zsh
  cd $W && git add tldw_chatbook/Widgets/Library/library_collections_capture_reader.py \
    Tests/UI/test_library_crit10_pagers.py Docs/User_Guide/library/collections.md
  git commit -m "fix(library-collections): label Quick Capture's note box and point Library files to Read later

  TASK-34000.36 L-34 (AC#5, AC#6c): the note box gets the placeholder
  \"Note (optional)\" and the empty state says captures are web pages saved
  by URL, and that a Library file is kept with Read later in Media.

  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
  ```

  **Rebase notes.**
  - **#4028** adds `Static("Note (optional)", classes="form-label")` above the `TextArea`: keep it and our placeholder. The same string then shows as label and placeholder, like #4028's other fields (D13, accepted).
  - **#4145, if it lands first.** It adds `if not capture_enabled: return "No saved captures yet."` just above our line. Keep its branch and give it the pointer too: `return f"No saved captures yet. {COLLECTIONS_READ_LATER_POINTER}"`. A user who cannot capture is exactly the one who needs to hear about Read later. Keep our sentence for the enabled branch, and leave its heading change alone.
  - **#4145's own crit10 node** `test_unknown_capture_capability_explains_disabled_action_without_inviting_it` pins `== "No saved captures yet."`. In the same rebase commit, re-pin it to `"No saved captures yet. To keep a Library file for later, use Read later in Media."` (crit10 is ours; written out, per the file's rule) and run crit10 whole.
  - **#4145, if it lands after this PR:** tell its owner the disabled branch should append `COLLECTIONS_READ_LATER_POINTER`.

---

## Task 2: L-34 Read later says where the item went, and Sets ▸ Review read-later shows the count (AC#6a, AC#6b)

Dossier §1 rows AC#6a and AC#6b. A successful Read later is silent (`library_media_controller.py:5353-5393`). The picker's "Review read-later" has no count (`library_review_set_picker.py:119-125`), and the screen builds the picker from set rows alone (`library_screen.py:31013-31209`). The counter already exists: `MediaDatabase.count_read_it_later_media` (`Client_Media_DB_v2.py:3793`), the one Home uses (`app.py:1918-1940`).

**Files:**
- Modify: `tldw_chatbook/Library/review_set_state.py` (append the read-later copy helpers)
- Modify: `tldw_chatbook/UI/Library_Modules/library_media_controller.py` (`_toggle_library_media_read_later`, `:5353-5393`; one new method after `_notify_library_media_read_later_warning`)
- Modify: `tldw_chatbook/Widgets/Library/library_review_set_picker.py` (constructor; the actions row, `:119-125`)
- Modify: `tldw_chatbook/UI/Screens/library_screen.py` (`_review_set_picker_worker`, `:31013-31035`; `_push_review_set_picker`, `:31194-31209`)
- Modify: `Tests/Architecture/test_library_modules_size_ratchet.py` (`:634`), `Tests/Architecture/test_screen_size_ratchet.py` (`:1795`)
- Modify: `Docs/User_Guide/library/media-and-conversations.md` (`:500`, `:560`)
- Test: `Tests/UI/test_review_set_picker_dialog.py`, `Tests/UI/test_review_set_walker.py`, create `Tests/UI/test_library_read_later_findable.py`

**Interfaces:**
- Produces, in `tldw_chatbook/Library/review_set_state.py` (pure, no imports added):
  - `READ_LATER_ENTRY: str = "Review read-later"`
  - `READ_LATER_EMPTY_REASON: str = "Review read-later unavailable — nothing is saved for later. Press Read later on an open Media item."`
  - `read_later_entry_label(count: int | None) -> str` → `"Review read-later"` for `None`, else `"Review read-later (N)"`.
  - `read_later_saved_notice(count: int | None) -> str` → `"Saved for later · find it in Media ▸ Sets ▸ " + read_later_entry_label(count) + "."`
- Produces: `LibraryMediaController._library_read_later_count(self) -> int | None` (async). Reads `getattr(getattr(self.app_instance, "media_db", None), "count_read_it_later_media", None)`; returns `None` when that is not callable; otherwise `int(await self._run_library_service_call(counter, isolate_in_worker=True))`, and `None` (logged at debug with `logger.opt(exception=True)`) if that raises.
- Produces: `LibraryReviewSetPickerDialog(rows, *, read_later_count: int | None = None)`; `LibraryScreen._push_review_set_picker(self, rows, *, read_later_count: int | None = None)`.
- The picker button keeps its id `#library-review-set-picker-read-later` and its `PICKER_READ_LATER` decision. Its label is `Text(read_later_entry_label(count))`, or for 0 `Text(library_disabled_action_label(read_later_entry_label(0), True))` → "○ Review read-later (0)" with `disabled=True`. For 0 only, a `Static(READ_LATER_EMPTY_REASON, id="library-review-set-picker-read-later-reason", markup=False)` is composed directly above the actions row.

- [ ] **Step 1: Write the dialog REDs** in `Tests/UI/test_review_set_picker_dialog.py`

  Give `ModalHarness.__init__` a keyword `read_later_count=_UNSET`, with a module-level sentinel `_UNSET = object()`, and store it. `show()` passes the keyword **only when it is not `_UNSET`**: `LibraryReviewSetPickerDialog(self.rows)` otherwise, `LibraryReviewSetPickerDialog(self.rows, read_later_count=self.read_later_count)` when given (P3). The 8 existing nodes therefore construct the dialog exactly as today and stay green on base, while an explicit `None` still goes through the new keyword. Add a polling helper, because no focus or result check may rest on one pause (P6):

  ```python
  async def _until(pilot, predicate, message: str, timeout: float = 5.0) -> None:
      deadline = time.monotonic() + timeout
      while not predicate():
          if time.monotonic() > deadline:
              raise AssertionError(message)
          await pilot.pause(0.02)
  ```

  (`import time` at the top.) Append:

  ```python
  # --- TASK-34000.36 (L-34): the entry point names the read-later count -----


  @pytest.mark.asyncio
  @pytest.mark.parametrize(
      ("count", "label"),
      [(None, "Review read-later"), (3, "Review read-later (3)")],
  )
  async def test_read_later_action_names_the_queue_count(count, label) -> None:
      """AC#6b. RED on 5f89b829c1: TypeError, no ``read_later_count``."""
      app = ModalHarness([], read_later_count=count)
      async with app.run_test(size=(80, 24)) as pilot:
          app.show()
          await pilot.pause()
          button = app.screen.query_one("#library-review-set-picker-read-later", Button)
          assert str(button.label) == label
          assert not button.disabled
          assert not app.screen.query("#library-review-set-picker-read-later-reason")


  @pytest.mark.asyncio
  async def test_read_later_action_is_disabled_with_a_reason_when_nothing_is_saved() -> None:
      """Review Focus 1: an empty queue is a disabled "○" action with its reason
      on screen, never a press that opens nothing."""
      from tldw_chatbook.Library.review_set_state import READ_LATER_EMPTY_REASON

      app = ModalHarness([], read_later_count=0)
      async with app.run_test(size=(80, 24)) as pilot:
          app.show()
          await pilot.pause()
          button = app.screen.query_one("#library-review-set-picker-read-later", Button)
          assert str(button.label) == "○ Review read-later (0)"
          assert button.disabled
          reason = app.screen.query_one("#library-review-set-picker-read-later-reason", Static)
          assert str(reason.renderable) == READ_LATER_EMPTY_REASON
          assert reason.region.height > 0 and reason.region.bottom <= 24


  @pytest.mark.asyncio
  async def test_read_later_action_by_key_dismisses_with_read_later_decision() -> None:
      """The user's Enter on the counted action resolves the same decision."""
      app = ModalHarness([], read_later_count=2)
      async with app.run_test(size=(80, 24)) as pilot:
          app.show()
          await pilot.pause()
          button = app.screen.query_one("#library-review-set-picker-read-later", Button)
          button.focus()
          await _until(pilot, lambda: app.screen.focused is button, "the action never took focus")
          await pilot.press("enter")
          await _until(pilot, lambda: app.results == [("read_later", "")], f"no decision: {app.results!r}")
  ```

- [ ] **Step 2: Write the worker REDs** in `Tests/UI/test_review_set_walker.py`

  In `_picker_fake`: make the pushed modal record its keywords (`async def push(rows, **kwargs)` appending `kwargs` to `fake._pushed_kwargs`), and give the fake a Media controller whose count is the real method, bound at call time so the file's old nodes still pass on the old code:

  ```python
      async def read_later_count():
          return await LibraryMediaController._library_read_later_count(fake)

      fake._media_controller = SimpleNamespace(_library_read_later_count=read_later_count)
  ```

  Append:

  ```python
  @pytest.mark.asyncio
  async def test_picker_worker_hands_the_picker_the_read_later_count(tmp_path):
      """AC#6b: the count is Home's counter over the real Media DB, so a trashed
      saved item is not counted. RED on 5f89b829c1: the push carries no keywords."""
      from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase

      media_db = MediaDatabase(db_path=str(tmp_path / "media.db"), client_id="t")
      ids = []
      for index in range(3):
          media_id, _uuid, _msg = media_db.add_media_with_keywords(
              title=f"Later {index}", media_type="document", content=f"c{index}"
          )
          ids.append(media_id)
          media_db.save_media_to_read_it_later(media_id)
      media_db.mark_as_trash(ids[1])
      fake = _picker_fake(_service(tmp_path), decision=None)
      fake.app_instance.media_db = media_db

      await fake._review_set_picker_worker()

      assert fake._pushed_kwargs == [{"read_later_count": 2}]


  @pytest.mark.asyncio
  async def test_picker_worker_passes_no_count_without_a_media_db(tmp_path):
      """No counter, no number: the picker keeps its plain label."""
      fake = _picker_fake(_service(tmp_path), decision=None)

      await fake._review_set_picker_worker()

      assert fake._pushed_kwargs == [{"read_later_count": None}]
  ```

- [ ] **Step 3: Create the real-store file** `Tests/UI/test_library_read_later_findable.py`

  File docstring: TASK-34000.36 L-34 and TASK-32910; the owner ruling (one place to find later items); everything here runs a real `MediaDatabase`, the real `LocalMediaReadingService` and the test app's real `LibraryCollectionsDB`, so "the same store" is a fact about one database. `pytestmark = pytest.mark.bootstrap_profile` (async tests need no asyncio mark: `asyncio_mode = "auto"`); `SIZE = (160, 45)`; `TITLES = ("Team handbook", "Paper retrieval practice", "Meeting notes", "Reading list")`.

  Imports at module top: `from types import SimpleNamespace`; `pytest`; `textual.widgets.Button`; `MediaDatabase` (`tldw_chatbook.DB.Client_Media_DB_v2`); `LocalMediaReadingService`, `MediaReadingScopeService` (`tldw_chatbook.Media`); `LibraryScreen`; `_build_test_app` (`Tests.UI.app_factory`); `LibraryProductionCSSHarness`, `_seed_conversations`, `_wait_for_condition`, `_wait_for_library_shell`, `_wait_for_selector` (`Tests.UI.test_library_shell`). Every new product name (`read_later_saved_notice`, the picker class) is imported inside the test that uses it.

  Helpers (later tasks reuse them):
  - `_real_library(tmp_path, *, saved: tuple[int, ...] = (), trashed: tuple[int, ...] = ())` → `(host, app, screen, db, ids, notices)`. It seeds one `MediaDatabase(db_path=str(tmp_path / "media.db"), client_id="task-34000-36")` with one `document` per title (`add_media_with_keywords`), saves `ids[i]` for each `i` in `saved` (in that order) and trashes `ids[i]` for each `i` in `trashed` (`mark_as_trash`). It builds the app as `Tests/UI/test_library_media_bulk_delete_real_db.py:_real_media_host` does (`_build_test_app()`, `library_new_profile_admission = False`, `_seed_conversations(app, [], media=[])`), then sets `app.media_db = db` and `app.media_reading_scope_service = MediaReadingScopeService(LocalMediaReadingService(db), None)`. It records `app.notify` calls as `(str(message), kwargs)` into `notices`, builds `screen = LibraryScreen(app)` and returns `LibraryProductionCSSHarness(app, screen=screen)`.
  - `_press_by_key(screen, pilot, selector) -> Button`: wait for the selector, `.focus()`, wait until `screen.focused is` it, then `pilot.press("enter")`.
  - `_open_by_link(screen, pilot, backing_id: int)`: `await screen._open_library_item_by_id("media", str(backing_id))`, then wait until `reader_session.loaded_id == f"local:media:{backing_id}"` and `pending_request is None`.
  - `_active_set(screen)`: `screen._review_set_service().get_active_review_set()`.
  - `_painted(host, region)`: as in Task 1.

  Tests:

  ```python
  async def test_read_later_confirmation_names_where_the_item_went(tmp_path):
      """AC#6a: a first-timer pressed Read later and could not find the item
      again. The confirmation now names the one place it can be found, with
      the count that place shows (owner ruling, 2026-12-13).

      Review Focus 2: Remove later says nothing about where it went.

      RED on 5f89b829c1: the save is silent -- no "Saved for later" notice.
      """
      from tldw_chatbook.Library.review_set_state import read_later_saved_notice

      host, app, screen, db, ids, notices = _real_library(tmp_path)
      async with host.run_test(size=SIZE) as pilot:
          await _wait_for_library_shell(screen, pilot)
          await _open_by_link(screen, pilot, ids[2])
          await _press_by_key(screen, pilot, "#library-media-read-later")
          await _wait_for_condition(
              pilot,
              lambda: any(text.startswith("Saved for later") for text, _ in notices),
              message=lambda: f"no Saved-for-later notice; notices={notices!r}",
          )
          saved = [(t, k) for t, k in notices if t.startswith("Saved for later")]
          assert saved == [
              ("Saved for later · find it in Media ▸ Sets ▸ Review read-later (1).",
               {"markup": False})
          ]
          assert saved[0][0] == read_later_saved_notice(1)
          assert db.count_read_it_later_media() == 1

          await _wait_for_condition(
              pilot,
              lambda: str(screen.query_one("#library-media-read-later", Button).label)
              == "Remove later",
              message="the toggle never showed the saved state",
          )
          await _press_by_key(screen, pilot, "#library-media-read-later")
          await _wait_for_condition(
              pilot,
              lambda: db.count_read_it_later_media() == 0
              and str(screen.query_one("#library-media-read-later", Button).label)
              == "Read later",
              message="Remove later never landed",
          )
          # P5: a notice would be sent after the detail refresh and an awaited
          # off-loop count, so absence is only evidence once the worker is done.
          await _wait_for_condition(
              pilot,
              lambda: not any(
                  w.name == "library_media_read_later_toggle" and not w.is_finished
                  for w in screen.workers
              ),
              message="the Read later toggle worker never finished",
          )
          assert [t for t, _ in notices if t.startswith("Saved for later")] == [saved[0][0]]


  async def test_sets_names_the_read_later_count_and_opens_those_items(tmp_path):
      """AC#6b: the place the confirmation names shows the count, and pressing
      it opens exactly the saved items, newest saved first.

      RED on 5f89b829c1: the label is "Review read-later", with no count.
      """
      from tldw_chatbook.Widgets.Library.library_review_set_picker import (
          LibraryReviewSetPickerDialog,
      )

      host, app, screen, db, ids, _notices = _real_library(tmp_path, saved=(0, 2))
      async with host.run_test(size=SIZE) as pilot:
          await _wait_for_library_shell(screen, pilot)
          screen.query_one("#library-row-browse-media", Button).press()  # setup
          await _wait_for_condition(  # P6: a first-page recompose replaces Sets
              pilot,
              lambda: screen._library_media_browse_controller.applied_result is not None,
              message="the Media page never applied",
          )
          await _press_by_key(screen, pilot, "#library-media-review-sets")
          await _wait_for_condition(
              pilot,
              lambda: isinstance(host.screen, LibraryReviewSetPickerDialog),
              message="the Sets picker never opened",
          )
          picker = host.screen
          button = picker.query_one("#library-review-set-picker-read-later", Button)
          assert str(button.label) == "Review read-later (2)"
          assert "Review read-later (2)" in _painted(host, button.region)
          button.focus()
          await _wait_for_condition(
              pilot, lambda: picker.focused is button, message="never focused"
          )
          await pilot.press("enter")
          expected = db.list_read_it_later_media_ids()
          await _wait_for_condition(
              pilot,
              lambda: _active_set(screen) is not None
              and screen._media_state.reader_session.loaded_id
              == f"local:media:{expected[0]}",
              message="the Read later set never opened in the Reader",
          )
          active = _active_set(screen)
          assert active.origin == "read_later"
          assert [item.backing_media_id for item in active.items] == expected
          banner = screen.query_one("#library-media-review-banner")
          assert "1 of 2" in _painted(host, banner.region)
  ```

- [ ] **Step 4: Run all the REDs and read the reasons**

  ```zsh
  t Tests/UI/test_review_set_picker_dialog.py -k "count or nothing_is_saved or by_key"
  t Tests/UI/test_review_set_walker.py -k "read_later_count or no_count"
  t Tests/UI/test_library_read_later_findable.py
  ```

  Expected on the code before the change:
  - dialog: `TypeError: … unexpected keyword argument 'read_later_count'` for every new node (capability-absent);
  - walker: `assert [{}] == [{'read_later_count': 2}]` and `assert [{}] == [{'read_later_count': None}]`;
  - findable: the confirmation test fails at its first wait (`no Saved-for-later notice; notices=[]`); the Sets test fails `assert 'Review read-later' == 'Review read-later (2)'`.

  Then run both edited files whole on the old code: every pre-existing node passes (the fake reaches the new name only at call time).

- [ ] **Step 5: Implement**
  - `review_set_state.py`: append the constants and the two pure functions (Interfaces above), with a comment naming TASK-34000.36 L-34 and the owner ruling.
  - `library_media_controller.py`: add `_library_read_later_count` (Interfaces). In `_start_library_media_read_later_toggle`, give the existing `run_worker(...)` call `name="library_media_read_later_toggle"` (P5; it is not exclusive, so no group is needed). In `_toggle_library_media_read_later`, record `saved_now = not currently_saved` only after the service call returned without raising. After `await self._refresh_library_media_detail(media_id)`, if `saved_now`: `count = await self._library_read_later_count()`, set `count = None` when it is 0 (ruling R4), then `notify(read_later_saved_notice(count), markup=False)` through `getattr(self.app_instance, "notify", None)`, as `_notify_library_media_read_later_warning` does. Import `read_later_saved_notice` inside the method.
  - `library_review_set_picker.py`: the constructor keyword, and the label, `disabled` and reason line described in Interfaces. Import `READ_LATER_EMPTY_REASON` and `read_later_entry_label` from `tldw_chatbook.Library.review_set_state`, and `library_disabled_action_label` from `tldw_chatbook.Library.library_shell_state`, at module top (the picker itself is imported lazily). Touch only the Read later `Button(...)` call and the new `Static` above the actions row. Leave line `:126` (Close) and the tooltip line alone.
  - `library_screen.py`: in `_review_set_picker_worker`, between collecting `rows` and pushing, `read_later_count = await self._media_controller._library_read_later_count()`, then `self._push_review_set_picker(rows, read_later_count=read_later_count)`. `_push_review_set_picker` takes the keyword and passes it to `LibraryReviewSetPickerDialog(rows, read_later_count=read_later_count)`. Update its docstring.

- [ ] **Step 6: Run green, then the Read later and review-set consumers**

  ```zsh
  t Tests/UI/test_library_read_later_findable.py
  tn Tests/UI/test_review_set_picker_dialog.py Tests/UI/test_review_set_walker.py Tests/Library/test_library_shell_state.py
  tn Tests/UI/test_library_media_actions_target_opened_item.py Tests/UI/test_library_media_actions_target_opened_item_extended.py Tests/UI/test_review_set_banner.py
  t Tests/UI/test_library_shell.py -k "read_later or review_set"
  tb Tests/UI/test_library_shell.py -k "read_later or review_set"
  ```

  Expected: all pass; the two shell runs agree node by node. The static-fake Read later pins (`test_library_shell.py`, `…target_opened_item…`) now also produce a notice without a count (the fake service does not write the test app's `media_db`, ruling R4); none of them pins notifications. If one does, STOP and report.

- [ ] **Step 7: Mutation controls.**
  (a) Notify on every successful toggle, not only a save (drop the `saved_now` guard): the confirmation test fails on the second `Saved for later` notice.
  (b) Make `read_later_entry_label` ignore the count: the dialog count node and the Sets test fail.
  (c) Compose the zero-count button enabled: the "nothing is saved" node fails.
  Restore each with Edit and re-run green.

- [ ] **Step 8: User Guide** `Docs/User_Guide/library/media-and-conversations.md`: the "Read later" ↔ "Remove later" row (`:500`) says a save confirms "Saved for later · find it in Media ▸ Sets ▸ Review read-later (N)." and a removal stays quiet. The Sets paragraph (`:560`) says **Review read-later (N)** shows how many items are saved; with none it reads "○ Review read-later (0)" with the reason under it.

- [ ] **Step 9: Ratchets, ADR, guards**
  - Raise the `library_media_controller.py` row ("TASK-34000.36 L-34: Read later names where the item went; the one read-later counter") and the `LibraryScreen` row (lines only; methods unchanged) to the measured sizes. Run `rat`.
  - `adr` (quote it), `mk`, `tcount` (expected 6).

- [ ] **Step 10: Commit**

  ```zsh
  cd $W && git add tldw_chatbook/Library/review_set_state.py \
    tldw_chatbook/UI/Library_Modules/library_media_controller.py \
    tldw_chatbook/Widgets/Library/library_review_set_picker.py \
    tldw_chatbook/UI/Screens/library_screen.py \
    Tests/UI/test_review_set_picker_dialog.py Tests/UI/test_review_set_walker.py \
    Tests/UI/test_library_read_later_findable.py \
    Tests/Architecture/test_library_modules_size_ratchet.py \
    Tests/Architecture/test_screen_size_ratchet.py \
    Docs/User_Guide/library/media-and-conversations.md
  git commit -m "fix(library-media): Read later says where the item went, and Sets counts it

  TASK-34000.36 L-34 (AC#6a, AC#6b): a save confirms \"Saved for later · find
  it in Media ▸ Sets ▸ Review read-later (N).\", and the picker's action shows
  the same count, read from the counter Home uses. An empty queue is a
  disabled \"○\" action with its reason on screen.

  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
  ```

  **Rebase notes.**
  - #4028 makes Close `compact=True` on the line after our hunk: keep both.
  - #4026 widens the picker CSS: keep it.
  - #4187 re-pins the Media controller row (12452) and the screen row: dev's value plus our measured growth.
  - #4187 also edits `media-and-conversations.md:499`, the line before our `:500` row: keep its wording and re-apply ours to the Read later row.
  - #4187 appends at the walker file's tail (`:1641+`), where this task appends: keep both blocks, ours after theirs.

---

## Task 3: TASK-32910 — Home's read-it-later link lands on the Read later set

TASK-32910's description and dossier §1 row AC#7, corrected by the pre-flight scan (P1).
- Home emits `{MEDIA_NAV_CONTEXT_BROWSE_SUBVIEW: MEDIA_BROWSE_SUBVIEW_READ_IT_LATER}` to the `media` route (`home_screen.py:133-135`), which resolves to Library (`screen_registry.py:323`).
- The app lays the alias default `{mode: "media"}` under it (`app_navigation.py:1011`, `shell_destinations.py:349`), so Library receives `{"mode": "media", "browse_subview": "read-it-later"}`.
- The app applies that **before** `switch_screen` (`:1048` vs `:1088`), so a reused Library receives it while suspended.
- Today the mode half lands on the Media list and nothing reads the other half: no set opens.
- Ruling R1: Library reads `browse_subview` and opens the same Read later set the Sets picker builds.

**Files:**
- Modify: `tldw_chatbook/UI/Library_Modules/library_unavailable_navigation.py` (`_apply_navigation_context_state`: its local `Constants` import at `:578-588`; one assignment after the `mutation_in_flight` guard, `:602-603`, before the character-admission branch)
- Modify: `tldw_chatbook/UI/Screens/library_screen.py`:
  - a class attribute near `_library_stage_pick_landing` (`:1700`);
  - `on_mount`, right after the pending-source worker (`:9691`);
  - `_apply_navigation_context_after_source_admission`, after its recompose and `_arm_library_row_entry_focus` (`:11703`);
  - the picker's `PICKER_READ_LATER` branch (`:31042-31045`);
  - two new methods beside `_review_read_later_pairs`.

  `_library_navigation_context_target_row` is **not** changed: the merged `mode: "media"` already picks `LIBRARY_ROW_BROWSE_MEDIA` (`screen_constants.py:463`).
- Modify: `tldw_chatbook/Constants.py:82-85` (the stale comment only)
- Modify: `Tests/Architecture/test_library_modules_size_ratchet.py` (`:1308`), `Tests/Architecture/test_screen_size_ratchet.py`
- Modify: `Docs/User_Guide/home.md:104`
- Test: `Tests/UI/test_library_read_later_findable.py`, `Tests/UI/test_review_set_walker.py` (three name tuples)

**Interfaces:**
- Consumes: Task 2's helpers in the findable file; the existing `_review_read_later_pairs()` and `_create_and_open_review_set(name, origin, pairs)`.
- Produces:
  - `LibraryScreen._pending_library_read_later_review: bool = False` (class attribute).
  - In `_apply_navigation_context_state`, right after `if self._prompts_state.mutation_in_flight: return` and **before** `if character_admission is not None:` (P2): `self._pending_library_read_later_review = context.get(MEDIA_NAV_CONTEXT_BROWSE_SUBVIEW) == MEDIA_BROWSE_SUBVIEW_READ_IT_LATER`. It is assigned on every admitted navigation, so the next one clears a stale flag. Nothing else changes there: the mode half already sets the destination.
  - `async LibraryScreen._open_read_later_review_set(self) -> None`: `pairs = await self._review_read_later_pairs()`, then `self._create_and_open_review_set("Read later", "read_later", pairs)`. Any exception is logged (`logger.opt(exception=True).warning`) and becomes `self._notify_review_set("Couldn't open your read-later items.", severity="error")`.
  - `LibraryScreen._start_pending_library_read_later_review(self) -> None`: if the flag is set, clear it and `self.run_worker(self._open_read_later_review_set(), exclusive=True, group="library_review_set", exit_on_error=False)`.
  - Consumption sites:
    - the mounted path (which also serves a suspended, reused Library): in `_apply_navigation_context_after_source_admission` after `await self.recompose()` and `self._arm_library_row_entry_focus(target_row_id)`;
    - the before-mount path: in `on_mount`, right after the `_pending_library_source_open` worker is started.

- [ ] **Step 1: Write the REDs** (append to `Tests/UI/test_library_read_later_findable.py`)

  ```python
  # --- TASK-32910: Home's read-it-later link ----------------------------------


  def _home_read_later_context() -> dict:
      """The context the app actually delivers for Home's suggestion (P1): the
      ``media`` alias default laid under Home's own key, as
      ``app_navigation.py:1011`` merges them."""
      from tldw_chatbook.Constants import TAB_MEDIA
      from tldw_chatbook.UI.Navigation.shell_destinations import LEGACY_ROUTE_NAV_CONTEXTS
      from tldw_chatbook.UI.Screens.home_screen import _home_primary_action_context

      home = _home_primary_action_context(SimpleNamespace(action_id="review_read_later"))
      return {**LEGACY_ROUTE_NAV_CONTEXTS[TAB_MEDIA], **home}


  @pytest.mark.parametrize("arm", ["mounted", "before-mount", "reused-suspended"])
  async def test_home_read_it_later_link_lands_on_the_read_later_set(tmp_path, arm):
      """TASK-32910 AC#1/#2, asserting the landing view, not that navigation
      happened. Three ways the app delivers the context: to a mounted
      Library, before Library mounts, and to a reused Library while it is
      suspended (the app applies context before ``switch_screen``).

      RED on 5f89b829c1: the merged context's mode lands Library on the Media
      list, and nothing reads ``browse_subview``, so no review set opens.
      """
      from textual.screen import Screen

      from tldw_chatbook.Constants import TAB_MEDIA
      from tldw_chatbook.Library.library_shell_state import LIBRARY_ROW_BROWSE_MEDIA
      from tldw_chatbook.UI.Navigation.screen_registry import resolve_screen_route

      context = _home_read_later_context()
      assert context == {"mode": "media", "browse_subview": "read-it-later"}
      assert resolve_screen_route(TAB_MEDIA).class_name == "LibraryScreen"
      host, app, screen, db, ids, _notices = _real_library(tmp_path, saved=(1, 3))
      if arm == "before-mount":
          screen.apply_navigation_context(context)
      async with host.run_test(size=SIZE) as pilot:
          await _wait_for_library_shell(screen, pilot)
          if arm == "mounted":
              screen.apply_navigation_context(context)
          elif arm == "reused-suspended":
              await host.push_screen(Screen())
              await _wait_for_condition(
                  pilot, lambda: host.screen is not screen, message="Library never suspended"
              )
              screen.apply_navigation_context(context)  # app_navigation.py:1048
              await host.pop_screen()                   # ... then the switch, :1088
              await _wait_for_condition(
                  pilot, lambda: host.screen is screen, message="Library never resumed"
              )
          expected = db.list_read_it_later_media_ids()
          await _wait_for_condition(
              pilot,
              lambda: _active_set(screen) is not None
              and screen._media_state.reader_session.loaded_id
              == f"local:media:{expected[0]}"
              and screen._media_state.reader_session.pending_request is None,
              message=lambda: (
                  f"never landed: row={screen._library_selected_row_id!r} "
                  f"set={_active_set(screen)!r} "
                  f"session={screen._media_state.reader_session!r}"
              ),
          )
          assert screen._library_selected_row_id == LIBRARY_ROW_BROWSE_MEDIA
          assert _active_set(screen).origin == "read_later"
          assert [i.backing_media_id for i in _active_set(screen).items] == expected
          banner = screen.query_one("#library-media-review-banner")
          painted = _painted(host, banner.region)
          assert "Read later" in painted and "1 of 2" in painted
  ```

  TASK-32910 AC#3 ("has a reader") is proven by this behaviour, not by a source-text check: the context the app delivers is the one the test applies.

  In `Tests/UI/test_review_set_walker.py`, add `"_open_read_later_review_set"` to the name tuple of the three read-later picker tests (`test_picker_worker_read_later_builds_a_set_in_saved_order`, `…_empty_notifies_without_a_set`, `test_read_later_pairs_run_against_the_real_media_db`). Their loops bind through `getattr(LibraryScreen, name)` once per loop, so `_LIBRARY_UNBOUND_TEST_CALLS` does not move.

- [ ] **Step 2: Run the REDs and read the reasons**

  ```zsh
  t Tests/UI/test_library_read_later_findable.py -k home_read_it_later
  t Tests/UI/test_review_set_walker.py -k read_later
  ```

  Expected on the code before the change: all three arms fail at the wait with `never landed: row='browse-media' set=None …` (on the Media list, nothing open). The three walker nodes fail with `AttributeError: … '_open_read_later_review_set'` (capability-absent).

- [ ] **Step 3: Implement**
  - The assignment, the attribute, the two methods and the two consumption sites, as in Interfaces. Add `MEDIA_BROWSE_SUBVIEW_READ_IT_LATER` and `MEDIA_NAV_CONTEXT_BROWSE_SUBVIEW` to `_apply_navigation_context_state`'s local `Constants` import (that module imports them lazily; keep it that way).
  - The picker's `PICKER_READ_LATER` branch becomes `await self._open_read_later_review_set(); return`.
  - `Constants.py:82-85`: replace the comment (it still describes the retired MediaScreen) with: "Home's read-it-later suggestion writes this to the `media` route, which resolves to LibraryScreen; the alias adds `mode: media`, and Library opens the Read later review set in the Reader (TASK-32910)."
  - **STOP condition (widened, P1).** For any arm, and especially before-mount and reused-suspended: if the Reader opens and something then moves it, do not paper over it with a longer wait. Triggers:
    - the first Media page, or `on_screen_resume`'s visit refresh, puts the view back to `list` or changes `loaded_id`;
    - `reader_session.pending_request` never settles.

    STOP and report the session, view and active set after each step (apply, page applied, resume), so the coordinator can move consumption, for example to where the pending media deep link is consumed, or to after the resume refresh.

- [ ] **Step 4: Run green, then the navigation and Home consumers**

  ```zsh
  t Tests/UI/test_library_read_later_findable.py
  t Tests/UI/test_review_set_walker.py
  tn Tests/UI/test_home_screen.py -k "read_it_later or read_later"
  tn Tests/UI/test_library_canvas_scoped_sync.py Tests/UI/test_library_screen_reuse.py Tests/UI/test_screen_navigation.py
  tn Tests/Home/test_dashboard_state.py
  t Tests/UI/test_library_shell.py -k "navigation_context or deep_link or read_later"
  tb Tests/UI/test_library_shell.py -k "navigation_context or deep_link or read_later"
  ```

  Expected: all pass. `test_home_read_it_later_primary_lands_on_queue_subview` still holds unchanged (it pins Home's emission, ruling R1). A RecoveryRequired red in a navigation file is compared with `tb`/`tw` and reported, not fixed.

- [ ] **Step 5: Mutation controls.**
  (a) Assign `False` instead of the comparison in `_apply_navigation_context_state`: all three arms fail.
  (b) Remove only the `on_mount` consumption: the before-mount arm fails, and the other two pass.
  (c) Remove only the after-recompose consumption: the mounted and reused-suspended arms fail, and before-mount passes.
  (d) Move the assignment after the character-admission branch: no arm changes. That is P2's ordering, which a review checks by reading; say so in the report.
  Restore each with Edit and re-run green.

- [ ] **Step 6: User Guide** `Docs/User_Guide/home.md:104`: the read-it-later row opens Library ▸ Media with your Read later items as a review set, the Reader on the newest saved item ("Reviewing: Read later — 1 of N").

- [ ] **Step 7: Ratchets, ADR, guards.** Raise the `library_unavailable_navigation.py` row (0 slack) and the `LibraryScreen` row (lines and methods +2) by the measured growth ("TASK-32910: Home's read-it-later link lands on the Read later set"). Run `rat`, then `adr`, `mk`, `tcount` (expected 6).

- [ ] **Step 8: Commit**

  ```zsh
  cd $W && git add tldw_chatbook/UI/Screens/library_screen.py \
    tldw_chatbook/UI/Library_Modules/library_unavailable_navigation.py \
    tldw_chatbook/Constants.py Docs/User_Guide/home.md \
    Tests/UI/test_library_read_later_findable.py Tests/UI/test_review_set_walker.py \
    Tests/Architecture/test_library_modules_size_ratchet.py \
    Tests/Architecture/test_screen_size_ratchet.py
  git commit -m "fix(library): Home's read-it-later link lands on the Read later set

  TASK-32910: the media route resolves to Library, whose alias adds mode
  media, so the link landed on the Media list and nothing read Home's
  browse_subview key. Library now reads it and opens the same Read later
  review set the Sets picker builds: mounted, not yet mounted, or reused
  while suspended.

  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
  ```

  **Rebase notes (#4051).**
  - #4051 inserts at `on_mount` `:9665` and in `_apply_navigation_context_state`: keep both. Our assignment stays after the `mutation_in_flight` guard and before the character branch.
  - #4051 wraps the `_arm_library_row_entry_focus` line (`:11703`) in an `if/else`. Put our `_start_pending_library_read_later_review()` call **after** the whole `if/else`, so both branches reach it, then re-run the three arms.
  - #4051 also touches `_library_navigation_context_target_row` (`:11553`), which this task does not edit.
  - Rows: `library_unavailable_navigation.py` becomes #4051's 853 plus our growth, and the screen row its (33723, 1324) plus ours.

---

## Task 4: L-34 AC#7 check — Home's count and the Read later set count the same store

Spec AC#7 ("checked once TASK-32910 lands"). Both sides read one predicate (`Client_Media_DB_v2.py:3754-3830`; deleted and trashed rows excluded), and a review set caps at 500 (`review_set_state.REVIEW_SET_CAP`). This task pins that agreement at the user's level with the input most likely to split it: a saved item that was later trashed.

**Files:**
- Test: `Tests/UI/test_library_read_later_findable.py`

**Interfaces:**
- Consumes: Task 3's landing; Task 2's picker count; `TldwCli._local_read_later_count` (`app.py:1918`); `choose_next_best_action` and `HomeDashboardInput` (`Home/dashboard_state.py:406`, `:235`).

- [ ] **Step 1: Write the check**

  ```python
  async def test_home_count_and_the_read_later_set_agree_when_a_saved_item_is_trashed(tmp_path):
      """AC#7: Home's "Read-it-later: N items", the set its link opens, and the
      Sets entry count one store and show the same items -- with a saved item
      trashed after it was saved.

      RED on 5f89b829c1: the link opens no set (TASK-32910). After Task 3 it
      passes; the mutation below proves it would catch the stores drifting.
      """
      from tldw_chatbook.Constants import TAB_MEDIA
      from tldw_chatbook.Home.dashboard_state import HomeDashboardInput, choose_next_best_action
      from tldw_chatbook.UI.Navigation.shell_destinations import LEGACY_ROUTE_NAV_CONTEXTS
      from tldw_chatbook.UI.Screens.home_screen import _home_primary_action_context
      from tldw_chatbook.Widgets.Library.library_review_set_picker import (
          LibraryReviewSetPickerDialog,
      )

      host, app, screen, db, ids, _notices = _real_library(
          tmp_path, saved=(0, 1, 2), trashed=(1,)
      )
      home_count = app._local_read_later_count()
      assert home_count == 2
      action = choose_next_best_action(
          HomeDashboardInput(model_ready=True, has_library_content=True,
                             console_ready=True, read_later_count=home_count)
      )
      assert action.label == "Read-it-later: 2 items"
      # P1: what the app delivers for Home's action on the ``media`` route.
      assert action.target_route == TAB_MEDIA
      context = {
          **LEGACY_ROUTE_NAV_CONTEXTS[action.target_route],
          **_home_primary_action_context(action),
      }
      async with host.run_test(size=SIZE) as pilot:
          await _wait_for_library_shell(screen, pilot)
          screen.apply_navigation_context(context)
          await _wait_for_condition(
              pilot, lambda: _active_set(screen) is not None,
              message="Home's link opened no set",
          )
          live = [i.backing_media_id for i in _active_set(screen).items]
          assert len(live) == home_count
          assert live == db.list_read_it_later_media_ids()
          assert ids[1] not in live
          await _wait_for_condition(  # P6: Sets only after the Media page applied
              pilot,
              lambda: screen._library_media_browse_controller.applied_result is not None,
              message="the Media page never applied",
          )
          await _press_by_key(screen, pilot, "#library-media-review-sets")
          await _wait_for_condition(
              pilot, lambda: isinstance(host.screen, LibraryReviewSetPickerDialog),
              message="the Sets picker never opened",
          )
          label = str(host.screen.query_one("#library-review-set-picker-read-later", Button).label)
          assert label == f"Review read-later ({home_count})"
  ```

  Check `HomeDashboardInput`'s required fields at `dashboard_state.py:235` before relying on the four keywords (`Tests/Home/test_dashboard_state.py:1588-1597` builds the same input).

- [ ] **Step 2: Run it on the code before Task 3 and after.**

  ```zsh
  t Tests/UI/test_library_read_later_findable.py -k agree_when_a_saved_item_is_trashed
  cp $W/Tests/UI/test_library_read_later_findable.py $WB/Tests/UI/ && \
    tb Tests/UI/test_library_read_later_findable.py -k agree_when_a_saved_item_is_trashed; \
    rm -f $WB/Tests/UI/test_library_read_later_findable.py
  ```

  Expected: HEAD passes; base fails `Home's link opened no set` (the RED). The file imports its new product names only inside test bodies, so it collects on base. Always remove the copy from `$WB`.

- [ ] **Step 3: Mutation control (P4).** In `LibraryMediaController._library_read_later_count`, pass `include_trash=True` to the counter: the picker reads "Review read-later (3)" and the last assert fails while Home still says 2. (A lister mutation in `_review_read_later_pairs` cannot bite: titles come from the trash-filtered `search_media`, so the trashed id drops out anyway.) Restore with Edit and re-run green.

- [ ] **Step 4: Guards.** `tcount` (expected 6). No product change, so no ratchet or ADR run.

- [ ] **Step 5: Commit**

  ```zsh
  cd $W && git add Tests/UI/test_library_read_later_findable.py
  git commit -m "test(library): Home's read-it-later count and the set it opens agree

  TASK-34000.36 L-34 AC#7: with a saved item trashed, Home's count, the Read
  later set its link opens and the Sets entry's count are one store and the
  same items.

  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
  ```

---

## Task 5: L-11 — Enabled says on or off in words, and a disabled built-in row has no ✓ (AC#1, AC#2)

Dossier §1 rows AC#1 and AC#2. The preview composes `Static(" Enabled ")` beside a `Switch` (`library_skill_work_pane.py:169-175`). Painted, the on and off states are identical; only colour differs. The row's ✓ is the trust glyph (`Library/library_skills_state.py:957`), and `· Disabled` is appended last (`library_skills_canvas.py:1341-1351`), so truncation cuts it first.

**Files:**
- Modify: `tldw_chatbook/Widgets/Library/library_skills_canvas.py` (two new pure functions beside `skill_context_toggle_label`, `:530-551`; the row label in `_compose_list`, `:1341-1351`)
- Modify: `tldw_chatbook/Widgets/Library/library_skill_work_pane.py` (the import `:10`; the preview toolbar `:169-175`)
- Modify: `tldw_chatbook/UI/Library_Modules/library_skills_builtin_controller.py` (the import `:18`; `handle_library_skill_builtin_enabled`, `:199-211`)
- Modify: `tldw_chatbook/UI/Screens/library_screen.py` (the delegator `:23870-23874`; drop `Switch` from the import at `:56` once `grep -n "Switch" tldw_chatbook/UI/Screens/library_screen.py` shows no other use)
- Modify: the two ratchet files (measure; raise only what grew)
- Modify: `Docs/User_Guide/library/skills.md` (`:95-120`)
- Test: `Tests/UI/test_library_skills_builtin_rows.py`; create `Tests/UI/test_library_skills_builtin_journeys.py`

**Interfaces:**
- Produces, in `library_skills_canvas.py`:
  - `skill_builtin_enabled_label(enabled: bool) -> str` → `library_toggle_label("Enabled", ("on", "off"), 0 if enabled else 1)`, which is "Enabled: ✓ on ⇄ off" when on and "Enabled: on ⇄ ✓ off" when off.
  - `skill_list_row_label(row: SkillListRow) -> str`: the whole row Button label, markup-escaped name included. The glyph slot is `" "` for a built-in with `builtin_disabled`, otherwise `row.trust_glyph`. The suffix is `" · " + trust_label` when there is one; then `" · Disabled · Built-in"` for a disabled built-in, `" · Built-in"` for an enabled one, and `" · overrides built-in"` for an overriding copy (Task 6 changes that word). `"› "` leads when `row.selected`. So a disabled built-in reads `"  character-creator · Disabled · Built-in"` (`"›   character-creator · Disabled · Built-in"` when selected), and an enabled one `"✓ character-creator · Built-in"`.
- The toggle is `Button(skill_builtin_enabled_label(...), id="library-skill-builtin-enabled", classes="library-canvas-action", compact=True)`. Same id, so the canvas's same-ID focus preservation keeps focus on it across the recompose.
- `LibrarySkillsBuiltinController.handle_library_skill_builtin_enabled(self, event: Button.Pressed) -> None`. Target = `not preview["enabled"]`. Write the flipped preview synchronously (`s._library_skill_builtin_preview = {**preview, "enabled": target}`), then schedule `_set_library_skill_builtin_enabled(name, target)` in the existing group. A second press before the worker runs therefore flips back (Review Focus 4).
- Screen: `@on(Button.Pressed, "#library-skill-builtin-enabled") def handle_library_skill_builtin_enabled(self, event: Button.Pressed)`.

- [ ] **Step 1: Write the unit and pane REDs** in `Tests/UI/test_library_skills_builtin_rows.py`

  Re-pin, then retire:
  - Rename `test_preview_pane_is_read_only_markdown_with_customize_and_switch` to `…_with_customize_and_enabled_toggle` (whole-file census entry; confirm with `grep -n "customize_and_switch" scripts/ui_pr_gate_census.txt`, expected no hit). Its Switch asserts become `toggle = app.query_one("#library-skill-builtin-enabled", Button)` and `str(toggle.label) == "Enabled: ✓ on ⇄ off"`.
  - Delete `test_preview_enabled_label_hugs_its_text_under_the_app_stylesheet`. Its claim (TASK-33003.22: a static label pushed the Switch off a 211-column screen) needs a separate label, which no longer exists. The painted test below proves the toggle is whole on screen at 80 and 120 columns. Say so in the commit body.
  - Remove `Switch` from the file's imports.

  Add `class _StyledPreviewApp(ConsolidatedCSSApp)` with `CSS_PATH = [str(path) for path in APP_STYLESHEETS]` and `__init__(self, *, enabled: bool = True, **preview_extra)`. Its `compose` yields `LibrarySkillWorkPane(mode="preview", builtin_preview={"name": NAME, "content": "# Character Creator\n", "enabled": enabled, **preview_extra}, id="library-skill-work-pane")`. Task 7 passes `copy_needs_review=` through `preview_extra`, and leaves it out for its "missing" case. Then append:

  ```python
  # --- TASK-34000.36 (L-11): the value in words --------------------------------


  def test_builtin_enabled_label_states_its_value_in_text():
      """AC#1 (copy). RED on 5f89b829c1: ImportError (capability-absent)."""
      from tldw_chatbook.Widgets.Library.library_skills_canvas import (
          skill_builtin_enabled_label,
      )

      assert skill_builtin_enabled_label(True) == "Enabled: ✓ on ⇄ off"
      assert skill_builtin_enabled_label(False) == "Enabled: on ⇄ ✓ off"


  @pytest.mark.parametrize("size", [(120, 36), (80, 24)])
  def test_builtin_enabled_control_says_on_or_off_in_text(size):
      """AC#1, painted under the app stylesheet: a monochrome capture tells the
      two states apart. RED on 5f89b829c1: both states paint
      'Customize      Enabled ▊▔▔▔▔▔▔▔▔▎' (dossier probe)."""

      async def painted(enabled: bool) -> str:
          app = _StyledPreviewApp(enabled=enabled)
          async with app.run_test(size=size) as pilot:
              await pilot.pause()
              return "\n".join(s.text for s in app.screen._compositor.render_strips())

      on, off = asyncio.run(painted(True)), asyncio.run(painted(False))
      assert "Enabled: ✓ on ⇄ off" in on
      assert "Enabled: on ⇄ ✓ off" in off


  def test_disabled_builtin_row_never_reads_as_enabled():
      """AC#2: no ✓ on a disabled built-in, and "Disabled" ahead of "Built-in"
      so truncation keeps it. RED on 5f89b829c1: ImportError (capability-absent);
      the row read '› ✓ character-creator · Built-in · Disabled'."""
      from dataclasses import replace

      from tldw_chatbook.Widgets.Library.library_skills_canvas import skill_list_row_label

      row = _rows([{"name": NAME, "source": "builtin", "builtin_disabled": True}])[NAME]
      assert skill_list_row_label(row) == "  character-creator · Disabled · Built-in"
      assert skill_list_row_label(replace(row, selected=True)) == (
          "›   character-creator · Disabled · Built-in"
      )
      enabled = _rows([{"name": NAME, "source": "builtin"}])[NAME]
      assert skill_list_row_label(enabled) == "✓ character-creator · Built-in"


  def test_two_quick_enabled_presses_end_where_they_started(monkeypatch):
      """Review Focus 4: each press flips from the last press, not from a value
      a pending worker has not written yet. RED on 5f89b829c1: the handler
      reads ``event.value`` (the Switch contract) -- AttributeError."""
      monkeypatch.setattr(lsbc, "_sync_library_canvas", lambda *a, **k: True)
      fake = _controller_stand_in(app_instance=SimpleNamespace(app_config={}))
      fake._library_skill_builtin_preview = {"name": NAME, "enabled": True}
      targets: list[tuple[str, bool]] = []

      async def _done() -> None:
          return None

      def record(name, enabled):
          targets.append((name, enabled))
          return _done()

      fake.builtin._set_library_skill_builtin_enabled = record
      event = SimpleNamespace(
          button=SimpleNamespace(id="library-skill-builtin-enabled"), stop=lambda: None
      )
      fake.builtin.handle_library_skill_builtin_enabled(event)
      fake.builtin.handle_library_skill_builtin_enabled(event)
      assert targets == [(NAME, False), (NAME, True)]
      assert fake._library_skill_builtin_preview["enabled"] is True
  ```

- [ ] **Step 2: Create the real-Library file** `Tests/UI/test_library_skills_builtin_journeys.py`

  File docstring: TASK-34000.36 L-11/L-28 on the real Library screen; real `LocalSkillsService` and `SkillsScopeService` (the dossier's scratch Pilot recipe); a real `SkillTrustService` for the trust arm; painted claims under `LibraryProductionCSSHarness`. `pytestmark = pytest.mark.bootstrap_profile` (auto asyncio mode); `NAME = "character-creator"`; `import tldw_chatbook.app  # noqa: F401` at collection time (as `test_library_skills_builtin_rows.py` does); `from tldw_chatbook.UI.Library_Modules import library_skills_builtin_controller as lsbc`. Other imports at module top:
  - `pytest`; `Button`, `Static`, `TextArea` (`textual.widgets`);
  - `LocalSkillsService` (`tldw_chatbook.Skills_Interop.local_skills_service`), `SkillsScopeService` (`…skills_scope_service`);
  - `_build_test_app` (`Tests.UI.app_factory`);
  - `LibraryProductionCSSHarness`, `_active_library_screen`, `_wait_for_condition`, `_wait_for_library_shell`, `_wait_for_selector` (`Tests.UI.test_library_shell`).

  New product names (`skill_builtin_customize_consequence`, the copy constants) are imported inside the tests.

  Helpers (Tasks 6 and 7 reuse them):
  - `_skills_app(tmp_path, *, disabled: bool = False, trust=None)` → `(host, app, local)`. Set `app.app_config.setdefault("skills", {})["disabled_builtins"] = [NAME] if disabled else []` and `app.library_new_profile_admission = False`. Build `LocalSkillsService(store_dir=tmp_path / "store", trust_service=trust, allow_untrusted_without_trust_service=trust is None, policy_enforcer=None, builtin_disabled_loader=lambda: frozenset(app.app_config.get("skills", {}).get("disabled_builtins", [])))`. Wire the empty static Notes, Media and Conversation services from `Tests.UI.test_destination_shells`, and `app.skills_scope_service = SkillsScopeService(local_service=local, server_service=None, policy_enforcer=None)`. Return `LibraryProductionCSSHarness(app)`.
  - `_ready_trust(tmp_path)`: the dossier's `probe_customize_trust.py` recipe, with the marker inside the trust store (P8). Set `trust_dir = tmp_path / "trust"`, then `SkillTrustService(skills_dir=tmp_path / "store" / "skills", trust_store=SkillTrustStore(store_dir=trust_dir, marker_store=FileSkillTrustGenerationMarkerStore(trust_dir / "marker.json", store_dir=trust_dir)))`. That is the only layout the marker store's docstring supports (`skill_trust_store.py:132-145`); the probe's marker outside the store dir is the anti-pattern it names. Then `unlock_with_passphrase("passphrase", salt=b"7" * 32)`. Call `bootstrap_trust()` after the `LocalSkillsService` exists.
  - `_open_skills(screen, pilot)`: setup press of `#library-row-browse-skills`, then wait for `#library-skill-row-{NAME}`.
  - `_row_labels(screen) -> list[str]` (`str(b.label)` for `#library-skills-list Button`), `_press_by_key`, `_painted`, and `_record_focus(monkeypatch, screen) -> list` (records every `set_focus` write, then calls through).

  First test:

  ```python
  @pytest.mark.parametrize("size", [(120, 36), (80, 24)])
  async def test_disabled_builtin_reads_off_in_words_and_turns_on_by_key(tmp_path, monkeypatch, size):
      """AC#1, AC#2 on the real screen: the disabled row has no ✓ and says
      Disabled; the toggle says off; Enter turns it on, the label, the row and
      the saved config follow, and focus never leaves the toggle.

      RED on 5f89b829c1: the painted row is '✓ character-creator · Built-in ·
      Disabled' (or cut before "Disabled"), and there is no Button toggle.
      """
      saved: list = []
      monkeypatch.setattr(lsbc, "save_setting_to_cli_config", lambda *a: saved.append(a) or True)
      host, app, _local = _skills_app(tmp_path, disabled=True)
      async with host.run_test(size=size) as pilot:
          screen = _active_library_screen(host)
          await _wait_for_library_shell(screen, pilot)
          await _open_skills(screen, pilot)
          row = screen.query_one(f"#library-skill-row-{NAME}", Button)
          painted_row = _painted(host, row.region)
          assert "Disabled" in painted_row and "✓" not in painted_row
          await _press_by_key(screen, pilot, f"#library-skill-row-{NAME}")
          toggle = await _wait_for_selector(screen, pilot, "#library-skill-builtin-enabled")
          assert str(toggle.label) == "Enabled: on ⇄ ✓ off"
          assert "Enabled: on ⇄ ✓ off" in _painted(host, toggle.region)
          toggle.focus()
          await _wait_for_condition(pilot, lambda: screen.focused is toggle, message="toggle never focused")
          writes = _record_focus(monkeypatch, screen)
          await pilot.press("enter")
          await _wait_for_condition(
              pilot,
              lambda: str(screen.query_one("#library-skill-builtin-enabled", Button).label)
              == "Enabled: ✓ on ⇄ off"
              and NAME not in app.app_config["skills"]["disabled_builtins"]
              and bool(saved)
              and f"› ✓ {NAME} · Built-in" in _row_labels(screen),
              message=lambda: f"label/config/row never followed: rows={_row_labels(screen)!r} saved={saved!r}",
          )
          # Every write, not just the end state: a detour would be hidden by it.
          assert all(w.id == "library-skill-builtin-enabled" for w in writes if w is not None)
          assert screen.focused.id == "library-skill-builtin-enabled"
  ```

- [ ] **Step 3: Run the REDs and read the reasons**

  ```zsh
  t Tests/UI/test_library_skills_builtin_rows.py
  t Tests/UI/test_library_skills_builtin_journeys.py
  ```

  Expected on the code before the change: the four new unit/pane nodes fail as their docstrings state; the renamed node fails on `query_one(..., Button)` (it is a Switch); the journey fails on `"✓" not in painted_row`; the rest of the file passes.

- [ ] **Step 4: Implement**
  - `library_skills_canvas.py`: the two functions (Interfaces), with docstrings naming TASK-34000.36 L-11. `_compose_list` uses `skill_list_row_label(row)` and stops building the label inline. The "overrides built-in" word stays for Task 6.
  - `library_skill_work_pane.py`: replace the `Static(" Enabled ")` and the `Switch` with the Button; drop `Switch` from the import; import `skill_builtin_enabled_label` from `.library_skills_canvas`. Leave the `Customize` Button and the rest of the toolbar as they are (#4026 inserts `‹ Back` before Customize).
  - `library_skills_builtin_controller.py`: the handler (Interfaces); drop `Switch` from the import.
  - `library_screen.py`: the delegator's decorator and type; drop `Switch` from the import.

- [ ] **Step 5: Run green, then the Skills consumers**

  ```zsh
  t Tests/UI/test_library_skills_builtin_rows.py Tests/UI/test_library_skills_builtin_journeys.py
  tn Tests/UI/test_library_skills_canvas.py Tests/UI/test_library_skill_editor_journeys.py Tests/UI/test_library_skill_import_trust_journeys.py Tests/UI/test_library_skill_files_journeys.py Tests/UI/test_library_choice_strips.py Tests/Skills/test_builtin_skills.py
  t Tests/UI/test_library_shell.py -k "skill"
  tb Tests/UI/test_library_shell.py -k "skill"
  ```

  Expected: all pass except the known dev red in `test_builtin_skills.py` (confirm with `tb`). If focus leaves the toggle after Enter, STOP and report the recorded writes; do not loosen the assertion.

- [ ] **Step 6: Mutation controls.**
  (a) Keep `row.trust_glyph` on a disabled built-in: the row unit and the journey fail.
  (b) Make the toggle's label a fixed "Enabled": both painted sizes fail.
  (c) Drop the synchronous preview flip in the handler: the two-presses node fails.
  Restore each with Edit and re-run green.

- [ ] **Step 7: User Guide** `Docs/User_Guide/library/skills.md` "Built-in skills":
  - the row reads **✓ … · Built-in**, or **Disabled · Built-in** with no ✓;
  - reword `:99-100`, which says a built-in "always shows ✓": an enabled built-in shows ✓, and a disabled one shows none;
  - the Enabled control reads **Enabled: ✓ on ⇄ off**, and one press switches it.

- [ ] **Step 8: Ratchets, ADR, guards.** `rat` (raise the built-in controller row or the screen row only if they measure over; the screen loses one import line). Then `adr`, `mk`, `tcount` (expected 8).

- [ ] **Step 9: Commit**

  ```zsh
  cd $W && git add tldw_chatbook/Widgets/Library/library_skills_canvas.py \
    tldw_chatbook/Widgets/Library/library_skill_work_pane.py \
    tldw_chatbook/UI/Library_Modules/library_skills_builtin_controller.py \
    tldw_chatbook/UI/Screens/library_screen.py \
    Tests/UI/test_library_skills_builtin_rows.py Tests/UI/test_library_skills_builtin_journeys.py \
    Tests/Architecture/test_library_modules_size_ratchet.py Tests/Architecture/test_screen_size_ratchet.py \
    Docs/User_Guide/library/skills.md
  git commit -m "fix(library-skills): Enabled says on or off in words; a disabled row has no ✓

  TASK-34000.36 L-11 (AC#1, AC#2): the built-in preview's Switch painted the
  same in both states. It is now the house toggle, \"Enabled: ✓ on ⇄ off\".
  A disabled built-in row drops the trust ✓ and puts Disabled before
  Built-in. Retires the TASK-33003.22 label-width pin: the toggle carries
  its own label, and the painted test covers it at 80 and 120 columns.

  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
  ```

  **Rebase note.** #4026 inserts `‹ Back` before Customize in the same toolbar and leaves our lines alone; keep both. #4028's ASCII glyph map does not reach `library_toggle_label`; that is a follow-up.

---

## Task 6: L-28 part 1 — an overriding copy says it replaces the built-in, and its pane offers Reset to built-in (AC#4, reset half)

Dossier §1 row AC#4 and Q2. The user copy replaces the built-in record (`local_skills_service.py:471-474`) and its row reads "overrides built-in" (`library_skills_canvas.py:1347-1348`), with no way back short of Delete. Deleting the copy brings the built-in back (`Tests/Skills/test_builtin_skills.py:147-162`). This task lands Reset for any overriding copy; Task 7 makes Customize open the copy.

**Files:**
- Modify: `tldw_chatbook/Library/library_skills_state.py` (`SkillEditorState`, `:680-730`; `build_skill_editor_state`, `:1043-1130`)
- Modify: `tldw_chatbook/UI/Library_Modules/library_skills_state.py` (`LibrarySkillsState`, after `builtin_preview`, `:344`)
- Modify: `tldw_chatbook/Widgets/Library/library_skills_canvas.py` (copy constants; `skill_list_row_label`'s override word; `__init__`/`sync_state` keyword)
- Modify: `tldw_chatbook/Widgets/Library/library_skill_work_pane.py` (`compose`, `:79`; new methods; `restore_workflow_focus`, `:257-268`)
- Modify: `tldw_chatbook/UI/Library_Modules/library_skills_builtin_controller.py` (new handler and worker, after `_customize_library_skill_builtin`'s neighbours, away from `:162-197`)
- Modify: `tldw_chatbook/UI/Library_Modules/library_skills_controller.py` (`_library_skills_canvas_kwargs`, `:993-1030`)
- Modify: `tldw_chatbook/UI/Screens/library_screen.py` (`_reset_library_skill_editor_state`, `:23834-23862`; a delegator beside the built-in ones, `:23864-23874`)
- Modify: the two ratchet files; `Docs/User_Guide/library/skills.md`
- Test: `Tests/UI/test_library_skills_builtin_rows.py`, `Tests/UI/test_library_skills_builtin_journeys.py`

**Interfaces:**
- Consumes: Task 5's `skill_list_row_label`.
- Produces:
  - `SkillEditorState.overrides_builtin: bool = False`, set by `build_skill_editor_state` from `bool(detail.get("overrides_builtin"))` (the service's `get_skill` carries it: `SkillResponse` allows extras).
  - `LibrarySkillsState.builtin_reset_confirming: bool = False` (controller shim `_library_skill_builtin_reset_confirming`, generated). The screen's `_reset_library_skill_editor_state` sets it False.
  - In `library_skills_canvas.py`:
    - `SKILL_REPLACES_BUILTIN_COPY = "Replaces the built-in."`;
    - `SKILL_RESET_BUILTIN_LABEL = "Reset to built-in…"`;
    - `skill_builtin_reset_confirm_copy(name: str) -> str` → `f'Reset "{name}" to the built-in? This deletes your copy, its saved edits and any unsaved changes.'`;
    - the overriding-copy suffix in `skill_list_row_label` becomes `" · replaces built-in"`;
    - `LibrarySkillsListCanvas.__init__` and `.sync_state` take `builtin_reset_confirming: bool = False`, stored as an attribute.
  - `_library_skills_canvas_kwargs` passes `"builtin_reset_confirming": self._library_skill_builtin_reset_confirming`.
  - `LibrarySkillWorkPane`:
    - `_compose_builtin_replacement(self, state: SkillEditorState) -> ComposeResult`, called from `compose()` right after `_compose_mode_strip()`, in every mode. It yields nothing unless `state.overrides_builtin and not state.plugin_owned and not self.is_create`. Otherwise:
      - a `Horizontal(id="library-skill-replacement-row", classes="ds-toolbar")` (`h-auto`) holding `Static(SKILL_REPLACES_BUILTIN_COPY, id="library-skill-replaces-builtin", markup=False)` (`w-auto`) and `Button(SKILL_RESET_BUILTIN_LABEL, id="library-skill-reset-builtin", classes="library-canvas-action library-skill-reset-builtin-action", compact=True)`;
      - then `Static(skill_builtin_reset_confirm_copy(state.name), id="library-skill-reset-builtin-confirm-copy", classes="destination-purpose", markup=False)`;
      - and `Horizontal(id="library-skill-reset-builtin-confirm-row", classes="ds-toolbar")` holding `Button("Cancel", id="library-skill-reset-builtin-cancel", …)` then `Button("Reset", id="library-skill-reset-builtin-confirm", …)`. Both carry `library-canvas-action library-skill-reset-builtin-action`, `compact=True`. Cancel is left, Reset is right.
      - The arm button is displayed when not confirming; the confirm copy and row are displayed when confirming (from `self.builtin_reset_confirming`).
    - `sync_builtin_reset(self, confirming: bool, *, focus: bool = False) -> None`: sets `self.builtin_reset_confirming` (so the next canvas sync sees no change and does not recompose) and flips those three `display` values in place (`self.query(...)` tolerates absence). With `focus=True` it then focuses `#library-skill-reset-builtin-cancel` when confirming, otherwise `#library-skill-reset-builtin`.
    - `release_owned_focus(self) -> None`: `self.screen.set_focus(None)` when the focused widget is inside this pane (the guard `sync_state` already uses).
    - `restore_workflow_focus`: a `self.mode == "preview"` branch whose selector is `#library-skill-builtin-customize`.
  - `LibrarySkillsBuiltinController._library_skill_work_pane(self) -> LibrarySkillWorkPane | None`: `s.query_one("#library-skill-work-pane", LibrarySkillWorkPane)`, or `None` on `NoMatches`/`QueryError` (the `_sync_library_skill_lifecycle_actions` guard). Every pane call below goes through it and skips when it is `None`.
  - `LibrarySkillsBuiltinController.handle_library_skill_reset_builtin(self, event: Button.Pressed) -> None` dispatches on `event.button.id`:
    - `library-skill-reset-builtin` (arm): only in the editor, on an overriding, not-plugin-owned copy, nothing in flight. Set the flag True, then `pane.sync_builtin_reset(True, focus=True)`.
    - `…-cancel`: set the flag False, then `pane.sync_builtin_reset(False, focus=True)`.
    - `…-confirm`: ignored while `_library_skill_mutation_in_flight`. Otherwise set it True, `s._sync_library_skill_lifecycle_actions()`, and `s.run_worker(self._reset_library_skill_to_builtin(name, version, generation), exclusive=True, group="library_skill_reset_builtin", exit_on_error=False)`. Here `name = s._selected_skill_name`, `version = s._library_skill_editor_state.version`, `generation = s._library_skill_detail_generation`.
    - **Never disable** `#library-skill-reset-builtin-confirm`, `…-cancel` or `#library-skill-reset-builtin` while the delete runs (P7). Disabling a focused button blurs it, and Textual's `_reset_focus` hands focus to a neighbour, which breaks the focus record and strands a keyboard user. The in-flight guard above is the whole interlock. `_sync_library_skill_lifecycle_actions` does not touch these buttons; keep it that way.
  - `async LibrarySkillsBuiltinController._reset_library_skill_to_builtin(self, skill_name: str, version: int | None, generation: int) -> None`:
    - Call `service.delete_skill(skill_name, mode="local", expected_version=version, isolate_in_worker=True)` through `s._run_library_service_call`.
    - Return untouched unless `s._library_skill_detail_request_is_current(skill_name=…, generation=…)`. Then clear the in-flight flag.
    - On an exception: `notify("Couldn't reset this skill to the built-in.", severity="error")`, disarm (flag False, `pane.sync_builtin_reset(False, focus=True)`), `_sync_library_skill_lifecycle_actions()`.
    - When `deleted` is false (the delete path's own reading of the result): `notify("This skill changed elsewhere — refresh and try again.", severity="warning")` and disarm.
    - On success: `s._refresh_library_skills_after_committed_mutation()`, `pane.release_owned_focus()`, `self._open_library_skill_builtin_preview(skill_name)`, and `notify(f'"{skill_name}" is the built-in again — your copy was deleted.', markup=False)`.
  - Screen: `@on(Button.Pressed, ".library-skill-reset-builtin-action") def handle_library_skill_reset_builtin(self, event)` forwards to `self._skills_controller.builtin.handle_library_skill_reset_builtin(event)`. One method, three buttons.

- [ ] **Step 1: Write the unit and pane REDs** (append to `Tests/UI/test_library_skills_builtin_rows.py`)
  - `test_editor_state_carries_overrides_builtin`: `build_skill_editor_state({"name": NAME, "overrides_builtin": True}).overrides_builtin is True`; `build_skill_editor_state({"name": NAME}).overrides_builtin is False`. RED: `AttributeError`.
  - `test_overriding_copy_row_says_it_replaces_the_builtin`: `skill_list_row_label(_rows([{"name": NAME, "source": "local", "overrides_builtin": True, "trust_status": "quarantined_added", "trust_blocked": True}])[NAME]) == "⚠ character-creator · needs review · replaces built-in"`. RED: `… · overrides built-in`.
  - `test_reset_row_shows_only_on_an_overriding_copy`: mount `LibrarySkillWorkPane(mode="editor", editor_state=…, reader_mode="overview", is_create=False, id="library-skill-work-pane")` three times. On an overriding copy, `#library-skill-replaces-builtin` reads `"Replaces the built-in."` and `#library-skill-reset-builtin` reads `"Reset to built-in…"`, displayed, while the confirm row is not displayed. On a plain user skill and on an overriding but `plugin_owned` one, there is no `#library-skill-replacement-row`. RED: no such widget.
  - `test_reset_confirm_puts_cancel_left_of_reset_and_names_what_goes`. P7: an **editor** host, not `_StyledPreviewApp` (that one composes preview mode). Add `class _StyledEditorApp(ConsolidatedCSSApp)` with `CSS_PATH = [str(path) for path in APP_STYLESHEETS]`, mounting `LibrarySkillWorkPane(mode="editor", editor_state=<the overriding copy>, reader_mode="overview", is_create=False, builtin_reset_confirming=True, id="library-skill-work-pane")`. At (80, 24): the confirm copy is `skill_builtin_reset_confirm_copy(NAME)` and is painted; `cancel.region.x < confirm.region.x`; the arm button is not displayed. RED: no such widget.
  - `test_reset_deletes_the_copy_then_opens_the_builtin_preview` (controller stand-in). Build `_controller_stand_in(...)` with these extras:
    - `app_instance=SimpleNamespace(skills_scope_service=_service(delete_skill=…))`, where `delete_skill` records its keywords and returns `{"deleted": True}`;
    - `_run_library_service_call=_direct_call`;
    - `_library_skill_detail_request_is_current=lambda **k: True`;
    - `_sync_library_skill_lifecycle_actions=lambda: True`;
    - `_library_skill_mutation_in_flight=True`, `_library_skill_builtin_reset_confirming=True`;
    - `query_one=lambda *a, **k: pane`, where `pane` is a `SimpleNamespace` recording `sync_builtin_reset(confirming, focus=False)` and `release_owned_focus()` calls.
    Also replace `fake.builtin._open_library_skill_builtin_preview` with a recorder. Run `asyncio.run(fake.builtin._reset_library_skill_to_builtin(NAME, 4, 0))`. Assert the delete got `(NAME,)` and `{"mode": "local", "expected_version": 4}`, `release_owned_focus` ran before the preview opened for `NAME`, `"refresh" in fake.calls`, `fake._library_skill_mutation_in_flight is False`, and the notice is `'"character-creator" is the built-in again — your copy was deleted.'`. Record notices with their kwargs, and the kwargs include `markup=False`. RED: `AttributeError` (no `_reset_library_skill_to_builtin`).
  - `test_reset_the_service_refuses_keeps_the_copy_open`, parametrized: `delete_skill` raises; and returns `{"deleted": False}`. No preview opens, no refresh, `_library_skill_builtin_reset_confirming is False`, the pane got `sync_builtin_reset(False, focus=True)`, and the notice is the error or the changed-elsewhere warning respectively. RED: as above.

  Add a `_direct_call` that also accepts a plain function (`result = fn(*args, **kwargs); return await result if inspect.isawaitable(result) else result`). Every existing caller keeps working.

- [ ] **Step 2: Write the journey REDs** (append to `Tests/UI/test_library_skills_builtin_journeys.py`; size (120, 36))

  ```python
  async def test_reset_to_builtin_is_one_confirm_away_on_an_overriding_copy(tmp_path, monkeypatch):
      """AC#4 (ruling Q2 (a)): the copy's row says it replaces the built-in; its
      pane offers Reset; the inline confirm is Cancel-left, Reset-right; focus
      follows each step; Reset deletes the copy and brings the built-in back,
      open, with the only "›" on its row.

      RED on 5f89b829c1: the row says "overrides built-in" and the pane has no
      Reset.
      """
      host, app, local = _skills_app(tmp_path)
      await local.seed_builtin_skills(names=[NAME])
      async with host.run_test(size=(120, 36)) as pilot:
          screen = _active_library_screen(host)
          await _wait_for_library_shell(screen, pilot)
          await _open_skills(screen, pilot)
          assert f"✓ {NAME} · trusted · replaces built-in" in _row_labels(screen)
          await _press_by_key(screen, pilot, f"#library-skill-row-{NAME}")
          arm = await _wait_for_selector(screen, pilot, "#library-skill-reset-builtin")
          writes = _record_focus(monkeypatch, screen)
          await _press_by_key(screen, pilot, "#library-skill-reset-builtin")
          cancel = screen.query_one("#library-skill-reset-builtin-cancel", Button)
          confirm = screen.query_one("#library-skill-reset-builtin-confirm", Button)
          await _wait_for_condition(pilot, lambda: screen.focused is cancel, message="arming never focused Cancel")
          assert cancel.region.x < confirm.region.x and not arm.display
          await pilot.press("enter")
          await _wait_for_condition(
              pilot, lambda: arm.display and screen.focused is arm,
              message="Cancel never returned focus to Reset to built-in…",
          )
          assert (await local.get_skill(NAME))["source"] == "local"
          await _press_by_key(screen, pilot, "#library-skill-reset-builtin")
          await _wait_for_condition(pilot, lambda: screen.focused is cancel, message="re-arm never focused Cancel")
          await pilot.press("tab")
          await _wait_for_condition(pilot, lambda: screen.focused is confirm, message="Tab never reached Reset")
          writes.clear()
          await pilot.press("enter")
          await _wait_for_condition(
              pilot,
              lambda: screen._skills_state.view == "preview"
              and bool(screen.query("#library-skill-builtin-customize"))
              and getattr(screen.focused, "id", None) == "library-skill-builtin-customize",
              message=lambda: f"never back on the built-in: view={screen._skills_state.view!r} focused={screen.focused!r}",
          )
          assert (await local.get_skill(NAME, include_disabled_builtins=True))["source"] == "builtin"
          await _wait_for_condition(
              pilot,
              lambda: [label for label in _row_labels(screen) if label.startswith("› ")]
              == [f"› ✓ {NAME} · Built-in"],
              message=lambda: f"rows={_row_labels(screen)!r}",
          )
          assert [w.id for w in writes if w is not None] == ["library-skill-builtin-customize"]


  async def test_reset_cancel_keeps_unsaved_edits_in_the_copy(tmp_path):
      """Review Focus 3: the confirm says unsaved changes go too, and Cancel
      keeps what was typed. RED on 5f89b829c1: no Reset."""
      host, app, local = _skills_app(tmp_path)
      await local.seed_builtin_skills(names=[NAME])
      async with host.run_test(size=(120, 36)) as pilot:
          screen = _active_library_screen(host)
          await _wait_for_library_shell(screen, pilot)
          await _open_skills(screen, pilot)
          await _press_by_key(screen, pilot, f"#library-skill-row-{NAME}")
          await _press_by_key(screen, pilot, "#library-skill-mode-edit")
          body = await _wait_for_selector(screen, pilot, "#library-skill-body")
          body.focus()
          await _wait_for_condition(pilot, lambda: screen.focused is body, message="body never focused")
          await pilot.press("end")
          await pilot.press("x")
          await _wait_for_condition(pilot, lambda: screen._skills_state.dirty, message="typing never marked the copy dirty")
          await _press_by_key(screen, pilot, "#library-skill-reset-builtin")
          copy = screen.query_one("#library-skill-reset-builtin-confirm-copy", Static)
          assert "any unsaved changes" in str(copy.renderable)
          await _wait_for_condition(
              pilot, lambda: getattr(screen.focused, "id", None) == "library-skill-reset-builtin-cancel",
              message="arming never focused Cancel",
          )
          await pilot.press("enter")
          await _wait_for_condition(
              pilot, lambda: screen.query_one("#library-skill-reset-builtin").display,
              message="Cancel never withdrew the confirm",
          )
          assert screen._skills_state.dirty
          assert screen.query_one("#library-skill-body", TextArea).text.rstrip().endswith("x")
  ```

  Before relying on the ids `#library-skill-mode-edit` and `#library-skill-body` and on `screen._skills_state.dirty`, check them in the canvas and the screen (`grep -n "library-skill-body\|library-skill-mode-" tldw_chatbook/Widgets/Library/*.py`).

- [ ] **Step 3: Run the REDs and read the reasons**

  ```zsh
  t Tests/UI/test_library_skills_builtin_rows.py -k "overrides_builtin or replaces or reset"
  t Tests/UI/test_library_skills_builtin_journeys.py -k reset
  ```

  Expected on the code before the change: as each docstring states (capability-absent for the units; the journeys fail on the row word, or at `_wait_for_selector("#library-skill-reset-builtin")`).

- [ ] **Step 4: Implement** everything in Interfaces. Notes:
  - The arm, Cancel and confirm handlers flip display in place and then focus the target directly. Nothing in this flow recomposes before the confirm succeeds, so typed text survives without a snapshot.
  - The success path detaches focus (`release_owned_focus`) **before** the preview open recomposes the pane. Otherwise Textual hands focus to a neighbour when the focused confirm button is removed, and the preview's restore branch (which only acts when focus is gone or inside the pane) would never run.
  - The handlers and the worker reach the pane only through `_library_skill_work_pane()` (`LibrarySkillWorkPane` is already in the Library pre-import closure, so importing it in this controller adds no module).
  - Every notice that names the skill passes `markup=False`.

- [ ] **Step 5: Run green, then the Skills consumers** (the Task 5 command block, which includes Task 5's journey, plus `t Tests/Architecture/test_library_skills_wiring.py`). Expected: all pass except the known dev reds.
  - **Pre-flight risk (T5↔T6).** The new preview branch in `restore_workflow_focus` runs from a `call_after_refresh` and can race the same-ID focus restore that Task 5's Enabled journey depends on. If that journey's record now shows a write to Customize, the branch fired while the toggle was being re-mounted. Make the branch act only when nothing is focused (`self.app.focused is None`) and re-run. Never loosen Task 5's assertion.
  - If the Reset success path's focus record shows a write other than Customize (a list row, the rail), STOP and report the writes; do not loosen the assertion.

- [ ] **Step 6: Mutation controls.**
  (a) Swap the Cancel and Reset Buttons: the order node and the journey fail.
  (b) Skip `release_owned_focus`: the journey's focus record fails.
  (c) Open nothing after a successful delete: the journey fails at the preview wait.
  (d) Restore "overrides built-in": the row unit and the journey fail.
  Restore each with Edit and re-run green.

- [ ] **Step 7: User Guide** `Docs/User_Guide/library/skills.md`: a copy's row reads **replaces built-in**. Opening it shows "Replaces the built-in." and **Reset to built-in…**, which asks first (Cancel left, Reset right), then deletes your copy, its edits and any unsaved changes, and opens the built-in again. Replace "Delete your copy to go back to the built-in."

- [ ] **Step 8: Ratchets, ADR, guards.** Raise the built-in controller row (append a new `_BUDGETS[...]` line), the skills controller row if it measures over 3171, and the `LibraryScreen` row (methods +1). Comment: "TASK-34000.36 L-28: Reset to built-in on an overriding copy". Then `rat`, `adr`, `mk`, `tcount` (expected 8).

- [ ] **Step 9: Commit**

  ```zsh
  cd $W && git add tldw_chatbook/Library/library_skills_state.py \
    tldw_chatbook/UI/Library_Modules/library_skills_state.py \
    tldw_chatbook/Widgets/Library/library_skills_canvas.py \
    tldw_chatbook/Widgets/Library/library_skill_work_pane.py \
    tldw_chatbook/UI/Library_Modules/library_skills_builtin_controller.py \
    tldw_chatbook/UI/Library_Modules/library_skills_controller.py \
    tldw_chatbook/UI/Screens/library_screen.py \
    Tests/UI/test_library_skills_builtin_rows.py Tests/UI/test_library_skills_builtin_journeys.py \
    Tests/Architecture/test_library_modules_size_ratchet.py Tests/Architecture/test_screen_size_ratchet.py \
    Docs/User_Guide/library/skills.md
  git commit -m "feat(library-skills): an overriding copy offers Reset to built-in

  TASK-34000.36 L-28 (AC#4, ruling Q2 (a)): the copy's row says it replaces
  the built-in, and its pane offers Reset to built-in… as an inline confirm
  (Cancel left, Reset right). Reset deletes the copy and its edits and opens
  the built-in again, with focus on Customize.

  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
  ```

  **Rebase notes.**
  - **#4051** inserts at the same lines as this task:
    - `library_skill_work_pane.py` `:132` and `sync_state` (`:213`), near our `restore_workflow_focus` branch;
    - the `SkillEditorState` tail (`:728`) and `build_skill_editor_state`;
    - the `LibrarySkillsState` tail (`:342`);
    - the canvas `__init__`/`sync_state` after `builtin_preview`;
    - `_library_skills_canvas_kwargs` after `"detail_retryable"`;
    - `_reset_library_skill_editor_state` (`:23860`).

    Keep both sides at each: our fields, keywords and the reset line after theirs.
  - #4051 also re-pins the screen row to (33723, 1324): dev's value plus our measured growth.
  - **#4028** reorders the trust-reset Cancel/Reset. That is a different confirm row, so keep it.

---

## Task 7: L-28 part 2 — Customize warns first, then opens the copy (AC#3, AC#4 open half; the #4026 slice, last)

Dossier §1 rows AC#3 and AC#4, and Q1. The preview says nothing before Customize (`library_skill_work_pane.py:146-176`). Customize seeds the copy, then resets to the list without opening it (`library_skills_builtin_controller.py:192-197`), leaving "Select a skill to inspect it here." and a "›" on a row whose pane is empty. In the real app the copy is always `quarantined_added` (dossier probe), so it opens in Trust; with no trust service and the escape hatch on (the compat mode), it is trusted and opens in Edit.

**Files:**
- Modify: `tldw_chatbook/Widgets/Library/library_skills_canvas.py` (two constants, one pure function)
- Modify: `tldw_chatbook/Widgets/Library/library_skill_work_pane.py` (`_compose_builtin_preview`: one `Static` after the toolbar, before the `Markdown`)
- Modify: `tldw_chatbook/UI/Library_Modules/library_skills_builtin_controller.py` (a module function; `_refresh_library_skill_builtin_preview`, `:84-117`; `_customize_library_skill_builtin`, `:162-197`)
- Modify: `tldw_chatbook/UI/Library_Modules/library_skills_controller.py` (`_open_library_skill_editor_for_review`, `:2848-2879`)
- Modify: the two ratchet files; `Docs/User_Guide/library/skills.md`
- Test: `Tests/UI/test_library_skills_builtin_rows.py`, `Tests/UI/test_library_skills_builtin_journeys.py`

**Interfaces:**
- Consumes: Task 6's `overrides_builtin`, the "replaces built-in" row word and the Reset row; Task 5's toggle.
- Produces:
  - In `library_skills_canvas.py`:
    - `SKILL_BUILTIN_CUSTOMIZE_REPLACES_COPY = "Customize makes your own copy, which replaces this built-in until you reset it."`;
    - `SKILL_BUILTIN_CUSTOMIZE_REVIEW_COPY = "Your copy needs review before the assistant can use it."`;
    - `skill_builtin_customize_consequence(needs_review: bool) -> str` → the first, plus `" "` and the second when `needs_review`.
  - The preview composes `Static(skill_builtin_customize_consequence(bool(preview.get("copy_needs_review", True))), id="library-skill-builtin-consequence", classes="destination-purpose", markup=False)` directly after the toolbar. A missing key warns (ruling R2).
  - `builtin_copy_needs_review(scope_service: Any) -> bool`, a module function in `library_skills_builtin_controller.py`. It returns False only when `scope_service.local_service` exists, its `trust_service` is None, and its `allow_untrusted_without_trust_service` is true. It returns True otherwise, including when the scope service has no local service and when reading `trust_service` raises (that property may build the trust service, which is why it runs isolated). The docstring names `LocalSkillsService._trust_fields_for_record` as the rule it mirrors.
  - `_refresh_library_skill_builtin_preview` adds `"copy_needs_review"` to the preview dict. The value is `await s._run_library_service_call(builtin_copy_needs_review, service, isolate_in_worker=True)`, made inside the existing `try`; an exception leaves it True.
  - `LibrarySkillsController._open_library_skill_editor_for_review(self, skill_name: str, *, reader_mode: str = "trust") -> None` sets `self._library_skill_reader_mode = coerce_skill_reader_mode(reader_mode)`. The existing review-link caller is unchanged.
  - `_customize_library_skill_builtin` on success: compute `notice` as today (ruling R7), `s._refresh_library_skills_after_committed_mutation()`, then `await s._open_library_skill_editor_for_review(skill_name, reader_mode="trust" if blocked else "edit")` with `blocked = isinstance(copy, Mapping) and bool(copy.get("trust_blocked"))`, then `s.app.notify(notice)`. The old `s._reset_library_skill_editor_state()` call goes (the open resets). The two "Nothing was copied" paths are unchanged: no open, the preview stays.

- [ ] **Step 1: Write the unit and pane REDs** in `Tests/UI/test_library_skills_builtin_rows.py`
  - `test_preview_says_customize_replaces_the_builtin_and_needs_review`, parametrized `copy_needs_review` ∈ {True, False, missing}. The styled preview app at (80, 24): `#library-skill-builtin-consequence` renders `skill_builtin_customize_consequence(expected)`, with `expected` True for True and for missing, and is painted whole (`" ".join(painted.split())` contains it). RED: no such Static (capability-absent import inside the body).
  - `test_builtin_copy_needs_review_follows_the_services_trust_rule`, parametrized:
    - `SimpleNamespace()` → True;
    - `local_service=SimpleNamespace(trust_service=None, allow_untrusted_without_trust_service=True)` → False;
    - the same with the flag False → True;
    - `trust_service=object()` → True;
    - a local service whose `trust_service` property raises → True.
    RED: `ImportError`.
  - Re-pin `test_customize_seeds_only_that_builtin_and_refreshes`. Its stand-in gets `_open_library_skill_editor_for_review`, an async recorder appending `("open", name, reader_mode)`. Assert `("open", NAME, "trust" if blocked else "edit") in fake.calls`, `"refresh" in fake.calls`, and the notice as today. Drop the `"reset" in fake.calls` assert, since the open owns the reset. RED on the old code: no `("open", NAME, …)` call is recorded (the old tail resets and returns to the list).
  - Re-pin `test_customize_that_copied_nothing_says_so` and `test_customize_of_a_modified_builtin_says_it_failed_integrity` (Review Focus 5): add the same recorder, and assert no `"open"` call and that the stand-in's view is still `"preview"` when it started there. These are **guards** (green on the old code); the pane-level Review Focus half is the preview test above.
  - Re-pin `test_preview_enabled_state_comes_from_config_and_reads_disabled`: the expected dict gains `"copy_needs_review": True` (the fake service has no local service). It uses Task 6's sync-capable `_direct_call`.

- [ ] **Step 2: Write the journey REDs** (append to `Tests/UI/test_library_skills_builtin_journeys.py`)

  ```python
  @pytest.mark.parametrize("size", [(120, 36), (80, 24)])
  async def test_customize_warns_first_then_opens_the_copy_in_edit(tmp_path, size):
      """AC#3, AC#4 (compat: no trust service, escape hatch on, so the copy is
      runnable): the warning says only that the copy replaces the built-in;
      after Customize the copy is open in Edit, its row says it replaces the
      built-in and is the only "›" row, and Reset is on screen.

      RED on 5f89b829c1: no warning line; after Customize the work pane reads
      "Select a skill to inspect it here." with view "list".
      """
      from tldw_chatbook.Widgets.Library.library_skills_canvas import (
          SKILL_BUILTIN_CUSTOMIZE_REPLACES_COPY,
      )

      host, app, local = _skills_app(tmp_path)
      async with host.run_test(size=size) as pilot:
          screen = _active_library_screen(host)
          await _wait_for_library_shell(screen, pilot)
          await _open_skills(screen, pilot)
          await _press_by_key(screen, pilot, f"#library-skill-row-{NAME}")
          line = await _wait_for_selector(screen, pilot, "#library-skill-builtin-consequence")
          assert str(line.renderable) == SKILL_BUILTIN_CUSTOMIZE_REPLACES_COPY
          assert "replaces this built-in" in " ".join(_painted(host, line.region).split())
          await _press_by_key(screen, pilot, "#library-skill-builtin-customize")
          await _wait_for_condition(
              pilot,
              lambda: screen._skills_state.view == "editor"
              and screen._skills_state.reader_mode == "edit"
              and screen._skills_state.editor_state is not None
              and screen._skills_state.editor_state.overrides_builtin,
              message=lambda: f"copy never opened: view={screen._skills_state.view!r}",
          )
          assert not screen.query("#library-skill-work-empty")
          await _wait_for_condition(
              pilot,
              lambda: [l for l in _row_labels(screen) if l.startswith("› ")]
              == [f"› ✓ {NAME} · trusted · replaces built-in"],
              message=lambda: f"rows={_row_labels(screen)!r}",
          )
          assert screen.query_one("#library-skill-reset-builtin").display


  async def test_customize_with_skill_trust_ready_says_review_and_opens_trust(tmp_path):
      """AC#3, AC#4 with a real, unlocked, bootstrapped SkillTrustService: the
      copy is quarantined_added, so the warning adds the review sentence and
      the copy opens in Trust, one press from review.

      RED on 5f89b829c1: no warning line; the pane returns to the list.
      """
      from tldw_chatbook.Widgets.Library.library_skills_canvas import (
          skill_builtin_customize_consequence,
      )

      trust = _ready_trust(tmp_path)
      host, app, local = _skills_app(tmp_path, trust=trust)
      trust.bootstrap_trust()
      async with host.run_test(size=(120, 36)) as pilot:
          screen = _active_library_screen(host)
          await _wait_for_library_shell(screen, pilot)
          await _open_skills(screen, pilot)
          await _press_by_key(screen, pilot, f"#library-skill-row-{NAME}")
          line = await _wait_for_selector(screen, pilot, "#library-skill-builtin-consequence")
          await _wait_for_condition(
              pilot,
              lambda: str(screen.query_one("#library-skill-builtin-consequence").renderable)
              == skill_builtin_customize_consequence(True),
              message="the review sentence never showed",
          )
          await _press_by_key(screen, pilot, "#library-skill-builtin-customize")
          await _wait_for_condition(
              pilot,
              lambda: screen._skills_state.view == "editor"
              and screen._skills_state.reader_mode == "trust"
              and bool(screen.query("#library-skill-trust-region")),
              message=lambda: f"copy never opened in Trust: view={screen._skills_state.view!r}",
          )
          await _wait_for_condition(
              pilot,
              lambda: [l for l in _row_labels(screen) if l.startswith("› ")]
              == [f"› ⚠ {NAME} · needs review · replaces built-in"],
              message=lambda: f"rows={_row_labels(screen)!r}",
          )
  ```

  (The consequence line is decided when the preview loads, so the trust arm waits for the sentence rather than reading it once.)

- [ ] **Step 3: Run the REDs and read the reasons**

  ```zsh
  t Tests/UI/test_library_skills_builtin_rows.py -k "consequence or needs_review or customize or comes_from_config"
  t Tests/UI/test_library_skills_builtin_journeys.py -k customize
  ```

  Expected on the code before the change: as each docstring states. The two "copied nothing" guards pass.

- [ ] **Step 4: Implement** everything in Interfaces. In `_customize_library_skill_builtin`, keep the hunk to the success tail (`:192-197`); the integrity and same-name branches stay byte-for-byte (#4026 reflows one of them).

- [ ] **Step 5: Run green, then the Skills consumers** (the Task 5 command block, plus `t Tests/Architecture/test_library_skills_wiring.py`). Expected: all pass except the known dev reds. The review-link route test (`test_review_link_routes_builtin_only_names_to_preview`) still passes with the default `reader_mode`.

- [ ] **Step 6: Mutation controls.**
  (a) Make `builtin_copy_needs_review` always return True: the compat journey fails on the line.
  (b) Make it always return False: the trust journey fails.
  (c) Open every copy in Trust: the compat journey fails on `reader_mode`.
  (d) Restore the old reset-and-return tail: both journeys fail.
  Restore each with Edit and re-run green.

- [ ] **Step 7: User Guide** `Docs/User_Guide/library/skills.md`: before you press Customize, the preview says "Customize makes your own copy, which replaces this built-in until you reset it.", adding "Your copy needs review before the assistant can use it." when skill trust is on. After Customize, your copy opens: in Trust when it needs review, otherwise in Edit.

- [ ] **Step 8: Ratchets, ADR, guards.** Raise the built-in controller row and, if it measures over, the skills controller row ("TASK-34000.36 L-28: Customize warns first and opens the copy"). Then `rat`, `adr`, `mk`, `tcount` (expected 8).

- [ ] **Step 9: Commit**

  ```zsh
  cd $W && git add tldw_chatbook/Widgets/Library/library_skills_canvas.py \
    tldw_chatbook/Widgets/Library/library_skill_work_pane.py \
    tldw_chatbook/UI/Library_Modules/library_skills_builtin_controller.py \
    tldw_chatbook/UI/Library_Modules/library_skills_controller.py \
    Tests/UI/test_library_skills_builtin_rows.py Tests/UI/test_library_skills_builtin_journeys.py \
    Tests/Architecture/test_library_modules_size_ratchet.py Docs/User_Guide/library/skills.md
  git commit -m "fix(library-skills): Customize says what it will do, then opens the copy

  TASK-34000.36 L-28 (AC#3, AC#4; ruling Q1 (a)): the preview says the copy
  replaces the built-in, and that it needs review when skill trust is on,
  decided by the service's own rule. Customize then opens the copy, in Trust
  when it is blocked and in Edit otherwise, instead of an empty pane with a
  stale marker.

  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
  ```

  **Rebase notes (#4026).**
  - #4026 adds, after the refresh in the same tail, `if isinstance(copy, Mapping) and copy.get("name") and callable(…): await s._open_library_skill_editor_for_review(str(copy["name"]))`. Ours subsumes it (it opens by `skill_name`, in Trust or Edit): drop theirs and keep ours.
  - #4026 reflows the same-name notice onto one line: take theirs.
  - Its `‹ Back` sits in the toolbar above our consequence line: keep it.
  - Its `check_action("library_skill_back")` change for the preview is unrelated: keep it.

---

## Final verification checklist (run by the coordinator, not an implementer)

- [ ] **1. Rebase state.** `git fetch origin && git rev-list --count HEAD..origin/dev`. If #4026, #4028, #4145, #4187, #4184, #4085 or #4051 landed:
  - `git rebase origin/dev` and apply each task's rebase notes, including #4145's crit10 re-pin (Task 1) and #4051's `if/else` placement (Task 3).
  - Re-measure every ratchet row from the ratchet tests' own output (dev's value plus this PR's measured growth), then re-run every task's test files.
  - **ADR-097 (P10).** If `adr` fails only on pass LOC (expected once #4187, #4184 or #4085 is in), set `MAX_PASS_ADDED_LOC` to dev's measured size plus this PR's measured growth. That is a LOC-only re-pin, pre-authorised by the owner decision of 2026-11-05. In the **same commit**, add a ledger row to `backlog/decisions/097-boot-budget-ratchets.md` in its table's format:
    - date, `screen pre-import payload`, `MAX_PASS_ADDED_LOC`, old → new;
    - TASK-34000.36 / TASK-32910, the PR's growth from same-session paired `adrb`/`adr` arms (both census lines, base sha and head), and the modules it sits in;
    - "Owner decision 2026-11-05 (LOC-only re-pin per PR, pre-authorised)".

    Also add a `#:` line beside the constant, in the test's own style. If `adr` fails on **modules**, STOP: never raise `MAX_PASS_ADDED_MODULES` here.

- [ ] **2. Light-tier selection, then every selected file, timed against the 40-minute cap.**

  ```zsh
  cd $W && HEAD_SHA=$(git rev-parse HEAD) && MB=$(git merge-base origin/dev HEAD) && \
  $PY -c "import json,sys; from pathlib import Path; sys.path.insert(0,'scripts/ci'); import tier_policy as t; print(json.dumps(t.select_changes(t.changed_paths('$MB','$HEAD_SHA'), Path.cwd()), indent=1))" > $S/light.json
  $PY -c "import json; print('\n'.join(json.load(open('$S/light.json'))['targets']))" > $S/light.txt
  START=$(date +%s); tn $(cat $S/light.txt); echo "light replay: $(( $(date +%s) - START )) s"
  ```

  The light job runs each file in its own process (about 5 s of overhead each, `tier_policy.GATED_PROCESS_SECONDS`), so add `5 × <file count>` to the measured seconds. Over about 30 minutes in total, STOP and report. Every red is fixed or proven shared with dev (`tb`) and reported; a shared red still fails the PR. `tcount` ≤ 12.

- [ ] **3. Guards.**

  ```zsh
  rat; adrb; adr; mk
  t Tests/Architecture
  (cd $W && $PY scripts/check_persistent_diagnostic_inventory.py)   # read every drift row before any --write
  (cd $W && $PY tldw_chatbook/css/check_bundle_sync.py)
  (cd $W && env PYTHON=$PY ./scripts/preflight.sh)
  uvx ruff@0.16.6 check tldw_chatbook --select F
  env -u TLDW_CONFIG_PATH $ENVS PYTHONPATH=$W:$W/packages/tldw_profile_core/src $PY -m pytest Tests --collect-only -q -p no:cacheprovider --rootdir=$W 2>&1 | tail -3
  t Tests/UI/test_library_shell.py -k "skill or read_later or review_set or navigation_context"
  tb Tests/UI/test_library_shell.py -k "skill or read_later or review_set or navigation_context"   # HEAVY file: compare node by node
  ```

  Every check exits 0, collection reports zero errors, and the two shell runs agree node by node.

- [ ] **4. Live verification (AC#9; the brief calls it AC#10).** The real app, an isolated profile, at **80x24, 120x36 and 160x45**, on a quiet host (`uptime` load average under about 15; wait otherwise). Follow the `verify` skill and `backlog/docs/lessons-live-verification.md` ("Isolate the profile before touching runtime state", "A bare interpreter call is not an isolated test", "A toast that lands under another toast can be unreadable at 80x24"). Never touch the real macOS keychain.

  ```zsh
  L=$W/.superpowers/sdd/2026-12-13-task-34000-polish-4/scratch/live-4b
  mkdir -p $L/cfg $L/xc $L/xd $L/home $L/docs $L/captures && : > $L/cfg/config.toml
  for t in "Team handbook" "Paper retrieval practice" "Meeting notes" "Reading list"; do printf '# %s\n\nBody of %s.\n' "$t" "$t" > "$L/docs/$t.md"; done
  export HOME=$L/home TLDW_CONFIG_PATH=$L/cfg/config.toml XDG_CONFIG_HOME=$L/xc XDG_DATA_HOME=$L/xd PYTHON_KEYRING_BACKEND=keyring.backends.null.Keyring
  ```

  Launch per size from `$W` with `PYTHONPATH=$W:$W/packages/tldw_profile_core/src` in a tmux pane of that size: `$PY -m tldw_chatbook.app`. Import `$L/docs` (Import ▸ folder). Capture each step as a `.txt` frame (and an `.ansi` for the monochrome claim) under `$L/captures/<size>-<step>.*`. **Real trust service:** before the L-28 steps, set up skill trust in this profile (Library ▸ Skills ▸ the trust header's set-up action, any passphrase). Under the null keyring the marker falls back to a file inside the profile, and the header must read ready before you press Customize. If setup is refused here, STOP and report; do not switch to the real keychain.

  | AC | What to do and capture |
  |---|---|
  | #1 | Skills ▸ character-creator: the toolbar reads "Enabled: ✓ on ⇄ off". Enter on it gives "Enabled: on ⇄ ✓ off"; Enter again turns it back. Monochrome `.txt` frames differ in words. |
  | #2 | With it off: the row reads "  character-creator · Disabled · Built-in" with no ✓, at every size (at 80x24 at least "· Disabled" survives). |
  | #3 | The preview shows "Customize makes your own copy, which replaces this built-in until you reset it. Your copy needs review before the assistant can use it." before any press. |
  | #4 | Customize: the copy opens in Trust (not "Select a skill to inspect it here."); the row reads "› ⚠ character-creator · needs review · replaces built-in" and no other row has "›"; "Reset to built-in…" ▸ Cancel ▸ Reset (Cancel left) brings back "› ✓ character-creator · Built-in" with focus on Customize. |
  | #5 | Collections ▸ Quick Capture: the empty note box shows "Note (optional)". |
  | #6 | Media ▸ open an item ▸ Read later: the toast reads "Saved for later · find it in Media ▸ Sets ▸ Review read-later (1)." and is readable at 80x24. Sets: "Review read-later (1)". Remove later: no toast. With none saved: "○ Review read-later (0)" and its reason. Collections with no captures: the empty state names Read later in Media. |
  | #7 | Save two items, trash one of them, visit another Library row (so Library is reused, P1), open Home: "Read-it-later: 1 item". Press it: Library ▸ Media, Reader on that item, "Reviewing: Read later — 1 of 1". Repeat once from a fresh launch that opens Home first (Library not yet mounted). |

  Also look (no AC; file a follow-up if true): does Back from a skill editor leave "›" on its row while the work pane is empty?

- [ ] **5. Task files.**
  - TASK-34000.36: tick AC#1–#9, as amended by the coordinator pre-step (`backlog task edit TASK-34000.36 --check-ac <n>`). The CLI renames the file again; move it back as in the pre-step.
  - TASK-32910: tick AC#1–#3 and set it Done.
  - Each needs `## Implementation Notes`: approach and files per finding; rulings R1–R7, the pre-flight rulings P1–P12 and the owner and controller rulings, including the AC#4/AC#8 amendments (pre-step) and the real merged context `{mode: media, browse_subview: read-it-later}` (R1); the ADR-097 ledger row if one was added; the ratchet numbers as measured; the `adrb`/`adr` lines; the light-replay seconds; the live-capture paths and the branch and date verified.
  - After every `backlog task edit`, run `git status`. The CLI renames task files on edit; `git mv` them back to their original names before committing.

- [ ] **6. Follow-ups** (IDs swept against origin/dev and every worktree, per `lessons-backlog-hygiene.md`):
  - **Census PR:** whole-file entries in `scripts/ui_pr_gate_census.txt` (and the measured `MINIMUM_FILES` block in `scripts/check_ui_pr_gate_census.py`) for `Tests/UI/test_library_read_later_findable.py` and `Tests/UI/test_library_skills_builtin_journeys.py`, each run 3/3 green first.
  - **Lessons PR:** only if a task surfaced a generalisable trap; state the incident.
  - **Trust-at-creation for Customize** (Q1 (b)): seed the copy trusted, since its bytes equal the digest-verified snapshot. This is a trust-model change and needs an owner call.
  - **ASCII glyph mode:** route `library_toggle_label`'s ✓/⇄ and the row glyph slot through #4028's resolver once it lands.
  - **Read later on list rows** (description only) and a Media "Read later (N)" filter (Q3 (b), LIB-28's "one save-for-later model"): a later IA decision.
  - **A producer-without-consumer check for navigation-context keys** (TASK-32910's suggestion, TASK-32906's remit).
  - **Duplicate tasks to tell their owners about:** TASK-45400.14 AC#3 (#4026: "Customize opens the copied skill") and TASK-45400.25 AC#1 (#4028: the note label) overlap AC#4 and AC#5 here.
  - **Test hygiene (optional):** the four RecoveryRequired files and the two Skills dev reds named in dossier §3.

- [ ] **7. No push by implementers.** The coordinator pushes after this checklist, reading the PR's comments and auto-merge state before any push.
