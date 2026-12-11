---
id: TASK-45917
title: Unlaned Canvas browser tests red on terminal evidence, route escape, served assets and restart
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-11 12:27'
updated_date: '2026-12-11 15:25'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - tests
dependencies:
  - TASK-45911
priority: medium
references:
  - Tests/Canvas/browser/test_canvas_served_flow.py
  - Tests/Canvas/browser/test_canvas_live_repair.py
  - Tests/Canvas/browser/test_canvas_native_flow.py
  - Tests/Canvas/browser/test_canvas_process_restart.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by TASK-45911 (sweep of unlaned test directories, dev 2bb0e6277d, 2026-12-11). These files are on no pull-request lane, so nothing caught them; the config-redirect red (raw_source_selection_changed) hid some of them until TASK-45911 removed it. Each reproduces alone.
- test_canvas_served_flow.py (12): test_actual_child_control_refusal_keeps_terminal_usable[snapshot|old-version|absent-broker] and test_actual_chatbook_console_finalizes_canvas_create_and_update[4 params] fail with 'terminal evidence missing ... CHATBOOK_CANVAS_CREATED'; test_canonical_adversarial_corpus_stays_in_served_product_route and test_mounted_production_authority_renders_and_settles_submit[False|True|failed] fail with 'browser traffic escaped trusted Canvas route: request'; test_served_shell_assets_are_declared_for_wheel_and_source_archive misses static/qrcodegen.js and static/mobile/*.
- test_canvas_live_repair.py::test_actual_child_failed_preview_repairs_only_confirmed_unsent_draft: the served terminal never shows 'Composer' within 45 s.
- test_canvas_native_flow.py::test_native_console_create_publication_automatically_opens_browser: 'create publication did not invoke native opener'.
- test_canvas_process_restart.py::test_owned_parent_and_all_children_restart_revokes_exact_durable_v2: 'owned process acknowledgement absent: state.json'.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each red node has a named cause, with the commit that changed the behaviour, and the task notes say whether the product or the test is wrong
- [x] #2 Every listed node passes; a product defect is fixed red first with a negative control, and a test re-pin keeps the property the test was written for
- [ ] #3 The files run on a pull-request lane, or the task notes say why not
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce every listed node alone on dev eda0eb87ba and capture what each failure actually observed (screen text, escaped request, child log), using temporary probes that are reverted before commit.
2. Name each cause: first-parent search through run.sh in a base worktree (p4-base-canvas) where a node has a known-good dev commit; `git log -S/-G` plus the ADR/task that made the change where the behaviour is a deliberate product decision.
3. Decide product vs test per group. Re-pin a test only where an accepted ruling changed the product (light tool surface, ADR-251 page id, deliberate packaging additions, WebGL/Canvas terminal renderer), keeping the property the test was written for; fix the product, red first with a negative control, if a defect is found.
4. Fix: per-group, smallest change in the shared test helpers (scripted child, live harness) so every caller is covered.
5. Verify: each node red before and green after alone; Tests/Canvas at -n 4 twice; covering runs head vs base for anything that imports changed modules; Tests/Architecture serially if product code changes; preflight, ruff F, ruff_gate.
6. AC #3: list lane entries and timings for the coordinator; no workflow edits.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
All 15 listed nodes pass. The description lists 15 node ids (12 + 1 + 1 + 1); `--collect-only` on the four functions gives the same 15. No product code changed: each red is a test that did not follow a deliberate product change, so in every group the product is right and the test was wrong. Base dev eda0eb87ba, 2026-12-11. Commits were found by first-parent search through run.sh in a separate base worktree, each step one node run alone.

**Causes**
- **Light tool surface**: #3295 (3926ab8e67, 2026-10-31, TASK-34100.5.3, owner ruling 2026-10-04). Plain Console chat offers only datetime, calculator and ask_user. The scripted model's `canvas_create` was refused with "Tool not permitted"; the screen showed `canvas_create · Blocked` and `canvas_tool_result_missing`. Last good 2561efd658, first bad 3926ab8e67.
  - Hits: control_refusal[snapshot|old-version|absent-broker], finalizes[normal-False|normal-True|read-publication-False|read-publication-True], live_repair, native_flow, process_restart.
  - Fix: the scripted child's first-run config, and the native test's config, turn on `[tools] full_agent_tools_enabled`, the user's own opt-in. The tests now drive Canvas as a user with Full agent tools on.
- **Page-scoped session poll**: ADR-251, df22692d70, merged as #3282 (0b4ee55d99, 2026-10-28). The shell polls `/canvas/api/session?terminal_id=<page id>`.
  - adversarial corpus and mounted[False|True|failed]: the route recorder refused every query, so the shell's own poll counted as an escape. Alone, with the bootstrap marker the redirect needed then: 0b4ee55d99^1 both pass, 0b4ee55d99 both fail with "escaped trusted Canvas route: request".
  - This is not a product escape. The request is same-origin, its owner is the top-level page, it uses an already-trusted shell path, and its query is only the page's own id.
  - Fix: `assert_generated_confined(trusted_shell_queries=...)` admits only that exact query, and only from the top-level page. Another id, an extra field, a fragment, or a renderer or Canvas-shell owner still counts as an escape (new unit tests in test_canvas_zero_egress.py).
  - read-publication-False|True also had a second cause, after #3295. The test's own interleaving `GET /canvas/api/session` sent no terminal_id. It read the login's unbound scope, so it never raced the held page read: `assert None == 'canvas_unavailable'`.
  - Alone, 3 runs each: 0b4ee55d99^1 passed 3 of 3, 0b4ee55d99 failed 1 of 3. The shell's own scoped poll sometimes races the held read itself, which is why it passed at all.
  - Fix: the GET carries the page's terminal_id. The property is kept: a session read interleaved with publication refuses the held selected read with canvas_unavailable.
- **Served assets**: 7cbd13f275, merged as #3533 (8be7babc14, 2026-11-19), declared devices.js, qrcodegen.js, passkeys.js and static/mobile/* in package-data. These are served since ADR-233/234/235 (2026-10-15). The test pinned the old 3 files.
  - Fix: the expected set now comes from `serve._SERVED_SHELL_ASSETS` and `_MOBILE_STATIC_ASSETS`, plus served_shell.html. A newly served file missing from package-data now fails this test; the 10-15..11-17 gap would have failed it.
  - The wheel and sdist ship the files: `Tests/Packaging/test_installed_distribution.py::test_built_artifact_contains_served_static_assets[wheel|sdist]` and `test_installed_wheel_reads_served_static_assets_without_writes`, 4 passed.
- **DOM text oracle**: 02fa496abd (2026-09-27, TASK-32905, first-parent) restored xterm's WebGL/Canvas renderers, so `#terminal` has no DOM text. The TASK-35521 sweep (0e8c240b9e, 2026-10-18) moved the other tests to `terminal_observer` but missed live_repair (3 sites) and process_restart (4 sites).
  - Fix: `terminal_observer(page).wait_for_text`.
- **Restart parent under the config redirect**: #2642 (24094f23d5, 2026-09-16). process_restart runs `canvas_release_parent.py` in a pytest subprocess, and that subprocess gets the per-test config redirect.
  - `serve.create_server` -> `get_cli_setting` then fails closed with RecoveryRequired raw_source_selection_changed, and no state.json is written. The parent's own log shows this at 24094f23d5, 0b4ee55d99 and eda0eb87ba.
  - First-parent search over 697 commits: last good 657f70ffe7 (the whole test passed), first bad 24094f23d5.
  - TASK-45911's keep list covers test_*.py files only. Fix: `@pytest.mark.bootstrap_profile` on `test_owned_parent_driver`.

**Negative controls.** Each fix was reverted alone at head and its node run alone:
- child opt-in removed: control_refusal[snapshot] red (CREATED missing);
- native opt-in removed: native red (0 == 1);
- parent marker removed: process_restart red (state.json absent);
- DOM oracle restored in live_repair or in process_restart: red ('Composer', actual '');
- unscoped read: read-publication red in 3 of 4 node-runs;
- mounted[False] given another page id: red (escaped route);
- package-data without qrcodegen.js: assets red;
- recorder unit tests: renderer and canvas-shell red without the owner clause; the admit test red under dev's refuse-every-query rule.

**Verification**
- Listed nodes, serially, alone: base 15 failed (543 s), head 15 passed (200 s).
- read-publication with the fix: 6 of 6 node-runs passed.
- Covering run (Tests/Canvas, Tests/Web_Server/test_canvas_control_spawn.py and Tests/test_keyring_isolation.py at -n 4): base 16 failed / 1314 passed; head run 1 1 failed / 1336 passed; head run 2 1 failed / 1336 passed. Head adds the 7 new recorder tests.
- The one head failure also fails on base, and is not Canvas: `test_keyring_isolation.py::test_each_recognised_python_child_with_a_fresh_environment_gets_the_pin_and_a_home`, flagging `Tests/CI/test_git_repository_env_isolation.py:91`.
- Tests/Architecture serially at head: 1 failed / 1608 passed. `test_backup_owner_inventory.py::test_every_persistence_source_symbol_has_reviewed_owner_row` (`tldw_chatbook/Notes/file_notes_git_diff.py::_open_beneath`) fails identically on base.
- Preflight: all passed.
- ruff F: clean on touched files. This removed an unused `config_module` import from canvas_live_harness.py; it was already unused on dev.
- ruff_gate: RATCHET OK. Its scope is tldw_chatbook, and the improvements it lists predate this branch.

**AC #3, left open (no workflow edits).** No pull-request lane in derived-artifacts.yml installs Chromium. Only test.yml's comprehensive core shards run `playwright install --with-deps chromium` (release callers and dispatch). A lane taking these files needs that step.
- Candidate entries: every test file in `Tests/Canvas/browser/`, 223 nodes at head. Head -n 4 covering run, summed test time per file:

  | File | Nodes | Summed time |
  | --- | --- | --- |
  | test_canvas_served_flow.py | 61 | 177 s |
  | test_canvas_zero_egress.py | 44 | 40 s |
  | test_canvas_process_restart.py | 2 | 33 s |
  | test_canvas_native_flow.py | 34 | 25 s |
  | test_canvas_live_repair.py | 1 | 15 s |
  | test_canvas_quota_probe.py | 4 | 4 s |
  | test_mermaid_scene_readability.py | 2 | 2 s |
  | test_canvas_mermaid.py | 49 | 1 s |
  | test_canvas_terminal_observer.py | 17 | 1 s |
  | test_canvas_startup_readiness.py | 5 | under 1 s |
  | test_canvas_guide_examples.py | 4 | under 1 s |

- All of Tests/Canvas plus the two extra files took 235 s wall at -n 4.
- normal-True failed once under a loaded machine and passed alone, so a lane should not run these files beside other browser-heavy jobs.

**Files**: Tests/Canvas/browser/canvas_live_chatbook_child.py, canvas_live_harness.py, canvas_release_parent.py, test_canvas_live_repair.py, test_canvas_native_flow.py, test_canvas_process_restart.py, test_canvas_served_flow.py, test_canvas_zero_egress.py.
<!-- SECTION:NOTES:END -->
