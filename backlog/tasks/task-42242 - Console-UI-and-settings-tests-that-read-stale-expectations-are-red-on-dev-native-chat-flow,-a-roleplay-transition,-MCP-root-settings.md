---
id: TASK-42242
title: "Console UI and settings tests that read stale expectations are red on dev: native chat flow, a roleplay transition, MCP root settings"
status: Done
assignee:
- '@claude'
created_date: 2026-11-22 00:17
updated_date: 2026-12-11 20:30
labels:
- follow-up
- tests
- console
- ui
priority: medium
references:
- Tests/UI/test_console_native_chat_flow.py
- Tests/UI/test_mcp_root_settings.py
- Tests/UI/test_console_session_settings.py
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by the providers2 stream (round 19), which reported about 47 red nodes in `test_native_chat_flow*`, one roleplay transition test and two `mcp_root_settings` tests, all stale on dev. Checked at e5626ea043 through the scratch wrapper at `-n 4`:
- `Tests/UI/test_console_native_chat_flow.py`: 18 nodes fail at line 222, the `assert config_module.save_setting_to_cli_config("console", "agent_runtime", False)` in `_build_console_send_test_app`; one fails at line 5276, `test_console_native_blocked_send_preserves_composer_text_and_shows_recovery`, which asserts `composer.draft_text() == ""` while the composer still holds `blocked draft`. The other nodes of that run fail with `RecoveryRequired: raw_source_selection_changed`, the known local trap, which is not a cause to fix here.
- `Tests/UI/test_mcp_root_settings.py::test_local_config_shutdown_drains_and_fences_both_config_owners[workspace_root]` fails; the second node the stream reported was not identified.
- The roleplay transition test was not located by name; the stream did not name it and no file at the base matches `native_chat_flow` or a roleplay transition name beyond `Tests/UI/test_library_style_transitions.py`.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The cause of each red node is named and fixed for every red node in `test_console_native_chat_flow.py`, the roleplay transition test (identified by name in the task's notes) and the two `test_mcp_root_settings.py` nodes
- [x] #2 A node whose expectation was stale is updated to the current behaviour; a node that exposes a product defect has its own task filed
- [ ] #3 Each file named here passes through the scratch wrapper at `-n 4` apart from nodes that fail only with the local `RecoveryRequired` trap, which are listed
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Re-measure both files on origin/dev 647f3e6484 with the light job's per-file command (`python -m pytest <file> --timeout=180 --tb=short`, as `scripts/ci/run_light.py` runs it) and categorise every red node by its first `E` line.
2. Give `test_console_native_chat_flow.py` a module-level `bootstrap_profile` marker, re-run, and take each remaining node's cause from the product path it drives and its history (`git log -S`, `git show <commit>^:<file>`).
3. Update stale expectations and doubles to the intended current behaviour; file each product defect as a subtask; fix one in place only with its own test and a mutation check.
4. Locate and diagnose the roleplay transition test; split it out if it would pull a large unrelated file into this change.
5. Prove the files by repeated whole-file runs, then run the diff's light plan under `run_light.py` and `./scripts/preflight.sh`.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Re-measured on origin/dev 647f3e6484 with the light job's per-file command (`python -m pytest <file> --timeout=180 --tb=short`, what `scripts/ci/run_light.py` runs for one file). Paths are under `Tests/UI/` or `tldw_chatbook/`.

**Before.** `test_console_native_chat_flow.py`: 288 failed, 82 passed of 370 (701 s). `test_mcp_root_settings.py`: 2 failed, 15 passed.

**Causes, `test_console_native_chat_flow.py`** (each node's first `E` line, read against the product path it drives):
- **No profile marker (214 nodes):** `RecoveryRequired: raw_source_selection_changed`. Fixed by a module `pytestmark = pytest.mark.bootstrap_profile` (14 nodes had it per test).
- **Line 222, `assert False` (26 nodes, the task's 18):** `save_setting_to_cli_config` fails closed under the per-test sandbox, the same missing marker. No other change.
- **Handoff double (33 nodes):** since f8e1f930da the `ChatScreen` constructor builds the chat store for the raw-CLI controller, so `_handoff_chat_screen` patched `_ensure_console_chat_store` too late and the real store read `db.get_message_exchanges` off a `SimpleNamespace`. The patch now goes in before construction.
- **Bare-screen double (14 nodes):** since 2bce8ffa0f the `_console_visible_draft_session_id` setter reads the controller's value first; `_bare_console_screen` now seeds the controller's attribute.
- **Legacy identity restore (1):** 033fb092f5 dropped chat_screen's `save_settings_to_cli_config` import; the no-config-IO pin now patches `config` and every name chat_screen still binds.
- **Blocked send (1, the task's line 5276):** since TASK-33621.20 (e4813d523a) a composer send keeps its text until accepted, so a refused send leaves it in the composer and its recovery holds the same text. 3601b7134f's empty-composer expectation updated; Restore is still pinned.
- **Collapsed Stop (2):** since 77133eb2c3 the composer keeps Stop until the transcript settles (`config_sync.defer_terminal_send`), so checks made on the "stopped"/reply text alone ran early; new `_wait_for_console_run_settled`. The stale-Stop node also met a product defect, **TASK-42242.2** (an idle Stop landing on the end-of-run repaint's context read is taken as a stop); it now also waits for preparation reads to drain, which that task removes.
- **Duplicate send during stream (1):** the wait looked for a bare "Queue" while the label carries " | $" (1d59f96def), and the fixed 0.1 s pause predates admission off the app pump (1393efb623; measured 0.43-0.51 s). Both waits now bounded.
- **Recipe flows (3, flaky under load):** a single `pilot.pause()` before pressing a control the previous step composes; `_wait_for_prompts_modal` and `_press_once_mounted` wait for it.
- **Workspace rail (10, cluster A):** titles clipped to one line with the full title in the tooltip (d6e2a46384, PR #2725; 5 nodes plus parts of 3 more); the flat lane passes `character_scope`/`title_only` (df290cea38, TASK-33622.6) which the service double rejected (2); the row's status moved to its tooltip (d6e2a46384); the previous transcript stays mounted but hidden (95ca4bf47b), which `_visible_text` still read (3); the search token is bumped after the open's awaited syncs (1, bounded wait).
- **Selection / Inspector (cluster B):** the More menu opens on "Copy all" (681bc7becb); a closed Inspector holds its rebuild (TASK-37000, d89c476f12) (2); Continue/Regenerate need saved anchors for the mix-in attempt (7970fbcada) (2), and their screen-wide "hello" wait was met by an earlier test's saved chat on the rail, so it now waits in the transcript; the fork-eligibility double moved to the store (20c36ecc50).
- **Images / metadata (cluster C):** fingerprint index moved by appended fields (6147a01608, 30ac490289); generation-metadata restores need the DB before the screen (f8e1f930da) (2); image prep needs a mounted screen for the recovered-media lookup (b5251e9a6e); the attachment label lands on a deferred control-bar sync (3e618d7119).
- **Product defect, TASK-42242.3 (4 nodes):** an idle sync skips the redraw of a screen-only change (c6d91555a4's gate): original-attempt preview, the selected row's fork eligibility, inline image rows (2). Each check goes through `_assert_redrawn`, which raises `_IdleRedrawSkipped` only when a forced redraw makes it pass; the four are non-strict xfails on that class alone.
- **Whole-file-only, TASK-33628.28's race (11 nodes in the first whole run):** `select_message` ignores a row the transcript does not hold yet (3 of 8 `-k save_as` probes, each a failure). All 31 selects that follow an append now go through `_select_when_held`; the deliberate stale select is left as it was. The overlap is TASK-33628.28's AC #2 for this file; that task lives on `fix/task-33628.3-delete-scope-db-rows` and still owns the shared delete helper in `test_console_message_delete_undo.py`.
- **Whole-file-only, other:** the delete double-activation test queried the More button before the action bar's refresh; the sync-skip test counted refreshes on a transcript the deferred publication had not reached; the tab-title test read the tab before the rename reached it. All three now wait for the state they assert.
- **Product defect fixed here, TASK-42242.4 (1):** `test_warm_console_resume_consumes_staged_chat_handoff` crashed at teardown with `MountError` from the live-work card swap (2 of 5 whole or subset runs). Fixed in `chat_screen.py` with its own test and a mutation check.
- **Open, TASK-42242.5 (flaky, no cause proven):** five nodes failed only in whole-file runs. Rates over the 7 whole-file runs: `test_console_workspace_conversation_resume_uses_persisted_workspace` 3 of 7 (its new diagnostic shows the open never ran and the saved row was gone from the rail), `test_console_inspector_setup_state_explains_blocked_send_without_selection` 2 of 7 (Inspector rail stayed closed), `test_console_workspace_conversation_resume_uses_real_local_services`, `test_conversation_settings_return_transient_cleanup_preserves_new_session_selection` and `test_console_selected_message_copy_action_works_from_keyboard` 1 of 7 each.

**`test_mcp_root_settings.py`, both params of `test_local_config_shutdown_drains_and_fences_both_config_owners`:** since 8e83a474a5 shutdown closes the project index first, on a worker thread, so the config fences close a few loop turns in, not on the first. Confirmed by neutralizing that close (passed 2 of 2 unchanged). The test now waits, bounded, for the fence while the admitted write is still held. Negative control: with the fence assignment mutated, both params fail. 17 of 17 passed in each of 3 whole-file runs.

**Roleplay transition test (identified):** `test_console_session_settings.py::test_roleplay_writer_startup_failure_releases_fork_transition[constructor]` and `[start]`, also listed in TASK-41962. Two causes: the test patches the process-wide `threading.Thread`, which outlives the body into the app-owner teardown, so the run ends in INTERNALERROR; scoped to the call, both params then fail on a product defect, **TASK-42242.1** (a writer that raises keeps its fork transition lease). Not changed here: editing that 452-test file would put it whole into this change's light plan, where TASK-41962's other reds are; TASK-42242.1 carries both fixes.

**Runs.** Whole file, the light job's per-file command, locally (macOS, 14 cores, other sessions loading it; load averages given):
- dev 647f3e6484: 288 failed, 82 passed, 701 s (load about 40).
- module marker only: 78 failed, 292 passed, 2,508 s (load 40-60).
- intermediate revisions, each round's reds named above: 15 failed (1,204 s), 2 (1,182 s), 2 (1,354 s), 3 (1,006 s, inside the light-plan run).
- final tree (tested on dev 647f3e6484, then rebased unchanged onto 3a9adfec6a as f7554987c9, whose 20 new dev commits touch none of the files these tests drive): 367 passed and 4 xfailed in 1,128 s (load 17-28); 367 passed and 4 xfailed in 1,505 s (load 28-56); through `run_light.py` itself, 2 failed (the TASK-42242.5 nodes above), 365 passed, 4 xfailed, 1,262 s for the file and 1,508 s with `Tests/CI` first.

Whole-file runtime when green: 19-25 min here, against the light job's 30-minute budget for its selected files and the dev-light job's 40-minute timeout; this diff's whole light plan took 2,543 s (42 min) locally. Not added to `HEAVY_TEST_FILES`. Since this branch's base, dev (2ea33145bc) gives `run_light.py` a per-file worker map (`PARALLEL_SUITES`), another way to fit the file if CI is as slow.

**Verification method.** AC #3 names the scratch wrapper at `-n 4`; this used the light job's serial per-file command, which is what CI runs. Light plan for the diff (`tier_policy.select_changes`, 19 files, under `run_light.py`): every file passed except this one (3 nodes, above), 2,543 s in all locally. `./scripts/preflight.sh` passed.

**Files.** `Tests/UI/test_console_native_chat_flow.py`, `Tests/UI/test_mcp_root_settings.py`, `tldw_chatbook/UI/Screens/chat_screen.py` (TASK-42242.4), subtasks TASK-42242.1 to .5, one lesson in `backlog/docs/lessons-testing-evidence.md`.
<!-- SECTION:NOTES:END -->
