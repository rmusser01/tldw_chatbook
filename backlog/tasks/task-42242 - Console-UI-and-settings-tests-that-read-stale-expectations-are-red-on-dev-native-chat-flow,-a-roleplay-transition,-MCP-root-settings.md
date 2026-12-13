---
id: TASK-42242
title: "Console UI and settings tests that read stale expectations are red on dev: native chat flow, a roleplay transition, MCP root settings"
status: Done
assignee:
- '@claude'
created_date: 2026-11-22 00:17
updated_date: 2026-12-12 22:50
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
- [x] #1 The cause of each red node is named and fixed for every red node in `test_console_native_chat_flow.py` and the two `test_mcp_root_settings.py` nodes; the roleplay transition test is identified by name and its causes are named in the task's notes, and its fix moves to TASK-42242.1, because editing its 452-test file would pull that whole file into this change's light plan
- [x] #2 A node whose expectation was stale is updated to the current behaviour; a node that exposes a product defect has its own task filed
- [x] #3 `test_console_native_chat_flow.py` and `test_mcp_root_settings.py` pass at `-n 4` apart from nodes that fail only with the local `RecoveryRequired` trap, which are listed; the roleplay transition nodes' passing run is TASK-42242.1's AC #2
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
- **Blocked send (1, the task's line 5276):** since 1393efb623 (TASK-33620.15) the Send button sends as Enter does, capturing the draft instead of taking it out of the composer, so a refused send leaves its text there and its recovery holds the same text; 98badbc6df (TASK-33620.15.26) marks that capture and e4813d523a (TASK-33621.20) has Restore rely on it. 3601b7134f's empty-composer expectation updated. Restore is pinned through its own handler with the composer emptied first, and must consume the recovery (with the text left in place, the old check could not fail; a mutation that restored an empty draft now turns it red).
- **Collapsed Stop (2):** since 77133eb2c3 the composer keeps Stop until the transcript settles (`config_sync.defer_terminal_send`), so checks made on the "stopped"/reply text alone ran early; new `_wait_for_console_run_settled`. The stale-Stop node also met a product defect, **TASK-42242.2** (an idle Stop landing on the end-of-run repaint's context read is taken as a stop); it now also waits for preparation reads to drain, which that task removes.
- **Duplicate send during stream (1):** the wait looked for a bare "Queue" while the label carries " | $" (1d59f96def), and the fixed 0.1 s pause predates admission off the app pump (1393efb623; measured 0.43-0.51 s). Both waits now bounded.
- **Recipe flows (3, flaky under load):** a single `pilot.pause()` before pressing a control the previous step composes; `_wait_for_prompts_modal` and `_press_once_mounted` wait for it.
- **Workspace rail (10, cluster A):** titles clipped to one line with the full title in the tooltip (d6e2a46384, PR #2725; 5 nodes plus parts of 3 more); the flat lane passes `character_scope`/`title_only` (df290cea38, TASK-33622.6) which the service double rejected (2); the row's status moved to its tooltip (d6e2a46384); the previous transcript stays mounted but hidden (95ca4bf47b), which `_visible_text` still read (3); the search token is bumped after the open's awaited syncs (1, bounded wait).
- **Selection / Inspector (cluster B):** the More menu opens on "Copy all" (681bc7becb); a closed Inspector holds its rebuild (TASK-37000, d89c476f12) (2); Continue/Regenerate need saved anchors for the mix-in attempt (7970fbcada) (2), and their screen-wide "hello" wait was met by an earlier test's saved chat on the rail, so it now waits in the transcript; the fork-eligibility double moved to the store (the sync reads it there through `sync_selected_fork_eligibility`, written in the resolution of merge 20c36ecc50, which neither parent has: it ported #2152's fork feature, 5d9b4bec5a, onto the split-out message module).
- **Images / metadata (cluster C):** fingerprint index moved by appended fields (6147a01608, 30ac490289); generation-metadata restores need the DB before the screen (f8e1f930da) (2); image prep needs a mounted screen for the recovered-media lookup (b5251e9a6e); the attachment label lands on a deferred control-bar sync (3e618d7119).
- **Product defect, TASK-42242.3 (3 marked nodes):** an idle sync skips the redraw of a screen-only change (c6d91555a4's gate): the original-attempt preview, the selected row's fork eligibility, inline image rows. Each check goes through `_assert_redrawn`, which records a check that only a forced redraw passes and carries on; `_idle_redraw_xfail` raises `_IdleRedrawSkipped` once the test has finished, and the nodes are non-strict xfails on that class alone. The save-image test pins the ephemeral accessor, so it forces its redraw and is not marked.
- **Whole-file-only, the shared Delete test helper's selection race (11 nodes in the first whole run):** `select_message` ignores a row the transcript does not hold yet (3 of 8 `-k save_as` probes, each a failure). All 31 selects that follow an append now go through `_select_when_held`; the deliberate stale select is left as it was. The same race in the shared delete helper (`test_console_message_delete_undo.py`) is tracked on the unpublished branch `fix/task-33628.3-delete-scope-db-rows`, which still owns that helper.
- **Whole-file-only, other:** the delete double-activation test queried the More button before the action bar's refresh; the sync-skip test counted refreshes on a transcript the deferred publication had not reached; the tab-title test read the tab before the rename reached it. All three now wait for the state they assert.
- **Product defect fixed here, TASK-42242.4 (1):** `test_warm_console_resume_consumes_staged_chat_handoff` crashed at teardown with `MountError` from the live-work card swap (2 of 5 whole or subset runs). Fixed in `chat_screen.py` with its own test and a mutation check.
- **Whole-file-only reds, TASK-42242.5 (Done there, each with its cause):** a probe of what every test leaves in the bootstrap profile ruled out cross-test pollution (config is restored, `ui_state.toml` is written once, the shared data folder is used only by the send-app tests on purpose). The reds were timing races in the tests (the Inspector rail helper raced the Console's first rail sync; the workspace helper focused a tree inside a collapsed rail section, so the mount-time focus restore moved focus off it and Enter reached the composer; selects, presses and asserts ran before the row, control or sync they needed) plus two product defects, filed with precise non-strict xfails: **TASK-42242.6** (the mount-time focus restore focuses the setup modal before it hides, leaving no focus) and **TASK-42242.7** (a settle timer restarts a failed Chat settings return and switches the user's session).

**`test_mcp_root_settings.py`, both params of `test_local_config_shutdown_drains_and_fences_both_config_owners`:** since 8e83a474a5 shutdown closes the project index first, on a worker thread, so the config fences close a few loop turns in, not on the first. Confirmed by neutralizing that close (passed 2 of 2 unchanged). The test now waits, bounded, for the fence while the admitted write is still held. Negative control: with the fence assignment mutated, both params fail. 17 of 17 passed in each of 3 whole-file runs.

**Roleplay transition test (identified):** `test_console_session_settings.py::test_roleplay_writer_startup_failure_releases_fork_transition[constructor]` and `[start]`, also listed in TASK-41962. Two causes: the test patches the process-wide `threading.Thread`, which outlives the body into the app-owner teardown, so the run ends in INTERNALERROR; scoped to the call, both params then fail on a product defect, **TASK-42242.1** (a writer that raises keeps its fork transition lease). Not changed here: editing that 452-test file would put it whole into this change's light plan, where TASK-41962's other reds are; TASK-42242.1 carries both fixes (its AC #2 is the patch scope), and TASK-41962, which lists both nodes, now records that in its notes.

**Review fixes (2026-12-12, rebased on dev 4eaca253f0).**
- **The idle-redraw xfails cut tests short.** `_IdleRedrawSkipped` was raised at the first check that only a forced redraw passed, so nothing after it ran. That included the save-image test, the only mounted pin that Save Image stays disabled in ephemeral chats: with the accessor's name broken, the xfailed version stayed green 3 of 3. Now `_assert_redrawn` records the skip, forces the redraw and carries on, and `_idle_redraw_xfail` raises once the body has finished. `--runxfail` shows each of the three marked tests raising only at the end, listing every skip (3, 1 and 4). A broken assertion after the skips fails as itself (2 of 2). The save-image test forces its redraw unmarked and fails 3 of 3 with the accessor's name broken.
- **What running to the end found.** Three more checks, all TASK-42242.3: hiding the preview; the sync's prune of a preview whose attempt was cleared; graphics mode never drawn. The old presence check had passed on the stale pixels row, so the image checks now read the spec the transcript last drew, and the forced redraw waits out the recovered-media lookup it restarts.
- **Workspace resume, root cause.** The helper focused a tree inside the collapsed Workspace section (`display: none`). The Console's mount-time focus restore, its `set_timer(0.2, ...)`, which Textual runs through `call_next`, moved focus off that hidden control, and Enter reached the composer. It was traced in a failing whole-file run; TASK-42242.5 has the trace and the 3-of-3 probes. The helper now opens the section the user's way and keeps the Enter key; the `action_select_cursor()` workaround is gone. No product task: moving focus off a hidden control is the restore's stated rule.
- **Blocked send.** Restore runs through its own handler with the composer emptied first and must consume the recovery. A mutation that restores an empty draft fails it.
- **Rail-state writes.** Waits for the save workers are bounded (20 s, via `asyncio.wait`) and shared (`_finish_console_rail_preference_saves`). The product side, a write outliving the app's 3 s quit grace, is **TASK-42242.8**.
- **Smaller fixes.** `_open_console_context_rail` waits for the first rail sync, as the Inspector opener does. One duplicated wait was removed. `Tests/CI/test_tiered_ci.py` pins the file's `-n 4` entry; dropping the entry from `run_light.py` fails the pin. The commit citations were corrected (1393efb623 for the composer-keeps-text origin; 20c36ecc50's resolution, which neither parent has, for the fork sync). The unpublished task ID was replaced by a description.
- **New race.** `test_console_collapsed_layout_follows_cross_workspace_tab_state` read the collapsed status before the deferred control-bar sync set its attachment label (1 of 9 `-n 4` runs on 5f3cbd71d1). It now waits for the status, bounded, so the count restarted on 15431391a7.

**Runs.** Whole file, run_light's per-file command, locally (macOS, 14 cores, shared with other sessions; load averages given):
- dev 647f3e6484: 288 failed, 82 passed, 701 s (load about 40). Module marker only: 78 failed, 2,508 s (load 40-60).
- Intermediate trees, each round's new reds named above or in TASK-42242.5: 15, 2, 2 and 3 failed, then rounds of concurrent runs that each surfaced one or two more.
- First final tree (02c7183db3; rebased on dev eea35844d4): 10 of 10 serial and 10 of 10 `-n 4` runs clean, before the review.
- Review tree 5f3cbd71d1 (rebased on dev 4eaca253f0): 3 of 3 serial clean, 8 of 9 `-n 4` (the attachment-status race above), so the count restarted.
- **Final test tree 15431391a7: 10 of 10 `-n 4` runs clean** (run_light's per-file command; 209-340 s each, load 9-31, beside the serial runs) **and 3 of 3 serial runs clean** (1,255-1,267 s, three at once). Every run passed 364. The rest xfailed or xpassed, each on its marker's exact exception class: the 3 idle-redraw nodes (TASK-42242.3) and the TASK-42242.6/.7 nodes.

**CI runtime.** Serially the file takes 19-25 min here when green, too close to the light job's 30-minute file budget and the dev-light job's 40-minute timeout. `scripts/ci/run_light.py` now runs it on four xdist workers (`PARALLEL_SUITES`): each worker gets its own bootstrap profile (`Tests/conftest.py` names the root by `PYTEST_XDIST_WORKER`), so the shared-profile surface each test sees is smaller, not larger; 4-9 min here. `select_changes` for this diff: light tier (`full: false`), 19 files and 73 targets, with one broad input noted, "CI, build or test configuration: scripts/ci/run_light.py".

**Verification.** AC #3: `test_console_native_chat_flow.py` 10 of 10 at `-n 4` (how CI runs it) on the final tree; `test_mcp_root_settings.py` 17 of 17 at `-n 4` (5 of 5 earlier; unchanged since, and passed in the light plan). Light plan for the final diff (`select_changes` from 4eaca253f0: 19 files, 73 targets, the same as before the review) under `run_light.py`: every file passed, the native file in 250 s on four workers, 1,356 s in all. Its one red was `Tests/CI/test_ui_lane_hybrid.py::test_a_stream_stopped_at_its_deadline_keeps_its_junit_and_failed_ids`, the load-sensitive node TASK-43751 tracks: it passed 3 of 3 alone, and a full `Tests/CI -n 4` re-run passed 2,460. `Tests/CI/test_tiered_ci.py`: 312 passed. `./scripts/preflight.sh` passed. Ruff shows only the three B905 findings dev already has in this file.

**Files.** `Tests/UI/test_console_native_chat_flow.py`, `Tests/UI/test_mcp_root_settings.py`, `Tests/CI/test_tiered_ci.py`, `tldw_chatbook/UI/Screens/chat_screen.py` (TASK-42242.4), `scripts/ci/run_light.py`, subtasks TASK-42242.1 to .8 (.4 and .5 Done here; .1, .2, .3, .6, .7 and .8 are open product defects with marked xfails or bounded waits), TASK-41962's notes, three lessons in `backlog/docs/lessons-testing-evidence.md`.
<!-- SECTION:NOTES:END -->
