---
id: TASK-43746
title: "Twenty async MCP snapshot wired-preparation tests build an unmounted ChatScreen the product no longer prepares"
status: Done
assignee:
- '@claude'
created_date: '2026-11-30 23:53'
updated_date: '2026-12-04 07:05'
labels:
- follow-up
- tests
- console
priority: medium
references:
- Tests/Chat/test_console_async_mcp_snapshot.py
- tldw_chatbook/Chat/console_configuration_preparation.py
- tldw_chatbook/UI/Console_Modules/turn_admission.py
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in round 30 (TASK-42656). Twenty nodes of `Tests/Chat/test_console_async_mcp_snapshot.py` are red on dev a1e85a8fc9 in each of four runs (`-n 2`). They are now strict xfails naming this task:
- `test_actual_screen_wiring_prepares_native_mcp_sources_off_ui_loop` (2)
- `test_actual_wired_preparation_refuses_drift_without_turn_or_draft_loss` (9)
- `test_actual_wired_preparation_accepts_only_mirroring_of_unchanged_composer` (3)
- `test_actual_wired_preparation_still_refuses_real_draft_drift` (4)
- `test_actual_wired_user_entry_issues_archive_proof_without_changing_captured_configuration` (2)

**Traced cause (a stale test fixture).**
- The `wired_case` fixture builds `ChatScreen(app)` without mounting it, over a controller with test producers. Its MCP sources are stock (`standard_console_sources` is True, checked with a temporary print).
- `capture_mounted_configuration_owned` returns None there. The controller's sources are not standard (`standard_console_configuration_sources` False), and `_build_console_turn_capture_selection` returns None for the unmounted screen ("DBG mounted None at selection").
- Preparation then falls back to the synchronous `capture_authority` in a finite local worker (`console_configuration_preparation.py` about line 2853). Since 11d71e5db5 (#3480) that path raises "Console preparation source unavailable; Send again." whenever the app has a managed Console runtime. So the probe's native read is never entered, and the tests fail on `_worker_entered` or on that refusal.
- In the app the mounted Console prepares on the stock mounted route, so this state is test-only.

**Tried in round 30's review round:** sharing the screen runtime's `_scratch_spaces` with the controller (the first gate in `select_configuration_values`) is not enough. The probe still never enters a native read, and the remaining gates (the screen's `_session` owner, the app instance, policy producers, readiness) need a mounted Console. The marks now say `raises=(RuntimeError, AssertionError)`.

**Fix needed:** rebuild `wired_case` on a mounted, ready Console (see `_wait_for_production_console_ready` in `Tests/UI/test_console_mcp_approval.py`) with stock producers, keeping each test's assertions. The tests' subject, native MCP reads off the UI loop and drift refused without loss, still exists on the mounted route.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The twenty tests run on a mounted, ready Console and pass with their assertions kept
- [x] #2 Their strict xfail marks are gone
<!-- AC:END -->

## Implementation Plan

1. Rebuild `wired_case` as an async fixture over a mounted, ready production Console (`_build_test_app` mounted with `run_test`, `_wait_for_production_console_ready`), with the snapshot case's MCP service installed before mount and the screen's own stock controller, store, session and producers (no test producers).
2. Keep every assertion of the twenty nodes; adapt only what the mounted route needs (the owner objects come from the screen). Remove their strict xfails.
3. Measure the file's serial time with the sandboxed step's flags before and after at the same load; report the delta and the cost per test if it grows by more than 60 s.

## Implementation Notes

**Fixture.** `wired_case` (Tests/Chat/test_console_async_mcp_snapshot.py) is now an async fixture that mounts the production Console (`_build_test_app(configured_default="chat")` under `run_test(size=(160, 48))`, `_wait_for_production_console_ready`, a ready local llama.cpp default, the catalog network seam off as Tests/UI's autouse fixture does) and takes the screen's own controller, store, visible session and composer. `wired_composer_case` uses the mounted composer instead of adding one.

**Stock MCP producers too.** Mounted with the snapshot case's custom manifest and governance (`_loop_projection`), every capture came back `mcp_capture_pending=True` with an empty maximum and no read: since 11d71e5db5 a managed Console reads MCP definitions at preparation only through stock producers (`_bounded_console_metadata` needs the default manifest and the app's policy enforcer) and leaves a custom producer's capture to the ordinary tree. So the fixture gives the case's local service the stock manifest and `app.service_policy_enforcer` over the case's stores, and the five wired functions no longer call `_loop_projection` (its loop asserts belong to those custom producers; none of the twenty asserted on them). Then the probe sees one off-loop read of each source.

**Stale arrangements, assertions kept.**
- Drift test: the mounted composer holds "owning draft" (preparation mirrors the composer into the store; empty, it erased the stored draft). `[draft]` launches without a pressed stash: a pressed capture keeps its body and later edits stay the next draft (077e5bfa09, TASK-38689), so draft drift refuses only an unpressed send (selection feedback's dispatch).
- `still_refuses_real_draft_drift` (4): the same, launched without a pressed stash.
- Archive proof (2): the UI proof rides `request.recovery_user_origin` since 064d5cb014; user entry also freezes the chat's mix-ins (8ae7a5ac78), so `prompt_mixins`/`prompt_mixins_revision` are excluded from the field comparison and the revision is asserted against the chat's preferences.

**Product defect, fixed (wiring.py `_prepare_console_turn_to_runtime`).** `accepts_only_mirroring_of_unchanged_composer["" | "previous draft"]` were red on the mounted Console on `composer.capture_draft_snapshot() == snapshot` after the transcript poll's sync (the draft generation changed). The mirror write did not record the visible draft revision, so the next `_sync_console_session_draft` reloaded the composer with its own text: a new draft generation, after which `commit_captured_draft` refuses and the sent text stays in the composer. The mirror now records the revision, as the composer's own observer does. Red before, green after; mutation (the new assignment replaced by `pass`): both pins red on that assertion.

**Results.** The twenty pass, strict xfails gone. Whole file at `-n 2`: 61 passed (was 35 passed, 27 xfailed).

**Measured.** Serial, the sandboxed step's flags (`-p no:xdist --timeout=180 --tb=short`), base then branch back to back at load 17-27: base 35 passed, 27 xfailed in 120.7 s; branch 61 passed in 242.4 s (+121.7 s). The 23 tests on the mounted Console cost it: 151.5 s together on the branch (5.0-10.1 s each, about 5-8 s of it the mount), where the xfails cost about 2.2-3 s of setup each. The three files at `-n 2`: 98 passed in each of three rounds (266.1 s, 298.8 s, 259.6 s; load 16-27).

**Covering set** (59 files: the three of this round, the two that reuse this fixture, every test file importing `wiring.py` or these test modules, and the ones pinning the changed copy or revision; `-n 2`, load 19-31): 1456 passed, 80 failed; the same 80 node ids at base: 79 red. The 80th, `test_console_visible_turn_attention.py::test_turns_finishing_in_the_visible_tab_raise_no_hidden_notice[start_chatting]`, timed out in its first-chat handoff wait before any send and passed 3 of 3 on the branch when rerun. `Tests/Architecture -p no:xdist`: the five reds the round brief lists for dev, nothing else; the `wiring.py` size row is raised 4000 -> 4007 by this change's lines, with a dated comment. Ruff F, `ruff_gate.py` and preflight pass.

Files: Tests/Chat/test_console_async_mcp_snapshot.py, Tests/UI/test_console_fallback_input_boundaries.py (shares the fixture: one arrangement detaches the composer's observer for an edit the store has not mirrored; its two `test_late_fallback_adapter_drift_refuses_before_admission` reds on dev now pass), tldw_chatbook/UI/Console_Modules/wiring.py, Tests/Architecture/test_module_size_ratchet.py.

**Review round 1.** A1: the drift cases moved to the unpressed route left 077e5bfa09's pressed rule without a pin on the mounted route (`Tests/UI/test_console_fallback_pressed_draft.py` is red on dev, TASK-42240). `test_actual_wired_pressed_send_keeps_its_capture_and_the_edit[edit|edit_away_and_back]` pins it: the turn is accepted with the captured text, and the edit stays in the composer and the store. With both pressed exemptions in `_prepare_console_turn_to_runtime` removed (the reviewer's M1), both cases are red (`RecoveryRequired: console_snapshot_owner_changed`). A5: the file's extra EOF newline is gone.

**After review round 1** (two pressed tests added, 63 tests, rebased onto dev f566302143): 379.9 s serially with the lane flags at load 23-29. Three of its slowest mounted tests timed back to back with and without TASK-43755's hold: 19.1/20.6 s with, 18.3 s without, so the rise is load and the two new mounted tests (18.6 s together).

**Review round 2 (r31 mcpsend fix 2).** `_worker_entered` (Tests/MCP/test_external_catalog_worker_ownership.py) waited a fixed 4 s for the probe's entered signal; the probe traces every call, so under load the wait ran out by under 10 ms in five different nodes (Lens B: red once in each of three `-n 2` rounds and two serial runs). It now guards a hang (30 s), keeping every behaviour assertion; every caller shares the helper. The shared `_wait_for_production_console_ready` had three 10 s waits (one failed `[attachment]` setup in run 5 of the soak); they are 30 s, as its own settle loop already was (TASK-41530). Soak at `-n 2`, load 13-32: the async MCP file with the ownership file 4 of 4 green before that last helper fix, then the changed files together 3 of 3 (309 passed, 1 xfailed) after it. The sandboxed lane comment now carries the re-projection (base 152.9/190.1 s, head 470.9/305.0 s serially, about 21.7-24.6 of 35 min); the mounted tests' setup cost was not cut.

**Review round 3 (r31 mcpsend fix 3).** Tests/UI/test_console_runtime_ownership.py: every remaining positive wait (1, 2, 5 and 10 s event/task/pump waits) is now a 30 s hang guard, assertions unchanged (the 0.5 s and the 5 s "must not happen" scans stay: they bound absence). Tests/UI/test_console_mcp_approval.py comment: the earlier failure at load ~90 was with the old 10 s waits; 30 s is the hang guard. The sandboxed lane comment carries the 49b77a94e0 measurement (head 257.0/232.5 s, base 149.3/143.2 s). Green at load 10-25: 248 passed, 1 xfailed over the upgrade, worker-ownership, runtime-ownership and send-draft files at -n 2.
