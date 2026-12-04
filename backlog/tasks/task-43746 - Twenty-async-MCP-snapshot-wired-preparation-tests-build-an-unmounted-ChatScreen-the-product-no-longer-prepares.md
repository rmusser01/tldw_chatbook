---
id: TASK-43746
title: "Twenty async MCP snapshot wired-preparation tests build an unmounted ChatScreen the product no longer prepares"
status: To Do
assignee: []
created_date: '2026-11-30 23:53'
updated_date: '2026-11-30 23:53'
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
- [ ] #1 The twenty tests run on a mounted, ready Console and pass with their assertions kept
- [ ] #2 Their strict xfail marks are gone
<!-- AC:END -->
