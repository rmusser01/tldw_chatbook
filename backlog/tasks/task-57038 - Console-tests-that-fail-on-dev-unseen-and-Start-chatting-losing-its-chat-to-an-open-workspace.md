---
id: TASK-57038
title: "Console tests that fail on dev unseen, and Start chatting losing its chat to an open workspace"
status: Done
assignee: ['@claude']
created_date: 2026-12-29 10:20
updated_date: 2026-12-29 21:35
labels:
- console
- tests
- workspaces
priority: medium
references:
- tldw_chatbook/UI/Console_Modules/session.py
- Tests/conftest.py
- Tests/UI/test_console_control_bar_coalescing.py
- Tests/UI/test_console_agent_fleet_sync_coalescing.py
- Tests/UI/test_console_headless_wake_fires.py
- Tests/UI/test_console_first_chat_first_mount.py
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Four Console test files fail on dev 0af25831b4 and no PR check says so. Three are on no PR list. The fourth, `test_console_visible_turn_attention.py`, passes alone and fails when `test_console_poll_reconciliation.py` runs before it in the same process, which one PR shard can do.

The order failure has a cause users can meet: with a workspace open, running setup again and choosing Start chatting opens the first chat, and Console then switches to a chat in the workspace.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Start chatting keeps its chat on screen when a workspace was open, and the workspace follows the chat (task-15120 ruling)
- [x] #2 An active workspace one shared-profile test leaves does not reach the next test
- [x] #3 The control bar, fleet sync, headless wake and visible turn files pass on dev, the last one also after the poll reconciliation file
- [x] #4 The control bar limit is unchanged, and the test fails when the coalescing is taken out
- [x] #5 PR checks run the three files that were on no list
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce each failure on dev and name its cause before any change.
2. Repair the product where it is wrong (the first chat's workspace) and the tests where they are.
3. Show each repaired test fail when what it protects is broken.
4. Add the files to the PR list; preflight, Ruff gate and a review.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Order failure, and the product bug behind it.** `test_console_poll_reconciliation.py` leaves its workspace active in the profile that `bootstrap_profile` tests share. The next test's Start chatting opened its first chat, which belongs to no workspace, and Console's next resume saw the old workspace and switched to a chat there. Every other way to open a chat moves the active workspace along (task-15120); this one did not. `consume_pending_console_first_chat_intent` now does, after the handoff is acknowledged, so a rolled-back handoff changes nothing. The blank chat Console opened in that workspace first stays as a second tab, as on dev: the first-mount cleanup only removes chats that still have the default title. `Tests/conftest.py` also deselects a left-over active workspace after each such test, as it already clears receipts (TASK-42018). Either repair alone makes the order pass.

**Control bar.** No regression in the product. Two things made the count wrong. Since b5251e9a6e a refresh that finds the config busy draws nothing, returns False and is asked for again; the test counted those refusals. And the app pushes its own first Console while the test pushed a second one, so the count covered both. The test now counts redraws of the app's own Console. The limit is now 6 redraws; it was 8 when every call was a redraw. Measured under load: 3 or 4 redraws per opening, and 14 with the coalescing taken out.

**Fleet sync and headless wakes.** The `bootstrap_profile` mark was missing, so a send was refused with `raw_source_selection_changed`. The fleet tests had the two-Console race as well: whichever landed last suspended the other, whose syncs never ran. The second fleet test asserted nothing about the run it is named for; it now checks that both requests share one.

**PR checks.** The three files are on `scripts/ui_pr_gate_census.txt`.

**Verified** on dev a6228a2669: the three files together 8 of 8, the poll file then the visible turn file 11 of 11, the first-chat file 10 of 10, both leak tests. In a broken copy: without coalescing both control bar tests and two fleet tests fail, with the wake gate shut all three wake tests, without the cleanup the leak test, and on dev the new first-chat test.

**Left for later.** `test_console_first_chat_controller.py` fails 12 of 12 on dev, because its fake still uses the constructor from before 04cc0664e9.
<!-- SECTION:NOTES:END -->
