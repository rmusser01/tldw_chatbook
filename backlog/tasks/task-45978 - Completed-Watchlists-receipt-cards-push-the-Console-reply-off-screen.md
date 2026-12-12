---
id: TASK-45978
title: Completed Watchlists receipt cards push the Console reply off screen
status: To Do
assignee: []
created_date: '2026-12-12 03:37'
labels:
  - ux
  - bug
  - follow-up
  - architecture-review-2026-10-25
dependencies: []
priority: medium
references:
  - backlog/tasks/task-45973 - UI-tests-hidden-behind-the-config-redirect-fail-for-other-causes.md
  - Tests/UI/test_console_watchlists_mounted_uat.py
  - tldw_chatbook/css/features/_console.tcss
  - tldw_chatbook/Widgets/Chat_Widgets/chat_task_cards.py
---

## Description

Found by TASK-45973 (2026-12-12, base dev 2ea33145bc). `Tests/UI/test_console_watchlists_mounted_uat.py::test_mounted_app_drives_console_approvals_receipts_and_navigation` now drives the whole Console Watchlists loop to the end: three source checks and one briefing complete, and the model's final reply (with the briefing marker) is in the transcript. It then fails at `assert BRIEFING_ONLY_MARKER in normal_svg`: the reply is not on screen at 180x50, and still not 5 s later.

A screen dump at that point shows why. The four completed receipt cards (`WatchlistsOperationCard`, "COMPLETE ... Runs/Artifacts · Stop following", about 6 rows each plus margins) fill the conversation column, and `#console-native-transcript` is left with 2 rows. The cards live in `#console-watchlists-operation-cards` inside `ChatTaskCards` (`#console-task-surface`). task-32287 (e7380ff815, 2026-09-10) changed that surface from Textual's `1fr` to `height: auto` so an approval card hugs its content, on the stated assumption that the surface is hidden whenever no card is pending. Followed receipts stay mounted after their operation completes, so with several of them the surface grows without a bound and the transcript shrinks to nothing. The user sees a stack of finished receipts and not the answer, unless they press "Stop following" on each.

How the receipt stack should behave (a height cap with scrolling, collapsing completed receipts, or unfollowing them on completion) is a Console design decision, so TASK-45973 filed it. The mounted UAT stays red at that assertion until then.

## Acceptance Criteria
- [ ] After a run that follows several Watchlists operations to completion, the final assistant reply is visible in the Console transcript at 180x50 and at 160x42
- [ ] Approval cards keep the task-32287 behaviour (the surface hugs a single card and never clips its action bar)
- [ ] `test_mounted_app_drives_console_approvals_receipts_and_navigation` passes past its screenshot assertions
