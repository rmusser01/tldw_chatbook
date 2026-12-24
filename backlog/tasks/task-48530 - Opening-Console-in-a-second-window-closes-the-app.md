---
id: TASK-48530
title: Opening Console in a second window closes the app
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-24 18:00'
updated_date: '2026-12-24 18:00'
labels:
  - console
  - bug
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Since PR 3345 only one process at a time may run Console for a profile (ADR-244). A second window that opens Console on the same profile meets that refusal deep inside the Console screen's refresh worker, and the whole window closes with a `ConsoleExecutionBusy` traceback. Console is the default start tab, so a second window usually closes soon after it starts. The start-up warning and the guide both say that a second copy keeps working.

The rule of one Console per profile stays. The second window should say so and stay usable.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A second window that opens Console while another window owns it stays open and says that Console is open in another window
- [ ] #2 Every other tab stays reachable from that message
- [ ] #3 Once the other window has closed, retrying opens Console with the chat or other target that was first requested
- [ ] #4 If Console's storage cannot be claimed for another reason, the window also stays open and says so
- [ ] #5 Background Console work in the second window is skipped without an error
- [ ] #6 The start-up warning and the User Guide describe what a second window can do
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce the crash in a test with the execution lease held elsewhere.
2. Claim the lease before the Console screen is built, at every place that builds one. On a refusal, show a small screen with the reason and a Retry button, and never keep it as the reusable Console.
3. Make the shared viewless start function (`_ensure_launch_runtime`) report "no Console" on a refusal, which its callers already handle.
4. Correct the start-up warning and the guide pages.
5. Run the navigation, lease and runtime tests, preflight, and two real app windows on a scratch profile.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The lease is now claimed before the Console screen is built, not first met inside that screen's refresh workers.

- `UI/Screens/console_unavailable_screen.py` (new): `claim_console` takes the lease with the same storage rules as the runtime. `create_console_screen` returns `ChatScreen`, or `ConsoleUnavailableScreen` with the reason and a Retry button. Retry claims again in place, then navigates with the context that was first requested. An unsafe or unreadable run store gets its own wording.
- `_create_navigation_screen` uses it, so navigation, the start-up tab and the Roleplay chat route are all covered. Navigation never keeps the stand-in as the reusable Console, and leaving it does not count as leaving Console (ADR-171).
- `_ensure_launch_runtime` returns `None` on a refusal. Launch wakes, Buddy, remote opens and the setup probe already handle that value.
- The start-up warning, `Docs/User_Guide/mcp.md`, `Docs/User_Guide/console/chat-basics.md` and `Docs/Architecture/console.md` describe the rule. The `app_navigation.py` size limit went from 1219 to 1226, with the reason beside it.

Tests: `Tests/UI/test_console_second_window.py` boots the real app with the lease held elsewhere. With the claim switched off it fails with the original `ConsoleExecutionBusy`. Two real app windows on one scratch profile were also driven by hand on 2026-12-24 (dev 6d349024f3): blocked start-up, Retry while blocked, Library and back, first window closed, Retry opens Console.
<!-- SECTION:NOTES:END -->
