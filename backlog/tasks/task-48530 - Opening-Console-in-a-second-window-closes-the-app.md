---
id: TASK-48530
title: Opening Console in a second window closes the app
status: Done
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
- [x] #1 A second window that opens Console while another window owns it stays open and says that Console is open in another window
- [x] #2 Every other tab stays reachable from that message
- [x] #3 Once the other window has closed, retrying opens Console with the chat or other target that was first requested
- [x] #4 If Console's storage cannot be claimed for another reason, the window also stays open and says so
- [x] #5 Background Console work in the second window is skipped without an error
- [x] #6 The start-up warning and the User Guide describe what a second window can do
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

- `ConsoleRuntime.claim_execution` takes the lease and returns the refusal. `UI/Screens/console_unavailable_screen.py` (new) builds `ChatScreen`, or `ConsoleUnavailableScreen` with the reason and a Retry button. An unsafe or unreadable run store gets its own wording, and the log names the rule it broke, without the path.
- `_create_navigation_screen` uses it, so navigation, the start-up tab and the Roleplay chat route are all covered. Navigation never keeps the stand-in as the reusable Console, leaving it does not count as leaving Console (ADR-171), and opening Console again from it keeps the chat that was asked for.
- `_ensure_launch_runtime` returns `None` on a refusal, which its callers already handle. The change-history cleanup leaves the store to the window that has Console.
- Settings ▸ Agents uses the same store, so it is unavailable in the second window too. It now says that instead of asking for a saved profile. The warning, the screen and the guide name this exception.
- Roleplay gets its own result kind, so it shows one notice that points to the Console tab. Buddy's "Open Console" and the palette's New chat first drop the chat kept for Retry, so it cannot open beside the one just asked for; Buddy then leaves its own saved chat for the retry. The palette says it opened Console only when it did.
- A second queued Retry press does nothing, and a navigation dropped while navigation is paused now reports that, so Retry is usable again.
- The `app_navigation.py` size limit went from 1219 to 1230, with the reason beside it. The diagnostic inventory gains the two new log lines; neither holds a path or user content.

Reviewed by Opus three times (twice this branch, once a parallel version of the same fix); none found anything critical, and their findings are included above. The CI failure on the first push came from the PR-lane census: a new entry also needs `MINIMUM_FILES` raised, which preflight does not check.

Tests: `Tests/UI/test_console_second_window.py` boots the real app with the lease held elsewhere, retries, and checks that the requested chat is the open one. With the claim switched off, the first version of that test failed with the original `ConsoleExecutionBusy`. Two real app windows on one scratch profile were also driven by hand on 2026-12-24 (dev 6d349024f3), before the review fixes: blocked start-up, Retry while blocked, Library and back, first window closed, Retry opens Console. The test leaves the profile's run store in place: on CI it shares one profile with earlier tests, and deleting a store one of them still had open left a `-wal` file that Console refuses.
<!-- SECTION:NOTES:END -->
