---
id: TASK-49325
title: >-
  Console: opening an unavailable chat's Library details leaves the Character
  list stale
status: Done
assignee:
  - '@claude'
created_date: '2026-12-25 21:40'
labels:
  - console
  - left-rail
  - bug
dependencies:
  - TASK-49221
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The Console left rail's Character section decides whether to reload by comparing the scope its list was read at with the current one. Opening an unavailable chat's Library details, or its repair, recorded the current scope as the list's own without reloading the list. If another writer had saved a chat just before, the check on return found nothing to do, and the new chat stayed missing until chat data changed again.

Searching and clearing afterwards also labelled the old rows with the newer data revision, so the revision check that guards opening a chat accepted them.

Found on 2026-12-25 by the code review of PR #4438 (TASK-49221), which fixed the same mistake in search. Reproduced with a real database: the list was read at revision 5, a chat saved at 6, and after either detour the return check reloaded nothing.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A chat saved before the user opens an unavailable chat's Library details is listed when they return to Console
- [x] #2 The same holds after opening an unavailable chat's repair
- [x] #3 Rows read at an older data revision are never published as newer ones after these detours, including after a search is cleared
- [x] #4 The list reloads once after such a detour and then settles, with no repeated reloads
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce the detour with a real database and the check that runs on return.
2. Add a failing controller test for each path that records a scope without reading the groups.
3. Stop those paths from advancing the recorded scope, as TASK-49221 did for search.
4. Run the Character suites and preflight.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The recorded scope now always names the one the listed groups were read at, so the check on return finds the change and reloads.

- `UI/Console_Modules/character_context.py`: `open_unavailable`, `_prepare_unavailable_repair` and `refresh_unavailable_details` read a fresh scope but no groups, and no longer publish it as `scope_fingerprint`. `refresh_unavailable_details` has no production caller; it was changed so the rule has no exception for the next one.
- Clearing a search restores the revision from that fingerprint, so old rows are no longer labelled with a newer revision. Nothing changed in `search()`.
- `search()` without a database still records the empty scope. From reading the code this is harmless: a returning database has a different scope and reloads the list, and until then the revision is 0, which activation refuses.

An idle Console runs no periodic scope check, so the window is any time since the last check, not a fraction of a second.

Stacked on PR #4438. The tests were rerun on 2026-12-26 on its head 2d593d3a57: the Character controller, display and refresh files and the size ratchets, with the one failure named below. The running-app check was made on 2026-12-25 on its earlier head 63bd975dd8. The new test covers the three paths and fails without the fix; it also asserts one reload and then none. In the running app (scratch profile, a second process saving a chat before "Open in Library"), the unfixed code came back to "Ada · 2 chats" while Library listed the new one, and the fixed code listed it. The repair path was checked with a real database and the return check, not in the running app.

`test_actual_full_reuses_successful_character_display` fails on this loaded Mac with and without the change (3 of 3 runs each on 63bd975dd8, then 1 of 1 each on 2d593d3a57).
<!-- SECTION:NOTES:END -->
