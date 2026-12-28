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
These detours no longer record a scope the listed groups were not read at, so the check on return finds the change and reloads.

- `UI/Console_Modules/character_context.py`: `open_unavailable`, `_prepare_unavailable_repair` and `refresh_unavailable_details` read a fresh scope but no groups, and no longer publish it as `scope_fingerprint`. `refresh_unavailable_details` has no production caller; it was changed so the rule has no exception for the next one.
- The controller now remembers the revision its listed groups were read at (`_groups_revision`), and clearing a search restores that one. It used the recorded scope, which a failed detour drops, and then kept the search's newer revision for the old rows. Falling back to 0 instead would have refused every listed chat until the next reload.
- Without a database, `refresh()` and `search()` still record the empty scope over the retained rows. That is needed, or every check would retry while the database is missing. It is harmless: activation refuses without a database, and a returning one has a different scope and reloads the list.

An idle Console runs no periodic scope check, so the window is any time since the last check, not a fraction of a second.

Verified on 2026-12-26 on PR #4438's head 2d593d3a57, before that PR merged:

- The Character controller file passes (84), as do the related refresh, display and ownership files and the size ratchets, except the failures named below.
- The detour test fails without the fix, and so do the two failed-detour cases where a chat was saved since. The two cases where none was saved pass either way.
- Running app on a scratch profile, with a second process saving a chat before each step: the list showed the new chat after "Open in Library" and after opening and cancelling "Repair in Library". After a search was cleared, a listed chat still opened; once another chat had been saved, opening one was refused and Retry reloaded the list. On 2026-12-25 the unfixed code had come back from "Open in Library" without the new chat.

`test_character_mount_loads_groups_without_duplicate_cold_resume_worker` failed in CI on this PR. It returned to the Console before the mount's own resume had run, and such a return starts no read. Delaying the mount by four seconds made the old test fail the same way (`0 == 1`); it now waits for the mount, and passes with that delay.

Two failures were not from this change:

- `test_original_character_avatar_repaint_with_bootstrap_profile` called another test without the `monkeypatch` argument that 2d593d3a57 (PR #4438) gave it. PR #4438 fixed it before it merged.
- `test_actual_full_reuses_successful_character_display` fails on this loaded Mac with and without it (3 of 3 runs each on 63bd975dd8, then 1 of 1 each on 2d593d3a57).
<!-- SECTION:NOTES:END -->
