---
id: TASK-46310
title: "Notes import View imported notes test flakes with the click hit nothing"
status: To Do
assignee: []
created_date: '2026-12-12 10:16'
labels:
  - library
  - ui
  - tests
  - flaky
  - follow-up
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/UI/test_library_notes_view_imported_reveals_destination.py::test_a_real_folder_import_then_view_reveals_its_first_imported_note` failed in UI Fast Lane shard 17 on three unrelated PRs on 2026-12-12:
- run 48928648463 (PR #4143);
- run 48924868092, attempt 1 (PR #4136);
- run 48927780415 (PR #4142).

Each time it failed at line 543, `await _click_settled(host, pilot, "#note-import-view-notes")`, with `the click on #note-import-view-notes hit nothing` (line 148).

On origin/dev 87e7233194, `_click_settled` (around line 125-148) waits until the button is enabled, inside the Library's region, the widget under its offset, and in the same place on two polls. It then calls `pilot.click(selector)`, which still found nothing at that point. So the receipt view moved or was replaced between the last poll and the click. A red required shard blocks the merge, so each occurrence costs a re-run.

Source: CI failures seen during the 2026-12-12 PR reviews (PRs #4136, #4142, #4143).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 What moves or replaces the View button between the settle check and the click is identified and recorded
- [ ] #2 The test waits on that condition, or the product stops the late change, so the click lands
- [ ] #3 The test passes repeatedly in a loaded run that reproduced the failure before the fix, with the counts recorded
<!-- AC:END -->
