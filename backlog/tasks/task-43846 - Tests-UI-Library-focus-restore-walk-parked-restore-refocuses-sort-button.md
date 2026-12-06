---
id: TASK-43846
title: "Tests/UI Library focus-restore walk fails in CI: a parked restore re-lands focus on library-prompts-sort after the walk cleared it"
status: To Do
assignee: []
created_date: '2026-12-01 15:40'
updated_date: '2026-12-01 15:40'
labels:
- follow-up
- ci
- tests
- flaky
priority: low
references:
- Tests/UI/test_library_resume_focus_every_route.py
- Tests/UI/test_library_notes_import_escape_keeps_running.py
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/UI/test_library_resume_focus_every_route.py::test_every_library_route_lands_its_entry_or_own_row[0]` failed inside `_walk_routes` (line 668) at `_clear_focus` (`Tests/UI/test_library_notes_import_escape_keeps_running.py:307`) with:

```text
AssertionError: a parked restore re-landed focus on 'library-prompts-sort'
assert Button(id='library-prompts-sort', ...) is None
 +  where Button(id='library-prompts-sort', ...) = LibraryScreen(...).focused
```

After the walk disarmed the list-entry focus and cleared focus, `LibraryScreen.focused` was the Prompts sort button, so a deferred focus restoration ran after the clear. The walk replaces `screen.set_timer` with a recording hook (line 655) before it starts.

Where it was seen (2026-12-01): in CI only, "UI Fast Lane (4)" on PR #3860's run for head `909d3b28c4`. It passed on that PR's previous run and passes locally on that branch (the whole file), which changes no Library file. The test file last changed on dev on 2026-11-23 (`1656854919`).

Not known: how the restore that re-landed focus was scheduled (in particular whether it goes through the `set_timer` the walk replaces), and what differs in CI timing.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The deferred restore that re-lands focus on `library-prompts-sort` is identified and recorded here, with the evidence that shows it.
- [ ] #2 The test passes on three consecutive runs of a UI Fast Lane, and no deferred focus restore can land after the walk has cleared focus, or the test is retired with a recorded reason.
- [ ] #3 If the product rather than the test is at fault (a restore really does re-focus a sort button after focus was cleared), the product defect is filed as its own task and linked here.
<!-- AC:END -->
