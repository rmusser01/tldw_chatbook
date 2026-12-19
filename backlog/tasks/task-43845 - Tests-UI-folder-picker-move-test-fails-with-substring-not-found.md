---
id: TASK-43845
title: "Tests/UI folder-picker move-into-collapsed-folder test fails in CI with ValueError: substring not found at painted.index(\"Projects\", study)"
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
- Tests/UI/test_library_notes_folder_picker_lists_every_folder.py
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/UI/test_library_notes_folder_picker_lists_every_folder.py::test_moving_a_folder_into_a_collapsed_folder_shows_the_destinations_notes` failed at line 496 with `ValueError: substring not found`.

After moving a folder, the test waits until `▾ Study` and the Study notes are painted (lines 480-493). It then reads the painted list:

```python
painted = _painted_list(host, screen)
study = painted.index("▾ Study")
assert painted.index("Projects", study) > study, painted   # line 496
```

`"Projects"` was not in the painted list after `▾ Study` at that moment. The wait's predicate does not include `"Projects"`, so nothing guarantees it is painted when the read happens.

Where it was seen (2026-12-01): in CI only, "UI Fast Lane (5)" on PR #3860's run for head `909d3b28c4`. It passed on that PR's previous run and passes locally on that branch, which changes no Library file. The test file last changed on dev on 2026-11-28 (`76aac874a6`).

Not known: whether `"Projects"` was not yet painted, had scrolled out of the painted region, or the list re-rendered between the wait and the read.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The cause of the missing `"Projects"` entry is identified and recorded here, with a reproduction or the evidence that shows it.
- [ ] #2 The test passes on three consecutive runs of a UI Fast Lane, and the read at line 496 no longer depends on state the wait does not guarantee, or the test is retired with a recorded reason.
- [ ] #3 If the product rather than the test is at fault (the destination's notes or the Projects entry really are missing after a move), the product defect is filed as its own task and linked here.
<!-- AC:END -->
