---
id: TASK-45918
title: Unlaned Character_Chat tests red on world-info budget, dictionary used-by and package data
status: To Do
assignee: []
created_date: '2026-12-11 12:27'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - tests
dependencies:
  - TASK-45911
priority: medium
references:
  - Tests/Character_Chat/test_world_info_diagnostics.py
  - Tests/Character_Chat/test_dictionary_attachment_index.py
  - Tests/Character_Chat/test_visual_identity_assets.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by TASK-45911 (sweep of unlaned test directories, dev 2bb0e6277d, 2026-12-11). These files are on no pull-request lane, so nothing caught them; the config-redirect red (raw_source_selection_changed) hid some of them until TASK-45911 removed it. Each reproduces alone.
- test_world_info_diagnostics.py (3): 'skipped:budget' == 'fired'.
- test_dictionary_attachment_index.py::TestParityWithTheOldScan (2): 'used-by diverged for dictionary id 1'.
- test_visual_identity_assets.py::test_samira_package_data_patterns_are_explicit_and_bounded: the package-data pattern list now starts with py.typed.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each red node has a named cause, with the commit that changed the behaviour, and the task notes say whether the product or the test is wrong
- [ ] #2 Every listed node passes; a product defect is fixed red first with a negative control, and a test re-pin keeps the property the test was written for
- [ ] #3 The files run on a pull-request lane, or the task notes say why not
<!-- AC:END -->
