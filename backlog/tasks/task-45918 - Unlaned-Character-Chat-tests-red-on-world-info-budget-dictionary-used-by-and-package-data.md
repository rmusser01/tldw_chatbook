---
id: TASK-45918
title: Unlaned Character_Chat tests red on world-info budget, dictionary used-by and package data
status: In Progress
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
- [x] #1 Each red node has a named cause, with the commit that changed the behaviour, and the task notes say whether the product or the test is wrong
- [x] #2 Every listed node passes; a product defect is fixed red first with a negative control, and a test re-pin keeps the property the test was written for
- [ ] #3 The files run on a pull-request lane, or the task notes say why not
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
All six reds were in the tests; the product is right in each case (dev d8e6e3b175, 2026-12-11).
- world_info_diagnostics (3): 0ac1d435fc (task-32808.10) moved the entry cost from `len // 4` to the shared estimator (tiktoken when available). `"AAAA " * 200` now costs 400 tokens, not 250, so the fixed budgets of 250/300/40 fit no entry at all. The budgets are now sized from the processor's own `_estimate_entry_tokens`, at 1.5x the larger of the two entries, with an assert that the two together still do not fit. After review, the budgets are sized from the larger entry rather than the first, so a tokenizer that splits one entry finer still fits it. The low-budget test still asserts its budget is under 500.
- dictionary_attachment_index parity (2): the test's oracle, the old unordered scan, read rows in table (rowid) order. dd8d60c9e8 added `idx_conversations_archive_chronology (deleted, ...)` and the planner now walks it, so the oracle's order changed. The service already orders by rowid. The oracle now says `ORDER BY rowid`.
- visual_identity_assets Samira package-data: the list grew (py.typed in b303aa897c, plus Pixel Migu, skills and tiktoken). The test now pins Samira's four patterns exactly and checks that no other pattern globs into Samira's directory.

Verification: the three files gave 104 passed, twice, at `-n 4`. Negative controls: a broad `assets/characters/*/*.json` pattern, and budgets of 3x one entry, each turn their tests red (4 failed). After the review change (base 82280a724f): the world-info and dictionary files give 51 passed serially. Never applying the budget in `world_info_processor.py` turns exactly the three budget tests red; the file was restored byte for byte.

AC#3: the three files go on a PR lane in the lanes PR for this burn-down (workflow edits are kept out of task PRs).
<!-- SECTION:NOTES:END -->
