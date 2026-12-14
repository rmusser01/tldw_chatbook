---
id: TASK-47115
title: UI app lookup census reads 1311 against its 1310 pin on dev
status: Done
assignee:
  - '@claude'
created_date: '2026-12-14 03:45'
updated_date: '2026-12-14 03:45'
labels:
  - dev-red
  - testing
  - architecture-review-2026-10-25
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/Architecture/test_app_string_lookup_census.py::test_app_string_lookups_match_their_pin[UI]` is red on dev 5c38da67ab: 1311 literal by-name lookups on the app object against a pin of 1310. It also fails in a CI-like Linux container. It runs in the PR fast lane for architecture tests, so every PR shows it. The census rule is to reach the app by attribute or a typed accessor, and never to raise the pin.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The census measures UI at exactly its 1310 pin, without raising it, by reading the app explicitly
- [x] #2 The changed lookup keeps its behaviour, pinned by a test that fails without the fallback
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**When it went red.** Walking dev's first-parent merges in the Linux container, the census reads 1311 from #4182's own head (f4c329174c) onward. #4182 (TASK-46540) fixed the Watchlists `notify` lookup, but the tree still measured 1311. Before #4182 the reading was 1320. The pin was last set at bfb640e41f (2026-12-03), where UI measured 1310.

**Cause.** A per-name diff of the census's own scan between bfb640e41f and dev gives:
- +1 `screen_stack`: `UI/Wizards/setup_entry.py` `open_wizard`, `getattr(app, "screen_stack", ())`, from afc97f9294 (TASK-34100.10);
- +1 `notify`: `UI/Library_Modules/library_rag_search_controller.py`;
- −1 `app_config`: the import wizard.

**Fix.** `open_wizard` reads `app.screen_stack` by attribute, and a stand-in without one still returns None through an `AttributeError` fallback. This is the same shape #4182 used for the Watchlists `notify`. UI now measures exactly 1310, so the pin is unchanged.

**Evidence**
- The census file passes: the UI lookup count is exactly 1310 on this branch. On dev it reads 1311, on macOS and in Linux.
- The setup-entry suites pass: `Tests/UI/test_first_run_wizard_cancel_route.py`, `test_setup_entry_failure.py`, `test_backup_restore_setup_entry.py` and `Tests/Wizards/test_setup_entry_guard.py`, 134 passed together with the census file.
- The new `test_open_wizard_reads_the_stack_by_attribute` passes. With the fallback removed it fails: `AttributeError: 'types.SimpleNamespace' object has no attribute 'screen_stack'`.
<!-- SECTION:NOTES:END -->
