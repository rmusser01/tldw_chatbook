---
id: TASK-45916
title: Unlaned App tests red on ingest provider resolution, a moved uuid import and the construct import allowlist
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
  - Tests/App/test_submit_library_ingest_job.py
  - Tests/App/test_construct_runtime_imports.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by TASK-45911 (sweep of unlaned test directories, dev 2bb0e6277d, 2026-12-11). These files are on no pull-request lane, so nothing caught them; the config-redirect red (raw_source_selection_changed) hid some of them until TASK-45911 removed it. Each reproduces alone.
- test_submit_library_ingest_job.py::TestIngestJobOptionsWiring::test_undispatchable_provider_records_skip_reason: provider 'custom' now resolves to api_name='custom-openai-api' instead of a skip reason.
- test_submit_library_ingest_job.py::test_folder_refusal_occurs_before_any_admitted_child: module 'tldw_chatbook.app' has no attribute 'uuid'; the import moved to app_ingest_queue in ee257a709f.
- test_construct_runtime_imports.py::test_construct_time_runtime_imports_stay_within_the_allowlist: TldwCli.__init__ now imports Utils.path_programs, which is not on the allowlist.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each red node has a named cause, with the commit that changed the behaviour, and the task notes say whether the product or the test is wrong
- [ ] #2 Every listed node passes; a product defect is fixed red first with a negative control, and a test re-pin keeps the property the test was written for
- [ ] #3 The files run on a pull-request lane, or the task notes say why not
<!-- AC:END -->
