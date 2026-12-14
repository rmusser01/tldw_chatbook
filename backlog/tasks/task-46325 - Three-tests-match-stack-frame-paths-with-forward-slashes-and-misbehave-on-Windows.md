---
id: TASK-46325
title: Three tests match stack-frame paths with forward slashes and misbehave on Windows
status: To Do
assignee: []
created_date: '2026-12-12 10:16'
labels:
  - tests
  - windows
  - bug
  - follow-up
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On Windows, a frame's `filename` / `co_filename` uses backslashes, so a check such as `endswith("pkg/module.py")` never matches there. On origin/dev 87e7233194 three tests rely on such a match:
- `Tests/Chat/test_response_rules_runtime.py::test_a_cancel_during_the_stop_read_does_not_leave_checking_shown` (stub at line 1066-1076, match at line 1072, `frame.filename.endswith("response_rules/runtime.py")`). On Windows the rule check's read never hangs, `entered` is never set, and the test fails at its `asyncio.timeout(15)`. That is a false red for anyone running the file locally on Windows.
- `Tests/DB/test_core_sqlite_owner_privacy.py`, line 70, `filename.endswith("Backup_Recovery/storage_admission.py")`. The one allowed origin of a `Path.resolve` call can never match on Windows, so an allowed resolve there would count as a privacy leak. From reading the code; not run.
- `Tests/Local_Ingestion/test_ingest_import_weight.py`, line 199-206: `co_filename.endswith("tldw_chatbook/config.py")` and the `FIVE` tuple's `"tldw_chatbook/app.py"`. Here the effect is the opposite: on Windows, config reads made through `config.py` or from `app.py` are not counted, so the import-weight guard there is blind and passes without checking them.

Source: local review of PR #4124 (TASK-42910), 2026-12-12; the other two came from a sweep for the same pattern.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each listed check matches the intended module whatever the OS path separator (for example by comparing normalized paths or resolved module files)
- [ ] #2 The response-rules test passes on Windows, and still fails if the rule check stops reading the stop
- [ ] #3 The import-weight guard still catches a config read added to one of its five modules, on Windows as well as Linux
- [ ] #4 No other frame-path check in `Tests/` uses a forward-slash literal, and the sweep's command is recorded
<!-- AC:END -->
