---
id: TASK-62625
title: 'Five review cases expect silence when an MCP approval fails after the user left the page'
status: To Do
assignee: []
created_date: '2026-12-30 08:45'
labels:
  - backup-recovery
  - dev-red
dependencies: []
references:
  - TASK-46190
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found on 2026-12-30 by running every backup test file that no workflow names (table: `backlog/docs/backup-tests-without-a-job-2026-12-30.md`, dev 0dd8cc6063).

**Side: the tests.** The app changed on purpose.

**Evidence.** `Tests/Backup_Recovery/test_mcp_recovery_publication.py::test_restored_review_completion_owns_its_view` fails for `failure` with the routes `mode`, `round_trip`, `screen`, `screen_round_trip` and `service`: "late review notified a different view". The other 17 cases of the file pass.

**Cause.** 8b64177976 (TASK-47110, 2026-12-14): an approval that the user accepted and that then fails is reported by the app even if the user has gone elsewhere: "MCP roots changed or are unavailable. Request a fresh review." The test still expects no message at all after a change of view.

**Proof.** Run again alone, the five cases fail the same way, and in each of them exactly this one message is what came late. It is sent from the failure branch of `_record_mcp_recovery_review` in `UI/MCP_Modules/mcp_workbench.py`.

**Direction:** for `failure`, expect exactly this one message on every route, and still no change of the newer view. For `success`, keep expecting no message.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 All 12 cases of the test pass on dev
- [ ] #2 With a planted fault that reports a late success, or drops the late failure, a case fails
<!-- AC:END -->
