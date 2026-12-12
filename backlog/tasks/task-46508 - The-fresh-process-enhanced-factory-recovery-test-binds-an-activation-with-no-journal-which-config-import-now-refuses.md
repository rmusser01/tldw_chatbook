---
id: TASK-46508
title: The fresh-process enhanced-factory recovery test binds an activation with no journal, which config import now refuses
status: To Do
assignee: []
created_date: '2026-12-12 21:00'
labels:
  - backup-recovery
  - dev-red
dependencies: []
references:
  - TASK-46190
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found while burning down TASK-46190 on 2026-12-12 (branch arch/bl-br-reds, dev 02768d14b8).

**Evidence.** `Tests/Backup_Recovery/test_projection_enhanced_recovery.py::test_actual_enhanced_factory_recovery[fresh]` fails in its fresh child with `RecoveryRequired: replacement_identity_unverified`:
- the fixture registers a pending operation, calls `bind_activation(...)` and approves owners, but never creates the operation's journal directory;
- the fresh child imports `config`, whose `CLI_APP_CLIENT_ID = installation_client_id()` resolves `replacement_data_identity()`;
- that refuses at `activation.py:628` because `operation-<key>` does not exist under the witness's control root.

The other routes of the file, which run without a fresh process, pass. Both the identity check and the config import date from b5251e9a6e, so this route has probably never been green.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The [fresh] route builds its restored activation the way a real restore does (with its journal), or the test records why a journal-less activation must be accepted, citing a product decision
- [ ] #2 test_actual_enhanced_factory_recovery[fresh] passes and still proves the enhanced factory's recovery in a new process
<!-- AC:END -->
