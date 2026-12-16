---
id: TASK-47527
title: Owner inventory misses three Workflows server-exchange producers on dev
status: Done
assignee:
  - '@claude'
created_date: '2026-12-16 03:30'
labels:
  - backup
  - dev-red
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
PR #4100 (TASK-45881, merged 2026-12-16 01:44Z) added three persistence-producer symbols to the Workflows server exchange: two `connect` calls in `WorkflowsScreen._fetch_server` and `_publish_server`, and an `open` in `WorkflowAuthoring.import_definition`. None of them has a reviewed row in `backlog/docs/backup-recovery-owner-inventory.md`. So `Tests/Architecture/test_backup_owner_inventory.py::test_every_persistence_source_symbol_has_reviewed_owner_row` is red on dev. Only the full tier runs that test (nightly, and PRs the selector sends to the full tier), so #4100's light job passed.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each of the three symbols has a reviewed owner row, classified to match its nearest existing precedent
- [x] #2 The owner-inventory guard passes on dev plus this change, CI-like
<!-- AC:END -->

## Implementation Plan

1. Read each producer and classify it against the existing rows.
2. Add the rows in sorted position within the census reconciliation section.
3. Run the guard file serially in CI-like mode.

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
All three rows are `unsupported | miscellaneous`.
- **The two screen `connect` calls** are `WorkflowExchange.connect(...)`, a client session to the active tldw server. Nothing durable is written locally, so they follow the client-session precedent: `SwarmUIClient.*` and `ImageGenerationService.initialize` `connect` rows.
- **`WorkflowAuthoring.import_definition`** opens the local workflow store exactly as its sibling `import_file` does, and those rows (`create`, `export_file`, `import_file`) are `unsupported | miscellaneous`.

Only `backlog/docs/backup-recovery-owner-inventory.md` changed (+3 rows).

**Verification** (2026-12-16, on dev cb04315375, `RUN_NO_CONFIG_PATH=1`, serial):
- before the change: the guard was red with exactly these 3 "added" rows. The whole of `Tests/Architecture` had 1613 passed and 1 failed (this test), from a run on a branch based on this dev.
- after: the whole guard file `Tests/Architecture/test_backup_owner_inventory.py`, 76 passed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
