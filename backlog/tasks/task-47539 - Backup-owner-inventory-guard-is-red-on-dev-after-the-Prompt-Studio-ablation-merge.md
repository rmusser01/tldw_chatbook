---
id: TASK-47539
title: Backup owner inventory guard is red on dev after the Prompt Studio ablation merge
status: Done
assignee:
  - '@claude'
created_date: '2026-12-17 14:40'
updated_date: '2026-12-17 15:59'
labels:
  - testing
  - dev-red
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found 2026-12-17 on dev d7cbd948e2, in a CI-like serial `Tests/Architecture` run for TASK-47119. #4244 (server TASK-16162, Studio ablation) left `test_backup_owner_inventory.py::test_every_persistence_source_symbol_has_reviewed_owner_row` red. Two new producers in `Widgets/Library/studio_pending.py` have no reviewed owner row:
- `PendingStore.read`, via `open_private_binary`;
- `PendingStore.save`, via `atomic_private_write_text`.

The same merge also reddened the client-protocol scan, which only counted Protocol methods and missed `base_url: str`. TASK-47650 (#4264) fixed that while this task was in review.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The owner-inventory guard passes on dev with no change to backup eligibility.
<!-- AC:END -->

## Implementation Plan

1. Add owner-inventory rows for the two `PendingStore` producers under the census reconciliation rules.
2. Run `Tests/Architecture` serially, `Tests/CI` and preflight.

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
- **Owner inventory.** The two `PendingStore` rows go into the census reconciliation table as `unsupported` / `miscellaneous`. That is rule 6: a new module with no reviewed cohort.
- **What the file holds.** It is `get_user_data_dir()/studio-pending/<sha256(server, account, project)>.json`, and it stores:
  - the full validated ablation create request;
  - its UUID idempotency key;
  - the optimization id.

  These let a launched but unconfirmed job be recovered, so the file is not `disposable`.
- **Cohort.** The closest semantic cohort is `runtime`, but its producer list is owner-signed, so moving the file there needs an owner review, not a red fix. Comparable new-module JSON stores are also `unsupported` / `miscellaneous`: `overlay_store`, `paste_staging`, `Tool_Packs/receipt_store` and `Workflows/authoring`.
- **Backup eligibility.** Nothing captures the file today, and this changes nothing about that.
- **Review round 1** (fresh reviewer) confirmed the classification and the placement: the `unsupported` block is in ASCII order.
- **Superseded half.** This PR also fixed the protocol scan, and two review rounds hardened that fix: the first version also exempted Protocol methods named like an `__init__` field. TASK-47650 (#4264) then landed its own fix on dev, which checks methods on the class only, so it has no such hole. This branch was rebuilt on dev 4b2bd65944 with the inventory rows only. The pre-shrink branch is kept as `backup/bl-studio-ablation-reds-pre-shrink` (d9efb9eab4).
- **File changed:** `backlog/docs/backup-recovery-owner-inventory.md`.
<!-- SECTION:NOTES:END -->
