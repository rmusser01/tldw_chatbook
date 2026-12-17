---
id: TASK-47539
title: Two Architecture guards are red on dev after the Prompt Studio ablation merge
status: Done
assignee: []
created_date: '2026-12-17 14:40'
labels:
  - testing
  - dev-red
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found 2026-12-17 on dev d7cbd948e2 (a CI-like serial `Tests/Architecture` run for TASK-47119). #4244 (server TASK-16162, Studio ablation) left two guards red:

- `test_backup_owner_inventory.py::test_every_persistence_source_symbol_has_reviewed_owner_row`: two new producers in `Widgets/Library/studio_pending.py` (`PendingStore.read` via `open_private_binary`, `PendingStore.save` via `atomic_private_write_text`) have no reviewed owner row.
- `test_server_service_client_protocols.py::test_service_protocol_lists_exactly_its_client_calls[server_prompt_studio_service.py]`: the service reads `client.base_url`, which its Protocol declares as `base_url: str`, but the scan only counted Protocol methods.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Both guards pass on dev with no change to backup eligibility or to the service.
- [x] #2 The protocol scan still fails when a Protocol lists an attribute the client does not set or the service does not read.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
- Owner inventory: the two `PendingStore` rows go into the census reconciliation table as `unsupported` / `miscellaneous` (rule 6: a new module with no reviewed cohort). The file is a private per-account idempotency receipt under the user data dir; nothing captures it today, and this changes nothing about that.
- Protocol scan: `protocol_methods` now also returns annotated Protocol attributes. `test_protocol_lists_only_methods_the_client_defines` accepts an attribute `TLDWAPIClient.__init__` assigns on `self` (read from its source with `ast`), since `hasattr` on the class cannot see instance attributes. The module docstring says so.
- Control, in memory (no file edited): renaming the Protocol's `base_url` to `base_urlx` makes all three checks fail (`used - listed` = `base_url`, `listed - used` = `base_urlx`, unknown to the client = `base_urlx`); the real file passes all three.
- Both files: 170 passed. Before the fix, both nodes fail on dev d7cbd948e2 (CI-like).
<!-- SECTION:NOTES:END -->
