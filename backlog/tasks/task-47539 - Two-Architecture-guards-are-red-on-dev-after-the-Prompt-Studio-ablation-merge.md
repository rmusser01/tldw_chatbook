---
id: TASK-47539
title: Two Architecture guards are red on dev after the Prompt Studio ablation merge
status: Done
assignee:
  - '@claude'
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

## Implementation Plan

1. Add owner-inventory rows for the two `PendingStore` producers under the census reconciliation rules.
2. Teach the protocol scan about annotated Protocol attributes without weakening its three failure modes.
3. Prove each guard with a control, then run `Tests/Architecture` serially, `Tests/CI` and preflight.

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
- Owner inventory: the two `PendingStore` rows go into the census reconciliation table as `unsupported` / `miscellaneous` (rule 6: a new module with no reviewed cohort). The file (`get_user_data_dir()/studio-pending/<sha256(server, account, project)>.json`) holds the full validated ablation create request, its UUID idempotency key and the optimization id, so a launched but unconfirmed job can be recovered; it is not `disposable`. The closest semantic cohort, `runtime`, has an owner-signed producer list, so moving it there is an owner review, not a red fix. Nothing captures it today, and this changes nothing about that.
- Protocol scan: a new `protocol_attributes` returns annotated Protocol attributes; the exact-uses test lists methods and attributes. The client-defines test checks methods on the `TLDWAPIClient` class and attributes on a constructed client (`__init__` only stores fields and validates timeouts; it opens no connection). Messages and the module docstring say "members".
- Review round 1 (fresh reviewer): my first version accepted any Protocol member `__init__` assigns, methods included, so a Protocol method named `ssl_verify` (or `token`, `timeout`, ...) passed though calling it fails at run time. Replaced with the reviewer's class/instance split; the `inspect`/`ast` source reader is gone. Rows, placement and the `base_url` Protocol member were confirmed.
- Controls (scratch worktree at b0525cb247, the pre-rebase copy of 6709847df9 with identical test, service and client files; `-k prompt_studio`; no committed self-test, matching the file's existing pattern):
  - a Protocol method `ssl_verify` the service calls fails "lacks: ['ssl_verify']";
  - renaming `base_url` to `base_urlx` fails both tests ("does not list: ['base_url']", "lacks: ['base_urlx']");
  - an unused `token: str` fails "never uses: ['token']";
  - the clean copy gives 2 passed.
- Both files: 170 passed. Before the fix, both nodes fail on dev d7cbd948e2 (CI-like).
- Checks on 66bb7982fe (rebased onto dev 120ee3e63f, CI-like):
  - `Tests/Architecture`, serial: 1616 passed, 5 skipped;
  - `Tests/CI`: 2494 passed, 3 skipped;
  - light targets: 16 passed;
  - preflight: passed;
  - `ruff_gate.py`: RATCHET OK.
- Review round 2 (same reviewer): clean. Its three wording Nits are fixed: the docstring summary now says "members", these results are recorded, and the control commit is traced. It confirmed that constructing the client makes no network or config access: an audit hook saw 0 socket/open/subprocess events.
- Files: `backlog/docs/backup-recovery-owner-inventory.md`, `Tests/Architecture/test_server_service_client_protocols.py`.
<!-- SECTION:NOTES:END -->
