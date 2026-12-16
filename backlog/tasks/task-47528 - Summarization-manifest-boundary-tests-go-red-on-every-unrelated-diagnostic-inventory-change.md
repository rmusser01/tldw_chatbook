---
id: TASK-47528
title: >-
  Summarization manifest-boundary tests go red on every unrelated diagnostic
  inventory change
status: Done
assignee:
  - '@claude'
created_date: '2026-12-16 18:29'
updated_date: '2026-12-16 18:29'
labels:
  - tests
  - dev-red
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Three tests in `Tests/LLM_Calls/test_summarization_diagnostic_privacy.py` are red on dev:
`test_manifest_boundary_changes_only_summarization_owner_diagnostics` (renamed here to
`..._reconciles_summarization_owner_diagnostics`) and the two mutant tests that call it
(`..._rejects_owned_digest_schema_changes`, `..._rejects_unreconciled_owned_digest`).

The cause is a frozen sha256, in `Tests/fixtures/summarization_diagnostic_review.json`, of the whole production
diagnostic inventory with only the summarization owner masked. Every reviewed inventory change anywhere else moves it.
The fixture says `5b34884221…` (last re-stamped 2026-11-13 in `17af75e120`); dev now gives a different value.

It has gone red and been re-stamped by hand 26 times on dev since it was created in #1496 (for example TASK-18801,
TASK-19191, TASK-19322 and `17af75e120`). No PR lane runs this file (only the nightly and release runs do), so the red
is found days later by whoever runs it. The pin also guards
nothing the inventory gate does not: `Tests/Architecture/test_persistent_diagnostic_inventory.py` and
`scripts/check_persistent_diagnostic_inventory.py` (preflight) already require every owner row to match a fresh
regeneration; the preflight checker, which the required CI job runs, compares the whole file to a rebuild.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 `Tests/LLM_Calls/test_summarization_diagnostic_privacy.py` passes as a whole on current dev
- [x] #2 An inventory change outside the summarization owners no longer breaks the file
- [x] #3 The file still fails when the summarization owner's checked row disagrees with the regenerated inventory, or its digest has the wrong schema
<!-- AC:END -->

## Implementation Plan

1. Delete the frozen whole-inventory hash: the two fixture fields, the projection/hash helpers, and the hash
   assertion in the boundary test, and rename the test to what it still checks.
2. Delete the tests that only exercised that hash (`..._tracks_reconciled_checked_and_generated_baselines`,
   `..._rejects_unknown_top_level_sections`, `..._rejects_new_generated_origin_dev_drift`).
3. Keep the owned-entry reconciliation (owner metadata, digest schema, checked == generated for the owner, ledger
   counts) and its two mutant tests.

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Dropped the frozen hash instead of re-stamping it a sixth time. The permanent "nothing outside the two owners moved"
assertion was TASK-3796's one-time review boundary. As a standing pin it froze the entire inventory, and the
inventory gate already reviews every row of that inventory.

Kept, and still failing when broken:
- the summarization owner's metadata (`path`, `owner`, `reason`);
- the field set and digest schema (`..._rejects_owned_digest_schema_changes`);
- checked == generated for the owner row (`..._rejects_unreconciled_owned_digest`);
- the ledger's deleted and retained counts against the generated `call_count`.

Review (local): no Critical/Important. Fixed: a product comment in `LLM_API_Calls.py` that pointed at the removed
boundary now points at the preflight checker; the in-test comment names that checker and the real re-stamp count; the
test is renamed; a dead `changed_fields <= mutable_fields` assertion is gone.

Files: `Tests/LLM_Calls/test_summarization_diagnostic_privacy.py`, `Tests/fixtures/summarization_diagnostic_review.json`,
`tldw_chatbook/LLM_Calls/LLM_API_Calls.py` (comment only).

Verification (2026-12-16 UTC, dev `9ce034a4ec`, CI-like through run.sh, `-n 4`):
- Before: the three tests above red on dev `cb04315375` (hash `5b34884221…` vs the current inventory).
- After: the whole file passes, 122 passed. The file had 125 tests; the 3 deleted ones only exercised the hash.
- AC#2 is shown by the same run: the inventory has moved outside the owner since the last stamp, and the file is green.
- AC#3: `..._rejects_owned_digest_schema_changes` and `..._rejects_unreconciled_owned_digest` pass. Negative control
  (review): with the digest-schema and checked == generated assertions disabled, both went red (`DID NOT RAISE`).
- `ruff check --select F` on the test file: clean.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
