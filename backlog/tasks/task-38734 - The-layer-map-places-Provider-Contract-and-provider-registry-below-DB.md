---
id: TASK-38734
title: "The layer map places Provider_Contract and provider_registry below DB"
status: To Do
created_date: 2026-11-04 02:55
labels:
- follow-up
- architecture-review-2026-10-25
- architecture
priority: low
references:
- Docs/Architecture/layer-map.md
- Tests/Architecture/test_layer_direction.py
- Tests/Architecture/layer_direction_allowlist.tsv
dependencies:
- TASK-36944.1
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-36944.1 created tldw_chatbook/Provider_Contract/, a pure package: it imports only the stdlib and the root module provider_registry.py, and an outbound-import pin enforces that. The layer map does not list either one, so both default to the domain layer (rank 2). DB modules import provider types from it, which leaves three upward-edge rows in layer_direction_allowlist.tsv: DB.AgentRuns_DB to Provider_Contract.sampling_params, and DB.ChaChaNotes_DB to Provider_Contract.provider_continuation and Provider_Contract.thinking_blocks.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Docs/Architecture/layer-map.md and the layer test classify Provider_Contract and provider_registry.py at a rank no higher than DB, with the reason stated in the map
- [ ] #2 The three DB to Provider_Contract allowlist rows are deleted, and test_allowlist_has_no_stale_rows and test_no_new_upward_import pass
- [ ] #3 Neither module gains an import from a higher layer; the Provider_Contract outbound-import pin still passes
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Not started: the premise is false (coordinator, 2026-11-28, follow-up burn-down).** The description says `Provider_Contract` imports only the standard library and `provider_registry`. It does not, and its own outbound pin (`PROVIDER_CONTRACT_OUTBOUND_IMPORTS`) has listed both imports since the pin was added (`096cf99f1c`, 2026-11-02; the package itself landed in `6d68a3abf5`):
- `provider_continuation.py:25` imports `model_capabilities` at module top (`moonshot_model_returns_reasoning_content`);
- `provider_continuation.py:500` imports `Plugins.continuation` lazily (`validate_envelope`, for schema v2 and v3 checkpoints).

Re-ranking the package at DB or kernel makes both of those imports upward, so AC#1 and AC#2 cannot both hold unless two production imports are removed or two allowlist rows are added (the allowlist may only shrink). The re-ranking was measured with the guard's own scan by the batch's implementer; the imports of `Plugins.continuation` back into the package, and the DB's path to the envelope validator (`DB/ChaChaNotes_DB.py:305-313` calls `parse_provider_continuation_json`, which reaches it for schema v2 and v3 checkpoints), make it a design task.

Options weighed: (1) remove both edges (the Moonshot predicate moves down with its regex and normalizer; the envelope validator needs a composition hook that cannot skip validation), as its own design; (2) add two allowlist rows with a dated exception; (3) rank only `provider_registry.py` at kernel, which is true and deletes one row but does not meet AC#2. No criterion was narrowed and no code was changed. Status stays To Do, and this task needs option 1 or an owner ruling on AC#2.
<!-- SECTION:NOTES:END -->
