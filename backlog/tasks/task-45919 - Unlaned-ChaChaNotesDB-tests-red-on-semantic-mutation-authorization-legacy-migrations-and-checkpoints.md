---
id: TASK-45919
title: Unlaned ChaChaNotesDB tests red on semantic mutation authorization, legacy migrations and checkpoints
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-11 12:27'
updated_date: '2026-12-11 13:23'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - tests
dependencies:
  - TASK-45911
priority: medium
references:
  - Tests/ChaChaNotesDB
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by TASK-45911 (sweep of unlaned test directories, dev 2bb0e6277d, 2026-12-11). These files are on no pull-request lane, so nothing caught them; the config-redirect red (raw_source_selection_changed) hid some of them until TASK-45911 removed it. Each reproduces alone. The directory already keeps the bootstrap profile, so these are not the config-redirect red. Twelve nodes, confirmed again with a fresh run on 2026-12-11 (12 failed, 563 passed):
- 'semantic mutation authorization required' (4): test_chachanotes_db.py::TestMessageAttachmentsTable::test_hard_delete_cascades_attachments, test_chachanotes_db_properties.py::...::test_hard_deleting_conversation_cascades_to_messages, test_message_generation_metadata.py::test_cascade_delete_with_message and ::test_swap_rejects_message_without_position_zero_image.
- 'CharactersRAGDB' object has no attribute 'is_memory_db' in legacy migrations (3): test_character_persona_runtime_parity.py::test_legacy_v13_rows_default_runtime_and_discovery_metadata and two test_chat_conversation_parity.py legacy-row nodes.
- test_console_dispatch_checkpoint_repository.py (3): test_continuation_handoff_atomically_transfers_ownership_and_sync_intent returns CONFLICT instead of COMMITTED; test_continuation_handoff_failure_rolls_back_both_owners[handoff_delete] does not raise the expected sqlite3.IntegrityError; [continuation_write] fails too.
- test_migration_atomicity.py::TestEntryVersionGuards::test_every_migration_step_has_an_entry_version_guard: v85->v86 onward have no entry-version guard.
- test_provider_continuation.py::test_generic_ancestor_edit_atomically_tombstones_all_descendant_checkpoints.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each red node has a named cause, with the commit that changed the behaviour, and the task notes say whether the product or the test is wrong
- [ ] #2 Every listed node passes; a product defect is fixed red first with a negative control, and a test re-pin keeps the property the test was written for
- [ ] #3 Tests/ChaChaNotesDB runs on a pull-request lane, or the task notes say why not
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce all 12 nodes red alone at 969bf6e7ce (PR #4089 head on dev 2bb0e6277d) and record the failing lines.
2. Name each cause and its commit from the code (`git log -S`/`-L`), then confirm it by running the nodes at the commit and its parent in a detached base worktree (p4-base-ccndb).
3. Semantic mutation authorization (4): the v57 guard is the product's safety property, so drive the tests through the routes the product itself uses: `mutate_message(..., hard_delete=True)` for message deletes (as `Canvas.repository.hard_purge_conversation` does) and `set_message_attachments` for attachment rows. Keep each FK-cascade assertion; the conversation cascade is shown on a legacy row that has no live revision, the state that cascade still governs.
4. Legacy `is_memory_db` (3): open PR #3610 already fixes `Tests/ChaChaNotesDB/legacy_conversation_schema.py`, the helper all three nodes use. Do not edit it; prove the fix by applying #3610's hunk to my worktree temporarily, then revert.
5. Dispatch checkpoint handoff (3): re-pin the file's continuation fixtures to the schema-3 checkpoint and destination continuation identity that the product requires since bf1886c95c. No product change, so nothing overlaps #4071/#3839 (read their console_dispatch_checkpoint.py hunks first).
6. Entry-version guard (1): v85->v92 delegate the guard to `_run_sql_step`; teach the source check to accept that delegate only when it passes the step's own entry version and the delegate itself is guarded.
7. Provider continuation (1): restore the pin to the tombstone-retention behaviour c78f641adf chose (descendants keep their checkpoint bytes), asserted as the exact bytes.
8. Negative controls for each re-pin (temporary source or test edit, red, revert). Run the nodes alone, then Tests/ChaChaNotesDB at -n 4 twice; covering runs on base vs head; Tests/Architecture serially; preflight; ruff F; ruff_gate.
9. AC #3 (lane): no workflow edit; list the lane entries for the coordinator.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
All twelve reds were stale tests, not product defects. Nine are re-pinned in this branch; the three legacy-migration nodes are fixed by open PR #3610 and are not edited here. No product code, migration or index changed. Each cause was confirmed by running the nodes at the named commit and at its parent in a detached base worktree: green at the parent, red at the commit.

| Node(s) | Cause (commit) | Wrong side | Fix |
|---|---|---|---|
| `test_message_generation_metadata.py::test_cascade_delete_with_message`, `test_chachanotes_db.py::TestMessageAttachmentsTable::test_hard_delete_cascades_attachments` | c78f641adf (2026-08-30, semantic trace ledger): the v57 guard refuses a raw `DELETE FROM messages` on a message that has a live semantic revision, and `add_message` now always creates one | test | Delete through `semantic_coordinator_for(db).mutate_message(..., hard_delete=True)`, the route `Canvas.repository.hard_purge_conversation` uses. It still issues `DELETE FROM messages`, so the FK-cascade assertions are unchanged. |
| `test_chachanotes_db_properties.py::TestCascadeAndLinkingProperties::test_hard_deleting_conversation_cascades_to_messages` | c78f641adf, same guard | test | The tracked message is deleted through the coordinator. The conversation-to-message cascade is shown on a legacy message with no revision, the only rows that cascade still governs. |
| `test_message_generation_metadata.py::test_swap_rejects_message_without_position_zero_image` | c78f641adf: the guard also refuses raw `INSERT INTO message_attachments` | test | Seed the position-1 image with `set_message_attachments`, the product's own writer. |
| `test_provider_continuation.py::test_generic_ancestor_edit_atomically_tombstones_all_descendant_checkpoints` | c78f641adf: an ancestor edit now tombstones descendants and keeps their `provider_continuation_json` (the same retention `Tests/Sync_Interop/test_console_thinking_sync.py` pins), but the test still expected NULL | test | Assert `deleted = 1` and the exact checkpoint bytes captured before the edit. |
| `test_character_persona_runtime_parity.py::test_legacy_v13_rows_default_runtime_and_discovery_metadata` and the two `test_chat_conversation_parity.py` legacy-row nodes | b4e6570dde (2026-09-02) made `transaction()` need `_connection_quiescence`; b5251e9a6e (2026-09-16) added the `is_memory_db` read in `core_operation`. All three nodes build their stand-in through `legacy_conversation_schema.py`, which sets neither attribute. | test | **Fixed by #3610.** Its hunk on that helper, applied to this branch temporarily, gave 3 passed; then reverted. The persona node uses the same helper, so it needs no separate fix. |
| `test_console_dispatch_checkpoint_repository.py::test_continuation_handoff_atomically_transfers_ownership_and_sync_intent`, `::test_continuation_handoff_failure_rolls_back_both_owners[handoff_delete]`, `[continuation_write]` | bf1886c95c (2026-10-28): the handoff accepts only a schema-3 checkpoint (`selected_provider`, explicit `managed_resume`) whose identity matches the destination's continuation provider, protocol and base URL | test | The file's continuation fixtures now carry that schema and destination identity. The helpers imported by `Tests/DB/test_chachanotes_v75_*`/`v77_*` (`_acceptance`, `_insert`, `_db_and_conversation`, `_start_dispatch`) are unchanged. |
| `test_migration_atomicity.py::TestEntryVersionGuards::test_every_migration_step_has_an_entry_version_guard` | 8caaeb5a75 (2026-12-06, ADR-373): steps v85->v92 call `_run_sql_step(conn, start, ...)`, which runs the entry guard; the scan read only each step's own body | test | A step counts as guarded through the delegate only when `_run_sql_step` itself calls `_require_migration_entry_version(conn, start, ...)` and the step passes its own entry version. |

**Negative controls.** Each was a temporary edit, followed by a run of the node and a revert.

| Edit | Result |
|---|---|
| `PRAGMA foreign_keys = OFF` before each of the three hard deletes | all three red: metadata survives, an attachment row survives, the legacy message survives |
| Remove the swap's position-0 check in `ChaChaNotes_DB.py` | red |
| Make the handoff keep the checkpoint row | transfer node red, and `[handoff_delete]` red with "DID NOT RAISE" |
| Remove the guard call in `_run_sql_step` | red, listing v85..v92 |
| Pass 84 instead of 85 at the v85 step | red, listing v85 |
| Drop `deleted = 1` from the descendant tombstone | red |
| Clear `provider_continuation_json` in it, with the v57 update guard dropped so the edit lands | red at the retained-bytes assertion |

**Verification (2026-12-11, base 969bf6e7ce = PR #4089 head on dev 2bb0e6277d).** `Tests/ChaChaNotesDB` at `-n 4`: base 12 failed / 563 passed; head 3 failed / 572 passed, the 3 being the #3610 nodes. Head was run twice with the same failing ids.
- Files that import this directory's helpers (`Tests/Chat/test_console_chat_start.py`, `test_response_rule_corrections.py`, `test_response_rules_trace_admission.py`, `Tests/DB/test_chachanotes_v75_*`, `v77_*`): 4 failed / 258 passed on both base and head, twice on head, with identical ids. The 4 are the `test_console_chat_start.py` native-start nodes already filed as TASK-42417.
- `ruff check --select F` on the touched files passes, and so does `Tests/lint/ruff_gate.py`. `ruff format --check` is clean on base and head.
- `scripts/preflight.sh` passes.
- `Tests/Architecture`, run serially with `--timeout=2400`: 1609 passed / 5 skipped on both base and head.

**AC #2.** Left unticked: the three legacy nodes pass only once #3610 lands, and the other nine pass here.

**AC #3 (lane).** No workflow edit in this task. Today only five `Tests/ChaChaNotesDB` files run on a pull-request lane, in `architecture-guards` ("Run Architecture guard contracts"). The whole directory ran 575 tests in about 60 s locally at `-n 4`; the lanes run pytest serially, so budget several times that. The lane entries needed are:
- either the six files this task touched, or the nine node ids, in a bootstrap-profile step (the directory keeps the bootstrap profile by name), e.g. after `Tests/ChaChaNotesDB/test_portrait_regions_migration.py` in that step;
- or the whole directory in its own job, which is better because it puts every file in the directory on a lane.

The three legacy nodes go green there once #3610 lands.

Files: `Tests/ChaChaNotesDB/test_message_generation_metadata.py`, `test_chachanotes_db.py`, `test_chachanotes_db_properties.py`, `test_console_dispatch_checkpoint_repository.py`, `test_migration_atomicity.py`, `test_provider_continuation.py`.

**Found, not fixed (same c78f641adf cause, outside this task's directory).** `Tests/DB/test_chachanotes_message_exchanges.py::test_hard_delete_cascades` and `Tests/DB/test_chachanotes_sync_log_retention.py`, nodes `::test_hard_deleting_a_message_removes_its_body_from_sync_log` and `::test_hard_deleting_a_conversation_cascades_the_purge_to_its_messages`.
<!-- SECTION:NOTES:END -->
