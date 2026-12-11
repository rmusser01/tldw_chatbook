---
id: TASK-45919
title: Unlaned ChaChaNotesDB tests red on semantic mutation authorization, legacy migrations and checkpoints
status: To Do
assignee: []
created_date: '2026-12-11 12:27'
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
- [ ] #1 Each red node has a named cause, with the commit that changed the behaviour, and the task notes say whether the product or the test is wrong
- [ ] #2 Every listed node passes; a product defect is fixed red first with a negative control, and a test re-pin keeps the property the test was written for
- [ ] #3 Tests/ChaChaNotesDB runs on a pull-request lane, or the task notes say why not
<!-- AC:END -->
