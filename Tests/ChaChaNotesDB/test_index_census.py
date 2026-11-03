"""Absolute census of the named indexes on the ChaChaNotes schema (task-19045).

Why this exists: the task-16840 close-out review constructed and disclosed a
MUT-INDEX escape — delete a ``CREATE INDEX`` from a ChaChaNotes migration step
and nothing in Tests/ turns red. The historical-bootstrap parity sweep
(``test_historical_bootstrap.py``) cannot catch it BY DESIGN: both sides of
its oracle run the same migration chain, so a deterministic chain mutation is
the identity on the comparison (16840's MUT-A honesty note). At the census
that filed task-19045, 84 of the 94 named indexes were unreferenced by any
test: a dropped or renamed index ships as a silent performance regression,
and a lost UNIQUE index as a silent integrity regression.

This module is the guard, mirroring the ``VALID_TABLES`` precedent
(``Tests/DB/test_sql_validation.py::TestChachanotesValidTablesMatchesLiveSchema``,
TASK-864): an explicit hand-maintained literal, asserted in BOTH directions
against a live fully-migrated DB. ``EXPECTED_CHACHANOTES_INDEXES`` is
deliberately NOT derived from the schema code it checks — a census that
re-derives its expectation from the migration chain would be the identity on
exactly the defect class it exists to catch. The literal IS the pin; updating
it is a deliberate schema-review act, not test appeasement (each failure
message says which side to fix).

What is pinned per index: name, table, the UNIQUE flag (from
``PRAGMA index_list``), and the key-column tuple in order (from
``PRAGMA index_info``). NOT pinned: partial-index ``WHERE`` clauses — their
SQL text is formatting-sensitive; the flag + column tuple are the durable
core. The census runs against BOTH a fresh bootstrap and a chain-migrated DB
(bootstrap genuinely at v4, reopen, full-chain replay) so a stop/resume
divergence the parity sweep normalizes away is also caught.

UNIQUE-ness decisions (AC #2): the UNIQUE flag is pinned for ALL indexes via
``IndexPin.unique`` — losing UNIQUE silently legalizes duplicate rows that
application code assumes cannot exist, so every one of the twenty-six is treated
as integrity-bearing:

* ``uq_canvas_revisions_single_root`` — at most one root revision per Canvas
  (partial). ADR-239's v81->v82 step made it the uniqueness rule in place of
  ``idx_canvas_revisions_canvas_sequence``, now a plain
  (canvas_id, sequence, id) index so offline siblings may share a sequence.
* ``character_conversation_search_one_ready_generation`` — at most one ready
  character-search projection generation per data authority (partial).
* ``uq_canvas_documents_id_conversation`` — supports the same-owner composite
  foreign key used by local reopen hints.
* ``uq_canvas_revisions_id_canvas`` — supports the same-Canvas composite parent
  foreign key used by revision ancestry.
* ``idx_message_trajectory_conv_seq`` — (conversation_id, seq) is the
  trajectory ledger's ordering identity; duplicate seq rows would corrupt
  replay order. Also pinned by a dedicated test below so a mechanical
  literal update cannot silently ride along with a schema downgrade.
* ``idx_actor_pack_persona_intents_state`` — deterministic startup recovery
  scans over unresolved Actor Pack Persona intents.
* ``idx_messages_conversation_id_id`` — message identity within a
  conversation; backs keyset pagination over (conversation_id, id).
* ``idx_notes_file_path_unique`` — at most one note per on-disk file path
  (the notes sync engine's file<->note mapping invariant; partial).
* ``idx_persona_visual_assets_version_key`` — (pack_version_id, asset_key)
  is an immutable visual-graph version's asset identity; duplicates would
  let two different assets answer for the same manifest key.
* ``idx_persona_visual_bindings_persona_active`` — at most one ACTIVE
  persona-visual binding per persona (partial, WHERE status = 'active').
* ``idx_visual_identity_bindings_actor_active`` — at most one ACTIVE visual
  identity binding per actor (partial, WHERE status = 'active').
* ``idx_console_trace_owners_root_segment`` — one globally reserved root per
  attached or detached trace owner; forks receive distinct child segments.
* ``uq_console_trace_calls_idempotency`` — one durable call reservation per
  idempotency identity.
* ``uq_console_trace_calls_owner_sequence`` — one call at each ordered
  owner/segment/turn/run sequence position.
* ``uq_console_trace_semantic_revisions_live_message`` — at most one live
  semantic revision locator per canonical message (partial).
* ``rag_citation_traces_import_identity_uq`` /
  ``rag_citation_traces_server_identity_uq`` /
  ``rag_evidence_snapshots_content_dedupe_uq`` /
  ``rag_message_trace_owners_active_message_uq`` — RAG trace/evidence
  identity and dedupe constraints (all partial).
* ``uq_note_folder_memberships_active_owner`` /
  ``uq_note_folders_active_normalized_path`` — folder-tree invariants: one
  active membership per (folder, note, ownership, owner); one active folder
  per normalized path (both partial, WHERE deleted = 0).
"""

from __future__ import annotations

import sqlite3
from typing import NamedTuple

import pytest

from Tests.ChaChaNotesDB.historical_bootstrap import (
    MINIMUM_BOOTSTRAP_VERSION,
    chachanotes_db_at_version,
    open_current_chachanotes_from_legacy,
)
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

_THIS_FILE = "Tests/ChaChaNotesDB/test_index_census.py"


class IndexPin(NamedTuple):
    """The pinned shape; expression key slots are reported as ``None``."""

    table: str
    unique: bool
    columns: tuple[str | None, ...]


#: The full expected set of named (non-autoindex) indexes on a fully-migrated
#: ChaChaNotes DB. HAND-MAINTAINED ON PURPOSE (see module docstring): update
#: it only as part of a deliberate schema change, in the same commit as the
#: migration that adds, drops, renames, or reshapes an index. Sorted by name.
EXPECTED_CHACHANOTES_INDEXES: dict[str, IndexPin] = {
    "idx_machine_followup_receipts_conversation": IndexPin(
        "console_machine_followup_receipts", False, ("conversation_id",)
    ),
    # v85->v86 prompt mix-ins (7970fbcada): the attempts' two message
    # locators and the revisions' reuse-candidate digest lookup.
    "idx_console_mixin_attempt_assistant": IndexPin(
        "console_prompt_mixin_attempts", False, ("assistant_message_id",)
    ),
    "idx_console_mixin_attempt_user": IndexPin(
        "console_prompt_mixin_attempts", False, ("user_message_id",)
    ),
    "idx_console_mixin_revision_digest": IndexPin(
        "console_prompt_mixin_revisions", False, ("conversation_id", "digest")
    ),
    # TASK-42517 (v87->v88): the attempts' result-revision locator.
    "idx_console_mixin_attempt_result_revision": IndexPin(
        "console_prompt_mixin_attempts", False, ("result_revision_id",)
    ),
    # TASK-42517 (v87->v88): the voice-promotion message locators.
    "idx_hook_continuation_receipts_assistant_message": IndexPin(
        "console_hook_continuation_receipts", False, ("assistant_message_id",)
    ),
    "idx_hook_continuation_receipts_parent_assistant_message": IndexPin(
        "console_hook_continuation_receipts", False, ("parent_assistant_message_id",)
    ),
    "idx_machine_followup_receipts_assistant_message": IndexPin(
        "console_machine_followup_receipts", False, ("assistant_message_id",)
    ),
    "idx_machine_followup_receipts_parent_assistant_message": IndexPin(
        "console_machine_followup_receipts", False, ("parent_assistant_message_id",)
    ),
    "idx_response_rule_assessments_message": IndexPin(
        "console_response_rule_assessments", False, ("message_id",)
    ),
    "idx_response_rule_drafts_message": IndexPin(
        "console_response_rule_drafts", False, ("message_id",)
    ),
    "idx_response_rule_fixtures_message": IndexPin(
        "console_response_rule_fixtures", False, ("message_id",)
    ),
    "idx_response_rule_validations_message": IndexPin(
        "console_response_rule_validations", False, ("message_id",)
    ),
    "idx_response_rule_assessments_source": IndexPin(
        "console_response_rule_assessments", False, ("conversation_id", "message_id")
    ),
    "idx_response_rule_drafts_scope": IndexPin(
        "console_response_rule_drafts", False, ("scope_kind", "scope_id")
    ),
    # TASK-36510: v87 voice-promotion message locators.
    "idx_machine_followup_receipts_assistant_message": IndexPin(
        "console_machine_followup_receipts", False, ("assistant_message_id",)
    ),
    "idx_machine_followup_receipts_parent_message": IndexPin(
        "console_machine_followup_receipts", False, ("parent_assistant_message_id",)
    ),
    "idx_response_rule_assessments_message": IndexPin(
        "console_response_rule_assessments", False, ("message_id",)
    ),
    "idx_response_rule_drafts_message": IndexPin(
        "console_response_rule_drafts", False, ("message_id",)
    ),
    "idx_response_rule_fixtures_message": IndexPin(
        "console_response_rule_fixtures", False, ("message_id",)
    ),
    "idx_response_rule_validations_message": IndexPin(
        "console_response_rule_validations", False, ("message_id",)
    ),
    "character_conversation_search_dirty_authority_revision": IndexPin(
        "character_conversation_search_dirty",
        False,
        ("data_authority_id", "source_revision"),
    ),
    "character_conversation_search_documents_character": IndexPin(
        "character_conversation_search_documents",
        False,
        ("data_authority_id", "character_id", "generation_id", "conversation_id"),
    ),
    "character_conversation_search_documents_revision": IndexPin(
        "character_conversation_search_documents",
        False,
        ("data_authority_id", "source_revision"),
    ),
    "character_conversation_search_generations_authority_status": IndexPin(
        "character_conversation_search_generations",
        False,
        ("data_authority_id", "status"),
    ),
    "character_conversation_search_one_ready_generation": IndexPin(
        "character_conversation_search_generations", True, ("data_authority_id",)
    ),
    "idx_actor_pack_persona_intents_state": IndexPin(
        "actor_pack_persona_intents", False, ("state", "created_at", "intent_id")
    ),
    "idx_buddy_visual_bindings_active": IndexPin(
        "buddy_visual_bindings", True, ("buddy_id",)
    ),
    "idx_canvas_documents_conversation": IndexPin(
        "canvas_documents", False, ("conversation_id", "deleted", "created_at", "id")
    ),
    # ADR-239 (v81->v82, 01b17108c7): no longer UNIQUE; siblings share a
    # sequence and uq_canvas_revisions_single_root keeps one root per Canvas.
    "idx_canvas_revisions_canvas_sequence": IndexPin(
        "canvas_revisions", False, ("canvas_id", "sequence", "id")
    ),
    "uq_canvas_revisions_single_root": IndexPin(
        "canvas_revisions", True, ("canvas_id",)
    ),
    "idx_canvas_revisions_origin_message": IndexPin(
        "canvas_revisions", False, ("origin_message_id", "canvas_id", "sequence")
    ),
    "idx_canvas_revisions_parent": IndexPin(
        "canvas_revisions", False, ("canvas_id", "parent_revision_id", "sequence")
    ),
    "idx_char_expr_images_char": IndexPin(
        "character_expression_images", False, ("character_id",)
    ),
    "idx_chat_dictionaries_deleted": IndexPin("chat_dictionaries", False, ("deleted",)),
    "idx_chat_dictionaries_enabled": IndexPin("chat_dictionaries", False, ("enabled",)),
    "idx_chat_dictionaries_name": IndexPin("chat_dictionaries", False, ("name",)),
    # ADR-224: partial expression index serving the character browse
    # visibility predicate + NOCASE name order (key tuple pinned; the
    # partial-index WHERE is deliberately not, per the module header).
    "idx_character_cards_visible_name": IndexPin("character_cards", False, ("name",)),
    "idx_collkw_kw": IndexPin("collection_keywords", False, ("keyword_id",)),
    "idx_console_aux_attempts_conversation_started": IndexPin(
        "console_auxiliary_attempts", False, ("conversation_id", "started_at")
    ),
    "idx_console_dispatch_checkpoint_conversation": IndexPin(
        "console_dispatch_checkpoints", False, ("conversation_id",)
    ),
    "idx_console_dispatch_checkpoints_user_message": IndexPin(
        "console_dispatch_checkpoints", False, ("user_message_id",)
    ),
    "idx_console_memories_boundary": IndexPin(
        "console_conversation_memories",
        False,
        ("conversation_id", "boundary_message_id"),
    ),
    "idx_console_memories_conversation_active": IndexPin(
        "console_conversation_memories",
        False,
        ("conversation_id", "active", "created_at"),
    ),
    "idx_console_memories_id_conversation": IndexPin(
        "console_conversation_memories", True, ("id", "conversation_id")
    ),
    "idx_console_memory_scopes_conversation_origin": IndexPin(
        "console_conversation_memory_scopes",
        False,
        ("conversation_id", "origin_kind", "coverage_kind"),
    ),
    "idx_console_memory_selections_activation": IndexPin(
        "console_conversation_memory_selections",
        False,
        ("conversation_id", "activation_message_id"),
    ),
    "idx_console_memory_selections_conversation_active_sequence": IndexPin(
        "console_conversation_memory_selections",
        False,
        ("conversation_id", "active", "sequence"),
    ),
    "idx_console_trace_artifacts_identity": IndexPin(
        "console_trace_artifacts",
        False,
        ("identity_digest", "media_type", "normalization_version"),
    ),
    "idx_console_trace_calls_owner_order": IndexPin(
        "console_trace_calls",
        False,
        ("owner_id", "turn_id", "run_id", "call_sequence"),
    ),
    # TASK-42857 (schema 90): provider-call chains by run_id.
    "idx_console_trace_calls_run_sequence": IndexPin(
        "console_trace_calls", False, ("run_id", "call_sequence")
    ),
    "idx_console_trace_calls_segment_order": IndexPin(
        "console_trace_calls",
        False,
        ("segment_id", "turn_id", "run_id", "call_sequence"),
    ),
    "idx_console_trace_calls_surface_policy": IndexPin(
        "console_trace_calls", False, ("surface_node_id", "policy_id")
    ),
    "idx_console_trace_events_call_order": IndexPin(
        "console_trace_events", False, ("call_id", "sequence")
    ),
    "idx_console_trace_events_segment_order": IndexPin(
        "console_trace_events", False, ("segment_id", "sequence")
    ),
    "idx_console_trace_events_semantic_revision_exact": IndexPin(
        "console_trace_events", False, ("semantic_revision_id",)
    ),
    "idx_console_trace_header_components_artifact": IndexPin(
        "console_trace_header_components", False, ("artifact_id", "header_id")
    ),
    "idx_console_trace_migration_status": IndexPin(
        "console_trace_migration_state", False, ("status", "migration_name")
    ),
    "idx_console_trace_owners_root_segment": IndexPin(
        "console_trace_owners", True, ("root_segment_id",)
    ),
    "idx_console_trace_redaction_artifact": IndexPin(
        "console_trace_redaction_spans",
        False,
        ("artifact_id", "policy_id", "field_path", "start_codepoint"),
    ),
    "idx_console_trace_redaction_revision": IndexPin(
        "console_trace_redaction_spans",
        False,
        ("semantic_revision_id", "policy_id", "field_path", "start_codepoint"),
    ),
    "idx_console_trace_redaction_spans_semantic_revision_exact": IndexPin(
        "console_trace_redaction_spans", False, ("semantic_revision_id",)
    ),
    "idx_console_trace_response_links_semantic_revision_exact": IndexPin(
        "console_trace_response_links", False, ("semantic_revision_id",)
    ),
    "idx_console_trace_retention_expiry": IndexPin(
        "console_trace_retention_roots", False, (None, "entity_kind", "entity_id")
    ),
    "idx_console_trace_response_artifact": IndexPin(
        "console_trace_response_links", False, ("artifact_id",)
    ),
    "idx_console_trace_revision_bindings_artifact": IndexPin(
        "console_trace_revision_bindings", False, ("artifact_id",)
    ),
    "idx_console_trace_segments_parent_boundary": IndexPin(
        "console_trace_segments",
        False,
        (
            "parent_segment_id",
            "inherited_through_sequence",
            "inherited_surface_head_id",
        ),
    ),
    "idx_console_trace_semantic_revisions_predecessor_exact": IndexPin(
        "console_trace_semantic_revisions", False, ("predecessor_revision_id",)
    ),
    "idx_console_trace_semantic_revisions_source": IndexPin(
        "console_trace_semantic_revisions",
        False,
        ("source_conversation_id", "source_message_id", "revision_sequence"),
    ),
    "idx_console_trace_semantic_revisions_source_message_exact": IndexPin(
        "console_trace_semantic_revisions", False, ("source_message_id",)
    ),
    "idx_console_trace_surface_nodes_predecessor": IndexPin(
        "console_trace_surface_nodes", False, ("predecessor_node_id", "segment_id")
    ),
    "idx_console_trace_surface_nodes_revision": IndexPin(
        "console_trace_surface_nodes", False, ("semantic_revision_id", "node_id")
    ),
    "idx_console_trace_surface_nodes_segment_order": IndexPin(
        "console_trace_surface_nodes", False, ("segment_id", "sequence")
    ),
    "idx_console_trace_surface_nodes_semantic_revision_exact": IndexPin(
        "console_trace_surface_nodes", False, ("semantic_revision_id",)
    ),
    "idx_console_trace_surface_replacements_predecessor": IndexPin(
        "console_trace_surface_replacements",
        False,
        ("segment_id", "predecessor_head_id"),
    ),
    "idx_conv_char": IndexPin("conversations", False, ("character_id",)),
    # ADR-224: keyset order (character_id equality prefix, then
    # last_modified DESC, id DESC) for get_conversations_for_character.
    "idx_conv_char_lm": IndexPin(
        "conversations", False, ("character_id", "last_modified", "id")
    ),
    "idx_conversation_dictionaries_conv": IndexPin(
        "conversation_dictionaries", False, ("conversation_id",)
    ),
    "idx_conversation_dictionaries_dict": IndexPin(
        "conversation_dictionaries", False, ("dictionary_id",)
    ),
    "idx_conversation_dictionary_attachments_dictionary": IndexPin(
        "conversation_dictionary_attachments", False, ("dictionary_id",)
    ),
    "idx_conversation_local_marks_type": IndexPin(
        "conversation_local_marks",
        False,
        ("mark_type", "updated_at", "conversation_id"),
    ),
    "idx_conversation_world_books_book": IndexPin(
        "conversation_world_books", False, ("world_book_id",)
    ),
    "idx_conversation_world_books_conv": IndexPin(
        "conversation_world_books", False, ("conversation_id",)
    ),
    "idx_conversations_archive": IndexPin(
        "conversations", False, ("archived", "deleted", "last_modified", "id")
    ),
    "idx_conversations_archived_browse_order": IndexPin(
        "conversations", False, ("archived", "last_modified", "id")
    ),
    # ADR-166 (v84->v85): the archive chronology browse.
    "idx_conversations_archive_chronology": IndexPin(
        "conversations", False, ("deleted", "archived", "archived_at", "id")
    ),
    "idx_conversations_assistant_identity": IndexPin(
        "conversations", False, ("assistant_kind", "assistant_id")
    ),
    "idx_conversations_discovery_entity": IndexPin(
        "conversations", False, ("discovery_entity_id",)
    ),
    "idx_conversations_discovery_owner": IndexPin(
        "conversations", False, ("discovery_owner",)
    ),
    "idx_conversations_last_modified": IndexPin(
        "conversations", False, ("last_modified", "id")
    ),
    "idx_conversations_parent": IndexPin(
        "conversations", False, ("parent_conversation_id",)
    ),
    "idx_conversations_root": IndexPin("conversations", False, ("root_id",)),
    "idx_conversations_runtime_backend": IndexPin(
        "conversations", False, ("runtime_backend",)
    ),
    "idx_conversations_scope_type": IndexPin("conversations", False, ("scope_type",)),
    "idx_conversations_state": IndexPin("conversations", False, ("state",)),
    "idx_conversations_topic_label": IndexPin("conversations", False, ("topic_label",)),
    "idx_conversations_workspace_id": IndexPin(
        "conversations", False, ("workspace_id",)
    ),
    "idx_convkw_kw": IndexPin("conversation_keywords", False, ("keyword_id",)),
    "idx_flashcard_templates_name": IndexPin("flashcard_templates", False, ("name",)),
    "idx_flashcards_deck_id": IndexPin("flashcards", False, ("deck_id",)),
    "idx_flashcards_next_review": IndexPin("flashcards", False, ("next_review",)),
    "idx_fleet_progress_conversation_sequence": IndexPin(
        "fleet_progress_messages", False, ("conversation_id", "sequence")
    ),
    "idx_hook_continuation_receipts_conversation": IndexPin(
        "console_hook_continuation_receipts", False, ("conversation_id",)
    ),
    "idx_hook_continuation_receipts_assistant_message": IndexPin(
        "console_hook_continuation_receipts", False, ("assistant_message_id",)
    ),
    "idx_hook_continuation_receipts_parent_message": IndexPin(
        "console_hook_continuation_receipts", False, ("parent_assistant_message_id",)
    ),
    "idx_kept_briefings_kept_at": IndexPin("kept_briefings", False, ("kept_at", "id")),
    "idx_kept_scripts_briefing": IndexPin("kept_scripts", False, ("kept_briefing_id",)),
    "idx_message_attachments_message": IndexPin(
        "message_attachments", False, ("message_id",)
    ),
    "idx_message_exchanges_message": IndexPin(
        "message_exchanges", False, ("message_id",)
    ),
    "idx_message_exchanges_capture_detail": IndexPin(
        "message_exchanges", False, ("capture_detail", "message_id")
    ),
    "idx_message_generation_metadata_message": IndexPin(
        "message_generation_metadata", False, ("message_id",)
    ),
    "idx_message_trajectory_conv_seq": IndexPin(
        "message_trajectory_metadata", True, ("conversation_id", "seq")
    ),
    "idx_message_trajectory_metadata_message": IndexPin(
        "message_trajectory_metadata", False, ("message_id",)
    ),
    "idx_message_trajectory_msg": IndexPin(
        "message_trajectory_metadata", False, ("message_id",)
    ),
    "idx_message_trajectory_turn": IndexPin(
        "message_trajectory_metadata", False, ("conversation_id", "turn_id", "seq")
    ),
    "idx_messages_conversation_id_id": IndexPin(
        "messages", True, ("conversation_id", "id")
    ),
    "idx_messages_feedback": IndexPin("messages", False, ("feedback",)),
    "idx_messages_role": IndexPin("messages", False, ("role",)),
    "idx_messages_selected_variant": IndexPin(
        "messages", False, ("variant_of", "is_selected_variant")
    ),
    "idx_messages_variant_of": IndexPin("messages", False, ("variant_of",)),
    "idx_messages_variants_by_parent": IndexPin(
        "messages", False, ("parent_message_id", "variant_number")
    ),
    "idx_mindmap_nodes_mindmap_id": IndexPin("mindmap_nodes", False, ("mindmap_id",)),
    "idx_msg_gen_meta_message": IndexPin(
        "message_generation_metadata", False, ("message_id",)
    ),
    "idx_msgs_conv_ts": IndexPin("messages", False, ("conversation_id", "timestamp")),
    "idx_msgs_conversation": IndexPin("messages", False, ("conversation_id",)),
    "idx_msgs_parent": IndexPin("messages", False, ("parent_message_id",)),
    "idx_msgs_ranking": IndexPin("messages", False, ("ranking",)),
    "idx_msgs_timestamp": IndexPin("messages", False, ("timestamp",)),
    "idx_note_folder_memberships_active_folder": IndexPin(
        "note_folder_memberships", False, ("folder_id", "note_id")
    ),
    "idx_note_folder_memberships_active_note": IndexPin(
        "note_folder_memberships", False, ("note_id", "folder_id")
    ),
    "idx_note_folder_memberships_managed_owner": IndexPin(
        "note_folder_memberships",
        False,
        ("owner_id", "deleted", "folder_id", "note_id", "owner_active"),
    ),
    "idx_note_folder_memberships_restore_review": IndexPin(
        "note_folder_memberships", False, ("owner_active", "owner_id")
    ),
    "idx_note_folders_active_parent": IndexPin(
        "note_folders", False, ("parent_id", "normalized_name")
    ),
    "idx_note_sync_publication_intents_pending": IndexPin(
        "note_sync_publication_intents",
        False,
        (
            "server_profile_id",
            "dataset_id",
            "note_id",
            "entity_version",
            "intent_id",
        ),
    ),
    "idx_notes_organization_adoption_reviews_open": IndexPin(
        "notes_organization_adoption_reviews",
        False,
        ("server_profile_id", "dataset_id", "domain", "created_at"),
    ),
    "idx_notes_organization_heads_cursor": IndexPin(
        "notes_organization_heads",
        False,
        ("server_profile_id", "dataset_id", "server_cursor"),
    ),
    "idx_notes_organization_heads_note_subject": IndexPin(
        "notes_organization_heads",
        False,
        (None, "domain", "server_profile_id", "dataset_id", "object_id"),
    ),
    "idx_notes_organization_intents_note_subject_latest": IndexPin(
        "notes_organization_sync_intents",
        False,
        (
            None,
            "server_profile_id",
            "dataset_id",
            "domain",
            "object_id",
            "intent_sequence",
        ),
    ),
    "idx_notes_organization_intents_pending": IndexPin(
        "notes_organization_sync_intents",
        False,
        ("server_profile_id", "dataset_id", "intent_sequence"),
    ),
    "idx_notekw_kw": IndexPin("note_keywords", False, ("keyword_id",)),
    "idx_note_links_target": IndexPin(
        "note_links", False, ("target_note_id", "source_note_id")
    ),
    "idx_notes_file_path": IndexPin("notes", False, ("file_path_on_disk",)),
    "idx_notes_file_path_unique": IndexPin("notes", True, ("file_path_on_disk",)),
    "idx_notes_is_synced": IndexPin("notes", False, ("is_externally_synced",)),
    "idx_notes_last_modified": IndexPin("notes", False, ("last_modified",)),
    "idx_notes_sync_excluded": IndexPin("notes", False, ("sync_excluded",)),
    "idx_notes_sync_root": IndexPin("notes", False, ("sync_root_folder",)),
    "idx_persona_visual_assets_version_key": IndexPin(
        "persona_visual_assets", True, ("pack_version_id", "asset_key")
    ),
    "idx_persona_visual_bindings_persona_active": IndexPin(
        "persona_visual_bindings", True, ("persona_id",)
    ),
    "idx_quiz_attempts_quiz_id": IndexPin("quiz_attempts", False, ("quiz_id",)),
    "idx_quiz_attempts_started_at": IndexPin("quiz_attempts", False, ("started_at",)),
    "idx_quiz_questions_order": IndexPin(
        "quiz_questions", False, ("quiz_id", "order_index", "id")
    ),
    "idx_quiz_questions_quiz_id": IndexPin("quiz_questions", False, ("quiz_id",)),
    "idx_quizzes_last_modified": IndexPin("quizzes", False, ("last_modified",)),
    "idx_quizzes_name": IndexPin("quizzes", False, ("name",)),
    "idx_quizzes_workspace_id": IndexPin("quizzes", False, ("workspace_id",)),
    "idx_rag_citation_traces_legacy_message": IndexPin(
        "rag_citation_traces", False, ("legacy_message_id",)
    ),
    "idx_rag_message_trace_owners_message": IndexPin(
        "rag_message_trace_owners", False, ("message_id",)
    ),
    "idx_review_history_flashcard_id": IndexPin(
        "review_history", False, ("flashcard_id",)
    ),
    "idx_study_sessions_entity": IndexPin(
        "study_sessions", False, ("entity_type", "entity_id")
    ),
    "idx_sync_conflicts_note": IndexPin("sync_conflicts", False, ("note_id",)),
    "idx_sync_conflicts_resolution": IndexPin("sync_conflicts", False, ("resolution",)),
    "idx_sync_conflicts_session": IndexPin("sync_conflicts", False, ("session_id",)),
    "idx_sync_log_entity": IndexPin("sync_log", False, ("entity", "entity_id")),
    "idx_sync_log_ts": IndexPin("sync_log", False, ("timestamp",)),
    "idx_sync_sessions_started": IndexPin("sync_sessions", False, ("started_at",)),
    "idx_sync_sessions_status": IndexPin("sync_sessions", False, ("status",)),
    "idx_topics_parent_id": IndexPin("topics", False, ("parent_id",)),
    "idx_topics_path_id": IndexPin("topics", False, ("path_id",)),
    "idx_transcript_annotations_conv_row": IndexPin(
        "transcript_annotations", False, ("conversation_id", "row_key")
    ),
    "idx_transcript_annotations_message": IndexPin(
        "transcript_annotations", False, ("message_id",)
    ),
    "idx_visual_identity_assets_pack_expression": IndexPin(
        "visual_identity_assets",
        False,
        ("pack_id", "pack_version_id", "expression_key", "deleted"),
    ),
    "idx_visual_identity_bindings_actor_active": IndexPin(
        "visual_identity_bindings", True, ("owner_user_id", "actor_kind", "actor_id")
    ),
    "idx_visual_identity_packs_owner_status": IndexPin(
        "visual_identity_packs", False, ("owner_user_id", "status")
    ),
    "idx_world_book_entries_book": IndexPin(
        "world_book_entries", False, ("world_book_id",)
    ),
    "idx_world_book_entries_enabled": IndexPin(
        "world_book_entries", False, ("enabled",)
    ),
    "idx_world_book_entries_position": IndexPin(
        "world_book_entries", False, ("position",)
    ),
    "idx_world_books_deleted": IndexPin("world_books", False, ("deleted",)),
    "idx_world_books_enabled": IndexPin("world_books", False, ("enabled",)),
    "idx_world_books_name": IndexPin("world_books", False, ("name",)),
    "rag_citation_traces_import_identity_uq": IndexPin(
        "rag_citation_traces",
        True,
        ("profile_id", "import_package_fingerprint", "external_trace_id"),
    ),
    "rag_citation_traces_server_identity_uq": IndexPin(
        "rag_citation_traces",
        True,
        (
            "connection_authority_id",
            "origin_scope_id",
            "server_trace_id",
            "wire_schema_version",
        ),
    ),
    "rag_evidence_snapshots_content_dedupe_uq": IndexPin(
        "rag_evidence_snapshots",
        True,
        (
            "governance_scope_id",
            "authority_id",
            "confidentiality_policy_id",
            "revocation_scope_id",
            "content_hash",
        ),
    ),
    "rag_message_trace_owners_active_message_uq": IndexPin(
        "rag_message_trace_owners",
        True,
        ("profile_id", "message_id", "message_revision"),
    ),
    "uq_canvas_documents_id_conversation": IndexPin(
        "canvas_documents", True, ("id", "conversation_id")
    ),
    "uq_canvas_revisions_id_canvas": IndexPin(
        "canvas_revisions", True, ("id", "canvas_id")
    ),
    "uq_keyword_collections_sync_id": IndexPin(
        "keyword_collections", True, ("sync_id",)
    ),
    "uq_keywords_sync_id": IndexPin("keywords", True, ("sync_id",)),
    "uq_console_trace_calls_idempotency": IndexPin(
        "console_trace_calls", True, ("idempotency_key",)
    ),
    "uq_console_trace_calls_owner_sequence": IndexPin(
        "console_trace_calls",
        True,
        ("owner_id", "segment_id", "turn_id", "run_id", "call_sequence"),
    ),
    "uq_console_trace_semantic_revisions_live_message": IndexPin(
        "console_trace_semantic_revisions", True, ("live_message_id",)
    ),
    "uq_note_folder_memberships_active_owner": IndexPin(
        "note_folder_memberships",
        True,
        ("folder_id", "note_id", "ownership", "owner_id"),
    ),
    "uq_note_folders_active_normalized_path": IndexPin(
        "note_folders", True, ("normalized_path",)
    ),
    "uq_note_folders_sync_id": IndexPin("note_folders", True, ("sync_id",)),
    "uq_note_organization_receipts_unresolved_note": IndexPin(
        "note_organization_receipts", True, ("note_id",)
    ),
}


def _census(conn: sqlite3.Connection) -> dict[str, IndexPin]:
    """Read every named (non-autoindex) index from a live connection.

    Returns:
        Mapping of index name to its live ``IndexPin`` (table, unique flag
        from ``PRAGMA index_list``, key-column tuple from
        ``PRAGMA index_info``).
    """
    rows = conn.execute(
        "SELECT name, tbl_name FROM sqlite_master "
        "WHERE type = 'index' AND name NOT LIKE 'sqlite_autoindex_%'"
    ).fetchall()
    unique_by_name: dict[str, bool] = {}
    for table in {row["tbl_name"] for row in rows}:
        for index_row in conn.execute(f'PRAGMA index_list("{table}")'):
            unique_by_name[index_row["name"]] = bool(index_row["unique"])
    census: dict[str, IndexPin] = {}
    for row in rows:
        name = row["name"]
        columns = tuple(
            info_row["name"]
            for info_row in conn.execute(f'PRAGMA index_info("{name}")')
        )
        census[name] = IndexPin(row["tbl_name"], unique_by_name[name], columns)
    return census


@pytest.fixture(scope="module", params=["fresh_bootstrap", "chain_migrated_from_v4"])
def live_index_census(request, tmp_path_factory) -> dict[str, IndexPin]:
    """Census of a live fully-migrated DB, built two independent ways.

    ``fresh_bootstrap`` builds the DB straight through in one process;
    ``chain_migrated_from_v4`` bootstraps a genuinely v4-shaped DB (patched
    ``_CURRENT_SCHEMA_VERSION``, real chain), closes it, and reopens it
    unpatched so the production chain replays v4 -> current as a real upgrade
    would. Asserting the same absolute census on both catches a stop/resume
    divergence that the parity sweep in ``test_historical_bootstrap.py``
    normalizes away (both of ITS sides run the same chain).
    """
    if request.param == "fresh_bootstrap":
        db = CharactersRAGDB(":memory:", client_id="index-census-fresh")
        try:
            return _census(db.get_connection())
        finally:
            db.close_connection()
    db_path = tmp_path_factory.mktemp("index_census") / "chain_migrated.sqlite"
    with chachanotes_db_at_version(db_path, MINIMUM_BOOTSTRAP_VERSION):
        pass  # bootstrap a genuinely-v4 DB, then close it
    db = open_current_chachanotes_from_legacy(db_path, client_id="index-census-chain")
    try:
        return _census(db.get_connection())
    finally:
        db.close_connection()


class TestChachanotesIndexCensusMatchesLiveSchema:
    """task-19045: the absolute index census, both directions.

    Mirrors ``TestChachanotesValidTablesMatchesLiveSchema`` (TASK-864): the
    expected set is hand-maintained, so these tests fail the moment the
    literal and the live schema diverge — in either direction — instead of a
    dropped index shipping as a silent performance or integrity regression.
    """

    def test_no_missing_indexes(self, live_index_census):
        """Every pinned index must exist on the live, fully-migrated DB."""
        missing = sorted(set(EXPECTED_CHACHANOTES_INDEXES) - set(live_index_census))
        assert not missing, (
            f"Pinned ChaChaNotes indexes are MISSING from the live schema: "
            f"{missing}. A migration dropped or renamed them, and no other "
            f"test turns red for that (task-19045: a deleted CREATE INDEX in "
            f"a migration step is otherwise silent). If the drop/rename is "
            f"deliberate, update EXPECTED_CHACHANOTES_INDEXES in {_THIS_FILE} "
            f"in the same commit as the schema change; otherwise restore the "
            f"CREATE INDEX in tldw_chatbook/DB/ChaChaNotes_DB.py (or the "
            f"migrations/*.sql file the step executes)."
        )

    def test_no_unexpected_indexes(self, live_index_census):
        """Every live named index must be pinned in the expected literal."""
        unexpected = sorted(set(live_index_census) - set(EXPECTED_CHACHANOTES_INDEXES))
        paste_lines = "\n".join(
            f'    "{name}": IndexPin('
            f'"{live_index_census[name].table}", '
            f"{live_index_census[name].unique}, "
            f"{live_index_census[name].columns!r}),"
            for name in unexpected
        )
        assert not unexpected, (
            f"Live ChaChaNotes schema defines indexes not pinned in "
            f"EXPECTED_CHACHANOTES_INDEXES: {unexpected}. If your migration "
            f"deliberately adds them, pin them in {_THIS_FILE} (sorted by "
            f"name) in the same commit — ready to paste:\n{paste_lines}"
        )

    def test_index_shapes_match(self, live_index_census):
        """Table, UNIQUE flag, and key-column tuple must match per index.

        The UNIQUE flag comparison is the integrity half of this census: a
        ``unique=True`` pin going ``False`` live means duplicate rows the
        application assumes impossible have become legal — treat that as a
        data-integrity regression unless the migration explicitly intends it.
        """
        divergent = []
        for name in sorted(set(EXPECTED_CHACHANOTES_INDEXES) & set(live_index_census)):
            expected = EXPECTED_CHACHANOTES_INDEXES[name]
            live = live_index_census[name]
            if expected != live:
                note = ""
                if expected.unique and not live.unique:
                    note = "  <-- UNIQUE flag LOST (integrity regression)"
                divergent.append(
                    f"{name}: expected {expected!r} != live {live!r}{note}"
                )
        assert not divergent, (
            "Pinned index shapes diverge from the live ChaChaNotes schema "
            "(update EXPECTED_CHACHANOTES_INDEXES in "
            f"{_THIS_FILE} only if the schema change is deliberate):\n"
            + "\n".join(divergent)
        )


class TestLoadBearingUniqueIndexes:
    """AC #2's minimum pin, kept independent of the big literal.

    A developer mechanically updating ``EXPECTED_CHACHANOTES_INDEXES`` on a
    red census could ride a UNIQUE downgrade through the shape test; the
    ledger index below gets its own named guard so that downgrade must be
    confronted explicitly.
    """

    def test_trajectory_ledger_index_is_unique(self, live_index_census):
        """(conversation_id, seq) is the trajectory ledger's ordering identity.

        ``message_trajectory_metadata`` rows are an append-only sidecar
        ledger ordered by ``seq`` within a conversation; without UNIQUE,
        duplicate seq values become legal and replay order is ambiguous.
        """
        name = "idx_message_trajectory_conv_seq"
        assert name in live_index_census, (
            f"{name} is missing from the live schema entirely — the "
            f"trajectory ledger has lost its ordering-identity index."
        )
        live = live_index_census[name]
        assert live.unique, (
            f"{name} exists but is no longer UNIQUE (live pin: {live!r}). "
            f"Duplicate (conversation_id, seq) ledger rows are now legal — "
            f"an integrity regression; restore the UNIQUE in "
            f"tldw_chatbook/DB/migrations/"
            f"chachanotes_v37_to_v38_message_trajectory_metadata.sql."
        )
        assert live.columns == ("conversation_id", "seq"), (
            f"{name} no longer covers (conversation_id, seq): {live!r}"
        )
