"""Exact current core sqlite_schema SQL, captured from installed domain constructors.

Provenance: TASK-32562, dev a3142cb35 merge qualification.
Prompts v5: TASK-33422, installed native v4-to-v5 migration qualification.
Captured from fresh actual constructors in private test directories and checked
by test_schema_policy_matches_installed_store. Requalification must compare actual schemas,
not change version labels or silently normalize SQL. Only declared historical variants
are supported; Prompts v4 is retained alongside its installed v5 catalog.
TASK-33621.3 requalified db.chachanotes.primary at v74 (the ALTER-added
console_auxiliary_attempts.failure_reason) from a fresh actual constructor.
PR #2946 requalified v75, including continuation receipts, from the same constructor.
TASK-19565 requalified v76 the same way: the notes_au guard step recreates the
trigger with the body the catalog already carried, so all 533 entries are
unchanged and only the version moves.
"""

from pathlib import Path
from textwrap import indent

PROMPTS_DRAFTS_TABLE_SQL = "CREATE TABLE LocalPromptDrafts (\n                        draft_id INTEGER PRIMARY KEY AUTOINCREMENT,\n                        content TEXT NOT NULL CHECK(length(trim(content)) > 0),\n                        created_at TEXT NOT NULL,\n                        updated_at TEXT NOT NULL,\n                        version INTEGER NOT NULL DEFAULT 1 CHECK(version >= 1)\n                    )"
PROMPTS_DRAFTS_INDEX_SQL = "CREATE INDEX idx_local_prompt_drafts_updated\n                    ON LocalPromptDrafts(updated_at DESC, draft_id DESC)\n                    "
PROMPTS_V4_TO_V5_SQL = (
    PROMPTS_DRAFTS_TABLE_SQL,
    PROMPTS_DRAFTS_INDEX_SQL,
    "UPDATE schema_version SET version = 5 WHERE version = 4",
)

CORE_SCHEMAS = (
    (
        "db.chachanotes.primary",
        76,
        (
            "CREATE INDEX character_conversation_search_dirty_authority_revision\n  ON character_conversation_search_dirty(data_authority_id, source_revision)",
            "CREATE INDEX character_conversation_search_documents_character\n  ON character_conversation_search_documents(\n    data_authority_id, character_id, generation_id, conversation_id\n  )",
            "CREATE INDEX character_conversation_search_documents_revision\n  ON character_conversation_search_documents(data_authority_id, source_revision)",
            "CREATE INDEX character_conversation_search_generations_authority_status\n  ON character_conversation_search_generations(data_authority_id, status)",
            "CREATE UNIQUE INDEX character_conversation_search_one_ready_generation\n  ON character_conversation_search_generations(data_authority_id)\n  WHERE status = 'ready'",
            "CREATE INDEX idx_actor_pack_persona_intents_state\n    ON actor_pack_persona_intents(state, created_at, intent_id)",
            "CREATE UNIQUE INDEX idx_buddy_visual_bindings_active ON buddy_visual_bindings(buddy_id) WHERE status='active'",
            "CREATE INDEX idx_canvas_documents_conversation\n  ON canvas_documents(conversation_id, deleted, created_at, id)",
            "CREATE UNIQUE INDEX idx_canvas_revisions_canvas_sequence\n  ON canvas_revisions(canvas_id, sequence)",
            "CREATE INDEX idx_canvas_revisions_origin_message\n  ON canvas_revisions(origin_message_id, canvas_id, sequence)",
            "CREATE INDEX idx_canvas_revisions_parent\n  ON canvas_revisions(canvas_id, parent_revision_id, sequence)",
            "CREATE INDEX idx_char_expr_images_char ON character_expression_images(character_id)",
            "CREATE INDEX idx_chat_dictionaries_deleted ON chat_dictionaries(deleted)",
            "CREATE INDEX idx_chat_dictionaries_enabled ON chat_dictionaries(enabled)",
            "CREATE INDEX idx_chat_dictionaries_name ON chat_dictionaries(name)",
            "CREATE INDEX idx_collkw_kw ON collection_keywords(keyword_id)",
            "CREATE INDEX idx_console_aux_attempts_conversation_started\n  ON console_auxiliary_attempts(conversation_id, started_at DESC)",
            "CREATE INDEX idx_console_dispatch_checkpoint_conversation\n    ON console_dispatch_checkpoints(conversation_id)",
            "CREATE INDEX idx_console_dispatch_checkpoints_user_message\n  ON console_dispatch_checkpoints(user_message_id)",
            "CREATE INDEX idx_console_memories_boundary\n  ON console_conversation_memories(conversation_id, boundary_message_id)",
            "CREATE INDEX idx_console_memories_conversation_active\n  ON console_conversation_memories(conversation_id, active, created_at DESC)",
            "CREATE UNIQUE INDEX idx_console_memories_id_conversation\n  ON console_conversation_memories(id, conversation_id)",
            "CREATE INDEX idx_console_memory_scopes_conversation_origin\n  ON console_conversation_memory_scopes(conversation_id, origin_kind, coverage_kind)",
            "CREATE INDEX idx_console_memory_selections_activation\n  ON console_conversation_memory_selections(conversation_id, activation_message_id)",
            "CREATE INDEX idx_console_memory_selections_conversation_active_sequence\n  ON console_conversation_memory_selections(conversation_id, active, sequence DESC)",
            "CREATE INDEX idx_console_trace_artifacts_identity\n  ON console_trace_artifacts(identity_digest, media_type, normalization_version)",
            "CREATE INDEX idx_console_trace_calls_owner_order\n  ON console_trace_calls(owner_id, turn_id, run_id, call_sequence)",
            "CREATE INDEX idx_console_trace_calls_segment_order\n  ON console_trace_calls(segment_id, turn_id, run_id, call_sequence)",
            "CREATE INDEX idx_console_trace_calls_surface_policy\n  ON console_trace_calls(surface_node_id, policy_id)\n  WHERE surface_node_id IS NOT NULL",
            "CREATE INDEX idx_console_trace_events_call_order\n  ON console_trace_events(call_id, sequence)\n  WHERE call_id IS NOT NULL",
            "CREATE INDEX idx_console_trace_events_segment_order\n  ON console_trace_events(segment_id, sequence)",
            "CREATE INDEX idx_console_trace_events_semantic_revision_exact\n  ON console_trace_events(semantic_revision_id)",
            "CREATE INDEX idx_console_trace_header_components_artifact\n  ON console_trace_header_components(artifact_id, header_id)",
            "CREATE INDEX idx_console_trace_migration_status\n  ON console_trace_migration_state(status, migration_name)",
            "CREATE UNIQUE INDEX idx_console_trace_owners_root_segment\n  ON console_trace_owners(root_segment_id)",
            "CREATE INDEX idx_console_trace_redaction_artifact\n  ON console_trace_redaction_spans(artifact_id, policy_id, field_path,\n                                   start_codepoint)\n  WHERE artifact_id IS NOT NULL",
            "CREATE INDEX idx_console_trace_redaction_revision\n  ON console_trace_redaction_spans(semantic_revision_id, policy_id, field_path,\n                                   start_codepoint)\n  WHERE semantic_revision_id IS NOT NULL",
            "CREATE INDEX idx_console_trace_redaction_spans_semantic_revision_exact\n  ON console_trace_redaction_spans(semantic_revision_id)",
            "CREATE INDEX idx_console_trace_response_artifact\n  ON console_trace_response_links(artifact_id)\n  WHERE artifact_id IS NOT NULL",
            "CREATE INDEX idx_console_trace_response_links_semantic_revision_exact\n  ON console_trace_response_links(semantic_revision_id)",
            "CREATE INDEX idx_console_trace_response_revision\n  ON console_trace_response_links(semantic_revision_id)\n  WHERE semantic_revision_id IS NOT NULL",
            "CREATE INDEX idx_console_trace_retention_expiry\n  ON console_trace_retention_roots(\n    julianday(retain_until), entity_kind, entity_id\n  )",
            "CREATE INDEX idx_console_trace_revision_bindings_artifact\n  ON console_trace_revision_bindings(artifact_id)\n  WHERE artifact_id IS NOT NULL",
            "CREATE INDEX idx_console_trace_segments_parent_boundary\n  ON console_trace_segments(\n    parent_segment_id, inherited_through_sequence, inherited_surface_head_id\n  )",
            "CREATE INDEX idx_console_trace_semantic_revisions_predecessor_exact\n  ON console_trace_semantic_revisions(predecessor_revision_id)",
            "CREATE INDEX idx_console_trace_semantic_revisions_source\n  ON console_trace_semantic_revisions(source_conversation_id, source_message_id,\n                                      revision_sequence)",
            "CREATE INDEX idx_console_trace_semantic_revisions_source_message_exact\n  ON console_trace_semantic_revisions(source_message_id)",
            "CREATE INDEX idx_console_trace_surface_nodes_predecessor\n  ON console_trace_surface_nodes(predecessor_node_id, segment_id)",
            "CREATE INDEX idx_console_trace_surface_nodes_revision\n  ON console_trace_surface_nodes(semantic_revision_id, node_id)\n  WHERE semantic_revision_id IS NOT NULL",
            "CREATE INDEX idx_console_trace_surface_nodes_segment_order\n  ON console_trace_surface_nodes(segment_id, sequence)",
            "CREATE INDEX idx_console_trace_surface_nodes_semantic_revision_exact\n  ON console_trace_surface_nodes(semantic_revision_id)",
            "CREATE INDEX idx_console_trace_surface_replacements_predecessor\n  ON console_trace_surface_replacements(segment_id, predecessor_head_id)",
            "CREATE INDEX idx_conv_char           ON conversations(character_id)",
            "CREATE INDEX idx_conversation_dictionaries_conv ON conversation_dictionaries(conversation_id)",
            "CREATE INDEX idx_conversation_dictionaries_dict ON conversation_dictionaries(dictionary_id)",
            "CREATE INDEX idx_conversation_dictionary_attachments_dictionary\n  ON conversation_dictionary_attachments(dictionary_id)",
            "CREATE INDEX idx_conversation_local_marks_type\n  ON conversation_local_marks(mark_type, updated_at DESC, conversation_id)",
            "CREATE INDEX idx_conversation_world_books_book ON conversation_world_books(world_book_id)",
            "CREATE INDEX idx_conversation_world_books_conv ON conversation_world_books(conversation_id)",
            "CREATE INDEX idx_conversations_archive\n    ON conversations(archived, deleted, last_modified DESC, id DESC)",
            "CREATE INDEX idx_conversations_assistant_identity ON conversations(assistant_kind, assistant_id)",
            "CREATE INDEX idx_conversations_discovery_entity ON conversations(discovery_entity_id)",
            "CREATE INDEX idx_conversations_discovery_owner ON conversations(discovery_owner)",
            "CREATE INDEX idx_conversations_parent ON conversations(parent_conversation_id)",
            "CREATE INDEX idx_conversations_root   ON conversations(root_id)",
            "CREATE INDEX idx_conversations_runtime_backend ON conversations(runtime_backend)",
            "CREATE INDEX idx_conversations_scope_type ON conversations(scope_type)",
            "CREATE INDEX idx_conversations_state ON conversations(state)",
            "CREATE INDEX idx_conversations_topic_label ON conversations(topic_label)",
            "CREATE INDEX idx_conversations_workspace_id ON conversations(workspace_id)",
            "CREATE INDEX idx_convkw_kw ON conversation_keywords(keyword_id)",
            "CREATE INDEX idx_flashcard_templates_name ON flashcard_templates(name)",
            "CREATE INDEX idx_flashcards_deck_id ON flashcards(deck_id)",
            "CREATE INDEX idx_flashcards_next_review ON flashcards(next_review)",
            "CREATE INDEX idx_hook_continuation_receipts_conversation\n    ON console_hook_continuation_receipts(conversation_id)",
            "CREATE INDEX idx_kept_briefings_kept_at ON kept_briefings(kept_at DESC, id DESC)",
            "CREATE INDEX idx_kept_scripts_briefing ON kept_scripts(kept_briefing_id)",
            "CREATE INDEX idx_message_attachments_message ON message_attachments(message_id)",
            "CREATE INDEX idx_message_exchanges_capture_detail\nON message_exchanges(capture_detail, message_id)",
            "CREATE INDEX idx_message_exchanges_message\n  ON message_exchanges(message_id)",
            "CREATE INDEX idx_message_generation_metadata_message\n  ON message_generation_metadata(message_id)",
            "CREATE UNIQUE INDEX idx_message_trajectory_conv_seq\n    ON message_trajectory_metadata (conversation_id, seq)",
            "CREATE INDEX idx_message_trajectory_metadata_message\n  ON message_trajectory_metadata(message_id)",
            "CREATE INDEX idx_message_trajectory_msg\n    ON message_trajectory_metadata (message_id)",
            "CREATE INDEX idx_message_trajectory_turn\n    ON message_trajectory_metadata (conversation_id, turn_id, seq)",
            "CREATE UNIQUE INDEX idx_messages_conversation_id_id\n  ON messages(conversation_id, id)",
            "CREATE INDEX idx_messages_feedback ON messages(feedback) WHERE feedback IS NOT NULL",
            "CREATE INDEX idx_messages_role ON messages(role)",
            "CREATE INDEX idx_messages_selected_variant ON messages(variant_of, is_selected_variant)",
            "CREATE INDEX idx_messages_variant_of ON messages(variant_of)",
            "CREATE INDEX idx_messages_variants_by_parent ON messages(parent_message_id, variant_number)",
            "CREATE INDEX idx_mindmap_nodes_mindmap_id ON mindmap_nodes(mindmap_id)",
            "CREATE INDEX idx_msg_gen_meta_message ON message_generation_metadata(message_id)",
            "CREATE INDEX idx_msgs_conv_ts      ON messages(conversation_id,timestamp)",
            "CREATE INDEX idx_msgs_conversation ON messages(conversation_id)",
            "CREATE INDEX idx_msgs_parent       ON messages(parent_message_id)",
            "CREATE INDEX idx_msgs_ranking      ON messages(ranking)",
            "CREATE INDEX idx_msgs_timestamp    ON messages(timestamp)",
            "CREATE INDEX idx_note_folder_memberships_active_folder\n  ON note_folder_memberships(folder_id, note_id) WHERE deleted = 0",
            "CREATE INDEX idx_note_folder_memberships_active_note\n  ON note_folder_memberships(note_id, folder_id) WHERE deleted = 0",
            "CREATE INDEX idx_note_folder_memberships_managed_owner\n  ON note_folder_memberships(\n    owner_id, deleted, folder_id, note_id, owner_active\n  ) WHERE ownership = 'managed'",
            "CREATE INDEX idx_note_folder_memberships_restore_review\n  ON note_folder_memberships(owner_active, owner_id)\n  WHERE deleted = 0 AND ownership = 'managed'",
            "CREATE INDEX idx_note_folders_active_parent\n  ON note_folders(parent_id, normalized_name) WHERE deleted = 0",
            "CREATE INDEX idx_note_links_target\n  ON note_links(target_note_id, source_note_id)",
            "CREATE INDEX idx_note_sync_publication_intents_pending\n  ON note_sync_publication_intents(\n    server_profile_id, dataset_id, note_id, entity_version, intent_id\n  )\n  WHERE acknowledged_at IS NULL AND cancelled_at IS NULL",
            "CREATE INDEX idx_notekw_kw ON note_keywords(keyword_id)",
            "CREATE INDEX idx_notes_file_path ON notes(file_path_on_disk) WHERE file_path_on_disk IS NOT NULL",
            "CREATE UNIQUE INDEX idx_notes_file_path_unique ON notes(file_path_on_disk) WHERE file_path_on_disk IS NOT NULL",
            "CREATE INDEX idx_notes_is_synced ON notes(is_externally_synced) WHERE is_externally_synced = 1",
            "CREATE INDEX idx_notes_last_modified ON notes(last_modified)",
            "CREATE INDEX idx_notes_organization_adoption_reviews_open\n  ON notes_organization_adoption_reviews(server_profile_id, dataset_id, domain, created_at)\n  WHERE state = 'open'",
            "CREATE INDEX idx_notes_organization_heads_cursor\n  ON notes_organization_heads(server_profile_id, dataset_id, server_cursor)",
            "CREATE INDEX idx_notes_organization_heads_note_subject\n  ON notes_organization_heads(\n    CASE\n      WHEN domain = 'notes.folder_link'\n        THEN json_extract(payload_json, '$.note_id')\n      WHEN domain = 'notes.keyword_link'\n        AND json_extract(payload_json, '$.subject_type') = 'note'\n        THEN json_extract(payload_json, '$.subject_id')\n    END,\n    domain,\n    server_profile_id,\n    dataset_id,\n    object_id\n  )\n  WHERE domain = 'notes.folder_link'\n     OR (domain = 'notes.keyword_link'\n         AND json_extract(payload_json, '$.subject_type') = 'note')",
            "CREATE INDEX idx_notes_organization_intents_note_subject_latest\n  ON notes_organization_sync_intents(\n    CASE\n      WHEN domain = 'notes.folder_link'\n        THEN json_extract(payload_json, '$.note_id')\n      WHEN domain = 'notes.keyword_link'\n        AND json_extract(payload_json, '$.subject_type') = 'note'\n        THEN json_extract(payload_json, '$.subject_id')\n    END,\n    server_profile_id,\n    dataset_id,\n    domain,\n    object_id,\n    intent_sequence DESC\n  )\n  WHERE domain = 'notes.folder_link'\n     OR (domain = 'notes.keyword_link'\n         AND json_extract(payload_json, '$.subject_type') = 'note')",
            "CREATE INDEX idx_notes_organization_intents_pending\n  ON notes_organization_sync_intents(server_profile_id, dataset_id, intent_sequence)\n  WHERE acknowledged_at IS NULL",
            "CREATE INDEX idx_notes_sync_excluded ON notes(sync_excluded)",
            "CREATE INDEX idx_notes_sync_root ON notes(sync_root_folder) WHERE sync_root_folder IS NOT NULL",
            "CREATE UNIQUE INDEX idx_persona_visual_assets_version_key\n    ON persona_visual_assets(pack_version_id, asset_key)",
            "CREATE UNIQUE INDEX idx_persona_visual_bindings_persona_active\n    ON persona_visual_bindings(persona_id)\n    WHERE status = 'active'",
            "CREATE INDEX idx_quiz_attempts_quiz_id ON quiz_attempts(quiz_id)",
            "CREATE INDEX idx_quiz_attempts_started_at ON quiz_attempts(started_at)",
            "CREATE INDEX idx_quiz_questions_order ON quiz_questions(quiz_id, order_index, id)",
            "CREATE INDEX idx_quiz_questions_quiz_id ON quiz_questions(quiz_id)",
            "CREATE INDEX idx_quizzes_last_modified ON quizzes(last_modified)",
            "CREATE INDEX idx_quizzes_name ON quizzes(name)",
            "CREATE INDEX idx_quizzes_workspace_id ON quizzes(workspace_id)",
            "CREATE INDEX idx_rag_citation_traces_legacy_message\n  ON rag_citation_traces(legacy_message_id)",
            "CREATE INDEX idx_rag_message_trace_owners_message\n  ON rag_message_trace_owners(message_id)",
            "CREATE INDEX idx_review_history_flashcard_id ON review_history(flashcard_id)",
            "CREATE INDEX idx_study_sessions_entity ON study_sessions(entity_type, entity_id)",
            "CREATE INDEX idx_sync_conflicts_note ON sync_conflicts(note_id)",
            "CREATE INDEX idx_sync_conflicts_resolution ON sync_conflicts(resolution)",
            "CREATE INDEX idx_sync_conflicts_session ON sync_conflicts(session_id)",
            "CREATE INDEX idx_sync_log_entity ON sync_log(entity,entity_id)",
            "CREATE INDEX idx_sync_log_ts     ON sync_log(timestamp)",
            "CREATE INDEX idx_sync_sessions_started ON sync_sessions(started_at)",
            "CREATE INDEX idx_sync_sessions_status ON sync_sessions(status)",
            "CREATE INDEX idx_topics_parent_id ON topics(parent_id)",
            "CREATE INDEX idx_topics_path_id ON topics(path_id)",
            "CREATE INDEX idx_transcript_annotations_conv_row\n    ON transcript_annotations (conversation_id, row_key)",
            "CREATE INDEX idx_transcript_annotations_message\n  ON transcript_annotations(message_id)",
            "CREATE INDEX idx_visual_identity_assets_pack_expression\n    ON visual_identity_assets(pack_id, pack_version_id, expression_key, deleted)",
            "CREATE UNIQUE INDEX idx_visual_identity_bindings_actor_active\n    ON visual_identity_bindings(owner_user_id, actor_kind, actor_id)\n    WHERE status = 'active'",
            "CREATE INDEX idx_visual_identity_packs_owner_status\n    ON visual_identity_packs(owner_user_id, status)",
            "CREATE INDEX idx_world_book_entries_book ON world_book_entries(world_book_id)",
            "CREATE INDEX idx_world_book_entries_enabled ON world_book_entries(enabled)",
            "CREATE INDEX idx_world_book_entries_position ON world_book_entries(position)",
            "CREATE INDEX idx_world_books_deleted ON world_books(deleted)",
            "CREATE INDEX idx_world_books_enabled ON world_books(enabled)",
            "CREATE INDEX idx_world_books_name ON world_books(name)",
            "CREATE UNIQUE INDEX rag_citation_traces_import_identity_uq\nON rag_citation_traces(\n  profile_id,\n  import_package_fingerprint,\n  external_trace_id\n)\nWHERE origin = 'imported'",
            "CREATE UNIQUE INDEX rag_citation_traces_server_identity_uq\nON rag_citation_traces(\n  connection_authority_id,\n  origin_scope_id,\n  server_trace_id,\n  wire_schema_version\n)\nWHERE origin = 'server'",
            "CREATE UNIQUE INDEX rag_evidence_snapshots_content_dedupe_uq\nON rag_evidence_snapshots(\n  governance_scope_id,\n  authority_id,\n  confidentiality_policy_id,\n  revocation_scope_id,\n  content_hash\n)\nWHERE content_hash IS NOT NULL",
            "CREATE UNIQUE INDEX rag_message_trace_owners_active_message_uq\nON rag_message_trace_owners(profile_id, message_id, message_revision)\nWHERE state = 'active'",
            "CREATE UNIQUE INDEX uq_canvas_documents_id_conversation\n  ON canvas_documents(id, conversation_id)",
            "CREATE UNIQUE INDEX uq_canvas_revisions_id_canvas\n  ON canvas_revisions(id, canvas_id)",
            "CREATE UNIQUE INDEX uq_console_trace_calls_idempotency\n  ON console_trace_calls(idempotency_key)",
            "CREATE UNIQUE INDEX uq_console_trace_calls_owner_sequence\n  ON console_trace_calls(owner_id, segment_id, turn_id, run_id, call_sequence)",
            "CREATE UNIQUE INDEX uq_console_trace_semantic_revisions_live_message\n  ON console_trace_semantic_revisions(live_message_id)\n  WHERE live_message_id IS NOT NULL",
            "CREATE UNIQUE INDEX uq_keyword_collections_sync_id ON keyword_collections(sync_id)",
            "CREATE UNIQUE INDEX uq_keywords_sync_id ON keywords(sync_id)",
            "CREATE UNIQUE INDEX uq_note_folder_memberships_active_owner\n  ON note_folder_memberships(folder_id, note_id, ownership, owner_id)\n  WHERE deleted = 0",
            "CREATE UNIQUE INDEX uq_note_folders_active_normalized_path\n  ON note_folders(normalized_path) WHERE deleted = 0",
            "CREATE UNIQUE INDEX uq_note_folders_sync_id ON note_folders(sync_id)",
            "CREATE UNIQUE INDEX uq_note_organization_receipts_unresolved_note\n  ON note_organization_receipts(note_id)",
            "CREATE TABLE actor_pack_persona_intents (\n    intent_id TEXT PRIMARY KEY\n        CHECK(length(intent_id) = 32\n              AND intent_id = lower(intent_id)\n              AND intent_id NOT GLOB '*[^0-9a-f]*'),\n    persona_id TEXT NOT NULL\n        CHECK(length(persona_id) BETWEEN 1 AND 200\n              AND instr(persona_id, char(0)) = 0),\n    operation TEXT NOT NULL CHECK(operation IN ('create', 'copy', 'update')),\n    state TEXT NOT NULL CHECK(state IN ('prepared', 'committed', 'quarantined')),\n    old_profile_json TEXT CHECK(old_profile_json IS NULL OR length(old_profile_json) <= 2097152),\n    new_profile_json TEXT NOT NULL CHECK(length(new_profile_json) <= 2097152),\n    old_profile_sha256 TEXT\n        CHECK(old_profile_sha256 IS NULL OR (\n              length(old_profile_sha256) = 64\n              AND old_profile_sha256 NOT GLOB '*[^0-9a-f]*')),\n    new_profile_sha256 TEXT NOT NULL\n        CHECK(length(new_profile_sha256) = 64\n              AND new_profile_sha256 NOT GLOB '*[^0-9a-f]*'),\n    old_store_sha256 TEXT NOT NULL\n        CHECK(length(old_store_sha256) = 64\n              AND old_store_sha256 NOT GLOB '*[^0-9a-f]*'),\n    new_store_sha256 TEXT NOT NULL\n        CHECK(length(new_store_sha256) = 64\n              AND new_store_sha256 NOT GLOB '*[^0-9a-f]*'),\n    old_registry_uuid TEXT\n        CHECK(old_registry_uuid IS NULL OR (\n              length(old_registry_uuid) = 36\n              AND old_registry_uuid = lower(old_registry_uuid)\n              AND old_registry_uuid NOT GLOB '*[^0-9a-f-]*'\n              AND length(replace(old_registry_uuid, '-', '')) = 32\n              AND substr(old_registry_uuid, 9, 1) = '-'\n              AND substr(old_registry_uuid, 14, 1) = '-'\n              AND substr(old_registry_uuid, 15, 1) = '4'\n              AND substr(old_registry_uuid, 19, 1) = '-'\n              AND substr(old_registry_uuid, 20, 1) IN ('8', '9', 'a', 'b')\n              AND substr(old_registry_uuid, 24, 1) = '-')),\n    new_registry_uuid TEXT NOT NULL\n        CHECK(length(new_registry_uuid) = 36\n              AND new_registry_uuid = lower(new_registry_uuid)\n              AND new_registry_uuid NOT GLOB '*[^0-9a-f-]*'\n              AND length(replace(new_registry_uuid, '-', '')) = 32\n              AND substr(new_registry_uuid, 9, 1) = '-'\n              AND substr(new_registry_uuid, 14, 1) = '-'\n              AND substr(new_registry_uuid, 15, 1) = '4'\n              AND substr(new_registry_uuid, 19, 1) = '-'\n              AND substr(new_registry_uuid, 20, 1) IN ('8', '9', 'a', 'b')\n              AND substr(new_registry_uuid, 24, 1) = '-'),\n    quarantine_reason TEXT\n        CHECK(quarantine_reason IS NULL OR (\n              length(quarantine_reason) BETWEEN 1 AND 64\n              AND quarantine_reason NOT GLOB '*[^a-z0-9_]*')),\n    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP\n)",
            "CREATE TABLE actor_portable_identities (\n    actor_kind TEXT NOT NULL\n        CHECK(actor_kind IN ('character', 'persona')),\n    local_actor_id TEXT NOT NULL\n        CHECK(length(local_actor_id) BETWEEN 1 AND 200\n              AND instr(local_actor_id, char(0)) = 0),\n    portable_uuid TEXT NOT NULL UNIQUE\n        CHECK(length(portable_uuid) = 36\n              AND portable_uuid = lower(portable_uuid)\n              AND portable_uuid NOT GLOB '*[^0-9a-f-]*'\n              AND length(replace(portable_uuid, '-', '')) = 32\n              AND substr(portable_uuid, 9, 1) = '-'\n              AND substr(portable_uuid, 14, 1) = '-'\n              AND substr(portable_uuid, 15, 1) = '4'\n              AND substr(portable_uuid, 19, 1) = '-'\n              AND substr(portable_uuid, 20, 1) IN ('8', '9', 'a', 'b')\n              AND substr(portable_uuid, 24, 1) = '-'),\n    source_portable_uuid TEXT\n        CHECK(source_portable_uuid IS NULL OR (\n              length(source_portable_uuid) = 36\n              AND source_portable_uuid = lower(source_portable_uuid)\n              AND source_portable_uuid NOT GLOB '*[^0-9a-f-]*'\n              AND length(replace(source_portable_uuid, '-', '')) = 32\n              AND substr(source_portable_uuid, 9, 1) = '-'\n              AND substr(source_portable_uuid, 14, 1) = '-'\n              AND substr(source_portable_uuid, 15, 1) = '4'\n              AND substr(source_portable_uuid, 19, 1) = '-'\n              AND substr(source_portable_uuid, 20, 1) IN ('8', '9', 'a', 'b')\n              AND substr(source_portable_uuid, 24, 1) = '-'\n              AND source_portable_uuid <> portable_uuid)),\n    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n    version INTEGER NOT NULL DEFAULT 1 CHECK(version > 0),\n    PRIMARY KEY(actor_kind, local_actor_id)\n)",
            "CREATE TABLE agent_lessons_seed_state(\n  profile_id TEXT NOT NULL,\n  dataset_id TEXT NOT NULL,\n  scope_mode TEXT NOT NULL CHECK(scope_mode IN ('local_only', 'synchronized')),\n  state TEXT NOT NULL CHECK(state IN ('unknown', 'not_seeded', 'seeded')),\n  folder_sync_id TEXT,\n  seed_fingerprint TEXT NOT NULL CHECK(\n    length(seed_fingerprint) = 64\n    AND seed_fingerprint = lower(seed_fingerprint)\n    AND seed_fingerprint NOT GLOB '*[^0-9a-f]*'\n  ),\n  PRIMARY KEY(profile_id, dataset_id)\n) WITHOUT ROWID",
            "CREATE TABLE buddy_profiles (\n    id TEXT PRIMARY KEY CHECK(length(id) BETWEEN 1 AND 128),\n    name TEXT NOT NULL CHECK(length(name) BETWEEN 1 AND 256),\n    status TEXT NOT NULL DEFAULT 'active' CHECK(status IN ('active','archived','deleted')),\n    source_key TEXT UNIQUE,\n    version INTEGER NOT NULL DEFAULT 1 CHECK(version > 0),\n    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP\n)",
            "CREATE TABLE buddy_visual_bindings (\n    id INTEGER PRIMARY KEY AUTOINCREMENT,\n    buddy_id TEXT NOT NULL REFERENCES buddy_profiles(id),\n    buddy_revision INTEGER NOT NULL CHECK(buddy_revision > 0),\n    pack_id INTEGER NOT NULL REFERENCES persona_visual_packs(id),\n    active_version_id INTEGER NOT NULL,\n    status TEXT NOT NULL DEFAULT 'active' CHECK(status IN ('active','archived','deleted')),\n    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n    version INTEGER NOT NULL DEFAULT 1 CHECK(version > 0),\n    FOREIGN KEY(pack_id,active_version_id) REFERENCES persona_visual_pack_versions(pack_id,id)\n)",
            "CREATE TABLE canvas_conversation_hints(\n  conversation_id TEXT PRIMARY KEY NOT NULL\n    REFERENCES conversations(id) ON DELETE CASCADE,\n  last_canvas_id TEXT NOT NULL,\n  updated_at TEXT NOT NULL\n    CHECK(length(updated_at) > 0),\n  FOREIGN KEY(last_canvas_id, conversation_id)\n    REFERENCES canvas_documents(id, conversation_id) ON DELETE CASCADE\n)",
            "CREATE TABLE canvas_documents(\n  id TEXT PRIMARY KEY NOT NULL\n    CHECK(length(id) = 36),\n  conversation_id TEXT NOT NULL\n    REFERENCES conversations(id) ON DELETE CASCADE,\n  created_at TEXT NOT NULL\n    CHECK(length(created_at) > 0),\n  deleted INTEGER NOT NULL DEFAULT 0\n    CHECK(deleted IN (0, 1)),\n  deleted_at TEXT DEFAULT NULL,\n  CHECK(\n    (deleted = 0 AND deleted_at IS NULL)\n    OR (deleted = 1 AND length(deleted_at) > 0)\n  )\n)",
            "CREATE TABLE canvas_revisions(\n  id TEXT PRIMARY KEY NOT NULL\n    CHECK(length(id) = 36),\n  canvas_id TEXT NOT NULL\n    REFERENCES canvas_documents(id) ON DELETE CASCADE,\n  parent_revision_id TEXT DEFAULT NULL,\n  sequence INTEGER NOT NULL\n    CHECK(sequence > 0),\n  title TEXT NOT NULL\n    CHECK(length(title) > 0),\n  runtime_profile TEXT NOT NULL\n    CHECK(\n      length(runtime_profile) BETWEEN 3 AND 64\n      AND runtime_profile = lower(runtime_profile)\n      AND substr(runtime_profile, 1, 1) GLOB '[a-z]'\n      AND runtime_profile NOT GLOB '*[^a-z0-9-]*'\n      AND instr(runtime_profile, '-') > 1\n      AND runtime_profile NOT LIKE '%--%'\n      AND substr(runtime_profile, -1) <> '-'\n    ),\n  html TEXT NOT NULL,\n  content_sha256 TEXT NOT NULL\n    CHECK(\n      length(content_sha256) = 64\n      AND content_sha256 NOT GLOB '*[^0-9a-f]*'\n    ),\n  html_bytes INTEGER NOT NULL\n    CHECK(html_bytes >= 0 AND html_bytes = length(CAST(html AS BLOB))),\n  actor_kind TEXT NOT NULL\n    CHECK(actor_kind IN ('assistant', 'user_rename', 'user_import')),\n  origin_message_id TEXT NOT NULL\n    REFERENCES messages(id) ON DELETE RESTRICT,\n  origin_turn_id TEXT NOT NULL\n    CHECK(length(origin_turn_id) > 0),\n  created_at TEXT NOT NULL\n    CHECK(length(created_at) > 0),\n  deleted_at TEXT DEFAULT NULL,\n  CHECK(\n    typeof(html) = 'text'\n    AND canvas_revision_payload_valid(\n      CAST(html AS BLOB), content_sha256, html_bytes\n    ) = 1\n  ),\n  CHECK(\n    (sequence = 1 AND parent_revision_id IS NULL)\n    OR (sequence > 1 AND parent_revision_id IS NOT NULL)\n  ),\n  FOREIGN KEY(parent_revision_id, canvas_id)\n    REFERENCES canvas_revisions(id, canvas_id)\n)",
            "CREATE TABLE character_cards(\n  id            INTEGER  PRIMARY KEY AUTOINCREMENT,\n  name          TEXT     UNIQUE NOT NULL,\n  description   TEXT,\n  personality   TEXT,\n  scenario      TEXT,\n  system_prompt TEXT,\n  image                     BLOB,\n  post_history_instructions TEXT,\n  first_message             TEXT,\n  message_example           TEXT,\n  creator_notes             TEXT,\n  alternate_greetings       TEXT,\n  tags                      TEXT,\n  creator                   TEXT,\n  character_version         TEXT,\n  extensions                TEXT,\n  created_at    DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  last_modified DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  deleted       BOOLEAN  NOT NULL DEFAULT 0,\n  client_id     TEXT     NOT NULL DEFAULT 'unknown',\n  version       INTEGER  NOT NULL DEFAULT 1\n)",
            "CREATE VIRTUAL TABLE character_cards_fts\nUSING fts5(\n  name, description, personality, scenario, system_prompt,\n  content='character_cards',\n  content_rowid='id'\n)",
            "CREATE TABLE 'character_cards_fts_config'(k PRIMARY KEY, v) WITHOUT ROWID",
            "CREATE TABLE 'character_cards_fts_data'(id INTEGER PRIMARY KEY, block BLOB)",
            "CREATE TABLE 'character_cards_fts_docsize'(id INTEGER PRIMARY KEY, sz BLOB)",
            "CREATE TABLE 'character_cards_fts_idx'(segid, term, pgno, PRIMARY KEY(segid, term)) WITHOUT ROWID",
            "CREATE VIRTUAL TABLE character_conversation_fts USING fts5(\n  character_label,\n  title,\n  body,\n  content='character_conversation_search_documents',\n  content_rowid='document_id'\n)",
            "CREATE TABLE 'character_conversation_fts_config'(k PRIMARY KEY, v) WITHOUT ROWID",
            "CREATE TABLE 'character_conversation_fts_data'(id INTEGER PRIMARY KEY, block BLOB)",
            "CREATE TABLE 'character_conversation_fts_docsize'(id INTEGER PRIMARY KEY, sz BLOB)",
            "CREATE TABLE 'character_conversation_fts_idx'(segid, term, pgno, PRIMARY KEY(segid, term)) WITHOUT ROWID",
            "CREATE TABLE character_conversation_search_dirty(\n  conversation_id TEXT PRIMARY KEY NOT NULL,\n  data_authority_id TEXT NOT NULL,\n  source_revision INTEGER NOT NULL CHECK(source_revision >= 0),\n  enqueued_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP\n)",
            "CREATE TABLE character_conversation_search_documents(\n  document_id INTEGER PRIMARY KEY AUTOINCREMENT,\n  data_authority_id TEXT NOT NULL,\n  conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,\n  character_id INTEGER NOT NULL REFERENCES character_cards(id) ON DELETE CASCADE,\n  character_label TEXT NOT NULL,\n  title TEXT NOT NULL,\n  body TEXT NOT NULL,\n  eligibility_digest TEXT NOT NULL,\n  validated_eligibility_digest TEXT NOT NULL,\n  source_revision INTEGER NOT NULL CHECK(source_revision >= 0),\n  generation_id TEXT NOT NULL\n    REFERENCES character_conversation_search_generations(generation_id) ON DELETE CASCADE,\n  UNIQUE(data_authority_id, generation_id, conversation_id)\n)",
            "CREATE TABLE character_conversation_search_generations(\n  generation_id TEXT PRIMARY KEY NOT NULL,\n  data_authority_id TEXT NOT NULL,\n  status TEXT NOT NULL CHECK(status IN ('building', 'ready', 'failed')),\n  policy_version INTEGER NOT NULL CHECK(policy_version > 0),\n  source_revision INTEGER NOT NULL CHECK(source_revision >= 0),\n  processed_conversations INTEGER NOT NULL DEFAULT 0 CHECK(processed_conversations >= 0),\n  error_code TEXT,\n  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  completed_at TEXT,\n  lease_expires_at TEXT,\n  updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP\n)",
            "CREATE TABLE character_conversation_search_revision(\n  singleton_id INTEGER PRIMARY KEY CHECK(singleton_id = 1),\n  data_revision INTEGER NOT NULL CHECK(data_revision >= 0),\n  updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP\n)",
            "CREATE TABLE character_conversation_search_state(\n  singleton_id INTEGER PRIMARY KEY CHECK(singleton_id = 1),\n  data_authority_id TEXT,\n  active_policy_version INTEGER,\n  activated INTEGER NOT NULL DEFAULT 0 CHECK(activated IN (0, 1)),\n  updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP\n)",
            "CREATE TABLE character_expression_images(\n  id            INTEGER PRIMARY KEY AUTOINCREMENT,\n  character_id  INTEGER NOT NULL REFERENCES character_cards(id) ON DELETE CASCADE ON UPDATE CASCADE,\n  state_id      TEXT    NOT NULL,\n  image         BLOB    NOT NULL,\n  mime          TEXT,\n  created_at    TEXT    NOT NULL DEFAULT (STRFTIME('%Y-%m-%dT%H:%M:%fZ','NOW')),\n  updated_at    TEXT    NOT NULL DEFAULT (STRFTIME('%Y-%m-%dT%H:%M:%fZ','NOW')),\n  deleted       INTEGER NOT NULL DEFAULT 0,\n  UNIQUE(character_id, state_id)\n)",
            "CREATE TABLE chat_dictionaries(\n  id              INTEGER  PRIMARY KEY AUTOINCREMENT,\n  name            TEXT     UNIQUE NOT NULL,\n  description     TEXT,\n  file_path       TEXT,\n  content         TEXT,\n  entries_json    TEXT,     -- JSON array of ChatDictionary objects\n  strategy        TEXT     DEFAULT 'sorted_evenly',\n  max_tokens      INTEGER  DEFAULT 1000,\n  enabled         BOOLEAN  NOT NULL DEFAULT 1,\n  created_at      DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  last_modified   DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  deleted         BOOLEAN  NOT NULL DEFAULT 0,\n  client_id       TEXT     NOT NULL DEFAULT 'unknown',\n  version         INTEGER  NOT NULL DEFAULT 1\n)",
            "CREATE VIRTUAL TABLE chat_dictionaries_fts\nUSING fts5(\n  name, description, content,\n  content='chat_dictionaries',\n  content_rowid='id'\n)",
            "CREATE TABLE 'chat_dictionaries_fts_config'(k PRIMARY KEY, v) WITHOUT ROWID",
            "CREATE TABLE 'chat_dictionaries_fts_data'(id INTEGER PRIMARY KEY, block BLOB)",
            "CREATE TABLE 'chat_dictionaries_fts_docsize'(id INTEGER PRIMARY KEY, sz BLOB)",
            "CREATE TABLE 'chat_dictionaries_fts_idx'(segid, term, pgno, PRIMARY KEY(segid, term)) WITHOUT ROWID",
            "CREATE TABLE collection_keywords(\n  collection_id INTEGER NOT NULL REFERENCES keyword_collections(id) ON DELETE CASCADE ON UPDATE CASCADE,\n  keyword_id    INTEGER NOT NULL REFERENCES keywords(id)            ON DELETE CASCADE ON UPDATE CASCADE,\n  created_at    DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  PRIMARY KEY(collection_id,keyword_id)\n)",
            "CREATE TABLE console_auxiliary_attempts(\n  operation_id             TEXT PRIMARY KEY NOT NULL,\n  conversation_id          TEXT NOT NULL\n                               REFERENCES conversations(id)\n                               ON DELETE CASCADE ON UPDATE CASCADE,\n  purpose                  TEXT NOT NULL,\n  provider                 TEXT NOT NULL,\n  model                    TEXT NOT NULL,\n  requested_output_cap     INTEGER NOT NULL CHECK(requested_output_cap > 0),\n  estimated_input_tokens   INTEGER NOT NULL CHECK(estimated_input_tokens >= 0),\n  status                   TEXT NOT NULL\n                                CHECK(status IN ('started','succeeded','failed','cancelled','stale','timed_out')),\n  started_at               DATETIME NOT NULL,\n  finished_at              DATETIME,\n  elapsed_ms               INTEGER CHECK(elapsed_ms >= 0),\n  pricing_provenance_json  TEXT,\n  provider_usage_json      TEXT\n, failure_reason TEXT\n  CHECK(\n    failure_reason IS NULL\n    OR (\n      status IN ('failed', 'cancelled', 'stale', 'timed_out')\n      AND length(failure_reason) BETWEEN 1 AND 64\n      AND failure_reason GLOB '[a-z]*'\n      AND failure_reason NOT GLOB '*[^a-z_]*'\n    )\n  ))",
            "CREATE TABLE console_conversation_capture_policy(\n  conversation_id TEXT PRIMARY KEY NOT NULL\n    REFERENCES conversations(id) ON DELETE CASCADE,\n  capture_detail TEXT NULL CHECK (capture_detail IN ('safe', 'full')),\n  capture_enabled INTEGER NULL CHECK (capture_enabled IN (0, 1)),\n  pii_redaction_enabled INTEGER NULL CHECK (pii_redaction_enabled IN (0, 1)),\n  updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  CHECK (\n    capture_detail IS NOT NULL\n    OR capture_enabled IS NOT NULL\n    OR pii_redaction_enabled IS NOT NULL\n  )\n)",
            "CREATE TABLE console_conversation_context_policy(\n  conversation_id      TEXT PRIMARY KEY\n                            REFERENCES conversations(id)\n                            ON DELETE CASCADE ON UPDATE CASCADE,\n  budget_mode          TEXT CHECK(budget_mode IN ('automatic','custom')),\n  custom_budget_tokens INTEGER CHECK(custom_budget_tokens > 0),\n  compaction_mode      TEXT CHECK(compaction_mode IN ('ask','automatic','off')),\n  trigger_ratio        REAL CHECK(trigger_ratio > 0 AND trigger_ratio <= 0.95),\n  target_ratio         REAL CHECK(target_ratio > 0 AND target_ratio < 1),\n  summary_max_tokens   INTEGER CHECK(summary_max_tokens > 0),\n  failure_behavior     TEXT CHECK(failure_behavior IN ('stop_and_ask','omit_older_context')),\n  carry_forward_mode   TEXT CHECK(carry_forward_mode IN ('memory_with_recent_turns','memory_with_latest_exchange')),\n  policy_revision      INTEGER NOT NULL DEFAULT 1 CHECK(policy_revision > 0),\n  updated_at           DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP\n, compaction_representation TEXT\n    CHECK(compaction_representation IN ('text_summary','visual_transcript','hybrid')))",
            "CREATE TABLE console_conversation_library_policy (\n    conversation_id TEXT PRIMARY KEY\n        REFERENCES conversations(id)\n        ON DELETE CASCADE ON UPDATE CASCADE,\n    schema_version INTEGER NOT NULL DEFAULT 1\n        CHECK(schema_version > 0),\n    auto_retrieve_on_send INTEGER NOT NULL DEFAULT 0\n        CHECK(auto_retrieve_on_send IN (0, 1)),\n    assistant_library_access INTEGER NOT NULL DEFAULT 0\n        CHECK(assistant_library_access IN (0, 1)),\n    policy_revision INTEGER NOT NULL DEFAULT 1\n        CHECK(policy_revision > 0),\n    updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP\n)",
            "CREATE TABLE console_conversation_memories(\n  id                       TEXT PRIMARY KEY,\n  conversation_id          TEXT NOT NULL\n                               REFERENCES conversations(id)\n                               ON DELETE CASCADE ON UPDATE CASCADE,\n  boundary_message_id      TEXT,\n  captured_leaf_message_id TEXT,\n  lineage_json             TEXT NOT NULL DEFAULT '[]',\n  summary_text             TEXT NOT NULL,\n  provider                 TEXT,\n  model                    TEXT,\n  prompt_id                TEXT,\n  prompt_revision          INTEGER CHECK(prompt_revision > 0),\n  prompt_digest            TEXT,\n  selected_units_json      TEXT NOT NULL DEFAULT '[]',\n  summarized_prefix_digest TEXT,\n  input_tokens             INTEGER CHECK(input_tokens >= 0),\n  output_tokens            INTEGER CHECK(output_tokens >= 0),\n  before_tokens            INTEGER CHECK(before_tokens >= 0),\n  after_tokens             INTEGER CHECK(after_tokens >= 0),\n  created_at               DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  revision                 INTEGER NOT NULL DEFAULT 1 CHECK(revision > 0),\n  active                   INTEGER NOT NULL DEFAULT 1 CHECK(active IN (0,1)),\n  source_kind              TEXT NOT NULL DEFAULT 'generated'\n                                CHECK(source_kind IN ('generated','legacy')),\n  reset_at                 DATETIME,\n  FOREIGN KEY (conversation_id, boundary_message_id)\n    REFERENCES messages(conversation_id, id)\n    ON DELETE CASCADE ON UPDATE CASCADE,\n  FOREIGN KEY (conversation_id, captured_leaf_message_id)\n    REFERENCES messages(conversation_id, id)\n    ON DELETE CASCADE ON UPDATE CASCADE\n)",
            "CREATE TABLE console_conversation_memory_scopes(\n  memory_id                   TEXT NOT NULL,\n  conversation_id             TEXT NOT NULL\n                                  REFERENCES conversations(id)\n                                  ON DELETE CASCADE ON UPDATE CASCADE,\n  coverage_kind               TEXT NOT NULL\n                                  CHECK(coverage_kind IN ('prefix', 'range')),\n  origin_kind                 TEXT NOT NULL\n                                  CHECK(origin_kind IN ('automatic', 'manual_rewind')),\n  selection_anchor_message_id TEXT,\n  PRIMARY KEY (memory_id),\n  FOREIGN KEY (memory_id, conversation_id)\n    REFERENCES console_conversation_memories(id, conversation_id)\n    ON DELETE CASCADE ON UPDATE CASCADE,\n  FOREIGN KEY (conversation_id, selection_anchor_message_id)\n    REFERENCES messages(conversation_id, id)\n    ON DELETE RESTRICT ON UPDATE CASCADE,\n  CHECK(\n    (origin_kind = 'automatic'\n      AND coverage_kind = 'prefix'\n      AND selection_anchor_message_id IS NULL)\n    OR\n    (origin_kind = 'manual_rewind'\n      AND selection_anchor_message_id IS NOT NULL)\n  )\n)",
            "CREATE TABLE console_conversation_memory_selections(\n  sequence              INTEGER PRIMARY KEY AUTOINCREMENT,\n  selection_id          TEXT NOT NULL UNIQUE,\n  conversation_id       TEXT NOT NULL\n                           REFERENCES conversations(id)\n                           ON DELETE CASCADE ON UPDATE CASCADE,\n  activation_message_id TEXT NOT NULL,\n  selected_memory_id    TEXT,\n  event_kind            TEXT NOT NULL CHECK(event_kind IN ('select', 'reset')),\n  suppresses_legacy     INTEGER NOT NULL DEFAULT 0 CHECK(suppresses_legacy IN (0, 1)),\n  created_at            DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  revision              INTEGER NOT NULL DEFAULT 1 CHECK(revision > 0),\n  active                INTEGER NOT NULL DEFAULT 1 CHECK(active IN (0, 1)),\n  FOREIGN KEY (conversation_id, activation_message_id)\n    REFERENCES messages(conversation_id, id)\n    ON DELETE RESTRICT ON UPDATE CASCADE,\n  FOREIGN KEY (selected_memory_id, conversation_id)\n    REFERENCES console_conversation_memories(id, conversation_id)\n    ON DELETE RESTRICT ON UPDATE CASCADE,\n  CHECK(\n    (event_kind = 'select' AND selected_memory_id IS NOT NULL)\n    OR\n    (event_kind = 'reset' AND selected_memory_id IS NULL)\n  )\n)",
            "CREATE TABLE console_dispatch_checkpoints (\n    assistant_message_id TEXT PRIMARY KEY\n        REFERENCES messages(id) ON DELETE CASCADE,\n    user_message_id TEXT NOT NULL\n        REFERENCES messages(id) ON DELETE CASCADE,\n    conversation_id TEXT NOT NULL\n        REFERENCES conversations(id) ON DELETE CASCADE,\n    schema_version INTEGER NOT NULL DEFAULT 1\n        CHECK(schema_version > 0),\n    preparation_id TEXT NOT NULL UNIQUE,\n    attempt_id TEXT NOT NULL,\n    state TEXT NOT NULL\n        CHECK(state IN ('accepted', 'dispatch_started')),\n    checkpoint_revision INTEGER NOT NULL DEFAULT 1\n        CHECK(checkpoint_revision > 0),\n    user_message_version INTEGER NOT NULL\n        CHECK(user_message_version > 0),\n    assistant_message_version INTEGER NOT NULL\n        CHECK(assistant_message_version > 0),\n    origin TEXT NOT NULL CHECK(origin IN ('manual', 'queued')),\n    queue_entry_id TEXT,\n    frozen_authority_json TEXT NOT NULL,\n    resolved_destination_json TEXT NOT NULL,\n    reconstructability_json TEXT NOT NULL,\n    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n    updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP\n)",
            "CREATE TABLE console_hook_continuation_receipts (\n    parent_turn_id TEXT NOT NULL CHECK(length(parent_turn_id) > 0),\n    stop_event_id TEXT NOT NULL CHECK(length(stop_event_id) > 0),\n    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,\n    parent_assistant_message_id TEXT NOT NULL REFERENCES messages(id) ON DELETE CASCADE,\n    assistant_message_id TEXT NOT NULL,\n    chain_id TEXT NOT NULL CHECK(length(chain_id) > 0),\n    admitted_turns INTEGER NOT NULL CHECK(admitted_turns BETWEEN 1 AND 3),\n    initiator TEXT NOT NULL CHECK(initiator = 'hook_continuation'),\n    PRIMARY KEY(parent_turn_id, stop_event_id)\n)",
            "CREATE TABLE console_trace_artifacts(\n  artifact_id TEXT PRIMARY KEY NOT NULL,\n  identity_digest TEXT NOT NULL\n    CHECK(length(identity_digest) = 64)\n    CHECK(identity_digest NOT GLOB '*[^0-9a-f]*'),\n  media_type TEXT NOT NULL CHECK(length(media_type) > 0),\n  normalization_version TEXT NOT NULL CHECK(length(normalization_version) > 0),\n  sanitized_bytes BLOB NOT NULL,\n  byte_length INTEGER NOT NULL CHECK(byte_length >= 0),\n  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  CHECK(typeof(sanitized_bytes) = 'blob'),\n  CHECK(length(sanitized_bytes) = byte_length)\n)",
            "CREATE TABLE console_trace_calls(\n  call_id TEXT PRIMARY KEY NOT NULL,\n  owner_id TEXT NOT NULL REFERENCES console_trace_owners(owner_id),\n  segment_id TEXT NOT NULL REFERENCES console_trace_segments(segment_id),\n  turn_id TEXT NOT NULL,\n  run_id TEXT NOT NULL,\n  call_sequence INTEGER NOT NULL CHECK(call_sequence >= 0),\n  idempotency_key TEXT NOT NULL CHECK(length(idempotency_key) > 0),\n  policy_id TEXT NOT NULL REFERENCES console_trace_policies(policy_id),\n  state TEXT NOT NULL DEFAULT 'reserved' CHECK(state IN (\n    'reserved', 'not_dispatched', 'dispatch_started', 'dispatch_unknown',\n    'response_started', 'complete', 'stopped', 'error', 'interrupted',\n    'abandoned'\n  )),\n  surface_node_id TEXT DEFAULT NULL REFERENCES console_trace_surface_nodes(node_id),\n  request_header_id TEXT DEFAULT NULL\n    REFERENCES console_trace_request_headers(header_id),\n  provider_name TEXT DEFAULT NULL,\n  model_name TEXT DEFAULT NULL,\n  route_identity TEXT DEFAULT NULL,\n  dispatch_started_at TEXT DEFAULT NULL,\n  response_started_at TEXT DEFAULT NULL,\n  settled_at TEXT DEFAULT NULL,\n  provider_inactive_at TEXT DEFAULT NULL,\n  outcome TEXT DEFAULT NULL CHECK(outcome IS NULL OR outcome IN (\n    'complete', 'stopped', 'error', 'interrupted', 'abandoned'\n  )),\n  usage_json TEXT DEFAULT NULL\n    CHECK(usage_json IS NULL OR\n          (json_valid(usage_json) AND json_type(usage_json) = 'object')),\n  integrity_state TEXT NOT NULL DEFAULT 'pending'\n    CHECK(integrity_state IN ('pending', 'complete', 'incomplete')),\n  omission_reason_code TEXT DEFAULT NULL,\n  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, reservation_provenance TEXT NOT NULL\n  DEFAULT 'crash_durable_reserved'\n  CHECK(reservation_provenance IN (\n    'crash_durable_reserved', 'post_dispatch_promoted'\n  )), import_reason_code TEXT DEFAULT NULL\n  CHECK(import_reason_code IS NULL OR\n        import_reason_code = 'provisional_voice_promoted'),\n  CHECK(\n    (surface_node_id IS NULL AND request_header_id IS NULL) OR\n    (surface_node_id IS NOT NULL AND request_header_id IS NOT NULL)\n  ),\n  CHECK(\n    (provider_name IS NULL AND model_name IS NULL AND route_identity IS NULL) OR\n    (provider_name IS NOT NULL AND model_name IS NOT NULL AND\n     route_identity IS NOT NULL)\n  ),\n  CHECK(\n    state IN ('reserved', 'not_dispatched') OR\n    (surface_node_id IS NOT NULL AND request_header_id IS NOT NULL AND\n     provider_name IS NOT NULL AND dispatch_started_at IS NOT NULL)\n  ),\n  CHECK(\n    (state IN ('complete', 'stopped', 'error', 'interrupted', 'abandoned') AND\n     outcome = state) OR\n    (state NOT IN ('complete', 'stopped', 'error', 'interrupted', 'abandoned') AND\n     outcome IS NULL)\n  ),\n  CHECK(\n    (state = 'reserved' AND dispatch_started_at IS NULL AND\n     response_started_at IS NULL AND settled_at IS NULL AND\n     provider_inactive_at IS NULL) OR\n    (state = 'not_dispatched' AND dispatch_started_at IS NULL AND\n     response_started_at IS NULL AND settled_at IS NOT NULL AND\n     provider_inactive_at IS NULL) OR\n    (state = 'dispatch_started' AND dispatch_started_at IS NOT NULL AND\n     response_started_at IS NULL AND settled_at IS NULL AND\n     provider_inactive_at IS NULL) OR\n    (state = 'dispatch_unknown' AND dispatch_started_at IS NOT NULL AND\n     response_started_at IS NULL AND settled_at IS NOT NULL AND\n     provider_inactive_at IS NULL) OR\n    (state = 'response_started' AND dispatch_started_at IS NOT NULL AND\n     response_started_at IS NOT NULL AND settled_at IS NULL AND\n     provider_inactive_at IS NULL) OR\n    (state IN ('complete', 'stopped', 'interrupted') AND\n     dispatch_started_at IS NOT NULL AND response_started_at IS NOT NULL AND\n     settled_at IS NOT NULL AND provider_inactive_at IS NULL) OR\n    (state = 'error' AND dispatch_started_at IS NOT NULL AND\n     settled_at IS NOT NULL AND provider_inactive_at IS NULL) OR\n    (state = 'abandoned' AND dispatch_started_at IS NOT NULL AND\n     response_started_at IS NULL AND settled_at IS NOT NULL AND\n     provider_inactive_at IS NOT NULL)\n  ),\n  CHECK(\n    usage_json IS NULL OR\n    state IN ('complete', 'stopped', 'error', 'interrupted', 'abandoned')\n  )\n)",
            "CREATE TABLE console_trace_compaction_state(\n  singleton_id INTEGER PRIMARY KEY NOT NULL CHECK(singleton_id = 1),\n  status TEXT NOT NULL DEFAULT 'pending'\n    CHECK(status IN ('pending', 'running', 'complete')),\n  reason_code TEXT NOT NULL DEFAULT 'awaiting_gc'\n    CHECK(length(reason_code) BETWEEN 1 AND 64),\n  last_gc_request_id TEXT DEFAULT NULL\n    CHECK(last_gc_request_id IS NULL OR length(last_gc_request_id) BETWEEN 1 AND 128),\n  attempt_id TEXT DEFAULT NULL\n    CHECK(attempt_id IS NULL OR length(attempt_id) BETWEEN 1 AND 128),\n  retry_count INTEGER NOT NULL DEFAULT 0 CHECK(retry_count BETWEEN 0 AND 32),\n  next_retry_at TEXT DEFAULT NULL,\n  progress_basis_points INTEGER NOT NULL DEFAULT 0\n    CHECK(progress_basis_points BETWEEN 0 AND 10000),\n  allocated_bytes_before INTEGER NOT NULL DEFAULT 0 CHECK(allocated_bytes_before >= 0),\n  allocated_bytes_after INTEGER NOT NULL DEFAULT 0 CHECK(allocated_bytes_after >= 0),\n  freelist_bytes_before INTEGER NOT NULL DEFAULT 0 CHECK(freelist_bytes_before >= 0),\n  freelist_bytes_after INTEGER NOT NULL DEFAULT 0 CHECK(freelist_bytes_after >= 0),\n  wal_bytes_before INTEGER NOT NULL DEFAULT 0 CHECK(wal_bytes_before >= 0),\n  wal_bytes_after INTEGER NOT NULL DEFAULT 0 CHECK(wal_bytes_after >= 0),\n  logical_live_bytes INTEGER NOT NULL DEFAULT 0 CHECK(logical_live_bytes >= 0),\n  started_at TEXT DEFAULT NULL,\n  completed_at TEXT DEFAULT NULL,\n  updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP\n)",
            "CREATE TABLE console_trace_events(\n  event_id TEXT PRIMARY KEY NOT NULL,\n  segment_id TEXT NOT NULL REFERENCES console_trace_segments(segment_id),\n  sequence INTEGER NOT NULL CHECK(sequence >= 0),\n  event_type TEXT NOT NULL CHECK(event_type IN (\n    'turn_boundary', 'call_boundary', 'surface_append', 'surface_replace',\n    'tool_call', 'tool_result', 'request_header_selection',\n    'provider_route_selection', 'response_selection', 'call_outcome',\n    'usage', 'gap'\n  )),\n  turn_id TEXT DEFAULT NULL,\n  call_id TEXT DEFAULT NULL REFERENCES console_trace_calls(call_id),\n  surface_node_id TEXT DEFAULT NULL REFERENCES console_trace_surface_nodes(node_id),\n  surface_replacement_id TEXT DEFAULT NULL\n    REFERENCES console_trace_surface_replacements(replacement_id),\n  request_header_id TEXT DEFAULT NULL\n    REFERENCES console_trace_request_headers(header_id),\n  semantic_revision_id TEXT DEFAULT NULL\n    REFERENCES console_trace_semantic_revisions(revision_id),\n  artifact_id TEXT DEFAULT NULL REFERENCES console_trace_artifacts(artifact_id),\n  omission_reason_code TEXT DEFAULT NULL,\n  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  UNIQUE(segment_id, sequence),\n  CHECK(semantic_revision_id IS NULL OR artifact_id IS NULL),\n  CHECK(event_type <> 'surface_append' OR surface_node_id IS NOT NULL),\n  CHECK(event_type <> 'surface_replace' OR surface_replacement_id IS NOT NULL),\n  CHECK(event_type <> 'request_header_selection' OR request_header_id IS NOT NULL),\n  CHECK(event_type NOT IN (\n    'call_boundary', 'response_selection', 'call_outcome', 'usage'\n  ) OR call_id IS NOT NULL),\n  CHECK(event_type <> 'gap' OR omission_reason_code IS NOT NULL)\n)",
            "CREATE TABLE console_trace_gc_marks(\n  request_id TEXT NOT NULL REFERENCES console_trace_gc_runs(request_id),\n  entity_kind TEXT NOT NULL CHECK(length(entity_kind) > 0),\n  entity_id TEXT NOT NULL CHECK(length(entity_id) > 0),\n  marked_epoch INTEGER NOT NULL CHECK(marked_epoch >= 0),\n  PRIMARY KEY(request_id, entity_kind, entity_id)\n)",
            "CREATE TABLE console_trace_gc_runs(\n  request_id TEXT PRIMARY KEY NOT NULL,\n  status TEXT NOT NULL DEFAULT 'pending'\n    CHECK(status IN ('pending', 'marked', 'completed', 'stale_epoch')),\n  operation_kind TEXT NOT NULL DEFAULT 'collect'\n    CHECK(operation_kind IN ('collect', 'purge_conversation')),\n  target_conversation_id TEXT DEFAULT NULL,\n  target_owner_id TEXT DEFAULT NULL,\n  target_root_segment_id TEXT DEFAULT NULL,\n  marked_epoch INTEGER DEFAULT NULL CHECK(marked_epoch IS NULL OR marked_epoch >= 0),\n  swept_epoch INTEGER DEFAULT NULL CHECK(swept_epoch IS NULL OR swept_epoch >= 0),\n  result_json TEXT DEFAULT NULL\n    CHECK(result_json IS NULL OR (json_valid(result_json) AND json_type(result_json) = 'object')),\n  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  CHECK(\n    (operation_kind = 'collect'\n      AND target_conversation_id IS NULL\n      AND target_owner_id IS NULL\n      AND target_root_segment_id IS NULL)\n    OR\n    (operation_kind = 'purge_conversation'\n      AND length(target_conversation_id) > 0\n      AND length(target_owner_id) > 0\n      AND length(target_root_segment_id) > 0)\n  )\n)",
            "CREATE TABLE console_trace_gc_segment_scopes(\n  request_id TEXT NOT NULL REFERENCES console_trace_gc_runs(request_id),\n  segment_id TEXT NOT NULL REFERENCES console_trace_segments(segment_id),\n  through_sequence INTEGER DEFAULT NULL\n    CHECK(through_sequence IS NULL OR through_sequence >= 0),\n  PRIMARY KEY(request_id, segment_id)\n)",
            "CREATE TABLE console_trace_graph_epoch(\n  singleton_id INTEGER PRIMARY KEY NOT NULL CHECK(singleton_id = 1),\n  epoch INTEGER NOT NULL DEFAULT 0 CHECK(epoch >= 0),\n  updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP\n)",
            "CREATE TABLE console_trace_header_components(\n  header_id TEXT NOT NULL REFERENCES console_trace_request_headers(header_id),\n  component_kind TEXT NOT NULL CHECK(length(component_kind) > 0),\n  ordinal INTEGER NOT NULL CHECK(ordinal >= 0),\n  artifact_id TEXT NOT NULL REFERENCES console_trace_artifacts(artifact_id),\n  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  PRIMARY KEY(header_id, component_kind, ordinal)\n)",
            "CREATE TABLE console_trace_maintenance_state(\n  singleton_id INTEGER PRIMARY KEY NOT NULL CHECK(singleton_id = 1),\n  state TEXT NOT NULL DEFAULT 'idle'\n    CHECK(state IN ('idle', 'marking', 'sweeping', 'compacting')),\n  lease_id TEXT DEFAULT NULL,\n  lease_owner TEXT DEFAULT NULL,\n  lease_expires_at TEXT DEFAULT NULL,\n  marked_epoch INTEGER DEFAULT NULL CHECK(marked_epoch IS NULL OR marked_epoch >= 0),\n  updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  CHECK(\n    (state = 'idle' AND lease_id IS NULL AND lease_owner IS NULL AND\n     lease_expires_at IS NULL AND marked_epoch IS NULL) OR\n    (state <> 'idle' AND lease_id IS NOT NULL AND lease_owner IS NOT NULL AND\n     lease_expires_at IS NOT NULL)\n  )\n)",
            "CREATE TABLE console_trace_migration_state(\n  migration_name TEXT PRIMARY KEY NOT NULL,\n  status TEXT NOT NULL DEFAULT 'pending'\n    CHECK(status IN ('pending', 'running', 'logical_complete', 'failed')),\n  last_exchange_id INTEGER DEFAULT NULL CHECK(last_exchange_id IS NULL OR last_exchange_id >= 0),\n  processed_rows INTEGER NOT NULL DEFAULT 0 CHECK(processed_rows >= 0),\n  processed_bytes INTEGER NOT NULL DEFAULT 0 CHECK(processed_bytes >= 0),\n  updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP\n)",
            "CREATE TABLE console_trace_owners(\n  owner_id TEXT PRIMARY KEY NOT NULL,\n  conversation_id TEXT UNIQUE DEFAULT NULL\n    REFERENCES conversations(id) ON DELETE SET NULL,\n  root_segment_id TEXT NOT NULL REFERENCES console_trace_segments(segment_id),\n  attached INTEGER NOT NULL DEFAULT 1 CHECK(attached IN (0, 1)),\n  detached_at TEXT DEFAULT NULL,\n  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  CHECK(\n    (attached = 1 AND conversation_id IS NOT NULL AND detached_at IS NULL) OR\n    (attached = 0 AND conversation_id IS NULL AND detached_at IS NOT NULL)\n  )\n)",
            "CREATE TABLE console_trace_policies(\n  policy_id TEXT PRIMARY KEY NOT NULL,\n  credential_filter_version TEXT NOT NULL CHECK(length(credential_filter_version) > 0),\n  pii_redaction_enabled INTEGER NOT NULL DEFAULT 0\n    CHECK(pii_redaction_enabled IN (0, 1)),\n  pii_ruleset_revision_id TEXT DEFAULT NULL,\n  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  CHECK(\n    (pii_redaction_enabled = 0) OR\n    (pii_redaction_enabled = 1 AND pii_ruleset_revision_id IS NOT NULL)\n  )\n)",
            "CREATE TABLE console_trace_redaction_spans(\n  span_id TEXT PRIMARY KEY NOT NULL,\n  policy_id TEXT NOT NULL REFERENCES console_trace_policies(policy_id),\n  source_kind TEXT NOT NULL CHECK(source_kind IN ('revision', 'artifact')),\n  semantic_revision_id TEXT DEFAULT NULL\n    REFERENCES console_trace_semantic_revisions(revision_id),\n  artifact_id TEXT DEFAULT NULL REFERENCES console_trace_artifacts(artifact_id),\n  field_path TEXT NOT NULL CHECK(length(field_path) > 0),\n  start_codepoint INTEGER NOT NULL CHECK(start_codepoint >= 0),\n  end_codepoint INTEGER NOT NULL CHECK(end_codepoint > start_codepoint),\n  category TEXT NOT NULL CHECK(length(category) > 0),\n  rule_id TEXT NOT NULL CHECK(length(rule_id) > 0),\n  detector_version TEXT NOT NULL CHECK(length(detector_version) > 0),\n  outcome TEXT NOT NULL CHECK(outcome IN ('applied', 'omitted', 'unavailable')),\n  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  CHECK(\n    (source_kind = 'revision' AND semantic_revision_id IS NOT NULL AND\n     artifact_id IS NULL) OR\n    (source_kind = 'artifact' AND semantic_revision_id IS NULL AND\n     artifact_id IS NOT NULL)\n  )\n)",
            "CREATE TABLE console_trace_request_headers(\n  header_id TEXT PRIMARY KEY NOT NULL,\n  provider_name TEXT NOT NULL CHECK(length(provider_name) > 0),\n  model_name TEXT NOT NULL CHECK(length(model_name) > 0),\n  route_identity TEXT NOT NULL CHECK(length(route_identity) > 0),\n  endpoint_identity TEXT NOT NULL CHECK(length(endpoint_identity) > 0),\n  generation_parameters_json TEXT NOT NULL,\n  adapter_defaults_json TEXT NOT NULL,\n  response_format_json TEXT NOT NULL,\n  reasoning_controls_json TEXT NOT NULL,\n  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  CHECK(json_valid(generation_parameters_json) AND\n        json_type(generation_parameters_json) = 'object'),\n  CHECK(json_valid(adapter_defaults_json) AND\n        json_type(adapter_defaults_json) = 'object'),\n  CHECK(json_valid(response_format_json) AND\n        json_type(response_format_json) = 'object'),\n  CHECK(json_valid(reasoning_controls_json) AND\n        json_type(reasoning_controls_json) = 'object')\n)",
            "CREATE TABLE console_trace_response_links(\n  response_link_id TEXT PRIMARY KEY NOT NULL,\n  call_id TEXT NOT NULL UNIQUE REFERENCES console_trace_calls(call_id),\n  link_kind TEXT NOT NULL CHECK(link_kind IN ('revision', 'artifact')),\n  semantic_revision_id TEXT DEFAULT NULL\n    REFERENCES console_trace_semantic_revisions(revision_id),\n  artifact_id TEXT DEFAULT NULL REFERENCES console_trace_artifacts(artifact_id),\n  verification_outcome TEXT NOT NULL\n    CHECK(verification_outcome IN ('verified_equal', 'sanitized_artifact')),\n  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  CHECK(\n    (link_kind = 'revision' AND semantic_revision_id IS NOT NULL AND\n     artifact_id IS NULL AND verification_outcome = 'verified_equal') OR\n    (link_kind = 'artifact' AND semantic_revision_id IS NULL AND\n     artifact_id IS NOT NULL AND verification_outcome = 'sanitized_artifact')\n  )\n)",
            "CREATE TABLE console_trace_retention_roots(\n  retention_id TEXT PRIMARY KEY NOT NULL,\n  entity_kind TEXT NOT NULL\n    CHECK(entity_kind IN ('owner', 'call', 'revision', 'artifact')),\n  entity_id TEXT NOT NULL CHECK(length(entity_id) > 0),\n  retain_until TEXT NOT NULL CHECK(length(retain_until) > 0),\n  reason_code TEXT NOT NULL CHECK(length(reason_code) > 0),\n  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  UNIQUE(entity_kind, entity_id, reason_code)\n)",
            "CREATE TABLE console_trace_revision_bindings(\n  revision_id TEXT NOT NULL\n    REFERENCES console_trace_semantic_revisions(revision_id),\n  policy_id TEXT NOT NULL REFERENCES console_trace_policies(policy_id),\n  binding_outcome TEXT NOT NULL CHECK(binding_outcome IN ('artifact', 'omission')),\n  artifact_id TEXT DEFAULT NULL REFERENCES console_trace_artifacts(artifact_id),\n  omission_reason_code TEXT DEFAULT NULL,\n  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  PRIMARY KEY(revision_id, policy_id),\n  CHECK(\n    (binding_outcome = 'artifact' AND artifact_id IS NOT NULL AND\n     omission_reason_code IS NULL) OR\n    (binding_outcome = 'omission' AND artifact_id IS NULL AND\n     omission_reason_code IS NOT NULL AND length(omission_reason_code) > 0)\n  )\n)",
            "CREATE TABLE console_trace_segments(\n  segment_id TEXT PRIMARY KEY NOT NULL,\n  parent_segment_id TEXT DEFAULT NULL,\n  inherited_through_sequence INTEGER DEFAULT NULL,\n  inherited_surface_head_id TEXT DEFAULT NULL\n    REFERENCES console_trace_surface_nodes(node_id),\n  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  CHECK(\n    (parent_segment_id IS NULL AND inherited_through_sequence IS NULL AND\n     inherited_surface_head_id IS NULL) OR\n    (parent_segment_id IS NOT NULL AND inherited_through_sequence >= 0 AND\n     inherited_surface_head_id IS NOT NULL)\n  ),\n  CHECK(parent_segment_id IS NULL OR parent_segment_id <> segment_id),\n  FOREIGN KEY(parent_segment_id, inherited_through_sequence)\n    REFERENCES console_trace_events(segment_id, sequence)\n)",
            "CREATE TABLE console_trace_semantic_revisions(\n  revision_id TEXT PRIMARY KEY NOT NULL,\n  source_conversation_id TEXT NOT NULL,\n  source_message_id TEXT NOT NULL,\n  revision_sequence INTEGER NOT NULL CHECK(revision_sequence >= 0),\n  normalized_role TEXT NOT NULL CHECK(length(normalized_role) > 0),\n  content_kind TEXT NOT NULL CHECK(length(content_kind) > 0),\n  creation_reason TEXT NOT NULL CHECK(length(creation_reason) > 0),\n  predecessor_revision_id TEXT DEFAULT NULL\n    REFERENCES console_trace_semantic_revisions(revision_id),\n  live_message_id TEXT DEFAULT NULL REFERENCES messages(id) ON DELETE RESTRICT,\n  live_locator_retired_at TEXT DEFAULT NULL,\n  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  CHECK(predecessor_revision_id IS NULL OR predecessor_revision_id <> revision_id),\n  CHECK(\n    (predecessor_revision_id IS NULL AND revision_sequence = 0) OR\n    (predecessor_revision_id IS NOT NULL AND revision_sequence > 0)\n  ),\n  CHECK(live_message_id IS NULL OR live_message_id = source_message_id),\n  CHECK(\n    (live_message_id IS NOT NULL AND live_locator_retired_at IS NULL) OR\n    (live_message_id IS NULL AND live_locator_retired_at IS NOT NULL)\n  ),\n  UNIQUE(source_message_id, revision_sequence)\n)",
            "CREATE TABLE console_trace_surface_nodes(\n  node_id TEXT PRIMARY KEY NOT NULL,\n  segment_id TEXT NOT NULL REFERENCES console_trace_segments(segment_id),\n  sequence INTEGER NOT NULL CHECK(sequence >= 0),\n  predecessor_node_id TEXT DEFAULT NULL\n    REFERENCES console_trace_surface_nodes(node_id),\n  component_kind TEXT NOT NULL CHECK(length(component_kind) > 0),\n  reference_kind TEXT NOT NULL\n    CHECK(reference_kind IN ('revision', 'artifact', 'omission')),\n  semantic_revision_id TEXT DEFAULT NULL\n    REFERENCES console_trace_semantic_revisions(revision_id),\n  artifact_id TEXT DEFAULT NULL REFERENCES console_trace_artifacts(artifact_id),\n  omission_reason_code TEXT DEFAULT NULL,\n  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  UNIQUE(segment_id, sequence),\n  UNIQUE(node_id, sequence),\n  CHECK(\n    (reference_kind = 'revision' AND semantic_revision_id IS NOT NULL AND\n     artifact_id IS NULL AND omission_reason_code IS NULL) OR\n    (reference_kind = 'artifact' AND semantic_revision_id IS NULL AND\n     artifact_id IS NOT NULL AND omission_reason_code IS NULL) OR\n    (reference_kind = 'omission' AND semantic_revision_id IS NULL AND\n     artifact_id IS NULL AND omission_reason_code IS NOT NULL AND\n     length(omission_reason_code) > 0)\n  )\n)",
            "CREATE TABLE console_trace_surface_replacements(\n  replacement_id TEXT PRIMARY KEY NOT NULL,\n  segment_id TEXT NOT NULL REFERENCES console_trace_segments(segment_id),\n  predecessor_head_id TEXT NOT NULL\n    REFERENCES console_trace_surface_nodes(node_id),\n  start_node_id TEXT NOT NULL,\n  start_sequence INTEGER NOT NULL CHECK(start_sequence >= 0),\n  end_node_id TEXT NOT NULL,\n  end_sequence INTEGER NOT NULL CHECK(end_sequence >= 0),\n  replacement_node_id TEXT NOT NULL\n    REFERENCES console_trace_surface_nodes(node_id),\n  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  FOREIGN KEY(start_node_id, start_sequence)\n    REFERENCES console_trace_surface_nodes(node_id, sequence),\n  FOREIGN KEY(end_node_id, end_sequence)\n    REFERENCES console_trace_surface_nodes(node_id, sequence),\n  CHECK(end_sequence >= start_sequence)\n)",
            "CREATE TABLE conversation_dictionaries(\n  conversation_id INTEGER NOT NULL REFERENCES conversations(id),\n  dictionary_id   INTEGER NOT NULL REFERENCES chat_dictionaries(id),\n  priority        INTEGER NOT NULL DEFAULT 0,\n  PRIMARY KEY (conversation_id, dictionary_id)\n)",
            "CREATE TABLE conversation_dictionary_attachments(\n  conversation_id TEXT    NOT NULL REFERENCES conversations(id)\n                            ON DELETE CASCADE ON UPDATE CASCADE,\n  dictionary_id   INTEGER NOT NULL,\n  PRIMARY KEY (conversation_id, dictionary_id)\n)",
            "CREATE TABLE conversation_dictionary_unresolved(\n  conversation_id TEXT PRIMARY KEY REFERENCES conversations(id)\n                        ON DELETE CASCADE ON UPDATE CASCADE\n)",
            "CREATE TABLE conversation_keywords(\n  conversation_id TEXT    NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,\n  keyword_id      INTEGER NOT NULL REFERENCES keywords(id) ON DELETE CASCADE ON UPDATE CASCADE,\n  created_at      DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  PRIMARY KEY(conversation_id,keyword_id)\n)",
            "CREATE TABLE conversation_local_marks (\n  conversation_id TEXT NOT NULL,\n  mark_type TEXT NOT NULL,\n  created_at TEXT NOT NULL,\n  updated_at TEXT NOT NULL,\n  PRIMARY KEY (conversation_id, mark_type)\n)",
            "CREATE TABLE conversation_world_books(\n  conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,\n  world_book_id   INTEGER NOT NULL REFERENCES world_books(id) ON DELETE CASCADE,\n  priority        INTEGER NOT NULL DEFAULT 0,\n  PRIMARY KEY (conversation_id, world_book_id)\n)",
            "CREATE TABLE conversations(\n  id                     TEXT PRIMARY KEY,            /* UUID */\n  root_id                TEXT NOT NULL,\n  forked_from_message_id TEXT REFERENCES messages(id) ON DELETE SET NULL,\n  parent_conversation_id TEXT REFERENCES conversations(id) ON DELETE SET NULL,\n  character_id           INTEGER REFERENCES character_cards(id)\n                          ON DELETE CASCADE ON UPDATE CASCADE,\n  title        TEXT,\n  rating       INTEGER CHECK(rating BETWEEN 1 AND 5),\n  created_at   DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  last_modified DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  deleted      BOOLEAN  NOT NULL DEFAULT 0,\n  client_id    TEXT     NOT NULL,\n  version      INTEGER  NOT NULL DEFAULT 1,\n  console_project_context_json TEXT\n, assistant_kind TEXT, assistant_id TEXT, persona_memory_mode TEXT, scope_type TEXT NOT NULL DEFAULT 'global', workspace_id TEXT, state TEXT NOT NULL DEFAULT 'in-progress', topic_label TEXT, topic_label_source TEXT, topic_last_tagged_at TEXT, topic_last_tagged_message_id TEXT, cluster_id TEXT, source TEXT, external_ref TEXT, runtime_backend TEXT NOT NULL DEFAULT 'local', discovery_owner TEXT NOT NULL DEFAULT 'general_chat', discovery_entity_id TEXT, system_prompt TEXT, metadata TEXT, active_leaf_message_id TEXT, context_summary TEXT, summary_boundary_message_id TEXT, assistant_authority_id TEXT\n  CHECK(\n    assistant_authority_id IS NULL\n    OR (\n      typeof(assistant_authority_id) = 'text'\n      AND length(CAST(assistant_authority_id AS BLOB)) BETWEEN 1 AND 256\n    )\n  ), thinking_history_policy TEXT DEFAULT NULL\n    CHECK(\n        thinking_history_policy IS NULL OR\n        thinking_history_policy IN ('auto', 'include', 'exclude')\n    ), active_leaf_before_message_id TEXT, archived INTEGER NOT NULL DEFAULT 0\n    CHECK (archived IN (0, 1)))",
            "CREATE VIRTUAL TABLE conversations_fts\nUSING fts5(\n  title,\n  content='conversations',\n  content_rowid='rowid'\n)",
            "CREATE TABLE 'conversations_fts_config'(k PRIMARY KEY, v) WITHOUT ROWID",
            "CREATE TABLE 'conversations_fts_data'(id INTEGER PRIMARY KEY, block BLOB)",
            "CREATE TABLE 'conversations_fts_docsize'(id INTEGER PRIMARY KEY, sz BLOB)",
            "CREATE TABLE 'conversations_fts_idx'(segid, term, pgno, PRIMARY KEY(segid, term)) WITHOUT ROWID",
            "CREATE TABLE db_schema_version(\n  schema_name TEXT PRIMARY KEY NOT NULL,\n  version     INTEGER NOT NULL\n)",
            "CREATE TABLE decks (\n    id TEXT PRIMARY KEY,\n    name TEXT NOT NULL UNIQUE,\n    description TEXT,\n    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,\n    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,\n    created_by TEXT NOT NULL,\n    last_modified_by TEXT NOT NULL,\n    version INTEGER DEFAULT 1,\n    is_deleted INTEGER DEFAULT 0,\n    card_count INTEGER DEFAULT 0,\n    metadata TEXT     -- JSON for Anki export settings, etc.\n)",
            "CREATE TABLE flashcard_assets (\n    asset_uuid TEXT PRIMARY KEY,\n    original_filename TEXT,\n    mime_type TEXT,\n    byte_size INTEGER NOT NULL DEFAULT 0,\n    content BLOB NOT NULL,\n    client_id TEXT NOT NULL DEFAULT 'unknown',\n    deleted INTEGER NOT NULL DEFAULT 0,\n    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,\n    last_modified TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP\n)",
            "CREATE TABLE flashcard_templates (\n    id TEXT PRIMARY KEY,\n    name TEXT NOT NULL,\n    model_type TEXT NOT NULL DEFAULT 'basic',\n    front_template TEXT NOT NULL,\n    back_template TEXT,\n    notes_template TEXT,\n    extra_template TEXT,\n    placeholder_definitions TEXT NOT NULL DEFAULT '[]',\n    client_id TEXT NOT NULL DEFAULT 'unknown',\n    version INTEGER NOT NULL DEFAULT 1,\n    deleted INTEGER NOT NULL DEFAULT 0,\n    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,\n    last_modified TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP\n)",
            "CREATE TABLE flashcards (\n    id TEXT PRIMARY KEY,\n    deck_id TEXT REFERENCES decks(id) ON DELETE CASCADE,\n    front TEXT NOT NULL,  -- Question/prompt\n    back TEXT NOT NULL,   -- Answer\n    tags TEXT,            -- Space-separated tags\n    type TEXT DEFAULT 'basic',  -- basic, cloze, reverse, etc.\n    \n    -- Spaced repetition fields (SM-2 algorithm)\n    interval INTEGER DEFAULT 0,  -- Days until next review\n    repetitions INTEGER DEFAULT 0,\n    ease_factor REAL DEFAULT 2.5,\n    next_review TIMESTAMP,\n    last_review TIMESTAMP,\n    \n    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,\n    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,\n    created_by TEXT NOT NULL,\n    last_modified_by TEXT NOT NULL,\n    version INTEGER DEFAULT 1,\n    is_deleted INTEGER DEFAULT 0,\n    is_suspended INTEGER DEFAULT 0,\n    metadata TEXT     -- JSON for additional Anki fields\n)",
            "CREATE VIRTUAL TABLE flashcards_fts USING fts5(\n    front, back, tags, content=flashcards, content_rowid=rowid\n)",
            "CREATE TABLE 'flashcards_fts_config'(k PRIMARY KEY, v) WITHOUT ROWID",
            "CREATE TABLE 'flashcards_fts_data'(id INTEGER PRIMARY KEY, block BLOB)",
            "CREATE TABLE 'flashcards_fts_docsize'(id INTEGER PRIMARY KEY, sz BLOB)",
            "CREATE TABLE 'flashcards_fts_idx'(segid, term, pgno, PRIMARY KEY(segid, term)) WITHOUT ROWID",
            "CREATE TABLE kept_briefings(\n  id                     INTEGER PRIMARY KEY AUTOINCREMENT,\n  source_briefing_id     INTEGER NOT NULL UNIQUE,\n  watchlist_name         TEXT,\n  body_markdown          TEXT NOT NULL,\n  covers_through_item_id INTEGER,\n  covers_from_ts         DATETIME,\n  selection_mode         TEXT,\n  model_used             TEXT,\n  item_count             INTEGER NOT NULL DEFAULT 0,\n  featured_count         INTEGER NOT NULL DEFAULT 0,\n  overflow_count         INTEGER NOT NULL DEFAULT 0,\n  origin                 TEXT NOT NULL CHECK(origin IN ('manual','scheduled')),\n  original_created_at    DATETIME,\n  kept_at                DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP\n)",
            "CREATE TABLE kept_scripts(\n  id                   INTEGER PRIMARY KEY AUTOINCREMENT,\n  kept_briefing_id     INTEGER NOT NULL REFERENCES kept_briefings(id) ON DELETE CASCADE ON UPDATE CASCADE,\n  source_script_id     INTEGER UNIQUE,\n  preset_name          TEXT NOT NULL,\n  roster_snapshot_json TEXT NOT NULL,\n  turns_json           TEXT NOT NULL,\n  model_used           TEXT,\n  original_created_at  DATETIME,\n  kept_at              DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP\n)",
            "CREATE TABLE keyword_collections(\n  id            INTEGER PRIMARY KEY AUTOINCREMENT,\n  name          TEXT    UNIQUE NOT NULL COLLATE NOCASE,\n  parent_id     INTEGER REFERENCES keyword_collections(id)\n                         ON DELETE SET NULL ON UPDATE CASCADE,\n  created_at    DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  last_modified DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  deleted       BOOLEAN  NOT NULL DEFAULT 0,\n  client_id     TEXT     NOT NULL DEFAULT 'unknown',\n  version       INTEGER  NOT NULL DEFAULT 1\n, sync_id TEXT)",
            "CREATE VIRTUAL TABLE keyword_collections_fts\nUSING fts5(\n  name,\n  content='keyword_collections',\n  content_rowid='id'\n)",
            "CREATE TABLE 'keyword_collections_fts_config'(k PRIMARY KEY, v) WITHOUT ROWID",
            "CREATE TABLE 'keyword_collections_fts_data'(id INTEGER PRIMARY KEY, block BLOB)",
            "CREATE TABLE 'keyword_collections_fts_docsize'(id INTEGER PRIMARY KEY, sz BLOB)",
            "CREATE TABLE 'keyword_collections_fts_idx'(segid, term, pgno, PRIMARY KEY(segid, term)) WITHOUT ROWID",
            "CREATE TABLE keywords(\n  id            INTEGER PRIMARY KEY AUTOINCREMENT,\n  keyword       TEXT    UNIQUE NOT NULL COLLATE NOCASE,\n  created_at    DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  last_modified DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  deleted       BOOLEAN  NOT NULL DEFAULT 0,\n  client_id     TEXT     NOT NULL DEFAULT 'unknown',\n  version       INTEGER  NOT NULL DEFAULT 1\n, sync_id TEXT)",
            "CREATE VIRTUAL TABLE keywords_fts\nUSING fts5(\n  keyword,\n  content='keywords',\n  content_rowid='id'\n)",
            "CREATE TABLE 'keywords_fts_config'(k PRIMARY KEY, v) WITHOUT ROWID",
            "CREATE TABLE 'keywords_fts_data'(id INTEGER PRIMARY KEY, block BLOB)",
            "CREATE TABLE 'keywords_fts_docsize'(id INTEGER PRIMARY KEY, sz BLOB)",
            "CREATE TABLE 'keywords_fts_idx'(segid, term, pgno, PRIMARY KEY(segid, term)) WITHOUT ROWID",
            "CREATE TABLE learning_paths (\n    id TEXT PRIMARY KEY,\n    title TEXT NOT NULL,\n    description TEXT,\n    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,\n    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,\n    created_by TEXT NOT NULL,\n    last_modified_by TEXT NOT NULL,\n    version INTEGER DEFAULT 1,\n    is_deleted INTEGER DEFAULT 0,\n    path_order TEXT,  -- JSON array of topic IDs in order\n    metadata TEXT     -- JSON for additional data\n)",
            "CREATE TABLE message_attachments(\n  message_id   TEXT    NOT NULL REFERENCES messages(id) ON DELETE CASCADE ON UPDATE CASCADE,\n  position     INTEGER NOT NULL CHECK (position >= 1),\n  data         BLOB    NOT NULL,\n  mime_type    TEXT    NOT NULL,\n  display_name TEXT    NOT NULL DEFAULT '',\n  PRIMARY KEY (message_id, position)\n)",
            "CREATE TABLE message_exchanges(\n  id           INTEGER PRIMARY KEY AUTOINCREMENT,\n  message_id   TEXT NOT NULL REFERENCES messages(id) ON DELETE CASCADE,\n  run_tag      TEXT NOT NULL,\n  seq          INTEGER NOT NULL,\n  status       TEXT NOT NULL,\n  abandoned    BOOLEAN NOT NULL DEFAULT 0,\n  capture_blob BLOB NOT NULL,\n  created_at   TEXT NOT NULL, capture_detail TEXT NOT NULL DEFAULT 'safe'\nCHECK (capture_detail IN ('safe', 'full')),\n  UNIQUE(message_id, run_tag, seq)\n)",
            "CREATE TABLE message_generation_metadata(\n  message_id      TEXT    NOT NULL REFERENCES messages(id) ON DELETE CASCADE ON UPDATE CASCADE,\n  position        INTEGER NOT NULL CHECK (position >= 0),\n  prompt          TEXT    NOT NULL,\n  negative_prompt TEXT    NOT NULL DEFAULT '',\n  backend         TEXT    NOT NULL,\n  model           TEXT,\n  seed            INTEGER,\n  style           TEXT,\n  params_json     TEXT    NOT NULL DEFAULT '{}',\n  created_at      DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  PRIMARY KEY (message_id, position)\n)",
            "CREATE TABLE message_trajectory_metadata (\n    message_id TEXT NOT NULL,\n    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,\n    turn_id TEXT NOT NULL,\n    seq INTEGER NOT NULL,\n    event_kind TEXT NOT NULL,\n    step_started_at REAL,\n    first_token_at REAL,\n    completed_at REAL,\n    model TEXT,\n    provider TEXT,\n    payload_json TEXT,\n    PRIMARY KEY (message_id, event_kind, seq),\n    FOREIGN KEY (message_id) REFERENCES messages(id) ON DELETE CASCADE\n)",
            "CREATE TABLE messages(\n  id                TEXT PRIMARY KEY,                 /* UUID */\n  conversation_id   TEXT  NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,\n  parent_message_id TEXT  REFERENCES messages(id)     ON DELETE SET NULL,\n  sender            TEXT  NOT NULL,\n  content           TEXT  NOT NULL, -- Text content of the message\n  image_data        BLOB DEFAULT NULL,\n  image_mime_type   TEXT DEFAULT NULL,\n  timestamp         DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  ranking           INTEGER,\n  last_modified     DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  deleted           BOOLEAN NOT NULL DEFAULT 0,\n  client_id         TEXT    NOT NULL,\n  version           INTEGER NOT NULL DEFAULT 1\n, feedback TEXT, role TEXT DEFAULT 'assistant', variant_of TEXT REFERENCES messages(id) ON DELETE CASCADE, variant_number INTEGER DEFAULT 1, is_selected_variant BOOLEAN DEFAULT 1, total_variants INTEGER DEFAULT 1, usage_json TEXT DEFAULT NULL, metadata_json TEXT DEFAULT NULL, provider_continuation_json TEXT DEFAULT NULL, assistant_generation_state TEXT\n    CHECK(\n        assistant_generation_state IS NULL OR\n        assistant_generation_state IN (\n            'accepted', 'dispatch_started', 'continuation_active',\n            'complete', 'stopped', 'failed', 'discarded'\n        )\n    ), thinking_blocks_json TEXT DEFAULT NULL)",
            "CREATE VIRTUAL TABLE messages_fts\nUSING fts5(\n  content,\n  content='messages',\n  content_rowid='rowid'\n)",
            "CREATE TABLE 'messages_fts_config'(k PRIMARY KEY, v) WITHOUT ROWID",
            "CREATE TABLE 'messages_fts_data'(id INTEGER PRIMARY KEY, block BLOB)",
            "CREATE TABLE 'messages_fts_docsize'(id INTEGER PRIMARY KEY, sz BLOB)",
            "CREATE TABLE 'messages_fts_idx'(segid, term, pgno, PRIMARY KEY(segid, term)) WITHOUT ROWID",
            "CREATE TABLE mindmap_nodes (\n    id TEXT PRIMARY KEY,\n    mindmap_id TEXT REFERENCES mindmaps(id) ON DELETE CASCADE,\n    parent_id TEXT REFERENCES mindmap_nodes(id) ON DELETE CASCADE,\n    text TEXT NOT NULL,\n    position_x REAL DEFAULT 0,\n    position_y REAL DEFAULT 0,\n    node_order INTEGER DEFAULT 0,\n    color TEXT,\n    icon TEXT,\n    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,\n    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,\n    metadata TEXT     -- JSON for additional properties\n)",
            "CREATE VIRTUAL TABLE mindmap_nodes_fts USING fts5(\n    text, content=mindmap_nodes, content_rowid=rowid\n)",
            "CREATE TABLE 'mindmap_nodes_fts_config'(k PRIMARY KEY, v) WITHOUT ROWID",
            "CREATE TABLE 'mindmap_nodes_fts_data'(id INTEGER PRIMARY KEY, block BLOB)",
            "CREATE TABLE 'mindmap_nodes_fts_docsize'(id INTEGER PRIMARY KEY, sz BLOB)",
            "CREATE TABLE 'mindmap_nodes_fts_idx'(segid, term, pgno, PRIMARY KEY(segid, term)) WITHOUT ROWID",
            "CREATE TABLE mindmaps (\n    id TEXT PRIMARY KEY,\n    title TEXT NOT NULL,\n    root_node_id TEXT,\n    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,\n    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,\n    created_by TEXT NOT NULL,\n    last_modified_by TEXT NOT NULL,\n    version INTEGER DEFAULT 1,\n    is_deleted INTEGER DEFAULT 0,\n    metadata TEXT     -- JSON for styling, layout preferences\n)",
            "CREATE TABLE note_folder_memberships(\n  id              TEXT PRIMARY KEY,\n  folder_id       TEXT NOT NULL REFERENCES note_folders(id),\n  note_id         TEXT NOT NULL REFERENCES notes(id),\n  ownership       TEXT NOT NULL CHECK(ownership IN ('manual', 'managed')),\n  owner_id        TEXT NOT NULL DEFAULT '',\n  owner_active    INTEGER NOT NULL DEFAULT 1 CHECK(owner_active IN (0, 1)),\n  version         INTEGER NOT NULL DEFAULT 1 CHECK(version >= 1),\n  deleted         INTEGER NOT NULL DEFAULT 0 CHECK(deleted IN (0, 1)),\n  created_at      TEXT NOT NULL,\n  modified_at     TEXT NOT NULL,\n  CHECK(\n    (ownership = 'manual' AND owner_id = '' AND owner_active = 1) OR\n    (ownership = 'managed' AND length(owner_id) > 0)\n  )\n)",
            "CREATE TABLE note_folder_sync_suppressions(\n  note_id TEXT NOT NULL REFERENCES notes(id) ON DELETE CASCADE ON UPDATE CASCADE,\n  folder_sync_id TEXT NOT NULL,\n  created_at TEXT NOT NULL,\n  PRIMARY KEY(note_id, folder_sync_id)\n)",
            "CREATE TABLE note_folders(\n  id              TEXT PRIMARY KEY,\n  parent_id       TEXT REFERENCES note_folders(id),\n  name            TEXT NOT NULL,\n  normalized_name TEXT NOT NULL,\n  path            TEXT NOT NULL,\n  normalized_path TEXT NOT NULL,\n  version         INTEGER NOT NULL DEFAULT 1 CHECK(version >= 1),\n  deleted         INTEGER NOT NULL DEFAULT 0 CHECK(deleted IN (0, 1)),\n  created_at      TEXT NOT NULL,\n  modified_at     TEXT NOT NULL, sync_id TEXT,\n  CHECK(parent_id IS NULL OR parent_id <> id)\n)",
            "CREATE TABLE note_keywords(\n  note_id    TEXT    NOT NULL REFERENCES notes(id)                 ON DELETE CASCADE ON UPDATE CASCADE,\n  keyword_id INTEGER NOT NULL REFERENCES keywords(id)              ON DELETE CASCADE ON UPDATE CASCADE,\n  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  PRIMARY KEY(note_id,keyword_id)\n)",
            "CREATE TABLE note_links(\n  source_note_id TEXT NOT NULL REFERENCES notes(id) ON DELETE CASCADE ON UPDATE CASCADE,\n  target_note_id TEXT NOT NULL,\n  PRIMARY KEY(source_note_id, target_note_id)\n)",
            "CREATE TABLE note_organization_receipts(\n  receipt_id TEXT PRIMARY KEY,\n  note_id TEXT NOT NULL REFERENCES notes(id),\n  requested_folder_name TEXT,\n  requested_folder_sync_id TEXT,\n  requested_keywords_json TEXT NOT NULL,\n  review_id TEXT,\n  collision_ids_json TEXT NOT NULL DEFAULT '[]',\n  note_version INTEGER NOT NULL,\n  organization_version TEXT NOT NULL CHECK(\n    length(organization_version) = 64\n    AND organization_version = lower(organization_version)\n    AND organization_version NOT GLOB '*[^0-9a-f]*'\n  ),\n  state TEXT NOT NULL CHECK(state IN (\n    'pending_organization', 'placement_review'\n  )),\n  created_at TEXT NOT NULL,\n  updated_at TEXT NOT NULL,\n  CHECK(\n    (state = 'pending_organization'\n      AND review_id IS NULL\n      AND collision_ids_json = '[]')\n    OR (state = 'placement_review'\n      AND review_id IS NOT NULL\n      AND collision_ids_json <> '[]')\n  )\n)",
            "CREATE TABLE note_sync_publication_intents(\n  intent_id TEXT PRIMARY KEY,\n  server_profile_id TEXT NOT NULL,\n  dataset_id TEXT NOT NULL,\n  note_id TEXT NOT NULL,\n  operation TEXT NOT NULL CHECK(operation IN ('create', 'update', 'delete')),\n  base_version INTEGER,\n  entity_version INTEGER NOT NULL CHECK(entity_version >= 1),\n  request_fingerprint TEXT NOT NULL CHECK(\n    length(request_fingerprint) = 64\n    AND request_fingerprint = lower(request_fingerprint)\n    AND request_fingerprint NOT GLOB '*[^0-9a-f]*'\n  ),\n  payload_json TEXT NOT NULL,\n  created_at TEXT NOT NULL,\n  outbox_client_envelope_id TEXT,\n  copied_at TEXT,\n  acknowledged_at TEXT,\n  cancelled_at TEXT,\n  UNIQUE(\n    server_profile_id, dataset_id, note_id, entity_version, operation\n  )\n)",
            "CREATE TABLE notes(\n  id            TEXT PRIMARY KEY,                     /* UUID */\n  title         TEXT NOT NULL,\n  content       TEXT NOT NULL,\n  created_at    DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  last_modified DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  deleted       BOOLEAN  NOT NULL DEFAULT 0,\n  client_id     TEXT     NOT NULL DEFAULT 'unknown',\n  version       INTEGER  NOT NULL DEFAULT 1\n, file_path_on_disk TEXT, relative_file_path_on_disk TEXT, sync_root_folder TEXT, last_synced_disk_file_hash TEXT, last_synced_disk_file_mtime REAL, is_externally_synced BOOLEAN NOT NULL DEFAULT 0, sync_strategy TEXT, sync_excluded BOOLEAN NOT NULL DEFAULT 0, file_extension TEXT DEFAULT '.md')",
            "CREATE VIRTUAL TABLE notes_fts\nUSING fts5(\n  title,content,\n  content='notes',\n  content_rowid='rowid'\n)",
            "CREATE TABLE 'notes_fts_config'(k PRIMARY KEY, v) WITHOUT ROWID",
            "CREATE TABLE 'notes_fts_data'(id INTEGER PRIMARY KEY, block BLOB)",
            "CREATE TABLE 'notes_fts_docsize'(id INTEGER PRIMARY KEY, sz BLOB)",
            "CREATE TABLE 'notes_fts_idx'(segid, term, pgno, PRIMARY KEY(segid, term)) WITHOUT ROWID",
            "CREATE TABLE notes_organization_adoption_reviews(\n  review_id TEXT PRIMARY KEY,\n  server_profile_id TEXT NOT NULL,\n  dataset_id TEXT NOT NULL,\n  domain TEXT NOT NULL CHECK(domain IN (\n    'notes.keyword', 'notes.keyword_collection', 'notes.folder'\n  )),\n  local_object_id TEXT NOT NULL,\n  remote_object_id TEXT,\n  collision_key TEXT NOT NULL,\n  display_name TEXT NOT NULL,\n  portable_path TEXT,\n  state TEXT NOT NULL CHECK(state IN ('open', 'resolved')),\n  resolution TEXT CHECK(resolution IN ('merge', 'rename_local', 'keep_local')),\n  created_at TEXT NOT NULL,\n  updated_at TEXT NOT NULL,\n  resolved_at TEXT,\n  UNIQUE(server_profile_id, dataset_id, domain, local_object_id),\n  CHECK(\n    (state = 'open' AND resolution IS NULL AND resolved_at IS NULL)\n    OR (state = 'resolved' AND resolution IS NOT NULL AND resolved_at IS NOT NULL)\n  )\n)",
            "CREATE TABLE notes_organization_heads(\n  server_profile_id TEXT NOT NULL,\n  dataset_id TEXT NOT NULL,\n  domain TEXT NOT NULL CHECK(domain IN (\n    'notes.keyword', 'notes.keyword_link',\n    'notes.keyword_collection', 'notes.keyword_collection_link',\n    'notes.folder', 'notes.folder_link'\n  )),\n  object_id TEXT NOT NULL,\n  operation TEXT NOT NULL CHECK(operation IN ('upsert', 'tombstone')),\n  schema_version INTEGER NOT NULL CHECK(schema_version = 1),\n  encryption_policy TEXT NOT NULL CHECK(encryption_policy = 'server_trusted_v1'),\n  payload_json TEXT NOT NULL,\n  payload_hash TEXT NOT NULL CHECK(\n    length(payload_hash) = 64 AND payload_hash = lower(payload_hash)\n    AND payload_hash NOT GLOB '*[^0-9a-f]*'\n  ),\n  object_revision INTEGER NOT NULL CHECK(object_revision >= 1),\n  object_hash TEXT NOT NULL CHECK(\n    length(object_hash) = 64 AND object_hash = lower(object_hash)\n    AND object_hash NOT GLOB '*[^0-9a-f]*'\n  ),\n  server_cursor TEXT NOT NULL,\n  deleted INTEGER NOT NULL CHECK(deleted IN (0, 1)),\n  apply_state TEXT NOT NULL CHECK(apply_state IN ('pending', 'applied', 'blocked')),\n  applied_at TEXT,\n  updated_at TEXT NOT NULL,\n  PRIMARY KEY(server_profile_id, dataset_id, domain, object_id),\n  CHECK(\n    (operation = 'upsert' AND deleted = 0)\n    OR (operation = 'tombstone' AND deleted = 1)\n  ),\n  CHECK(\n    (apply_state = 'applied' AND applied_at IS NOT NULL)\n    OR (apply_state <> 'applied' AND applied_at IS NULL)\n  )\n)",
            "CREATE TABLE notes_organization_sync_checkpoints(\n  server_profile_id TEXT NOT NULL,\n  dataset_id TEXT NOT NULL,\n  local_state TEXT NOT NULL CHECK(local_state IN (\n    'local_only', 'initializing', 'pulling', 'adoption_review', 'ready', 'failed'\n  )),\n  server_state TEXT NOT NULL CHECK(server_state IN (\n    'unknown', 'absent', 'initializing', 'ready', 'failed', 'incompatible'\n  )),\n  bootstrap_id TEXT,\n  captured_count INTEGER NOT NULL DEFAULT 0 CHECK(captured_count >= 0),\n  expected_count INTEGER NOT NULL DEFAULT 0 CHECK(expected_count >= 0),\n  error_code TEXT,\n  pull_cursor TEXT,\n  inventory_phase TEXT NOT NULL DEFAULT 'not_started' CHECK(inventory_phase IN (\n    'not_started', 'resources', 'links', 'tombstones', 'complete'\n  )),\n  last_inventory_key TEXT,\n  updated_at TEXT NOT NULL,\n  PRIMARY KEY(server_profile_id, dataset_id),\n  CHECK(captured_count <= expected_count),\n  CHECK(\n    local_state <> 'ready'\n    OR (server_state = 'ready' AND inventory_phase = 'complete' AND error_code IS NULL)\n  )\n)",
            "CREATE TABLE notes_organization_sync_intents(\n  intent_id TEXT PRIMARY KEY,\n  intent_sequence INTEGER NOT NULL,\n  predecessor_intent_id TEXT REFERENCES notes_organization_sync_intents(intent_id),\n  server_profile_id TEXT NOT NULL,\n  dataset_id TEXT NOT NULL,\n  domain TEXT NOT NULL CHECK(domain IN (\n    'notes.keyword', 'notes.keyword_link',\n    'notes.keyword_collection', 'notes.keyword_collection_link',\n    'notes.folder', 'notes.folder_link'\n  )),\n  object_id TEXT NOT NULL,\n  operation TEXT NOT NULL CHECK(operation IN ('upsert', 'tombstone')),\n  schema_version INTEGER NOT NULL CHECK(schema_version = 1),\n  encryption_policy TEXT NOT NULL CHECK(encryption_policy = 'server_trusted_v1'),\n  payload_json TEXT NOT NULL,\n  payload_hash TEXT NOT NULL CHECK(\n    length(payload_hash) = 64 AND payload_hash = lower(payload_hash)\n    AND payload_hash NOT GLOB '*[^0-9a-f]*'\n  ),\n  routing_metadata_json TEXT NOT NULL DEFAULT '{}',\n  base_server_cursor TEXT,\n  base_object_revision INTEGER,\n  base_object_hash TEXT,\n  dependency_refs_json TEXT NOT NULL DEFAULT '[]',\n  source_version INTEGER NOT NULL CHECK(source_version >= 1),\n  created_at TEXT NOT NULL,\n  outbox_client_envelope_id TEXT,\n  copied_at TEXT,\n  acknowledged_at TEXT,\n  CHECK(\n    (base_server_cursor IS NULL) = (base_object_revision IS NULL)\n    AND (base_object_revision IS NULL) = (base_object_hash IS NULL)\n  ),\n  CHECK(outbox_client_envelope_id IS NULL OR outbox_client_envelope_id = intent_id),\n  UNIQUE(server_profile_id, dataset_id, intent_sequence),\n  UNIQUE(server_profile_id, dataset_id, domain, object_id, source_version, operation)\n)",
            "CREATE TABLE persona_visual_assets (\n    id INTEGER PRIMARY KEY AUTOINCREMENT,\n    pack_id INTEGER NOT NULL REFERENCES persona_visual_packs(id),\n    pack_version_id INTEGER NOT NULL,\n    asset_key TEXT NOT NULL CHECK(asset_key <> ''),\n    role TEXT NOT NULL CHECK(role <> ''),\n    storage_relpath TEXT NOT NULL\n        CHECK(storage_relpath <> ''\n              AND substr(storage_relpath, 1, 1) <> '/'\n              AND instr(storage_relpath, char(92)) = 0\n              AND instr(storage_relpath, ':') = 0\n              AND storage_relpath <> '..'\n              AND storage_relpath NOT LIKE '../%'\n              AND storage_relpath NOT LIKE '%/../%'\n              AND storage_relpath NOT LIKE '%/..'),\n    mime_type TEXT NOT NULL CHECK(mime_type <> ''),\n    bytes INTEGER NOT NULL CHECK(bytes > 0),\n    sha256 TEXT NOT NULL\n        CHECK(length(sha256) = 64 AND sha256 NOT GLOB '*[^0-9a-f]*'),\n    width INTEGER NOT NULL CHECK(width > 0),\n    height INTEGER NOT NULL CHECK(height > 0),\n    frame_count INTEGER CHECK(frame_count IS NULL OR frame_count > 0),\n    duration_ms INTEGER CHECK(duration_ms IS NULL OR duration_ms > 0),\n    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n    FOREIGN KEY(pack_id, pack_version_id)\n        REFERENCES persona_visual_pack_versions(pack_id, id)\n)",
            "CREATE TABLE persona_visual_bindings (\n    id INTEGER PRIMARY KEY AUTOINCREMENT,\n    persona_id TEXT NOT NULL CHECK(persona_id <> ''),\n    persona_revision INTEGER NOT NULL CHECK(persona_revision >= 0),\n    pack_id INTEGER NOT NULL REFERENCES persona_visual_packs(id),\n    active_version_id INTEGER NOT NULL,\n    status TEXT NOT NULL DEFAULT 'active'\n        CHECK(status IN ('active', 'archived', 'deleted')),\n    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n    version INTEGER NOT NULL DEFAULT 1 CHECK(version > 0),\n    FOREIGN KEY(pack_id, active_version_id)\n        REFERENCES persona_visual_pack_versions(pack_id, id)\n)",
            "CREATE TABLE persona_visual_pack_versions (\n    id INTEGER PRIMARY KEY AUTOINCREMENT,\n    pack_id INTEGER NOT NULL REFERENCES persona_visual_packs(id),\n    version_number INTEGER NOT NULL CHECK(version_number > 0),\n    renderer_type TEXT NOT NULL CHECK(renderer_type <> ''),\n    manifest_version INTEGER NOT NULL CHECK(manifest_version > 0),\n    manifest_json TEXT NOT NULL,\n    manifest_sha256 TEXT NOT NULL\n        CHECK(length(manifest_sha256) = 64\n              AND manifest_sha256 NOT GLOB '*[^0-9a-f]*'),\n    storage_relpath TEXT NOT NULL\n        CHECK(storage_relpath <> ''\n              AND substr(storage_relpath, 1, 1) <> '/'\n              AND instr(storage_relpath, char(92)) = 0\n              AND instr(storage_relpath, ':') = 0\n              AND storage_relpath <> '..'\n              AND storage_relpath NOT LIKE '../%'\n              AND storage_relpath NOT LIKE '%/../%'\n              AND storage_relpath NOT LIKE '%/..'),\n    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n    UNIQUE(pack_id, version_number),\n    UNIQUE(pack_id, id)\n)",
            "CREATE TABLE persona_visual_packs (\n    id INTEGER PRIMARY KEY AUTOINCREMENT,\n    title TEXT NOT NULL CHECK(title <> ''),\n    description TEXT NOT NULL DEFAULT '',\n    status TEXT NOT NULL DEFAULT 'active'\n        CHECK(status IN ('active', 'archived', 'deleted')),\n    active_version_id INTEGER,\n    source_kind TEXT NOT NULL DEFAULT 'manual' CHECK(source_kind <> ''),\n    source_context_json TEXT NOT NULL DEFAULT '{}',\n    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n    version INTEGER NOT NULL DEFAULT 1 CHECK(version > 0),\n    FOREIGN KEY(id, active_version_id)\n        REFERENCES persona_visual_pack_versions(pack_id, id)\n)",
            "CREATE TABLE quiz_attempts (\n    id TEXT PRIMARY KEY,\n    quiz_id TEXT NOT NULL REFERENCES quizzes(id) ON DELETE CASCADE,\n    started_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,\n    completed_at TIMESTAMP,\n    score INTEGER,\n    total_possible INTEGER NOT NULL DEFAULT 0,\n    time_spent_seconds INTEGER,\n    questions_snapshot TEXT,\n    answers TEXT,\n    client_id TEXT NOT NULL DEFAULT 'unknown'\n)",
            "CREATE TABLE quiz_questions (\n    id TEXT PRIMARY KEY,\n    quiz_id TEXT NOT NULL REFERENCES quizzes(id) ON DELETE CASCADE,\n    question_type TEXT NOT NULL,\n    question_text TEXT NOT NULL,\n    options TEXT,\n    correct_answer TEXT,\n    explanation TEXT,\n    hint TEXT,\n    hint_penalty_points INTEGER NOT NULL DEFAULT 0,\n    source_citations_json TEXT,\n    points INTEGER NOT NULL DEFAULT 1,\n    order_index INTEGER NOT NULL DEFAULT 0,\n    tags_json TEXT,\n    deleted INTEGER NOT NULL DEFAULT 0,\n    client_id TEXT NOT NULL DEFAULT 'unknown',\n    version INTEGER NOT NULL DEFAULT 1,\n    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,\n    last_modified TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP\n)",
            "CREATE TABLE quizzes (\n    id TEXT PRIMARY KEY,\n    name TEXT NOT NULL,\n    description TEXT,\n    workspace_id TEXT,\n    total_questions INTEGER NOT NULL DEFAULT 0,\n    time_limit_seconds INTEGER,\n    passing_score INTEGER,\n    deleted INTEGER NOT NULL DEFAULT 0,\n    client_id TEXT NOT NULL DEFAULT 'unknown',\n    version INTEGER NOT NULL DEFAULT 1,\n    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,\n    last_modified TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP\n)",
            "CREATE TABLE rag_answer_attempt_payloads(\n  profile_id TEXT NOT NULL,\n  payload_id TEXT NOT NULL\n    CHECK(length(CAST(payload_id AS BLOB)) BETWEEN 1 AND 256),\n  trace_id TEXT NOT NULL,\n  attempt_id TEXT NOT NULL\n    CHECK(length(CAST(attempt_id AS BLOB)) BETWEEN 1 AND 256),\n  redaction_state TEXT NOT NULL\n    CHECK(redaction_state IN ('available','purged')),\n  retention_class TEXT NOT NULL CHECK(length(retention_class) BETWEEN 1 AND 256),\n  answer_body TEXT\n    CHECK(answer_body IS NULL OR length(CAST(answer_body AS BLOB)) <= 1048576),\n  body_integrity_hmac TEXT\n    CHECK(body_integrity_hmac IS NULL OR length(CAST(body_integrity_hmac AS BLOB)) BETWEEN 1 AND 256),\n  created_at TEXT NOT NULL,\n  retain_until TEXT,\n  purged_at TEXT,\n  PRIMARY KEY(profile_id, payload_id),\n  UNIQUE(profile_id, trace_id, attempt_id),\n  FOREIGN KEY(profile_id, trace_id)\n    REFERENCES rag_citation_traces(profile_id, trace_id) ON DELETE CASCADE,\n  CHECK(\n    (\n      redaction_state = 'available'\n      AND answer_body IS NOT NULL\n      AND body_integrity_hmac IS NOT NULL\n      AND purged_at IS NULL\n    )\n    OR (\n      redaction_state = 'purged'\n      AND answer_body IS NULL\n      AND body_integrity_hmac IS NULL\n      AND purged_at IS NOT NULL\n    )\n  )\n)",
            "CREATE TABLE rag_artifact_owner_leases(\n  profile_id TEXT NOT NULL,\n  artifact_store_id TEXT NOT NULL\n    CHECK(length(CAST(artifact_store_id AS BLOB)) BETWEEN 1 AND 256),\n  artifact_id TEXT NOT NULL\n    CHECK(length(CAST(artifact_id AS BLOB)) BETWEEN 1 AND 256),\n  artifact_revision INTEGER NOT NULL CHECK(artifact_revision >= 0),\n  trace_id TEXT NOT NULL,\n  lease_id TEXT UNIQUE NOT NULL\n    CHECK(length(CAST(lease_id AS BLOB)) BETWEEN 1 AND 256),\n  state TEXT NOT NULL\n    CHECK(state IN ('link_pending','live','unlink_pending','released')),\n  created_at TEXT NOT NULL,\n  updated_at TEXT NOT NULL,\n  retain_until TEXT,\n  PRIMARY KEY(profile_id, artifact_store_id, artifact_id, artifact_revision, trace_id),\n  FOREIGN KEY(profile_id, trace_id)\n    REFERENCES rag_citation_traces(profile_id, trace_id) ON DELETE RESTRICT\n)",
            "CREATE TABLE rag_artifact_owner_operations(\n  profile_id TEXT NOT NULL,\n  operation_id TEXT NOT NULL\n    CHECK(length(CAST(operation_id AS BLOB)) BETWEEN 1 AND 256),\n  artifact_store_id TEXT NOT NULL,\n  artifact_id TEXT NOT NULL,\n  artifact_revision INTEGER NOT NULL CHECK(artifact_revision >= 0),\n  trace_id TEXT NOT NULL,\n  operation_kind TEXT NOT NULL CHECK(operation_kind IN ('link','unlink')),\n  state TEXT NOT NULL CHECK(state IN ('pending','applied','acknowledged')),\n  created_at TEXT NOT NULL,\n  updated_at TEXT NOT NULL,\n  PRIMARY KEY(profile_id, operation_id),\n  UNIQUE(\n    profile_id,\n    artifact_store_id,\n    artifact_id,\n    artifact_revision,\n    trace_id,\n    operation_kind\n  ),\n  FOREIGN KEY(profile_id, artifact_store_id, artifact_id, artifact_revision, trace_id)\n    REFERENCES rag_artifact_owner_leases(\n      profile_id,\n      artifact_store_id,\n      artifact_id,\n      artifact_revision,\n      trace_id\n    ) ON DELETE RESTRICT\n)",
            "CREATE TABLE rag_citation_traces(\n  profile_id TEXT NOT NULL\n    CHECK(length(CAST(profile_id AS BLOB)) BETWEEN 1 AND 256),\n  trace_id TEXT NOT NULL\n    CHECK(length(CAST(trace_id AS BLOB)) BETWEEN 1 AND 256),\n  schema_version INTEGER NOT NULL CHECK(schema_version = 1),\n  request_id TEXT NOT NULL\n    CHECK(length(CAST(request_id AS BLOB)) BETWEEN 1 AND 256),\n  generation_id TEXT NOT NULL\n    CHECK(length(CAST(generation_id AS BLOB)) BETWEEN 1 AND 256),\n  origin_scope_id TEXT NOT NULL\n    CHECK(length(CAST(origin_scope_id AS BLOB)) BETWEEN 1 AND 256),\n  origin TEXT NOT NULL\n    CHECK(origin IN ('local','server','imported','legacy_inferred')),\n  lifecycle TEXT NOT NULL CHECK(lifecycle = 'sealed'),\n  completeness_at_seal TEXT NOT NULL\n    CHECK(completeness_at_seal IN ('complete','partial','redacted','unavailable')),\n  selected_attempt_id TEXT NOT NULL\n    CHECK(length(CAST(selected_attempt_id AS BLOB)) BETWEEN 1 AND 256),\n  policy_version TEXT NOT NULL\n    CHECK(length(CAST(policy_version AS BLOB)) BETWEEN 1 AND 256),\n  aggregate_json TEXT NOT NULL\n    CHECK(length(CAST(aggregate_json AS BLOB)) <= 262144),\n  visibility_state TEXT NOT NULL\n    CHECK(visibility_state IN ('migrating','active')),\n  created_at TEXT NOT NULL,\n  sealed_at TEXT NOT NULL,\n  connection_authority_id TEXT\n    CHECK(connection_authority_id IS NULL OR length(CAST(connection_authority_id AS BLOB)) BETWEEN 1 AND 256),\n  tenant_id TEXT\n    CHECK(tenant_id IS NULL OR length(CAST(tenant_id AS BLOB)) BETWEEN 1 AND 256),\n  server_trace_id TEXT\n    CHECK(server_trace_id IS NULL OR length(CAST(server_trace_id AS BLOB)) BETWEEN 1 AND 256),\n  wire_schema_version TEXT\n    CHECK(wire_schema_version IS NULL OR length(CAST(wire_schema_version AS BLOB)) BETWEEN 1 AND 256),\n  import_package_fingerprint TEXT\n    CHECK(import_package_fingerprint IS NULL OR length(CAST(import_package_fingerprint AS BLOB)) BETWEEN 1 AND 256),\n  external_trace_id TEXT\n    CHECK(external_trace_id IS NULL OR length(CAST(external_trace_id AS BLOB)) BETWEEN 1 AND 256),\n  legacy_conversation_id TEXT\n    CHECK(legacy_conversation_id IS NULL OR length(CAST(legacy_conversation_id AS BLOB)) BETWEEN 1 AND 256),\n  legacy_message_id TEXT\n    CHECK(legacy_message_id IS NULL OR length(CAST(legacy_message_id AS BLOB)) BETWEEN 1 AND 256),\n  PRIMARY KEY(profile_id, trace_id),\n  CHECK(\n    (\n      origin = 'local'\n      AND origin_scope_id = profile_id\n      AND connection_authority_id IS NULL\n      AND tenant_id IS NULL\n      AND server_trace_id IS NULL\n      AND wire_schema_version IS NULL\n      AND import_package_fingerprint IS NULL\n      AND external_trace_id IS NULL\n      AND legacy_conversation_id IS NULL\n      AND legacy_message_id IS NULL\n    )\n    OR (\n      origin = 'server'\n      AND connection_authority_id IS NOT NULL\n      AND server_trace_id IS NOT NULL\n      AND wire_schema_version IS NOT NULL\n      AND origin_scope_id = COALESCE(tenant_id, 'authority-root')\n      AND import_package_fingerprint IS NULL\n      AND external_trace_id IS NULL\n      AND legacy_conversation_id IS NULL\n      AND legacy_message_id IS NULL\n    )\n    OR (\n      origin = 'imported'\n      AND origin_scope_id = import_package_fingerprint\n      AND import_package_fingerprint IS NOT NULL\n      AND external_trace_id IS NOT NULL\n      AND connection_authority_id IS NULL\n      AND tenant_id IS NULL\n      AND server_trace_id IS NULL\n      AND wire_schema_version IS NULL\n      AND legacy_conversation_id IS NULL\n      AND legacy_message_id IS NULL\n    )\n    OR (\n      origin = 'legacy_inferred'\n      AND origin_scope_id = profile_id\n      AND legacy_conversation_id IS NOT NULL\n      AND legacy_message_id IS NOT NULL\n      AND connection_authority_id IS NULL\n      AND tenant_id IS NULL\n      AND server_trace_id IS NULL\n      AND wire_schema_version IS NULL\n      AND import_package_fingerprint IS NULL\n      AND external_trace_id IS NULL\n    )\n  )\n)",
            "CREATE TABLE rag_evidence_runs(\n  profile_id TEXT NOT NULL,\n  trace_id TEXT NOT NULL,\n  run_id TEXT NOT NULL\n    CHECK(length(CAST(run_id AS BLOB)) BETWEEN 1 AND 256),\n  run_ordinal INTEGER NOT NULL CHECK(run_ordinal >= 0),\n  stage TEXT NOT NULL CHECK(length(stage) BETWEEN 1 AND 256),\n  redaction_state TEXT NOT NULL\n    CHECK(redaction_state IN ('available','redacted','purged')),\n  run_payload_json TEXT\n    CHECK(run_payload_json IS NULL OR length(CAST(run_payload_json AS BLOB)) <= 4194304),\n  started_at TEXT NOT NULL,\n  ended_at TEXT,\n  purged_at TEXT,\n  PRIMARY KEY(profile_id, trace_id, run_id),\n  UNIQUE(profile_id, trace_id, run_ordinal),\n  FOREIGN KEY(profile_id, trace_id)\n    REFERENCES rag_citation_traces(profile_id, trace_id) ON DELETE CASCADE,\n  CHECK(\n    (redaction_state = 'available' AND run_payload_json IS NOT NULL AND purged_at IS NULL)\n    OR (redaction_state = 'redacted' AND run_payload_json IS NULL)\n    OR (redaction_state = 'purged' AND run_payload_json IS NULL AND purged_at IS NOT NULL)\n  )\n)",
            "CREATE TABLE rag_evidence_snapshots(\n  profile_id TEXT NOT NULL\n    CHECK(length(CAST(profile_id AS BLOB)) BETWEEN 1 AND 256),\n  payload_id TEXT NOT NULL\n    CHECK(length(CAST(payload_id AS BLOB)) BETWEEN 1 AND 256),\n  governance_scope_id TEXT NOT NULL\n    CHECK(length(CAST(governance_scope_id AS BLOB)) BETWEEN 1 AND 256),\n  authority_id TEXT NOT NULL\n    CHECK(length(CAST(authority_id AS BLOB)) BETWEEN 1 AND 256),\n  confidentiality_policy_id TEXT NOT NULL\n    CHECK(length(CAST(confidentiality_policy_id AS BLOB)) BETWEEN 1 AND 256),\n  revocation_scope_id TEXT NOT NULL\n    CHECK(length(CAST(revocation_scope_id AS BLOB)) BETWEEN 1 AND 256),\n  origin_namespace TEXT NOT NULL\n    CHECK(length(CAST(origin_namespace AS BLOB)) BETWEEN 1 AND 256),\n  origin_payload_id TEXT NOT NULL\n    CHECK(length(CAST(origin_payload_id AS BLOB)) BETWEEN 1 AND 256),\n  storage_mode TEXT NOT NULL\n    CHECK(storage_mode IN ('embedded','server_reference','ephemeral','redacted')),\n  redaction_state TEXT NOT NULL\n    CHECK(redaction_state IN ('available','redacted','purged')),\n  retention_class TEXT NOT NULL CHECK(length(retention_class) BETWEEN 1 AND 256),\n  snapshot_text TEXT\n    CHECK(snapshot_text IS NULL OR length(CAST(snapshot_text AS BLOB)) <= 65536),\n  title TEXT,\n  source_identity_json TEXT\n    CHECK(source_identity_json IS NULL OR length(CAST(source_identity_json AS BLOB)) <= 16384),\n  locator_json TEXT\n    CHECK(locator_json IS NULL OR length(CAST(locator_json AS BLOB)) <= 16384),\n  lineage_json TEXT\n    CHECK(lineage_json IS NULL OR length(CAST(lineage_json AS BLOB)) <= 16384),\n  transformations_json TEXT\n    CHECK(transformations_json IS NULL OR length(CAST(transformations_json AS BLOB)) <= 16384),\n  content_hash TEXT\n    CHECK(content_hash IS NULL OR length(CAST(content_hash AS BLOB)) BETWEEN 1 AND 256),\n  comparison_fingerprint TEXT\n    CHECK(comparison_fingerprint IS NULL OR length(CAST(comparison_fingerprint AS BLOB)) BETWEEN 1 AND 256),\n  created_at TEXT NOT NULL,\n  retain_until TEXT,\n  purged_at TEXT,\n  PRIMARY KEY(profile_id, payload_id),\n  CHECK(\n    (redaction_state = 'available' AND purged_at IS NULL)\n    OR (redaction_state = 'redacted')\n    OR (\n      redaction_state = 'purged'\n      AND snapshot_text IS NULL\n      AND title IS NULL\n      AND source_identity_json IS NULL\n      AND locator_json IS NULL\n      AND lineage_json IS NULL\n      AND transformations_json IS NULL\n      AND content_hash IS NULL\n      AND comparison_fingerprint IS NULL\n      AND purged_at IS NOT NULL\n    )\n  )\n)",
            "CREATE TABLE rag_identity_context(\n  context_name TEXT PRIMARY KEY NOT NULL CHECK(context_name = 'default'),\n  profile_id TEXT UNIQUE NOT NULL\n    CHECK(length(CAST(profile_id AS BLOB)) BETWEEN 1 AND 256),\n  local_authority_id TEXT UNIQUE NOT NULL\n    CHECK(length(CAST(local_authority_id AS BLOB)) BETWEEN 1 AND 256),\n  fingerprint_key_id TEXT UNIQUE NOT NULL\n    CHECK(length(CAST(fingerprint_key_id AS BLOB)) BETWEEN 1 AND 256),\n  created_at TEXT NOT NULL\n)",
            "CREATE TABLE rag_legacy_migration_journal(\n  profile_id TEXT NOT NULL\n    CHECK(length(CAST(profile_id AS BLOB)) BETWEEN 1 AND 256),\n  conversation_id TEXT NOT NULL,\n  source_fingerprint TEXT NOT NULL\n    CHECK(length(CAST(source_fingerprint AS BLOB)) BETWEEN 1 AND 256),\n  state TEXT NOT NULL\n    CHECK(state IN ('pending','running','complete','failed','diverged')),\n  attempt_count INTEGER NOT NULL CHECK(attempt_count >= 0),\n  started_at TEXT NOT NULL,\n  updated_at TEXT NOT NULL,\n  next_message_cursor TEXT\n    CHECK(next_message_cursor IS NULL OR length(CAST(next_message_cursor AS BLOB)) BETWEEN 1 AND 256),\n  error_code TEXT CHECK(error_code IS NULL OR length(error_code) <= 256),\n  completed_at TEXT,\n  PRIMARY KEY(profile_id, conversation_id),\n  FOREIGN KEY(conversation_id) REFERENCES conversations(id) ON DELETE CASCADE\n)",
            "CREATE TABLE rag_message_trace_owners(\n  profile_id TEXT NOT NULL,\n  message_id TEXT NOT NULL,\n  message_revision INTEGER NOT NULL CHECK(message_revision >= 0),\n  trace_id TEXT NOT NULL,\n  state TEXT NOT NULL CHECK(state IN ('active','body_mismatch','deleted')),\n  body_fingerprint TEXT NOT NULL\n    CHECK(length(CAST(body_fingerprint AS BLOB)) BETWEEN 1 AND 256),\n  idempotency_key TEXT NOT NULL\n    CHECK(length(CAST(idempotency_key AS BLOB)) BETWEEN 1 AND 256),\n  created_at TEXT NOT NULL,\n  updated_at TEXT NOT NULL,\n  PRIMARY KEY(profile_id, message_id, message_revision, trace_id),\n  UNIQUE(profile_id, idempotency_key),\n  FOREIGN KEY(message_id) REFERENCES messages(id) ON DELETE CASCADE,\n  FOREIGN KEY(profile_id, trace_id)\n    REFERENCES rag_citation_traces(profile_id, trace_id) ON DELETE RESTRICT\n)",
            "CREATE TABLE rag_payload_tombstones(\n  profile_id TEXT NOT NULL\n    CHECK(length(CAST(profile_id AS BLOB)) BETWEEN 1 AND 256),\n  origin_namespace TEXT NOT NULL\n    CHECK(length(CAST(origin_namespace AS BLOB)) BETWEEN 1 AND 256),\n  origin_payload_id TEXT NOT NULL\n    CHECK(length(CAST(origin_payload_id AS BLOB)) BETWEEN 1 AND 256),\n  revocation_scope_id TEXT NOT NULL\n    CHECK(length(CAST(revocation_scope_id AS BLOB)) BETWEEN 1 AND 256),\n  reason_code TEXT NOT NULL CHECK(length(reason_code) BETWEEN 1 AND 256),\n  policy_version TEXT NOT NULL\n    CHECK(length(CAST(policy_version AS BLOB)) BETWEEN 1 AND 256),\n  revoked_at TEXT NOT NULL,\n  retain_until TEXT NOT NULL,\n  PRIMARY KEY(profile_id, origin_namespace, origin_payload_id)\n)",
            "CREATE TABLE rag_source_observations(\n  profile_id TEXT NOT NULL,\n  trace_id TEXT NOT NULL,\n  prompt_set_id TEXT NOT NULL\n    CHECK(length(CAST(prompt_set_id AS BLOB)) BETWEEN 1 AND 256),\n  evidence_ordinal INTEGER NOT NULL CHECK(evidence_ordinal >= 0),\n  snapshot_payload_id TEXT NOT NULL,\n  resolver_kind TEXT NOT NULL\n    CHECK(length(CAST(resolver_kind AS BLOB)) BETWEEN 1 AND 256),\n  resolver_version TEXT NOT NULL\n    CHECK(length(CAST(resolver_version AS BLOB)) BETWEEN 1 AND 256),\n  availability TEXT NOT NULL CHECK(length(availability) BETWEEN 1 AND 256),\n  permission_state TEXT NOT NULL CHECK(length(permission_state) BETWEEN 1 AND 256),\n  content_state TEXT NOT NULL CHECK(length(content_state) BETWEEN 1 AND 256),\n  location_state TEXT NOT NULL CHECK(length(location_state) BETWEEN 1 AND 256),\n  capabilities_json TEXT NOT NULL\n    CHECK(length(CAST(capabilities_json AS BLOB)) <= 8192),\n  request_nonce TEXT NOT NULL\n    CHECK(length(CAST(request_nonce AS BLOB)) BETWEEN 1 AND 256),\n  observed_at TEXT NOT NULL,\n  error_code TEXT CHECK(error_code IS NULL OR length(error_code) <= 256),\n  PRIMARY KEY(\n    profile_id,\n    trace_id,\n    prompt_set_id,\n    evidence_ordinal,\n    snapshot_payload_id,\n    resolver_kind,\n    resolver_version\n  ),\n  FOREIGN KEY(profile_id, trace_id)\n    REFERENCES rag_citation_traces(profile_id, trace_id) ON DELETE CASCADE,\n  FOREIGN KEY(profile_id, snapshot_payload_id)\n    REFERENCES rag_evidence_snapshots(profile_id, payload_id) ON DELETE CASCADE\n)",
            "CREATE TABLE rag_trace_evidence_refs(\n  profile_id TEXT NOT NULL,\n  trace_id TEXT NOT NULL,\n  prompt_set_id TEXT NOT NULL\n    CHECK(length(CAST(prompt_set_id AS BLOB)) BETWEEN 1 AND 256),\n  evidence_ordinal INTEGER NOT NULL CHECK(evidence_ordinal >= 0),\n  run_id TEXT NOT NULL,\n  snapshot_payload_id TEXT NOT NULL,\n  marker_ordinal INTEGER NOT NULL CHECK(marker_ordinal >= 0),\n  storage_mode TEXT NOT NULL\n    CHECK(storage_mode IN ('embedded','server_reference','ephemeral','redacted')),\n  PRIMARY KEY(profile_id, trace_id, prompt_set_id, evidence_ordinal),\n  UNIQUE(profile_id, trace_id, prompt_set_id, marker_ordinal),\n  FOREIGN KEY(profile_id, trace_id)\n    REFERENCES rag_citation_traces(profile_id, trace_id) ON DELETE CASCADE,\n  FOREIGN KEY(profile_id, trace_id, run_id)\n    REFERENCES rag_evidence_runs(profile_id, trace_id, run_id) ON DELETE CASCADE,\n  FOREIGN KEY(profile_id, snapshot_payload_id)\n    REFERENCES rag_evidence_snapshots(profile_id, payload_id) ON DELETE RESTRICT\n)",
            "CREATE TABLE research_quick_note_owner_proofs(\n  note_id     TEXT PRIMARY KEY NOT NULL\n              REFERENCES notes(id) ON DELETE CASCADE ON UPDATE CASCADE,\n  owner_proof TEXT NOT NULL CHECK (\n      length(owner_proof) = 64\n      AND owner_proof = lower(owner_proof)\n      AND owner_proof NOT GLOB '*[^0-9a-f]*'\n  ),\n  created_at  DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP\n)",
            "CREATE TABLE review_history (\n    id TEXT PRIMARY KEY,\n    flashcard_id TEXT REFERENCES flashcards(id) ON DELETE CASCADE,\n    reviewed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,\n    rating INTEGER NOT NULL,  -- 0-5 (Again, Hard, Good, Easy, etc.)\n    time_taken INTEGER,       -- Seconds to answer\n    interval_before INTEGER,  -- Previous interval\n    interval_after INTEGER,   -- New interval\n    ease_before REAL,\n    ease_after REAL\n)",
            "CREATE TABLE sqlite_sequence(name,seq)",
            "CREATE TABLE study_sessions (\n    id TEXT PRIMARY KEY,\n    entity_type TEXT NOT NULL,  -- topic, flashcard_deck, mindmap\n    entity_id TEXT NOT NULL,\n    started_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,\n    ended_at TIMESTAMP,\n    duration INTEGER,  -- Seconds\n    cards_reviewed INTEGER DEFAULT 0,\n    topics_completed INTEGER DEFAULT 0,\n    metadata TEXT     -- JSON for session details\n)",
            "CREATE TABLE sync_conflicts(\n  id INTEGER PRIMARY KEY AUTOINCREMENT,\n  session_id TEXT NOT NULL REFERENCES sync_sessions(session_id),\n  note_id TEXT REFERENCES notes(id),\n  file_path TEXT NOT NULL,\n  conflict_type TEXT NOT NULL CHECK(conflict_type IN ('both_changed', 'deleted_on_disk', 'deleted_in_db')),\n  db_content_hash TEXT,\n  disk_content_hash TEXT,\n  db_modified_time DATETIME,\n  disk_modified_time REAL,\n  resolution TEXT CHECK(resolution IN ('use_db', 'use_disk', 'merge', 'skip', NULL)),\n  resolved_at DATETIME,\n  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP\n, losing_side TEXT, losing_content TEXT, preserved_file_path TEXT)",
            "CREATE TABLE sync_log(\n  change_id   INTEGER  PRIMARY KEY AUTOINCREMENT,\n  entity      TEXT     NOT NULL,\n  entity_id   TEXT     NOT NULL,\n  operation   TEXT     NOT NULL CHECK(operation IN('create','update','delete')),\n  timestamp   DATETIME NOT NULL,\n  client_id   TEXT     NOT NULL,\n  version     INTEGER  NOT NULL,\n  payload     TEXT     NOT NULL          /* JSON blob */\n)",
            "CREATE TABLE sync_sessions(\n  id INTEGER PRIMARY KEY AUTOINCREMENT,\n  session_id TEXT UNIQUE NOT NULL,  -- UUID for the sync session\n  sync_root_folder TEXT NOT NULL,\n  sync_direction TEXT NOT NULL CHECK(sync_direction IN ('disk_to_db', 'db_to_disk', 'bidirectional')),\n  conflict_resolution TEXT NOT NULL CHECK(conflict_resolution IN ('ask', 'disk_wins', 'db_wins', 'newer_wins')),\n  started_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  completed_at DATETIME,\n  status TEXT NOT NULL CHECK(status IN ('running', 'completed', 'failed', 'cancelled')),\n  total_files INTEGER DEFAULT 0,\n  processed_files INTEGER DEFAULT 0,\n  conflicts_found INTEGER DEFAULT 0,\n  errors_count INTEGER DEFAULT 0,\n  client_id TEXT NOT NULL,\n  summary TEXT  -- JSON summary of the sync operation\n)",
            "CREATE TABLE topics (\n    id TEXT PRIMARY KEY,\n    path_id TEXT REFERENCES learning_paths(id) ON DELETE CASCADE,\n    parent_id TEXT REFERENCES topics(id) ON DELETE CASCADE,\n    title TEXT NOT NULL,\n    content TEXT,\n    topic_order INTEGER DEFAULT 0,\n    status TEXT DEFAULT 'not_started',  -- not_started, in_progress, completed\n    progress REAL DEFAULT 0.0,  -- 0.0 to 1.0\n    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,\n    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,\n    created_by TEXT NOT NULL,\n    last_modified_by TEXT NOT NULL,\n    version INTEGER DEFAULT 1,\n    is_deleted INTEGER DEFAULT 0,\n    metadata TEXT     -- JSON for additional data\n)",
            "CREATE VIRTUAL TABLE topics_fts USING fts5(\n    title, content, content=topics, content_rowid=rowid\n)",
            "CREATE TABLE 'topics_fts_config'(k PRIMARY KEY, v) WITHOUT ROWID",
            "CREATE TABLE 'topics_fts_data'(id INTEGER PRIMARY KEY, block BLOB)",
            "CREATE TABLE 'topics_fts_docsize'(id INTEGER PRIMARY KEY, sz BLOB)",
            "CREATE TABLE 'topics_fts_idx'(segid, term, pgno, PRIMARY KEY(segid, term)) WITHOUT ROWID",
            "CREATE TABLE transcript_annotations (\n    annotation_id TEXT PRIMARY KEY,\n    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,\n    row_key TEXT NOT NULL,\n    message_id TEXT,\n    quote_text TEXT NOT NULL,\n    comment TEXT NOT NULL,\n    created_at TEXT NOT NULL,\n    updated_at TEXT NOT NULL,\n    deleted BOOLEAN NOT NULL DEFAULT 0\n)",
            "CREATE TABLE visual_identity_assets (\n    id INTEGER PRIMARY KEY AUTOINCREMENT,\n    owner_user_id INTEGER NOT NULL,\n    pack_id INTEGER REFERENCES visual_identity_packs(id),\n    pack_version_id INTEGER NOT NULL REFERENCES visual_identity_pack_versions(id),\n    expression_key TEXT NOT NULL,\n    original_expression_key TEXT NOT NULL DEFAULT '',\n    display_label TEXT NOT NULL DEFAULT '',\n    source_filename TEXT NOT NULL,\n    storage_relpath TEXT NOT NULL,\n    content_type TEXT NOT NULL,\n    bytes INTEGER NOT NULL CHECK(bytes > 0),\n    sha256 TEXT NOT NULL,\n    width INTEGER NOT NULL CHECK(width > 0),\n    height INTEGER NOT NULL CHECK(height > 0),\n    source_context_json TEXT NOT NULL DEFAULT '{}',\n    is_animated INTEGER NOT NULL DEFAULT 0 CHECK(is_animated IN (0, 1)),\n    frame_count INTEGER,\n    duration_ms INTEGER,\n    preview_relpath TEXT,\n    deleted INTEGER NOT NULL DEFAULT 0 CHECK(deleted IN (0, 1)),\n    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP\n)",
            "CREATE TABLE visual_identity_bindings (\n    id INTEGER PRIMARY KEY AUTOINCREMENT,\n    owner_user_id INTEGER NOT NULL,\n    actor_kind TEXT NOT NULL CHECK(actor_kind IN ('character', 'persona')),\n    actor_id TEXT NOT NULL,\n    pack_id INTEGER NOT NULL REFERENCES visual_identity_packs(id),\n    active_version_id INTEGER NOT NULL REFERENCES visual_identity_pack_versions(id),\n    status TEXT NOT NULL DEFAULT 'active' CHECK(status IN ('active', 'deleted')),\n    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n    version INTEGER NOT NULL DEFAULT 1\n)",
            "CREATE TABLE visual_identity_pack_versions (\n    id INTEGER PRIMARY KEY AUTOINCREMENT,\n    pack_id INTEGER NOT NULL REFERENCES visual_identity_packs(id),\n    owner_user_id INTEGER NOT NULL,\n    version_number INTEGER NOT NULL,\n    default_expression_key TEXT NOT NULL DEFAULT 'neutral',\n    manifest_json TEXT NOT NULL,\n    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n    UNIQUE(pack_id, version_number)\n)",
            "CREATE TABLE visual_identity_packs (\n    id INTEGER PRIMARY KEY AUTOINCREMENT,\n    owner_user_id INTEGER NOT NULL,\n    title TEXT NOT NULL,\n    description TEXT NOT NULL DEFAULT '',\n    status TEXT NOT NULL DEFAULT 'active'\n        CHECK(status IN ('active', 'archived', 'deleted')),\n    active_version_id INTEGER REFERENCES visual_identity_pack_versions(id),\n    default_expression_key TEXT NOT NULL DEFAULT 'neutral',\n    source_kind TEXT NOT NULL DEFAULT 'manual',\n    source_context_json TEXT NOT NULL DEFAULT '{}',\n    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n    version INTEGER NOT NULL DEFAULT 1\n)",
            "CREATE TABLE world_book_entries(\n  id              INTEGER  PRIMARY KEY AUTOINCREMENT,\n  world_book_id   INTEGER  NOT NULL REFERENCES world_books(id) ON DELETE CASCADE,\n  keys            TEXT     NOT NULL, -- JSON array of keywords\n  content         TEXT     NOT NULL,\n  enabled         BOOLEAN  DEFAULT 1,\n  position        TEXT     DEFAULT 'before_char', -- before_char, after_char, at_start, at_end\n  insertion_order INTEGER  DEFAULT 0,\n  priority        INTEGER  DEFAULT 0,\n  selective       BOOLEAN  DEFAULT 0,\n  secondary_keys  TEXT,    -- JSON array of secondary keywords\n  case_sensitive  BOOLEAN  DEFAULT 0,\n  regex           BOOLEAN  DEFAULT 0,\n  extensions      TEXT,    -- JSON for future extensibility\n  created_at      DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  last_modified   DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP\n)",
            "CREATE VIRTUAL TABLE world_book_entries_fts\nUSING fts5(\n  keys, content,\n  content='world_book_entries',\n  content_rowid='id'\n)",
            "CREATE TABLE 'world_book_entries_fts_config'(k PRIMARY KEY, v) WITHOUT ROWID",
            "CREATE TABLE 'world_book_entries_fts_data'(id INTEGER PRIMARY KEY, block BLOB)",
            "CREATE TABLE 'world_book_entries_fts_docsize'(id INTEGER PRIMARY KEY, sz BLOB)",
            "CREATE TABLE 'world_book_entries_fts_idx'(segid, term, pgno, PRIMARY KEY(segid, term)) WITHOUT ROWID",
            "CREATE TABLE world_books(\n  id              INTEGER  PRIMARY KEY AUTOINCREMENT,\n  name            TEXT     UNIQUE NOT NULL,\n  description     TEXT,\n  scan_depth      INTEGER  DEFAULT 3,\n  token_budget    INTEGER  DEFAULT 500,\n  recursive_scanning BOOLEAN DEFAULT 0,\n  enabled         BOOLEAN  NOT NULL DEFAULT 1,\n  created_at      DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  last_modified   DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  deleted         BOOLEAN  NOT NULL DEFAULT 0,\n  client_id       TEXT     NOT NULL DEFAULT 'unknown',\n  version         INTEGER  NOT NULL DEFAULT 1\n)",
            "CREATE VIRTUAL TABLE world_books_fts\nUSING fts5(\n  name, description,\n  content='world_books',\n  content_rowid='id'\n)",
            "CREATE TABLE 'world_books_fts_config'(k PRIMARY KEY, v) WITHOUT ROWID",
            "CREATE TABLE 'world_books_fts_data'(id INTEGER PRIMARY KEY, block BLOB)",
            "CREATE TABLE 'world_books_fts_docsize'(id INTEGER PRIMARY KEY, sz BLOB)",
            "CREATE TABLE 'world_books_fts_idx'(segid, term, pgno, PRIMARY KEY(segid, term)) WITHOUT ROWID",
            "CREATE TRIGGER agent_lessons_seed_state_monotonic_update\nBEFORE UPDATE OF scope_mode, state ON agent_lessons_seed_state\nWHEN (OLD.state = 'seeded' AND NEW.state <> 'seeded')\n OR (\n   OLD.scope_mode = 'synchronized'\n   AND (\n     NEW.scope_mode <> 'synchronized'\n     OR (OLD.state = 'not_seeded' AND NEW.state = 'unknown')\n   )\n )\nBEGIN\n  SELECT RAISE(ABORT, 'agent_lessons_seed_state cannot regress');\nEND",
            "CREATE TRIGGER canvas_documents_ownership_immutable\nBEFORE UPDATE OF id, conversation_id, created_at ON canvas_documents\nWHEN\n  OLD.id IS NOT NEW.id\n  OR OLD.conversation_id IS NOT NEW.conversation_id\n  OR OLD.created_at IS NOT NEW.created_at\nBEGIN\n  SELECT RAISE(ABORT, 'canvas document ownership is immutable');\nEND",
            "CREATE TRIGGER canvas_origin_message_owner_guard\nBEFORE UPDATE OF conversation_id ON messages\nWHEN OLD.conversation_id IS NOT NEW.conversation_id\n  AND EXISTS (\n    SELECT 1\n      FROM canvas_revisions AS revision\n      JOIN canvas_documents AS document\n        ON document.id = revision.canvas_id\n     WHERE revision.origin_message_id = OLD.id\n       AND document.conversation_id IS NOT NEW.conversation_id\n  )\nBEGIN\n  SELECT RAISE(ABORT, 'canvas revision origin owner mismatch');\nEND",
            "CREATE TRIGGER canvas_revisions_no_delete\nBEFORE DELETE ON canvas_revisions\nWHEN canvas_revision_delete_authorized(OLD.canvas_id) <> 1\nBEGIN\n  SELECT RAISE(ABORT, 'canvas revision deletion authorization required');\nEND",
            "CREATE TRIGGER canvas_revisions_no_update\nBEFORE UPDATE ON canvas_revisions\nBEGIN\n  SELECT RAISE(ABORT, 'canvas revisions are immutable');\nEND",
            "CREATE TRIGGER canvas_revisions_origin_owner_guard\nBEFORE INSERT ON canvas_revisions\nWHEN NOT EXISTS (\n  SELECT 1\n    FROM canvas_documents AS document\n    JOIN messages AS message\n      ON message.id = NEW.origin_message_id\n   WHERE document.id = NEW.canvas_id\n     AND message.conversation_id = document.conversation_id\n)\nBEGIN\n  SELECT RAISE(ABORT, 'canvas revision origin owner mismatch');\nEND",
            "CREATE TRIGGER canvas_revisions_parent_guard\nBEFORE INSERT ON canvas_revisions\nWHEN NEW.parent_revision_id IS NOT NULL AND NOT EXISTS (\n  SELECT 1\n    FROM canvas_revisions AS parent\n   WHERE parent.id = NEW.parent_revision_id\n     AND parent.canvas_id = NEW.canvas_id\n     AND parent.sequence < NEW.sequence\n)\nBEGIN\n  SELECT RAISE(ABORT, 'canvas revision parent mismatch');\nEND",
            "CREATE TRIGGER character_cards_ad\nAFTER DELETE ON character_cards BEGIN\n  INSERT INTO character_cards_fts(character_cards_fts,rowid,\n                                  name,description,personality,scenario,system_prompt)\n  VALUES('delete',old.id,old.name,old.description,old.personality,old.scenario,old.system_prompt);\nEND",
            "CREATE TRIGGER character_cards_ai\nAFTER INSERT ON character_cards BEGIN\n  INSERT INTO character_cards_fts(rowid,name,description,personality,scenario,system_prompt)\n  SELECT new.id,new.name,new.description,new.personality,new.scenario,new.system_prompt\n  WHERE new.deleted = 0;\nEND",
            "CREATE TRIGGER character_cards_au\nAFTER UPDATE ON character_cards BEGIN\n  INSERT INTO character_cards_fts(character_cards_fts,rowid,\n                                  name,description,personality,scenario,system_prompt)\n  SELECT 'delete',old.id,old.name,old.description,old.personality,old.scenario,old.system_prompt\n  WHERE old.deleted = 0;\n\n  INSERT INTO character_cards_fts(rowid,name,description,personality,scenario,system_prompt)\n  SELECT new.id,new.name,new.description,new.personality,new.scenario,new.system_prompt\n  WHERE new.deleted = 0;\nEND",
            "CREATE TRIGGER character_cards_sync_create\nAFTER INSERT ON character_cards BEGIN\n  INSERT INTO sync_log(entity,entity_id,operation,timestamp,client_id,version,payload)\n  VALUES('character_cards',CAST(NEW.id AS TEXT),'create',NEW.last_modified,NEW.client_id,NEW.version,\n         json_object('id',NEW.id,'name',NEW.name,'description',NEW.description,'personality',NEW.personality,\n                     'scenario',NEW.scenario,'post_history_instructions',NEW.post_history_instructions,\n                     'first_message',NEW.first_message,'message_example',NEW.message_example,'creator_notes',NEW.creator_notes,\n                     'system_prompt',NEW.system_prompt,'alternate_greetings',NEW.alternate_greetings,'tags',NEW.tags,'creator',NEW.creator,\n                     'character_version',NEW.character_version,'extensions',NEW.extensions,'created_at',NEW.created_at,\n                     'last_modified',NEW.last_modified,'deleted',NEW.deleted,'client_id',NEW.client_id,'version',NEW.version));\nEND",
            "CREATE TRIGGER character_cards_sync_delete\nAFTER UPDATE ON character_cards\nWHEN OLD.deleted = 0 AND NEW.deleted = 1\nBEGIN\n  INSERT INTO sync_log(entity,entity_id,operation,timestamp,client_id,version,payload)\n  VALUES('character_cards',CAST(NEW.id AS TEXT),'delete',NEW.last_modified,NEW.client_id,NEW.version,\n         json_object('id',NEW.id,'deleted',NEW.deleted,'last_modified',NEW.last_modified,\n                     'version',NEW.version,'client_id',NEW.client_id));\nEND",
            "CREATE TRIGGER character_cards_sync_undelete\nAFTER UPDATE ON character_cards\nWHEN OLD.deleted = 1 AND NEW.deleted = 0\nBEGIN\n  INSERT INTO sync_log(entity,entity_id,operation,timestamp,client_id,version,payload)\n  VALUES('character_cards',CAST(NEW.id AS TEXT),'update',NEW.last_modified,NEW.client_id,NEW.version,\n         json_object('id',NEW.id,'name',NEW.name,'description',NEW.description,'personality',NEW.personality,\n                     'scenario',NEW.scenario,'post_history_instructions',NEW.post_history_instructions,\n                     'first_message',NEW.first_message,'message_example',NEW.message_example,'creator_notes',NEW.creator_notes,\n                     'system_prompt',NEW.system_prompt,'alternate_greetings',NEW.alternate_greetings,'tags',NEW.tags,'creator',NEW.creator,\n                     'character_version',NEW.character_version,'extensions',NEW.extensions,'created_at',NEW.created_at,\n                     'last_modified',NEW.last_modified,'deleted',NEW.deleted,'client_id',NEW.client_id,'version',NEW.version));\nEND",
            "CREATE TRIGGER character_cards_sync_update\nAFTER UPDATE ON character_cards\nWHEN OLD.deleted = NEW.deleted AND (\n     OLD.name IS NOT NEW.name OR\n     OLD.description IS NOT NEW.description OR\n     OLD.personality IS NOT NEW.personality OR\n     OLD.scenario IS NOT NEW.scenario OR\n     OLD.image IS NOT NEW.image OR\n     OLD.post_history_instructions IS NOT NEW.post_history_instructions OR\n     OLD.first_message IS NOT NEW.first_message OR\n     OLD.message_example IS NOT NEW.message_example OR\n     OLD.creator_notes IS NOT NEW.creator_notes OR\n     OLD.system_prompt IS NOT NEW.system_prompt OR\n     OLD.alternate_greetings IS NOT NEW.alternate_greetings OR\n     OLD.tags IS NOT NEW.tags OR\n     OLD.creator IS NOT NEW.creator OR\n     OLD.character_version IS NOT NEW.character_version OR\n     OLD.extensions IS NOT NEW.extensions OR\n     OLD.last_modified IS NOT NEW.last_modified OR\n     OLD.version IS NOT NEW.version)\nBEGIN\n  INSERT INTO sync_log(entity,entity_id,operation,timestamp,client_id,version,payload)\n  VALUES('character_cards',CAST(NEW.id AS TEXT),'update',NEW.last_modified,NEW.client_id,NEW.version,\n         json_object('id',NEW.id,'name',NEW.name,'description',NEW.description,'personality',NEW.personality,\n                     'scenario',NEW.scenario,'post_history_instructions',NEW.post_history_instructions,\n                     'first_message',NEW.first_message,'message_example',NEW.message_example,'creator_notes',NEW.creator_notes,\n                     'system_prompt',NEW.system_prompt,'alternate_greetings',NEW.alternate_greetings,'tags',NEW.tags,'creator',NEW.creator,\n                     'character_version',NEW.character_version,'extensions',NEW.extensions,'created_at',NEW.created_at,\n                     'last_modified',NEW.last_modified,'deleted',NEW.deleted,'client_id',NEW.client_id,'version',NEW.version));\nEND",
            "CREATE TRIGGER character_conversation_search_characters_ad\nAFTER DELETE ON character_cards BEGIN\n  UPDATE character_conversation_search_revision\n     SET data_revision = data_revision + 1, updated_at = CURRENT_TIMESTAMP\n   WHERE singleton_id = 1;\n  INSERT INTO character_conversation_search_dirty(\n    conversation_id, data_authority_id, source_revision\n  )\n  SELECT c.id, state.data_authority_id, revision.data_revision\n    FROM conversations AS c,\n         character_conversation_search_state AS state,\n         character_conversation_search_revision AS revision\n   WHERE c.character_id = old.id\n     AND state.singleton_id = 1 AND state.activated = 1\n  ON CONFLICT(conversation_id) DO UPDATE SET\n    data_authority_id = excluded.data_authority_id,\n    source_revision = excluded.source_revision,\n    enqueued_at = CURRENT_TIMESTAMP;\nEND",
            "CREATE TRIGGER character_conversation_search_characters_ai\nAFTER INSERT ON character_cards BEGIN\n  UPDATE character_conversation_search_revision\n     SET data_revision = data_revision + 1, updated_at = CURRENT_TIMESTAMP\n   WHERE singleton_id = 1;\n  INSERT INTO character_conversation_search_dirty(\n    conversation_id, data_authority_id, source_revision\n  )\n  SELECT c.id, state.data_authority_id, revision.data_revision\n    FROM conversations AS c,\n         character_conversation_search_state AS state,\n         character_conversation_search_revision AS revision\n   WHERE c.character_id = new.id\n     AND state.singleton_id = 1 AND state.activated = 1\n  ON CONFLICT(conversation_id) DO UPDATE SET\n    data_authority_id = excluded.data_authority_id,\n    source_revision = excluded.source_revision,\n    enqueued_at = CURRENT_TIMESTAMP;\nEND",
            "CREATE TRIGGER character_conversation_search_characters_au\nAFTER UPDATE ON character_cards BEGIN\n  UPDATE character_conversation_search_revision\n     SET data_revision = data_revision + 1, updated_at = CURRENT_TIMESTAMP\n   WHERE singleton_id = 1;\n  INSERT INTO character_conversation_search_dirty(\n    conversation_id, data_authority_id, source_revision\n  )\n  SELECT c.id, state.data_authority_id, revision.data_revision\n    FROM conversations AS c,\n         character_conversation_search_state AS state,\n         character_conversation_search_revision AS revision\n   WHERE c.character_id = new.id\n     AND state.singleton_id = 1 AND state.activated = 1\n  ON CONFLICT(conversation_id) DO UPDATE SET\n    data_authority_id = excluded.data_authority_id,\n    source_revision = excluded.source_revision,\n    enqueued_at = CURRENT_TIMESTAMP;\nEND",
            "CREATE TRIGGER character_conversation_search_conversations_ad\nAFTER DELETE ON conversations BEGIN\n  UPDATE character_conversation_search_revision\n     SET data_revision = data_revision + 1, updated_at = CURRENT_TIMESTAMP\n   WHERE singleton_id = 1;\n  INSERT INTO character_conversation_search_dirty(\n    conversation_id, data_authority_id, source_revision\n  )\n  SELECT old.id, state.data_authority_id, revision.data_revision\n    FROM character_conversation_search_state AS state,\n         character_conversation_search_revision AS revision\n   WHERE state.singleton_id = 1 AND state.activated = 1\n  ON CONFLICT(conversation_id) DO UPDATE SET\n    data_authority_id = excluded.data_authority_id,\n    source_revision = excluded.source_revision,\n    enqueued_at = CURRENT_TIMESTAMP;\nEND",
            "CREATE TRIGGER character_conversation_search_conversations_ai\nAFTER INSERT ON conversations BEGIN\n  UPDATE character_conversation_search_revision\n     SET data_revision = data_revision + 1, updated_at = CURRENT_TIMESTAMP\n   WHERE singleton_id = 1;\n  INSERT INTO character_conversation_search_dirty(\n    conversation_id, data_authority_id, source_revision\n  )\n  SELECT new.id, state.data_authority_id, revision.data_revision\n    FROM character_conversation_search_state AS state,\n         character_conversation_search_revision AS revision\n   WHERE state.singleton_id = 1 AND state.activated = 1\n  ON CONFLICT(conversation_id) DO UPDATE SET\n    data_authority_id = excluded.data_authority_id,\n    source_revision = excluded.source_revision,\n    enqueued_at = CURRENT_TIMESTAMP;\nEND",
            "CREATE TRIGGER character_conversation_search_conversations_au\nAFTER UPDATE ON conversations BEGIN\n  UPDATE character_conversation_search_revision\n     SET data_revision = data_revision + 1, updated_at = CURRENT_TIMESTAMP\n   WHERE singleton_id = 1;\n  INSERT INTO character_conversation_search_dirty(\n    conversation_id, data_authority_id, source_revision\n  )\n  SELECT new.id, state.data_authority_id, revision.data_revision\n    FROM character_conversation_search_state AS state,\n         character_conversation_search_revision AS revision\n   WHERE state.singleton_id = 1 AND state.activated = 1\n  ON CONFLICT(conversation_id) DO UPDATE SET\n    data_authority_id = excluded.data_authority_id,\n    source_revision = excluded.source_revision,\n    enqueued_at = CURRENT_TIMESTAMP;\nEND",
            "CREATE TRIGGER character_conversation_search_documents_ad\nAFTER DELETE ON character_conversation_search_documents BEGIN\n  INSERT INTO character_conversation_fts(\n    character_conversation_fts, rowid, character_label, title, body\n  ) VALUES('delete', old.document_id, old.character_label, old.title, old.body);\nEND",
            "CREATE TRIGGER character_conversation_search_documents_ai\nAFTER INSERT ON character_conversation_search_documents BEGIN\n  INSERT INTO character_conversation_fts(rowid, character_label, title, body)\n  VALUES(new.document_id, new.character_label, new.title, new.body);\nEND",
            "CREATE TRIGGER character_conversation_search_documents_au\nAFTER UPDATE ON character_conversation_search_documents\nWHEN old.character_label IS NOT new.character_label\n  OR old.title IS NOT new.title OR old.body IS NOT new.body\nBEGIN\n  INSERT INTO character_conversation_fts(\n    character_conversation_fts, rowid, character_label, title, body\n  ) VALUES('delete', old.document_id, old.character_label, old.title, old.body);\n  INSERT INTO character_conversation_fts(rowid, character_label, title, body)\n  VALUES(new.document_id, new.character_label, new.title, new.body);\nEND",
            "CREATE TRIGGER character_conversation_search_messages_ad\nAFTER DELETE ON messages BEGIN\n  UPDATE character_conversation_search_revision\n     SET data_revision = data_revision + 1, updated_at = CURRENT_TIMESTAMP\n   WHERE singleton_id = 1;\n  INSERT INTO character_conversation_search_dirty(\n    conversation_id, data_authority_id, source_revision\n  )\n  SELECT old.conversation_id, state.data_authority_id, revision.data_revision\n    FROM character_conversation_search_state AS state,\n         character_conversation_search_revision AS revision\n   WHERE state.singleton_id = 1 AND state.activated = 1\n  ON CONFLICT(conversation_id) DO UPDATE SET\n    data_authority_id = excluded.data_authority_id,\n    source_revision = excluded.source_revision,\n    enqueued_at = CURRENT_TIMESTAMP;\nEND",
            "CREATE TRIGGER character_conversation_search_messages_ai\nAFTER INSERT ON messages BEGIN\n  UPDATE character_conversation_search_revision\n     SET data_revision = data_revision + 1, updated_at = CURRENT_TIMESTAMP\n   WHERE singleton_id = 1;\n  INSERT INTO character_conversation_search_dirty(\n    conversation_id, data_authority_id, source_revision\n  )\n  SELECT new.conversation_id, state.data_authority_id, revision.data_revision\n    FROM character_conversation_search_state AS state,\n         character_conversation_search_revision AS revision\n   WHERE state.singleton_id = 1 AND state.activated = 1\n  ON CONFLICT(conversation_id) DO UPDATE SET\n    data_authority_id = excluded.data_authority_id,\n    source_revision = excluded.source_revision,\n    enqueued_at = CURRENT_TIMESTAMP;\nEND",
            "CREATE TRIGGER character_conversation_search_messages_au\nAFTER UPDATE ON messages BEGIN\n  UPDATE character_conversation_search_revision\n     SET data_revision = data_revision + 1, updated_at = CURRENT_TIMESTAMP\n   WHERE singleton_id = 1;\n  INSERT INTO character_conversation_search_dirty(\n    conversation_id, data_authority_id, source_revision\n  )\n  SELECT new.conversation_id, state.data_authority_id, revision.data_revision\n    FROM character_conversation_search_state AS state,\n         character_conversation_search_revision AS revision\n   WHERE state.singleton_id = 1 AND state.activated = 1\n  ON CONFLICT(conversation_id) DO UPDATE SET\n    data_authority_id = excluded.data_authority_id,\n    source_revision = excluded.source_revision,\n    enqueued_at = CURRENT_TIMESTAMP;\nEND",
            "CREATE TRIGGER character_conversation_search_revision_no_delete\nBEFORE DELETE ON character_conversation_search_revision\nBEGIN\n  SELECT RAISE(ABORT, 'character conversation search revision is required');\nEND",
            "CREATE TRIGGER chat_dictionaries_ad\nAFTER DELETE ON chat_dictionaries BEGIN\n  DELETE FROM chat_dictionaries_fts WHERE rowid = OLD.id;\nEND",
            "CREATE TRIGGER chat_dictionaries_ai\nAFTER INSERT ON chat_dictionaries BEGIN\n  INSERT INTO chat_dictionaries_fts(rowid, name, description, content)\n  VALUES(NEW.id, NEW.name, NEW.description, NEW.content);\nEND",
            "CREATE TRIGGER chat_dictionaries_au\nAFTER UPDATE ON chat_dictionaries BEGIN\n  INSERT INTO chat_dictionaries_fts(chat_dictionaries_fts, rowid, name, description, content)\n  SELECT 'delete', OLD.id, OLD.name, OLD.description, OLD.content\n  WHERE OLD.deleted = 0;\n\n  INSERT INTO chat_dictionaries_fts(rowid, name, description, content)\n  SELECT NEW.id, NEW.name, NEW.description, NEW.content\n  WHERE NEW.deleted = 0;\nEND",
            "CREATE TRIGGER chat_dictionaries_sync_create\nAFTER INSERT ON chat_dictionaries BEGIN\n  INSERT INTO sync_log(entity, entity_id, operation, timestamp, client_id, version, payload)\n  VALUES('chat_dictionaries', CAST(NEW.id AS TEXT), 'create', NEW.last_modified, NEW.client_id, NEW.version,\n         json_object('id', NEW.id, 'name', NEW.name, 'description', NEW.description,\n                     'file_path', NEW.file_path, 'strategy', NEW.strategy, 'max_tokens', NEW.max_tokens,\n                     'enabled', NEW.enabled, 'created_at', NEW.created_at, 'last_modified', NEW.last_modified,\n                     'deleted', NEW.deleted, 'client_id', NEW.client_id, 'version', NEW.version));\nEND",
            "CREATE TRIGGER chat_dictionaries_sync_delete\nAFTER UPDATE ON chat_dictionaries\nWHEN OLD.deleted = 0 AND NEW.deleted = 1\nBEGIN\n  INSERT INTO sync_log(entity, entity_id, operation, timestamp, client_id, version, payload)\n  VALUES('chat_dictionaries', CAST(NEW.id AS TEXT), 'delete', NEW.last_modified, NEW.client_id, NEW.version,\n         json_object('id', NEW.id, 'deleted', NEW.deleted, 'last_modified', NEW.last_modified,\n                     'version', NEW.version, 'client_id', NEW.client_id));\nEND",
            "CREATE TRIGGER chat_dictionaries_sync_undelete\nAFTER UPDATE ON chat_dictionaries\nWHEN OLD.deleted = 1 AND NEW.deleted = 0\nBEGIN\n  INSERT INTO sync_log(entity, entity_id, operation, timestamp, client_id, version, payload)\n  VALUES('chat_dictionaries', CAST(NEW.id AS TEXT), 'update', NEW.last_modified, NEW.client_id, NEW.version,\n         json_object('id', NEW.id, 'name', NEW.name, 'description', NEW.description,\n                     'file_path', NEW.file_path, 'strategy', NEW.strategy, 'max_tokens', NEW.max_tokens,\n                     'enabled', NEW.enabled, 'created_at', NEW.created_at, 'last_modified', NEW.last_modified,\n                     'deleted', NEW.deleted, 'client_id', NEW.client_id, 'version', NEW.version));\nEND",
            "CREATE TRIGGER chat_dictionaries_sync_update\nAFTER UPDATE ON chat_dictionaries\nWHEN OLD.deleted = NEW.deleted AND (\n     OLD.name IS NOT NEW.name OR\n     OLD.description IS NOT NEW.description OR\n     OLD.file_path IS NOT NEW.file_path OR\n     OLD.content IS NOT NEW.content OR\n     OLD.entries_json IS NOT NEW.entries_json OR\n     OLD.strategy IS NOT NEW.strategy OR\n     OLD.max_tokens IS NOT NEW.max_tokens OR\n     OLD.enabled IS NOT NEW.enabled OR\n     OLD.last_modified IS NOT NEW.last_modified OR\n     OLD.version IS NOT NEW.version)\nBEGIN\n  INSERT INTO sync_log(entity, entity_id, operation, timestamp, client_id, version, payload)\n  VALUES('chat_dictionaries', CAST(NEW.id AS TEXT), 'update', NEW.last_modified, NEW.client_id, NEW.version,\n         json_object('id', NEW.id, 'name', NEW.name, 'description', NEW.description,\n                     'file_path', NEW.file_path, 'strategy', NEW.strategy, 'max_tokens', NEW.max_tokens,\n                     'enabled', NEW.enabled, 'created_at', NEW.created_at, 'last_modified', NEW.last_modified,\n                     'deleted', NEW.deleted, 'client_id', NEW.client_id, 'version', NEW.version));\nEND",
            "CREATE TRIGGER chat_dictionaries_update_timestamp\nAFTER UPDATE ON chat_dictionaries\nBEGIN\n  UPDATE chat_dictionaries SET last_modified = CURRENT_TIMESTAMP WHERE id = NEW.id;\nEND",
            "CREATE TRIGGER console_trace_artifacts_no_delete\nBEFORE DELETE ON console_trace_artifacts\nWHEN console_trace_gc_delete_authorized('console_trace_artifacts') <> 1\nBEGIN SELECT RAISE(ABORT, 'trace GC deletion authorization required'); END",
            "CREATE TRIGGER console_trace_artifacts_no_update\nBEFORE UPDATE ON console_trace_artifacts BEGIN\n  SELECT RAISE(ABORT, 'console_trace_artifacts is append-only');\nEND",
            "CREATE TRIGGER console_trace_call_boundary_source_guard\nBEFORE INSERT ON console_trace_events\nWHEN NEW.event_type = 'call_boundary' AND NEW.semantic_revision_id IS NOT NULL\n AND NOT EXISTS (\n   SELECT 1 FROM console_trace_calls AS call\n   JOIN console_trace_owners AS owner ON owner.owner_id = call.owner_id\n   JOIN console_trace_semantic_revisions AS revision\n     ON revision.revision_id = NEW.semantic_revision_id\n   WHERE call.call_id = NEW.call_id AND call.segment_id = NEW.segment_id\n     AND revision.source_message_id = call.turn_id\n     AND revision.source_conversation_id = owner.conversation_id\n )\nBEGIN\n  SELECT RAISE(ABORT, 'trace call boundary source does not own its turn');\nEND",
            "CREATE TRIGGER console_trace_calls_binding_guard\nBEFORE UPDATE ON console_trace_calls\nWHEN NEW.surface_node_id IS NOT NULL AND (\n  OLD.surface_node_id IS NOT NEW.surface_node_id OR\n  OLD.request_header_id IS NOT NEW.request_header_id OR\n  OLD.provider_name IS NOT NEW.provider_name OR\n  OLD.model_name IS NOT NEW.model_name OR\n  OLD.route_identity IS NOT NEW.route_identity\n) AND NOT EXISTS (\n  WITH RECURSIVE\n  inherited_chain(node_id, predecessor_node_id) AS (\n    SELECT node.node_id, node.predecessor_node_id\n      FROM console_trace_segments AS segment\n      JOIN console_trace_surface_nodes AS node\n        ON node.node_id = segment.inherited_surface_head_id\n     WHERE segment.segment_id = NEW.segment_id\n    UNION ALL\n    SELECT node.node_id, node.predecessor_node_id\n      FROM console_trace_surface_nodes AS node\n      JOIN inherited_chain AS successor\n        ON successor.predecessor_node_id = node.node_id\n  ),\n  call_surface_chain(node_id, predecessor_node_id) AS (\n    SELECT node.node_id, node.predecessor_node_id\n      FROM console_trace_surface_nodes AS node\n     WHERE node.node_id = NEW.surface_node_id\n    UNION ALL\n    SELECT node.node_id, node.predecessor_node_id\n      FROM console_trace_surface_nodes AS node\n      JOIN call_surface_chain AS successor\n        ON successor.predecessor_node_id = node.node_id\n  )\n  SELECT 1\n    FROM console_trace_segments AS segment\n    JOIN console_trace_surface_nodes AS surface\n      ON surface.node_id = NEW.surface_node_id\n    JOIN console_trace_request_headers AS header\n      ON header.header_id = NEW.request_header_id\n   WHERE segment.segment_id = NEW.segment_id\n     AND header.provider_name = NEW.provider_name\n     AND header.model_name = NEW.model_name\n     AND header.route_identity = NEW.route_identity\n     AND (\n       (segment.parent_segment_id IS NULL AND\n        surface.segment_id = NEW.segment_id) OR\n       (segment.parent_segment_id IS NOT NULL AND (\n         (surface.segment_id = NEW.segment_id AND EXISTS (\n           SELECT 1 FROM call_surface_chain\n            WHERE node_id = segment.inherited_surface_head_id\n         )) OR\n         EXISTS (\n           SELECT 1 FROM inherited_chain\n            WHERE node_id = surface.node_id\n         )\n       ))\n     )\n)\nBEGIN\n  SELECT RAISE(\n    ABORT,\n    'call binding must match reachable surface and immutable request header'\n  );\nEND",
            "CREATE TRIGGER console_trace_calls_immutable_guard\nBEFORE UPDATE ON console_trace_calls\nWHEN\n  OLD.call_id IS NOT NEW.call_id OR\n  OLD.owner_id IS NOT NEW.owner_id OR\n  OLD.segment_id IS NOT NEW.segment_id OR\n  OLD.turn_id IS NOT NEW.turn_id OR\n  OLD.run_id IS NOT NEW.run_id OR\n  OLD.call_sequence IS NOT NEW.call_sequence OR\n  OLD.idempotency_key IS NOT NEW.idempotency_key OR\n  OLD.policy_id IS NOT NEW.policy_id OR\n  OLD.created_at IS NOT NEW.created_at\nBEGIN\n  SELECT RAISE(ABORT, 'provider call ownership and identity are immutable');\nEND",
            "CREATE TRIGGER console_trace_calls_insert_reserved\nBEFORE INSERT ON console_trace_calls\nWHEN NOT (\n  (\n    NEW.reservation_provenance = 'crash_durable_reserved' AND\n    NEW.import_reason_code IS NULL AND\n    NEW.state = 'reserved' AND\n    NEW.surface_node_id IS NULL AND NEW.request_header_id IS NULL AND\n    NEW.provider_name IS NULL AND NEW.model_name IS NULL AND\n    NEW.route_identity IS NULL AND NEW.dispatch_started_at IS NULL AND\n    NEW.response_started_at IS NULL AND NEW.settled_at IS NULL AND\n    NEW.provider_inactive_at IS NULL AND NEW.outcome IS NULL AND\n    NEW.usage_json IS NULL AND NEW.integrity_state = 'pending' AND\n    NEW.omission_reason_code IS NULL\n  ) OR (\n    NEW.reservation_provenance = 'post_dispatch_promoted' AND\n    NEW.import_reason_code = 'provisional_voice_promoted' AND\n    NEW.state IN ('complete', 'stopped', 'error', 'interrupted') AND\n    NEW.surface_node_id IS NOT NULL AND NEW.request_header_id IS NOT NULL AND\n    NEW.provider_name IS NOT NULL AND NEW.model_name IS NOT NULL AND\n    NEW.route_identity IS NOT NULL AND NEW.dispatch_started_at IS NOT NULL AND\n    NEW.settled_at IS NOT NULL AND NEW.provider_inactive_at IS NULL AND\n    NEW.outcome = NEW.state AND\n    NEW.integrity_state = 'complete' AND NEW.omission_reason_code IS NULL AND\n    console_voice_trace_import_authorized(NEW.call_id) = 1\n  )\n)\nBEGIN\n  SELECT RAISE(\n    ABORT,\n    'provider call reservation provenance or terminal import authorization is invalid'\n  );\nEND",
            "CREATE TRIGGER console_trace_calls_lifecycle_guard\nBEFORE UPDATE ON console_trace_calls\nWHEN NEW.state IS NOT OLD.state AND NOT (\n  (OLD.state = 'reserved' AND NEW.state IN ('not_dispatched', 'dispatch_started')) OR\n  (OLD.state = 'dispatch_started' AND (\n    NEW.state IN ('response_started', 'dispatch_unknown', 'abandoned') OR\n    (NEW.state = 'error' AND NEW.response_started_at IS NULL)\n  )) OR\n  (OLD.state = 'response_started' AND NEW.state IN (\n    'complete', 'stopped', 'error', 'interrupted'\n  ))\n)\nBEGIN\n  SELECT RAISE(ABORT, 'invalid provider call lifecycle transition');\nEND",
            "CREATE TRIGGER console_trace_calls_no_delete\nBEFORE DELETE ON console_trace_calls\nWHEN console_trace_gc_delete_authorized('console_trace_calls') <> 1\nBEGIN SELECT RAISE(ABORT, 'trace GC deletion authorization required'); END",
            "CREATE TRIGGER console_trace_calls_open_root_epoch\nAFTER UPDATE OF state ON console_trace_calls\nWHEN (\n  OLD.state IN ('reserved', 'dispatch_started', 'response_started')\n) <> (\n  NEW.state IN ('reserved', 'dispatch_started', 'response_started')\n)\nBEGIN\n  UPDATE console_trace_graph_epoch\n     SET epoch = epoch + 1, updated_at = CURRENT_TIMESTAMP\n   WHERE singleton_id = 1;\nEND",
            "CREATE TRIGGER console_trace_calls_owner_lineage\nBEFORE INSERT ON console_trace_calls\nWHEN NOT EXISTS (\n  WITH RECURSIVE segment_ancestry(segment_id, depth) AS (\n    SELECT NEW.segment_id, 0\n    UNION ALL\n    SELECT segment.parent_segment_id, child.depth + 1\n      FROM console_trace_segments AS segment\n      JOIN segment_ancestry AS child\n        ON child.segment_id = segment.segment_id\n     WHERE segment.parent_segment_id IS NOT NULL\n  ),\n  effective_owner AS (\n    SELECT owner.owner_id, owner.attached\n      FROM segment_ancestry AS owned\n      JOIN console_trace_owners AS owner\n        ON owner.root_segment_id = owned.segment_id\n     ORDER BY owned.depth\n     LIMIT 1\n  )\n  SELECT 1\n    FROM effective_owner AS owner\n   WHERE owner.owner_id = NEW.owner_id\n     AND owner.attached = 1\n)\nBEGIN\n  SELECT RAISE(ABORT, 'provider call must use the active effective owner');\nEND",
            "CREATE TRIGGER console_trace_calls_provenance_update_guard\nBEFORE UPDATE ON console_trace_calls\nWHEN\n  OLD.reservation_provenance IS NOT NEW.reservation_provenance OR\n  OLD.import_reason_code IS NOT NEW.import_reason_code\nBEGIN\n  SELECT RAISE(ABORT, 'provider call provenance is immutable');\nEND",
            "CREATE TRIGGER console_trace_calls_set_once_guard\nBEFORE UPDATE ON console_trace_calls\nWHEN\n  (OLD.surface_node_id IS NOT NULL AND OLD.surface_node_id IS NOT NEW.surface_node_id) OR\n  (OLD.request_header_id IS NOT NULL AND OLD.request_header_id IS NOT NEW.request_header_id) OR\n  (OLD.provider_name IS NOT NULL AND OLD.provider_name IS NOT NEW.provider_name) OR\n  (OLD.model_name IS NOT NULL AND OLD.model_name IS NOT NEW.model_name) OR\n  (OLD.route_identity IS NOT NULL AND OLD.route_identity IS NOT NEW.route_identity) OR\n  (OLD.dispatch_started_at IS NOT NULL AND OLD.dispatch_started_at IS NOT NEW.dispatch_started_at) OR\n  (OLD.response_started_at IS NOT NULL AND OLD.response_started_at IS NOT NEW.response_started_at) OR\n  (OLD.settled_at IS NOT NULL AND OLD.settled_at IS NOT NEW.settled_at) OR\n  (OLD.provider_inactive_at IS NOT NULL AND OLD.provider_inactive_at IS NOT NEW.provider_inactive_at) OR\n  (OLD.outcome IS NOT NULL AND OLD.outcome IS NOT NEW.outcome) OR\n  (OLD.usage_json IS NOT NULL AND OLD.usage_json IS NOT NEW.usage_json) OR\n  (OLD.omission_reason_code IS NOT NULL AND\n   OLD.omission_reason_code IS NOT NEW.omission_reason_code) OR\n  (OLD.integrity_state IS NOT NEW.integrity_state AND NOT (\n    OLD.integrity_state = 'pending' AND\n    NEW.integrity_state IN ('complete', 'incomplete')\n  ))\nBEGIN\n  SELECT RAISE(ABORT, 'provider call settlement fields are set-once');\nEND",
            "CREATE TRIGGER console_trace_calls_terminal_guard\nBEFORE UPDATE ON console_trace_calls\nWHEN OLD.state IN (\n  'not_dispatched', 'dispatch_unknown', 'complete', 'stopped', 'error',\n  'interrupted', 'abandoned'\n) AND (\n  OLD.state IS NOT NEW.state OR\n  OLD.surface_node_id IS NOT NEW.surface_node_id OR\n  OLD.request_header_id IS NOT NEW.request_header_id OR\n  OLD.provider_name IS NOT NEW.provider_name OR\n  OLD.model_name IS NOT NEW.model_name OR\n  OLD.route_identity IS NOT NEW.route_identity OR\n  OLD.dispatch_started_at IS NOT NEW.dispatch_started_at OR\n  OLD.response_started_at IS NOT NEW.response_started_at OR\n  OLD.settled_at IS NOT NEW.settled_at OR\n  OLD.provider_inactive_at IS NOT NEW.provider_inactive_at OR\n  OLD.outcome IS NOT NEW.outcome OR\n  OLD.usage_json IS NOT NEW.usage_json OR\n  OLD.integrity_state IS NOT NEW.integrity_state OR\n  OLD.omission_reason_code IS NOT NEW.omission_reason_code\n)\nBEGIN\n  SELECT RAISE(ABORT, 'terminal provider call settlement is immutable');\nEND",
            "CREATE TRIGGER console_trace_compaction_state_immutable_key\nBEFORE UPDATE ON console_trace_compaction_state\nWHEN OLD.singleton_id IS NOT NEW.singleton_id\nBEGIN\n  SELECT RAISE(ABORT, 'trace compaction singleton identity is immutable');\nEND",
            "CREATE TRIGGER console_trace_compaction_state_no_delete\nBEFORE DELETE ON console_trace_compaction_state BEGIN\n  SELECT RAISE(ABORT, 'console_trace_compaction_state deletion prohibited');\nEND",
            "CREATE TRIGGER console_trace_conversations_detach_owner\nBEFORE DELETE ON conversations\nBEGIN\n  UPDATE console_trace_owners\n     SET conversation_id = NULL,\n         attached = 0,\n         detached_at = CURRENT_TIMESTAMP\n   WHERE conversation_id = OLD.id\n     AND attached = 1;\n  UPDATE console_trace_graph_epoch\n     SET epoch = epoch + 1\n   WHERE singleton_id = 1\n     AND changes() > 0;\nEND",
            "CREATE TRIGGER console_trace_events_append_order\nBEFORE INSERT ON console_trace_events\nWHEN EXISTS (\n  SELECT 1\n    FROM console_trace_events AS existing\n   WHERE existing.segment_id = NEW.segment_id\n     AND existing.sequence >= NEW.sequence\n)\nBEGIN\n  SELECT RAISE(\n    ABORT,\n    'trace event sequence must preserve per-segment append order'\n  );\nEND",
            "CREATE TRIGGER console_trace_events_lineage_guard\nBEFORE INSERT ON console_trace_events\nWHEN\n  (NEW.surface_node_id IS NOT NULL AND NOT EXISTS (\n    SELECT 1\n      FROM console_trace_surface_nodes AS surface\n     WHERE surface.node_id = NEW.surface_node_id\n       AND surface.segment_id = NEW.segment_id\n  )) OR\n  (NEW.surface_replacement_id IS NOT NULL AND NOT EXISTS (\n    SELECT 1\n      FROM console_trace_surface_replacements AS replacement\n     WHERE replacement.replacement_id = NEW.surface_replacement_id\n       AND replacement.segment_id = NEW.segment_id\n  )) OR\n  (NEW.call_id IS NOT NULL AND NOT EXISTS (\n    SELECT 1\n      FROM console_trace_calls AS call\n     WHERE call.call_id = NEW.call_id\n       AND call.segment_id = NEW.segment_id\n  )) OR\n  (NEW.request_header_id IS NOT NULL AND NOT EXISTS (\n    SELECT 1\n      FROM console_trace_calls AS call\n     WHERE call.call_id = NEW.call_id\n       AND call.segment_id = NEW.segment_id\n       AND call.request_header_id = NEW.request_header_id\n  ))\nBEGIN\n  SELECT RAISE(ABORT, 'trace event ownership lineage is inconsistent');\nEND",
            "CREATE TRIGGER console_trace_events_no_delete\nBEFORE DELETE ON console_trace_events\nWHEN console_trace_gc_delete_authorized('console_trace_events') <> 1\nBEGIN SELECT RAISE(ABORT, 'trace GC deletion authorization required'); END",
            "CREATE TRIGGER console_trace_events_no_update\nBEFORE UPDATE ON console_trace_events BEGIN\n  SELECT RAISE(ABORT, 'console_trace_events is append-only');\nEND",
            "CREATE TRIGGER console_trace_events_owner_guard\nBEFORE INSERT ON console_trace_events\nWHEN NOT EXISTS (\n  WITH RECURSIVE segment_ancestry(segment_id, depth) AS (\n    SELECT NEW.segment_id, 0\n    UNION ALL\n    SELECT segment.parent_segment_id, child.depth + 1\n      FROM console_trace_segments AS segment\n      JOIN segment_ancestry AS child\n        ON child.segment_id = segment.segment_id\n     WHERE segment.parent_segment_id IS NOT NULL\n  ),\n  effective_owner AS (\n    SELECT owner.conversation_id, owner.attached\n      FROM segment_ancestry AS owned\n      JOIN console_trace_owners AS owner\n        ON owner.root_segment_id = owned.segment_id\n     ORDER BY owned.depth\n     LIMIT 1\n  )\n  SELECT 1\n    FROM effective_owner AS owner\n   WHERE owner.attached = 1\n     AND (\n       NEW.semantic_revision_id IS NULL OR EXISTS (\n         SELECT 1\n           FROM console_trace_semantic_revisions AS revision\n          WHERE revision.revision_id = NEW.semantic_revision_id\n            AND revision.source_conversation_id = owner.conversation_id\n       )\n     )\n)\nBEGIN\n  SELECT RAISE(\n    ABORT,\n    'trace event requires one active effective owner and matching revision domain'\n  );\nEND",
            "CREATE TRIGGER console_trace_events_shape_guard\nBEFORE INSERT ON console_trace_events\nWHEN NOT (\n  (NEW.event_type = 'call_boundary' AND\n   NEW.turn_id IS NULL AND NEW.call_id IS NOT NULL AND\n   NEW.surface_node_id IS NULL AND NEW.surface_replacement_id IS NULL AND\n   NEW.request_header_id IS NULL AND NEW.artifact_id IS NULL AND\n   NEW.omission_reason_code IS NULL) OR\n  (NEW.event_type = 'turn_boundary' AND\n   NEW.turn_id IS NOT NULL AND\n   NEW.call_id IS NULL AND NEW.surface_node_id IS NULL AND\n   NEW.surface_replacement_id IS NULL AND NEW.request_header_id IS NULL AND\n   NEW.semantic_revision_id IS NULL AND NEW.artifact_id IS NULL AND\n   NEW.omission_reason_code IS NULL) OR\n  (NEW.event_type IN ('call_outcome', 'usage') AND\n   NEW.turn_id IS NULL AND NEW.call_id IS NOT NULL AND\n   NEW.surface_node_id IS NULL AND NEW.surface_replacement_id IS NULL AND\n   NEW.request_header_id IS NULL AND NEW.semantic_revision_id IS NULL AND\n   NEW.artifact_id IS NULL AND NEW.omission_reason_code IS NULL) OR\n  (NEW.event_type = 'surface_append' AND\n   NEW.turn_id IS NULL AND NEW.call_id IS NULL AND\n   NEW.surface_node_id IS NOT NULL AND NEW.surface_replacement_id IS NULL AND\n   NEW.request_header_id IS NULL AND NEW.semantic_revision_id IS NULL AND\n   NEW.artifact_id IS NULL AND NEW.omission_reason_code IS NULL) OR\n  (NEW.event_type = 'surface_replace' AND\n   NEW.turn_id IS NULL AND NEW.call_id IS NULL AND\n   NEW.surface_node_id IS NULL AND NEW.surface_replacement_id IS NOT NULL AND\n   NEW.request_header_id IS NULL AND NEW.semantic_revision_id IS NULL AND\n   NEW.artifact_id IS NULL AND NEW.omission_reason_code IS NULL) OR\n  (NEW.event_type IN ('tool_call', 'tool_result') AND\n   NEW.turn_id IS NULL AND NEW.call_id IS NOT NULL AND\n   NEW.surface_node_id IS NULL AND NEW.surface_replacement_id IS NULL AND\n   NEW.request_header_id IS NULL AND\n   ((NEW.semantic_revision_id IS NOT NULL) +\n    (NEW.artifact_id IS NOT NULL) +\n    (NEW.omission_reason_code IS NOT NULL)) = 1) OR\n  (NEW.event_type IN (\n     'request_header_selection', 'provider_route_selection'\n   ) AND\n   NEW.turn_id IS NULL AND NEW.call_id IS NOT NULL AND\n   NEW.surface_node_id IS NULL AND NEW.surface_replacement_id IS NULL AND\n   NEW.request_header_id IS NOT NULL AND NEW.semantic_revision_id IS NULL AND\n   NEW.artifact_id IS NULL AND NEW.omission_reason_code IS NULL) OR\n  (NEW.event_type = 'response_selection' AND\n   NEW.turn_id IS NULL AND NEW.call_id IS NOT NULL AND\n   NEW.surface_node_id IS NULL AND NEW.surface_replacement_id IS NULL AND\n   NEW.request_header_id IS NULL AND NEW.omission_reason_code IS NULL AND\n   ((NEW.semantic_revision_id IS NOT NULL) +\n    (NEW.artifact_id IS NOT NULL)) = 1) OR\n  (NEW.event_type = 'gap' AND\n   NEW.turn_id IS NULL AND NEW.call_id IS NULL AND\n   NEW.surface_node_id IS NULL AND NEW.surface_replacement_id IS NULL AND\n   NEW.request_header_id IS NULL AND NEW.semantic_revision_id IS NULL AND\n   NEW.artifact_id IS NULL AND NEW.omission_reason_code IS NOT NULL)\n)\nBEGIN\n  SELECT RAISE(ABORT, 'invalid trace event reference shape');\nEND",
            "CREATE TRIGGER console_trace_graph_epoch_monotonic\nBEFORE UPDATE ON console_trace_graph_epoch\nWHEN OLD.singleton_id IS NOT NEW.singleton_id OR NEW.epoch <> OLD.epoch + 1\nBEGIN\n  SELECT RAISE(ABORT, 'trace graph epoch must advance by exactly one');\nEND",
            "CREATE TRIGGER console_trace_graph_epoch_no_delete\nBEFORE DELETE ON console_trace_graph_epoch BEGIN\n  SELECT RAISE(ABORT, 'console_trace_graph_epoch deletion prohibited');\nEND",
            "CREATE TRIGGER console_trace_header_components_no_delete\nBEFORE DELETE ON console_trace_header_components\nWHEN console_trace_gc_delete_authorized('console_trace_header_components') <> 1\nBEGIN SELECT RAISE(ABORT, 'trace GC deletion authorization required'); END",
            "CREATE TRIGGER console_trace_header_components_no_update\nBEFORE UPDATE ON console_trace_header_components BEGIN\n  SELECT RAISE(ABORT, 'console_trace_header_components is append-only');\nEND",
            "CREATE TRIGGER console_trace_maintenance_state_immutable_key\nBEFORE UPDATE ON console_trace_maintenance_state\nWHEN OLD.singleton_id IS NOT NEW.singleton_id\nBEGIN\n  SELECT RAISE(ABORT, 'trace maintenance singleton identity is immutable');\nEND",
            "CREATE TRIGGER console_trace_maintenance_state_no_delete\nBEFORE DELETE ON console_trace_maintenance_state BEGIN\n  SELECT RAISE(ABORT, 'console_trace_maintenance_state deletion prohibited');\nEND",
            "CREATE TRIGGER console_trace_migration_root_epoch\nAFTER UPDATE OF status ON console_trace_migration_state\nWHEN (OLD.status <> 'logical_complete') <> (NEW.status <> 'logical_complete')\nBEGIN\n  UPDATE console_trace_graph_epoch\n     SET epoch = epoch + 1, updated_at = CURRENT_TIMESTAMP\n   WHERE singleton_id = 1;\nEND",
            "CREATE TRIGGER console_trace_migration_state_immutable_key\nBEFORE UPDATE ON console_trace_migration_state\nWHEN OLD.migration_name IS NOT NEW.migration_name\nBEGIN\n  SELECT RAISE(ABORT, 'trace migration identity is immutable');\nEND",
            "CREATE TRIGGER console_trace_migration_state_no_delete\nBEFORE DELETE ON console_trace_migration_state BEGIN\n  SELECT RAISE(ABORT, 'console_trace_migration_state deletion prohibited');\nEND",
            "CREATE TRIGGER console_trace_owners_active_prefix_guard\nBEFORE INSERT ON console_trace_owners\nWHEN EXISTS (\n  WITH RECURSIVE segment_ancestry(segment_id, depth) AS (\n    SELECT root.parent_segment_id, 0\n      FROM console_trace_segments AS root\n     WHERE root.segment_id = NEW.root_segment_id\n       AND root.parent_segment_id IS NOT NULL\n    UNION ALL\n    SELECT segment.parent_segment_id, child.depth + 1\n      FROM console_trace_segments AS segment\n      JOIN segment_ancestry AS child\n        ON child.segment_id = segment.segment_id\n     WHERE segment.parent_segment_id IS NOT NULL\n  ),\n  effective_owner AS (\n    SELECT owner.attached\n      FROM segment_ancestry AS owned\n      JOIN console_trace_owners AS owner\n        ON owner.root_segment_id = owned.segment_id\n     ORDER BY owned.depth\n     LIMIT 1\n  )\n  SELECT 1 FROM effective_owner WHERE attached = 0\n)\nBEGIN\n  SELECT RAISE(ABORT, 'trace owner cannot revive a detached owner prefix');\nEND",
            "CREATE TRIGGER console_trace_owners_detach_only\nBEFORE UPDATE ON console_trace_owners\nWHEN\n  OLD.owner_id IS NOT NEW.owner_id OR\n  OLD.root_segment_id IS NOT NEW.root_segment_id OR\n  OLD.created_at IS NOT NEW.created_at OR\n  NOT (\n    OLD.attached = 1 AND NEW.attached = 0 AND\n    OLD.conversation_id IS NOT NULL AND NEW.conversation_id IS NULL AND\n    OLD.detached_at IS NULL AND NEW.detached_at IS NOT NULL\n  )\nBEGIN\n  SELECT RAISE(ABORT, 'trace owner updates are limited to one-way detach');\nEND",
            "CREATE TRIGGER console_trace_owners_empty_root_guard\nBEFORE INSERT ON console_trace_owners\nWHEN\n  EXISTS (\n    SELECT 1 FROM console_trace_surface_nodes\n     WHERE segment_id = NEW.root_segment_id\n  ) OR\n  EXISTS (\n    SELECT 1 FROM console_trace_surface_replacements\n     WHERE segment_id = NEW.root_segment_id\n  ) OR\n  EXISTS (\n    SELECT 1 FROM console_trace_calls\n     WHERE segment_id = NEW.root_segment_id\n  ) OR\n  EXISTS (\n    SELECT 1 FROM console_trace_events\n     WHERE segment_id = NEW.root_segment_id\n  ) OR\n  EXISTS (\n    SELECT 1 FROM console_trace_segments\n     WHERE parent_segment_id = NEW.root_segment_id\n  )\nBEGIN\n  SELECT RAISE(ABORT, 'trace owner must attach to a distinct empty root segment');\nEND",
            "CREATE TRIGGER console_trace_owners_no_delete\nBEFORE DELETE ON console_trace_owners\nWHEN console_trace_gc_delete_authorized('console_trace_owners') <> 1\nBEGIN SELECT RAISE(ABORT, 'trace GC deletion authorization required'); END",
            "CREATE TRIGGER console_trace_policies_no_delete\nBEFORE DELETE ON console_trace_policies\nWHEN console_trace_gc_delete_authorized('console_trace_policies') <> 1\nBEGIN SELECT RAISE(ABORT, 'trace GC deletion authorization required'); END",
            "CREATE TRIGGER console_trace_policies_no_update\nBEFORE UPDATE ON console_trace_policies BEGIN\n  SELECT RAISE(ABORT, 'console_trace_policies is append-only');\nEND",
            "CREATE TRIGGER console_trace_redaction_spans_no_delete\nBEFORE DELETE ON console_trace_redaction_spans\nWHEN console_trace_gc_delete_authorized('console_trace_redaction_spans') <> 1\nBEGIN SELECT RAISE(ABORT, 'trace GC deletion authorization required'); END",
            "CREATE TRIGGER console_trace_redaction_spans_no_update\nBEFORE UPDATE ON console_trace_redaction_spans BEGIN\n  SELECT RAISE(ABORT, 'console_trace_redaction_spans is append-only');\nEND",
            "CREATE TRIGGER console_trace_request_headers_no_delete\nBEFORE DELETE ON console_trace_request_headers\nWHEN console_trace_gc_delete_authorized('console_trace_request_headers') <> 1\nBEGIN SELECT RAISE(ABORT, 'trace GC deletion authorization required'); END",
            "CREATE TRIGGER console_trace_request_headers_no_update\nBEFORE UPDATE ON console_trace_request_headers BEGIN\n  SELECT RAISE(ABORT, 'console_trace_request_headers is append-only');\nEND",
            "CREATE TRIGGER console_trace_response_links_no_delete\nBEFORE DELETE ON console_trace_response_links\nWHEN console_trace_gc_delete_authorized('console_trace_response_links') <> 1\nBEGIN SELECT RAISE(ABORT, 'trace GC deletion authorization required'); END",
            "CREATE TRIGGER console_trace_response_links_no_update\nBEFORE UPDATE ON console_trace_response_links BEGIN\n  SELECT RAISE(ABORT, 'console_trace_response_links is append-only');\nEND",
            "CREATE TRIGGER console_trace_response_links_owner_guard\nBEFORE INSERT ON console_trace_response_links\nWHEN NOT EXISTS (\n  WITH RECURSIVE segment_ancestry(segment_id, depth) AS (\n    SELECT call.segment_id, 0\n      FROM console_trace_calls AS call\n     WHERE call.call_id = NEW.call_id\n    UNION ALL\n    SELECT segment.parent_segment_id, child.depth + 1\n      FROM console_trace_segments AS segment\n      JOIN segment_ancestry AS child\n        ON child.segment_id = segment.segment_id\n     WHERE segment.parent_segment_id IS NOT NULL\n  ),\n  effective_owner AS (\n    SELECT owner.owner_id, owner.conversation_id, owner.attached\n      FROM segment_ancestry AS owned\n      JOIN console_trace_owners AS owner\n        ON owner.root_segment_id = owned.segment_id\n     ORDER BY owned.depth\n     LIMIT 1\n  )\n  SELECT 1\n    FROM console_trace_calls AS call\n    JOIN effective_owner AS owner\n      ON owner.owner_id = call.owner_id\n   WHERE call.call_id = NEW.call_id\n     AND owner.attached = 1\n     AND (\n       NEW.semantic_revision_id IS NULL OR EXISTS (\n         SELECT 1\n           FROM console_trace_semantic_revisions AS revision\n          WHERE revision.revision_id = NEW.semantic_revision_id\n            AND revision.source_conversation_id = owner.conversation_id\n       )\n     )\n)\nBEGIN\n  SELECT RAISE(\n    ABORT,\n    'response link requires one active effective owner and matching revision domain'\n  );\nEND",
            "CREATE TRIGGER console_trace_retention_roots_delete_epoch\nAFTER DELETE ON console_trace_retention_roots\nWHEN julianday(OLD.retain_until) > julianday('now')\nBEGIN\n  UPDATE console_trace_graph_epoch\n     SET epoch = epoch + 1, updated_at = CURRENT_TIMESTAMP\n   WHERE singleton_id = 1;\nEND",
            "CREATE TRIGGER console_trace_retention_roots_insert_epoch\nAFTER INSERT ON console_trace_retention_roots\nBEGIN\n  UPDATE console_trace_graph_epoch\n     SET epoch = epoch + 1, updated_at = CURRENT_TIMESTAMP\n   WHERE singleton_id = 1;\nEND",
            "CREATE TRIGGER console_trace_retention_roots_no_delete\nBEFORE DELETE ON console_trace_retention_roots\nWHEN console_trace_gc_delete_authorized('console_trace_retention_roots') <> 1\nBEGIN SELECT RAISE(ABORT, 'trace GC deletion authorization required'); END",
            "CREATE TRIGGER console_trace_retention_roots_no_update\nBEFORE UPDATE ON console_trace_retention_roots\nBEGIN SELECT RAISE(ABORT, 'console_trace_retention_roots is immutable'); END",
            "CREATE TRIGGER console_trace_revision_bindings_no_delete\nBEFORE DELETE ON console_trace_revision_bindings\nWHEN console_trace_gc_delete_authorized('console_trace_revision_bindings') <> 1\nBEGIN SELECT RAISE(ABORT, 'trace GC deletion authorization required'); END",
            "CREATE TRIGGER console_trace_revision_bindings_no_update\nBEFORE UPDATE ON console_trace_revision_bindings BEGIN\n  SELECT RAISE(ABORT, 'console_trace_revision_bindings is append-only');\nEND",
            "CREATE TRIGGER console_trace_segments_inherited_surface\nBEFORE INSERT ON console_trace_segments\nWHEN NEW.parent_segment_id IS NOT NULL AND NOT EXISTS (\n  WITH RECURSIVE\n  parent_inherited_chain(node_id, predecessor_node_id) AS (\n    SELECT node.node_id, node.predecessor_node_id\n      FROM console_trace_segments AS parent\n      JOIN console_trace_surface_nodes AS node\n        ON node.node_id = parent.inherited_surface_head_id\n     WHERE parent.segment_id = NEW.parent_segment_id\n    UNION ALL\n    SELECT node.node_id, node.predecessor_node_id\n      FROM console_trace_surface_nodes AS node\n      JOIN parent_inherited_chain AS successor\n        ON successor.predecessor_node_id = node.node_id\n  ),\n  last_surface_event(head_id) AS (\n    SELECT CASE event.event_type\n             WHEN 'surface_append' THEN event.surface_node_id\n             ELSE replacement.replacement_node_id\n           END\n      FROM console_trace_events AS event\n      LEFT JOIN console_trace_surface_replacements AS replacement\n        ON replacement.replacement_id = event.surface_replacement_id\n     WHERE event.segment_id = NEW.parent_segment_id\n       AND event.sequence <= NEW.inherited_through_sequence\n       AND event.event_type IN ('surface_append', 'surface_replace')\n     ORDER BY event.sequence DESC\n     LIMIT 1\n  ),\n  expected_surface(head_id) AS (\n    SELECT head_id FROM last_surface_event\n    UNION ALL\n    SELECT parent.inherited_surface_head_id\n      FROM console_trace_segments AS parent\n     WHERE parent.segment_id = NEW.parent_segment_id\n       AND NOT EXISTS (SELECT 1 FROM last_surface_event)\n  )\n  SELECT 1\n    FROM console_trace_segments AS parent\n    JOIN expected_surface AS expected\n      ON expected.head_id = NEW.inherited_surface_head_id\n    JOIN console_trace_surface_nodes AS head\n      ON head.node_id = expected.head_id\n   WHERE parent.segment_id = NEW.parent_segment_id\n     AND (\n       head.segment_id = parent.segment_id OR\n       EXISTS (\n         SELECT 1 FROM parent_inherited_chain\n          WHERE node_id = head.node_id\n       )\n     )\n)\nBEGIN\n  SELECT RAISE(\n    ABORT,\n    'inherited surface head must match the parent surface at the event boundary'\n  );\nEND",
            "CREATE TRIGGER console_trace_segments_no_delete\nBEFORE DELETE ON console_trace_segments\nWHEN console_trace_gc_delete_authorized('console_trace_segments') <> 1\nBEGIN SELECT RAISE(ABORT, 'trace GC deletion authorization required'); END",
            "CREATE TRIGGER console_trace_segments_no_update\nBEFORE UPDATE ON console_trace_segments BEGIN\n  SELECT RAISE(ABORT, 'console_trace_segments is append-only');\nEND",
            "CREATE TRIGGER console_trace_segments_parent_owner_guard\nBEFORE INSERT ON console_trace_segments\nWHEN NEW.parent_segment_id IS NOT NULL AND EXISTS (\n  WITH RECURSIVE segment_ancestry(segment_id, depth) AS (\n    SELECT NEW.parent_segment_id, 0\n    UNION ALL\n    SELECT segment.parent_segment_id, child.depth + 1\n      FROM console_trace_segments AS segment\n      JOIN segment_ancestry AS child\n        ON child.segment_id = segment.segment_id\n     WHERE segment.parent_segment_id IS NOT NULL\n  ),\n  effective_owner AS (\n    SELECT owner.attached\n      FROM segment_ancestry AS owned\n      JOIN console_trace_owners AS owner\n        ON owner.root_segment_id = owned.segment_id\n     ORDER BY owned.depth\n     LIMIT 1\n  )\n  SELECT 1 FROM effective_owner WHERE attached = 0\n)\nBEGIN\n  SELECT RAISE(ABORT, 'child segment cannot extend a detached owner prefix');\nEND",
            "CREATE TRIGGER console_trace_semantic_revisions_lineage\nBEFORE INSERT ON console_trace_semantic_revisions\nWHEN\n  (NEW.live_message_id IS NOT NULL AND NOT EXISTS (\n    SELECT 1\n      FROM messages AS source\n     WHERE source.id = NEW.live_message_id\n       AND source.id = NEW.source_message_id\n       AND source.conversation_id = NEW.source_conversation_id\n  )) OR\n  (NEW.predecessor_revision_id IS NOT NULL AND NOT EXISTS (\n    SELECT 1\n      FROM console_trace_semantic_revisions AS predecessor\n     WHERE predecessor.revision_id = NEW.predecessor_revision_id\n       AND predecessor.source_conversation_id = NEW.source_conversation_id\n       AND predecessor.source_message_id = NEW.source_message_id\n       AND predecessor.revision_sequence = NEW.revision_sequence - 1\n  ))\nBEGIN\n  SELECT RAISE(\n    ABORT,\n    'semantic revision locator or predecessor lineage is inconsistent'\n  );\nEND",
            "CREATE TRIGGER console_trace_semantic_revisions_locator_only\nBEFORE UPDATE ON console_trace_semantic_revisions\nWHEN\n  OLD.revision_id IS NOT NEW.revision_id OR\n  OLD.source_conversation_id IS NOT NEW.source_conversation_id OR\n  OLD.source_message_id IS NOT NEW.source_message_id OR\n  OLD.revision_sequence IS NOT NEW.revision_sequence OR\n  OLD.normalized_role IS NOT NEW.normalized_role OR\n  OLD.content_kind IS NOT NEW.content_kind OR\n  OLD.creation_reason IS NOT NEW.creation_reason OR\n  OLD.predecessor_revision_id IS NOT NEW.predecessor_revision_id OR\n  OLD.created_at IS NOT NEW.created_at OR\n  NOT (\n    OLD.live_message_id IS NOT NULL AND NEW.live_message_id IS NULL AND\n    OLD.live_locator_retired_at IS NULL AND\n    NEW.live_locator_retired_at IS NOT NULL\n  )\nBEGIN\n  SELECT RAISE(ABORT, 'semantic revision updates are limited to locator retirement');\nEND",
            "CREATE TRIGGER console_trace_semantic_revisions_no_delete\nBEFORE DELETE ON console_trace_semantic_revisions\nWHEN console_trace_gc_delete_authorized('console_trace_semantic_revisions') <> 1\nBEGIN SELECT RAISE(ABORT, 'trace GC deletion authorization required'); END",
            "CREATE TRIGGER console_trace_semantic_revisions_retirement_guard\nBEFORE UPDATE OF live_message_id, live_locator_retired_at\nON console_trace_semantic_revisions\nWHEN OLD.live_message_id IS NOT NULL AND (\n  NEW.live_message_id IS NOT NULL OR\n  NEW.live_locator_retired_at IS NULL OR\n  console_semantic_mutation_authorized(OLD.live_message_id, 'locator_retire') <> 1\n)\nBEGIN\n  SELECT RAISE(ABORT, 'semantic mutation authorization required for locator retirement');\nEND",
            "CREATE TRIGGER console_trace_surface_nodes_contiguous\nBEFORE INSERT ON console_trace_surface_nodes\nWHEN\n  (NEW.predecessor_node_id IS NULL AND (\n    NEW.sequence <> 0 OR EXISTS (\n      SELECT 1 FROM console_trace_segments AS segment\n       WHERE segment.segment_id = NEW.segment_id\n         AND segment.parent_segment_id IS NOT NULL\n    )\n  )) OR\n  (NEW.predecessor_node_id IS NOT NULL AND NOT EXISTS (\n    SELECT 1\n      FROM console_trace_surface_nodes AS predecessor\n      JOIN console_trace_segments AS segment\n        ON segment.segment_id = NEW.segment_id\n     WHERE predecessor.node_id = NEW.predecessor_node_id\n       AND predecessor.sequence = NEW.sequence - 1\n       AND (\n         (segment.parent_segment_id IS NULL AND\n          predecessor.segment_id = NEW.segment_id) OR\n         (segment.parent_segment_id IS NOT NULL AND (\n           predecessor.segment_id = NEW.segment_id OR\n           predecessor.node_id = segment.inherited_surface_head_id\n         ))\n       )\n  ))\nBEGIN\n  SELECT RAISE(\n    ABORT,\n    'surface node predecessor must be contiguous and within segment lineage'\n  );\nEND",
            "CREATE TRIGGER console_trace_surface_nodes_no_delete\nBEFORE DELETE ON console_trace_surface_nodes\nWHEN console_trace_gc_delete_authorized('console_trace_surface_nodes') <> 1\nBEGIN SELECT RAISE(ABORT, 'trace GC deletion authorization required'); END",
            "CREATE TRIGGER console_trace_surface_nodes_no_update\nBEFORE UPDATE ON console_trace_surface_nodes BEGIN\n  SELECT RAISE(ABORT, 'console_trace_surface_nodes is append-only');\nEND",
            "CREATE TRIGGER console_trace_surface_nodes_owner_guard\nBEFORE INSERT ON console_trace_surface_nodes\nWHEN NOT EXISTS (\n  WITH RECURSIVE segment_ancestry(segment_id, depth) AS (\n    SELECT NEW.segment_id, 0\n    UNION ALL\n    SELECT segment.parent_segment_id, child.depth + 1\n      FROM console_trace_segments AS segment\n      JOIN segment_ancestry AS child\n        ON child.segment_id = segment.segment_id\n     WHERE segment.parent_segment_id IS NOT NULL\n  ),\n  effective_owner AS (\n    SELECT owner.conversation_id, owner.attached\n      FROM segment_ancestry AS owned\n      JOIN console_trace_owners AS owner\n        ON owner.root_segment_id = owned.segment_id\n     ORDER BY owned.depth\n     LIMIT 1\n  )\n  SELECT 1\n    FROM effective_owner AS owner\n   WHERE owner.attached = 1\n     AND (\n       NEW.semantic_revision_id IS NULL OR EXISTS (\n         SELECT 1\n           FROM console_trace_semantic_revisions AS revision\n          WHERE revision.revision_id = NEW.semantic_revision_id\n            AND revision.source_conversation_id = owner.conversation_id\n       )\n     )\n)\nBEGIN\n  SELECT RAISE(\n    ABORT,\n    'surface node requires one active effective owner and matching revision domain'\n  );\nEND",
            "CREATE TRIGGER console_trace_surface_replacements_lineage\nBEFORE INSERT ON console_trace_surface_replacements\nWHEN NOT EXISTS (\n  WITH RECURSIVE\n  inherited_chain(node_id, predecessor_node_id) AS (\n    SELECT node.node_id, node.predecessor_node_id\n      FROM console_trace_segments AS segment\n      JOIN console_trace_surface_nodes AS node\n        ON node.node_id = segment.inherited_surface_head_id\n     WHERE segment.segment_id = NEW.segment_id\n    UNION ALL\n    SELECT node.node_id, node.predecessor_node_id\n      FROM console_trace_surface_nodes AS node\n      JOIN inherited_chain AS successor\n        ON successor.predecessor_node_id = node.node_id\n  ),\n  predecessor_chain(node_id, predecessor_node_id) AS (\n    SELECT node.node_id, node.predecessor_node_id\n      FROM console_trace_surface_nodes AS node\n     WHERE node.node_id = NEW.predecessor_head_id\n    UNION ALL\n    SELECT node.node_id, node.predecessor_node_id\n      FROM console_trace_surface_nodes AS node\n      JOIN predecessor_chain AS successor\n        ON successor.predecessor_node_id = node.node_id\n  ),\n  replacement_chain(node_id, predecessor_node_id) AS (\n    SELECT node.node_id, node.predecessor_node_id\n      FROM console_trace_surface_nodes AS node\n     WHERE node.node_id = NEW.replacement_node_id\n    UNION ALL\n    SELECT node.node_id, node.predecessor_node_id\n      FROM console_trace_surface_nodes AS node\n      JOIN replacement_chain AS successor\n        ON successor.predecessor_node_id = node.node_id\n  )\n  SELECT 1\n    FROM console_trace_segments AS segment\n    JOIN console_trace_surface_nodes AS predecessor_head\n      ON predecessor_head.node_id = NEW.predecessor_head_id\n    JOIN console_trace_surface_nodes AS replacement\n      ON replacement.node_id = NEW.replacement_node_id\n   WHERE segment.segment_id = NEW.segment_id\n     AND (\n       (segment.parent_segment_id IS NULL AND\n        predecessor_head.segment_id = NEW.segment_id) OR\n       (segment.parent_segment_id IS NOT NULL AND (\n         (predecessor_head.segment_id = NEW.segment_id AND EXISTS (\n           SELECT 1 FROM predecessor_chain\n            WHERE node_id = segment.inherited_surface_head_id\n         )) OR\n         EXISTS (\n           SELECT 1 FROM inherited_chain\n            WHERE node_id = predecessor_head.node_id\n         )\n       ))\n     )\n     AND replacement.segment_id = NEW.segment_id\n     AND replacement.node_id <> predecessor_head.node_id\n     AND EXISTS (\n       SELECT 1 FROM predecessor_chain\n        WHERE node_id = NEW.start_node_id\n     )\n     AND EXISTS (\n       SELECT 1 FROM predecessor_chain\n        WHERE node_id = NEW.end_node_id\n     )\n     AND EXISTS (\n       SELECT 1 FROM replacement_chain\n        WHERE node_id = NEW.predecessor_head_id\n     )\n)\nBEGIN\n  SELECT RAISE(ABORT, 'surface replacement references must remain within lineage');\nEND",
            "CREATE TRIGGER console_trace_surface_replacements_no_delete\nBEFORE DELETE ON console_trace_surface_replacements\nWHEN console_trace_gc_delete_authorized('console_trace_surface_replacements') <> 1\nBEGIN SELECT RAISE(ABORT, 'trace GC deletion authorization required'); END",
            "CREATE TRIGGER console_trace_surface_replacements_no_update\nBEFORE UPDATE ON console_trace_surface_replacements BEGIN\n  SELECT RAISE(ABORT, 'console_trace_surface_replacements is append-only');\nEND",
            "CREATE TRIGGER console_trace_surface_replacements_owner_guard\nBEFORE INSERT ON console_trace_surface_replacements\nWHEN NOT EXISTS (\n  WITH RECURSIVE segment_ancestry(segment_id, depth) AS (\n    SELECT NEW.segment_id, 0\n    UNION ALL\n    SELECT segment.parent_segment_id, child.depth + 1\n      FROM console_trace_segments AS segment\n      JOIN segment_ancestry AS child\n        ON child.segment_id = segment.segment_id\n     WHERE segment.parent_segment_id IS NOT NULL\n  ),\n  effective_owner AS (\n    SELECT owner.attached\n      FROM segment_ancestry AS owned\n      JOIN console_trace_owners AS owner\n        ON owner.root_segment_id = owned.segment_id\n     ORDER BY owned.depth\n     LIMIT 1\n  )\n  SELECT 1 FROM effective_owner WHERE attached = 1\n)\nBEGIN\n  SELECT RAISE(\n    ABORT,\n    'surface replacement requires one active effective owner'\n  );\nEND",
            "CREATE TRIGGER conversation_dictionary_index_ad\nAFTER DELETE ON conversations BEGIN\n  DELETE FROM conversation_dictionary_attachments WHERE conversation_id = OLD.id;\n  DELETE FROM conversation_dictionary_unresolved  WHERE conversation_id = OLD.id;\nEND",
            "CREATE TRIGGER conversation_dictionary_index_ai\nAFTER INSERT ON conversations\nWHEN NEW.metadata LIKE '%active_dictionaries%'\nBEGIN\n  INSERT OR IGNORE INTO conversation_dictionary_attachments(conversation_id, dictionary_id)\n  SELECT NEW.id, CAST(element.value AS INTEGER)\n    FROM json_each(\n           CASE WHEN json_valid(NEW.metadata) THEN NEW.metadata ELSE '{}' END,\n           '$.active_dictionaries'\n         ) AS element\n   WHERE json_type(CASE WHEN json_valid(NEW.metadata) THEN NEW.metadata ELSE '{}' END) = 'object'\n     AND json_type(CASE WHEN json_valid(NEW.metadata) THEN NEW.metadata ELSE '{}' END,\n                   '$.active_dictionaries') = 'array'\n     AND element.type = 'integer'\n     AND typeof(element.value) = 'integer';\n\n  INSERT OR IGNORE INTO conversation_dictionary_unresolved(conversation_id)\n  SELECT NEW.id\n   WHERE json_valid(NEW.metadata) = 0\n      OR (length(NEW.metadata) - length(replace(NEW.metadata, 'active_dictionaries', ''))) / 19 <> 1\n      OR EXISTS (\n           SELECT 1\n             FROM json_each(\n                    CASE WHEN json_valid(NEW.metadata) THEN NEW.metadata ELSE '{}' END,\n                    '$.active_dictionaries'\n                  ) AS element\n            WHERE json_type(CASE WHEN json_valid(NEW.metadata) THEN NEW.metadata ELSE '{}' END,\n                            '$.active_dictionaries') = 'array'\n              AND element.type NOT IN ('null', 'object', 'array')\n              AND NOT (element.type = 'integer' AND typeof(element.value) = 'integer')\n         );\nEND",
            "CREATE TRIGGER conversation_dictionary_index_au\nAFTER UPDATE ON conversations\nWHEN NEW.metadata IS NOT OLD.metadata OR NEW.id <> OLD.id\nBEGIN\n  DELETE FROM conversation_dictionary_attachments\n   WHERE conversation_id IN (OLD.id, NEW.id);\n  DELETE FROM conversation_dictionary_unresolved\n   WHERE conversation_id IN (OLD.id, NEW.id);\n\n  INSERT OR IGNORE INTO conversation_dictionary_attachments(conversation_id, dictionary_id)\n  SELECT NEW.id, CAST(element.value AS INTEGER)\n    FROM json_each(\n           CASE WHEN json_valid(NEW.metadata) THEN NEW.metadata ELSE '{}' END,\n           '$.active_dictionaries'\n         ) AS element\n   WHERE NEW.metadata LIKE '%active_dictionaries%'\n     AND json_type(CASE WHEN json_valid(NEW.metadata) THEN NEW.metadata ELSE '{}' END) = 'object'\n     AND json_type(CASE WHEN json_valid(NEW.metadata) THEN NEW.metadata ELSE '{}' END,\n                   '$.active_dictionaries') = 'array'\n     AND element.type = 'integer'\n     AND typeof(element.value) = 'integer';\n\n  INSERT OR IGNORE INTO conversation_dictionary_unresolved(conversation_id)\n  SELECT NEW.id\n   WHERE NEW.metadata LIKE '%active_dictionaries%'\n     AND (json_valid(NEW.metadata) = 0\n      OR (length(NEW.metadata) - length(replace(NEW.metadata, 'active_dictionaries', ''))) / 19 <> 1\n      OR EXISTS (\n           SELECT 1\n             FROM json_each(\n                    CASE WHEN json_valid(NEW.metadata) THEN NEW.metadata ELSE '{}' END,\n                    '$.active_dictionaries'\n                  ) AS element\n            WHERE json_type(CASE WHEN json_valid(NEW.metadata) THEN NEW.metadata ELSE '{}' END,\n                            '$.active_dictionaries') = 'array'\n              AND element.type NOT IN ('null', 'object', 'array')\n              AND NOT (element.type = 'integer' AND typeof(element.value) = 'integer')\n         ));\nEND",
            "CREATE TRIGGER conversations_ad\nAFTER DELETE ON conversations BEGIN\n  INSERT INTO conversations_fts(conversations_fts,rowid,title)\n  SELECT 'delete',old.rowid,old.title\n  WHERE old.title IS NOT NULL;\nEND",
            "CREATE TRIGGER conversations_ai\nAFTER INSERT ON conversations BEGIN\n  INSERT INTO conversations_fts(rowid,title)\n  SELECT new.rowid,new.title\n  WHERE new.deleted = 0 AND new.title IS NOT NULL;\nEND",
            "CREATE TRIGGER conversations_au\nAFTER UPDATE ON conversations BEGIN\n  INSERT INTO conversations_fts(conversations_fts,rowid,title)\n  SELECT 'delete',old.rowid,old.title\n  WHERE old.deleted = 0 AND old.title IS NOT NULL;\n\n  INSERT INTO conversations_fts(rowid,title)\n  SELECT new.rowid,new.title\n  WHERE new.deleted = 0 AND new.title IS NOT NULL;\nEND",
            "CREATE TRIGGER conversations_sync_create\nAFTER INSERT ON conversations BEGIN\n  INSERT INTO sync_log(entity,entity_id,operation,timestamp,client_id,version,payload)\n  VALUES('conversations',NEW.id,'create',NEW.last_modified,NEW.client_id,NEW.version,\n         json_object('id',NEW.id,'root_id',NEW.root_id,'forked_from_message_id',NEW.forked_from_message_id,\n                     'parent_conversation_id',NEW.parent_conversation_id,'character_id',NEW.character_id,\n                     'assistant_kind',NEW.assistant_kind,'assistant_id',NEW.assistant_id,\n                     'persona_memory_mode',NEW.persona_memory_mode,'scope_type',NEW.scope_type,\n                     'workspace_id',NEW.workspace_id,'state',NEW.state,'topic_label',NEW.topic_label,\n                     'topic_label_source',NEW.topic_label_source,'topic_last_tagged_at',NEW.topic_last_tagged_at,\n                     'topic_last_tagged_message_id',NEW.topic_last_tagged_message_id,'cluster_id',NEW.cluster_id,\n                     'source',NEW.source,'external_ref',NEW.external_ref,\n                     'runtime_backend',NEW.runtime_backend,'discovery_owner',NEW.discovery_owner,\n                     'discovery_entity_id',NEW.discovery_entity_id,'system_prompt',NEW.system_prompt,\n                     'metadata',NEW.metadata,'thinking_history_policy',NEW.thinking_history_policy,\n                     'title',NEW.title,'rating',NEW.rating,'created_at',NEW.created_at,'last_modified',NEW.last_modified,\n                     'deleted',NEW.deleted,'client_id',NEW.client_id,'version',NEW.version));\nEND",
            "CREATE TRIGGER conversations_sync_delete\nAFTER UPDATE ON conversations\nWHEN OLD.deleted = 0 AND NEW.deleted = 1\nBEGIN\n  INSERT INTO sync_log(entity,entity_id,operation,timestamp,client_id,version,payload)\n  VALUES('conversations',NEW.id,'delete',NEW.last_modified,NEW.client_id,NEW.version,\n         json_object('id',NEW.id,'deleted',NEW.deleted,'last_modified',NEW.last_modified,\n                     'version',NEW.version,'client_id',NEW.client_id));\nEND",
            "CREATE TRIGGER conversations_sync_undelete\nAFTER UPDATE ON conversations\nWHEN OLD.deleted = 1 AND NEW.deleted = 0\nBEGIN\n  INSERT INTO sync_log(entity,entity_id,operation,timestamp,client_id,version,payload)\n  VALUES('conversations',NEW.id,'update',NEW.last_modified,NEW.client_id,NEW.version,\n         json_object('id',NEW.id,'root_id',NEW.root_id,'forked_from_message_id',NEW.forked_from_message_id,\n                     'parent_conversation_id',NEW.parent_conversation_id,'character_id',NEW.character_id,\n                     'assistant_kind',NEW.assistant_kind,'assistant_id',NEW.assistant_id,\n                     'persona_memory_mode',NEW.persona_memory_mode,'scope_type',NEW.scope_type,\n                     'workspace_id',NEW.workspace_id,'state',NEW.state,'topic_label',NEW.topic_label,\n                     'topic_label_source',NEW.topic_label_source,'topic_last_tagged_at',NEW.topic_last_tagged_at,\n                     'topic_last_tagged_message_id',NEW.topic_last_tagged_message_id,'cluster_id',NEW.cluster_id,\n                     'source',NEW.source,'external_ref',NEW.external_ref,\n                     'runtime_backend',NEW.runtime_backend,'discovery_owner',NEW.discovery_owner,\n                     'discovery_entity_id',NEW.discovery_entity_id,'system_prompt',NEW.system_prompt,\n                     'metadata',NEW.metadata,'thinking_history_policy',NEW.thinking_history_policy,\n                     'title',NEW.title,'rating',NEW.rating,'created_at',NEW.created_at,'last_modified',NEW.last_modified,\n                     'deleted',NEW.deleted,'client_id',NEW.client_id,'version',NEW.version));\nEND",
            "CREATE TRIGGER conversations_sync_update\nAFTER UPDATE ON conversations\nWHEN OLD.deleted = NEW.deleted AND (\n     OLD.title IS NOT NEW.title OR\n     OLD.rating IS NOT NEW.rating OR\n     OLD.forked_from_message_id IS NOT NEW.forked_from_message_id OR\n     OLD.parent_conversation_id IS NOT NEW.parent_conversation_id OR\n     OLD.character_id IS NOT NEW.character_id OR\n     OLD.assistant_kind IS NOT NEW.assistant_kind OR\n     OLD.assistant_id IS NOT NEW.assistant_id OR\n     OLD.persona_memory_mode IS NOT NEW.persona_memory_mode OR\n     OLD.scope_type IS NOT NEW.scope_type OR\n     OLD.workspace_id IS NOT NEW.workspace_id OR\n     OLD.state IS NOT NEW.state OR\n     OLD.topic_label IS NOT NEW.topic_label OR\n     OLD.topic_label_source IS NOT NEW.topic_label_source OR\n     OLD.topic_last_tagged_at IS NOT NEW.topic_last_tagged_at OR\n     OLD.topic_last_tagged_message_id IS NOT NEW.topic_last_tagged_message_id OR\n     OLD.cluster_id IS NOT NEW.cluster_id OR\n     OLD.source IS NOT NEW.source OR\n     OLD.external_ref IS NOT NEW.external_ref OR\n     OLD.runtime_backend IS NOT NEW.runtime_backend OR\n     OLD.discovery_owner IS NOT NEW.discovery_owner OR\n     OLD.discovery_entity_id IS NOT NEW.discovery_entity_id OR\n     OLD.system_prompt IS NOT NEW.system_prompt OR\n     OLD.metadata IS NOT NEW.metadata OR\n     OLD.thinking_history_policy IS NOT NEW.thinking_history_policy OR\n     OLD.root_id IS NOT NEW.root_id OR\n     OLD.created_at IS NOT NEW.created_at OR\n     OLD.client_id IS NOT NEW.client_id OR\n     (OLD.archived IS NEW.archived AND (\n         OLD.last_modified IS NOT NEW.last_modified OR\n         OLD.version IS NOT NEW.version)))\nBEGIN\n  INSERT INTO sync_log(entity,entity_id,operation,timestamp,client_id,version,payload)\n  VALUES('conversations',NEW.id,'update',NEW.last_modified,NEW.client_id,NEW.version,\n         json_object('id',NEW.id,'root_id',NEW.root_id,'forked_from_message_id',NEW.forked_from_message_id,\n                     'parent_conversation_id',NEW.parent_conversation_id,'character_id',NEW.character_id,\n                     'assistant_kind',NEW.assistant_kind,'assistant_id',NEW.assistant_id,\n                     'persona_memory_mode',NEW.persona_memory_mode,'scope_type',NEW.scope_type,\n                     'workspace_id',NEW.workspace_id,'state',NEW.state,'topic_label',NEW.topic_label,\n                     'topic_label_source',NEW.topic_label_source,'topic_last_tagged_at',NEW.topic_last_tagged_at,\n                     'topic_last_tagged_message_id',NEW.topic_last_tagged_message_id,'cluster_id',NEW.cluster_id,\n                     'source',NEW.source,'external_ref',NEW.external_ref,\n                     'runtime_backend',NEW.runtime_backend,'discovery_owner',NEW.discovery_owner,\n                     'discovery_entity_id',NEW.discovery_entity_id,'system_prompt',NEW.system_prompt,\n                     'metadata',NEW.metadata,'thinking_history_policy',NEW.thinking_history_policy,\n                     'title',NEW.title,'rating',NEW.rating,'created_at',NEW.created_at,'last_modified',NEW.last_modified,\n                     'deleted',NEW.deleted,'client_id',NEW.client_id,'version',NEW.version));\nEND",
            "CREATE TRIGGER flashcards_ad AFTER DELETE ON flashcards BEGIN\n    INSERT INTO flashcards_fts(flashcards_fts, rowid, front, back, tags)\n    VALUES('delete', old.rowid, old.front, old.back, old.tags);\nEND",
            "CREATE TRIGGER flashcards_ai AFTER INSERT ON flashcards BEGIN\n    INSERT INTO flashcards_fts(rowid, front, back, tags) \n    VALUES (new.rowid, new.front, new.back, new.tags);\nEND",
            "CREATE TRIGGER flashcards_au AFTER UPDATE ON flashcards BEGIN\n    INSERT INTO flashcards_fts(flashcards_fts, rowid, front, back, tags)\n    VALUES('delete', old.rowid, old.front, old.back, old.tags);\n    INSERT INTO flashcards_fts(rowid, front, back, tags)\n    VALUES (new.rowid, new.front, new.back, new.tags);\nEND",
            "CREATE TRIGGER keyword_collections_ad\nAFTER DELETE ON keyword_collections BEGIN\n  INSERT INTO keyword_collections_fts(keyword_collections_fts,rowid,name)\n  VALUES('delete',old.id,old.name);\nEND",
            "CREATE TRIGGER keyword_collections_ai\nAFTER INSERT ON keyword_collections BEGIN\n  INSERT INTO keyword_collections_fts(rowid,name)\n  SELECT new.id,new.name\n  WHERE new.deleted = 0;\nEND",
            "CREATE TRIGGER keyword_collections_au\nAFTER UPDATE ON keyword_collections BEGIN\n  INSERT INTO keyword_collections_fts(keyword_collections_fts,rowid,name)\n  SELECT 'delete',old.id,old.name\n  WHERE old.deleted = 0;\n\n  INSERT INTO keyword_collections_fts(rowid,name)\n  SELECT new.id,new.name\n  WHERE new.deleted = 0;\nEND",
            "CREATE TRIGGER keyword_collections_sync_create\nAFTER INSERT ON keyword_collections BEGIN\n  INSERT INTO sync_log(entity,entity_id,operation,timestamp,client_id,version,payload)\n  VALUES('keyword_collections',CAST(NEW.id AS TEXT),'create',NEW.last_modified,NEW.client_id,NEW.version,\n         json_object('id',NEW.id,'name',NEW.name,'parent_id',NEW.parent_id,'created_at',NEW.created_at,\n                     'last_modified',NEW.last_modified,'deleted',NEW.deleted,'client_id',NEW.client_id,'version',NEW.version));\nEND",
            "CREATE TRIGGER keyword_collections_sync_delete\nAFTER UPDATE ON keyword_collections\nWHEN OLD.deleted = 0 AND NEW.deleted = 1\nBEGIN\n  INSERT INTO sync_log(entity,entity_id,operation,timestamp,client_id,version,payload)\n  VALUES('keyword_collections',CAST(NEW.id AS TEXT),'delete',NEW.last_modified,NEW.client_id,NEW.version,\n         json_object('id',NEW.id,'deleted',NEW.deleted,'last_modified',NEW.last_modified,\n                     'version',NEW.version,'client_id',NEW.client_id));\nEND",
            "CREATE TRIGGER keyword_collections_sync_undelete\nAFTER UPDATE ON keyword_collections\nWHEN OLD.deleted = 1 AND NEW.deleted = 0\nBEGIN\n  INSERT INTO sync_log(entity,entity_id,operation,timestamp,client_id,version,payload)\n  VALUES('keyword_collections',CAST(NEW.id AS TEXT),'update',NEW.last_modified,NEW.client_id,NEW.version,\n         json_object('id',NEW.id,'name',NEW.name,'parent_id',NEW.parent_id,'created_at',NEW.created_at,\n                     'last_modified',NEW.last_modified,'deleted',NEW.deleted,'client_id',NEW.client_id,'version',NEW.version));\nEND",
            "CREATE TRIGGER keyword_collections_sync_update\nAFTER UPDATE ON keyword_collections\nWHEN OLD.deleted = NEW.deleted AND (\n     OLD.name IS NOT NEW.name OR\n     OLD.parent_id IS NOT NEW.parent_id OR\n     OLD.last_modified IS NOT NEW.last_modified OR\n     OLD.version IS NOT NEW.version)\nBEGIN\n  INSERT INTO sync_log(entity,entity_id,operation,timestamp,client_id,version,payload)\n  VALUES('keyword_collections',CAST(NEW.id AS TEXT),'update',NEW.last_modified,NEW.client_id,NEW.version,\n         json_object('id',NEW.id,'name',NEW.name,'parent_id',NEW.parent_id,'created_at',NEW.created_at,\n                     'last_modified',NEW.last_modified,'deleted',NEW.deleted,'client_id',NEW.client_id,'version',NEW.version));\nEND",
            "CREATE TRIGGER keywords_ai\nAFTER INSERT ON keywords BEGIN\n  INSERT INTO keywords_fts(rowid, keyword)\n  SELECT new.id, new.keyword\n  WHERE new.deleted = 0;\nEND",
            "CREATE TRIGGER keywords_au\nAFTER UPDATE ON keywords BEGIN\n  /* delete the old doc only if it was indexed */\n  INSERT INTO keywords_fts(keywords_fts, rowid, keyword)\n  SELECT 'delete', old.id, old.keyword\n  WHERE old.deleted = 0;\n\n  /* add the new doc if it should be indexed */\n  INSERT INTO keywords_fts(rowid, keyword)\n  SELECT new.id, new.keyword\n  WHERE new.deleted = 0;\nEND",
            "CREATE TRIGGER keywords_bd\nBEFORE DELETE ON keywords BEGIN\n  INSERT INTO keywords_fts(keywords_fts, rowid, keyword)\n  SELECT 'delete', old.id, old.keyword\n  WHERE old.deleted = 0;\nEND",
            "CREATE TRIGGER keywords_sync_create\nAFTER INSERT ON keywords BEGIN\n  INSERT INTO sync_log(entity,entity_id,operation,timestamp,client_id,version,payload)\n  VALUES('keywords',CAST(NEW.id AS TEXT),'create',NEW.last_modified,NEW.client_id,NEW.version,\n         json_object('id',NEW.id,'keyword',NEW.keyword,'created_at',NEW.created_at,\n                     'last_modified',NEW.last_modified,'deleted',NEW.deleted,'client_id',NEW.client_id,'version',NEW.version));\nEND",
            "CREATE TRIGGER keywords_sync_delete\nAFTER UPDATE ON keywords\nWHEN OLD.deleted = 0 AND NEW.deleted = 1\nBEGIN\n  INSERT INTO sync_log(entity,entity_id,operation,timestamp,client_id,version,payload)\n  VALUES('keywords',CAST(NEW.id AS TEXT),'delete',NEW.last_modified,NEW.client_id,NEW.version,\n         json_object('id',NEW.id,'deleted',NEW.deleted,'last_modified',NEW.last_modified,\n                     'version',NEW.version,'client_id',NEW.client_id));\nEND",
            "CREATE TRIGGER keywords_sync_undelete\nAFTER UPDATE ON keywords\nWHEN OLD.deleted = 1 AND NEW.deleted = 0\nBEGIN\n  INSERT INTO sync_log(entity,entity_id,operation,timestamp,client_id,version,payload)\n  VALUES('keywords',CAST(NEW.id AS TEXT),'update',NEW.last_modified,NEW.client_id,NEW.version,\n         json_object('id',NEW.id,'keyword',NEW.keyword,'created_at',NEW.created_at,\n                     'last_modified',NEW.last_modified,'deleted',NEW.deleted,'client_id',NEW.client_id,'version',NEW.version));\nEND",
            "CREATE TRIGGER keywords_sync_update\nAFTER UPDATE ON keywords\nWHEN OLD.deleted = NEW.deleted AND (\n     OLD.keyword IS NOT NEW.keyword OR -- Though keyword itself is unlikely to change if it's the unique identifier\n     OLD.last_modified IS NOT NEW.last_modified OR\n     OLD.version IS NOT NEW.version)\nBEGIN\n  INSERT INTO sync_log(entity,entity_id,operation,timestamp,client_id,version,payload)\n  VALUES('keywords',CAST(NEW.id AS TEXT),'update',NEW.last_modified,NEW.client_id,NEW.version,\n         json_object('id',NEW.id,'keyword',NEW.keyword,'created_at',NEW.created_at,\n                     'last_modified',NEW.last_modified,'deleted',NEW.deleted,'client_id',NEW.client_id,'version',NEW.version));\nEND",
            "CREATE TRIGGER message_attachments_semantic_delete_guard\nBEFORE DELETE ON message_attachments\nWHEN EXISTS (\n  SELECT 1\n    FROM console_trace_semantic_revisions AS revision\n   WHERE revision.live_message_id = OLD.message_id\n) AND console_semantic_mutation_authorized(OLD.message_id, 'attachment_delete') <> 1\nBEGIN\n  SELECT RAISE(ABORT, 'semantic mutation authorization required for attachment delete');\nEND",
            "CREATE TRIGGER message_attachments_semantic_insert_guard\nBEFORE INSERT ON message_attachments\nWHEN EXISTS (\n  SELECT 1\n    FROM console_trace_semantic_revisions AS revision\n   WHERE revision.live_message_id = NEW.message_id\n) AND console_semantic_mutation_authorized(NEW.message_id, 'attachment_insert') <> 1\nBEGIN\n  SELECT RAISE(ABORT, 'semantic mutation authorization required for attachment insert');\nEND",
            "CREATE TRIGGER message_attachments_semantic_update_guard\nBEFORE UPDATE ON message_attachments\nWHEN (\n  EXISTS (\n    SELECT 1\n      FROM console_trace_semantic_revisions AS revision\n     WHERE revision.live_message_id = OLD.message_id\n  ) OR EXISTS (\n    SELECT 1\n      FROM console_trace_semantic_revisions AS revision\n     WHERE revision.live_message_id = NEW.message_id\n  )\n) AND (\n  console_semantic_mutation_authorized(OLD.message_id, 'attachment_update') <> 1 OR\n  OLD.message_id IS NOT NEW.message_id\n)\nBEGIN\n  SELECT RAISE(ABORT, 'semantic mutation authorization required for attachment update');\nEND",
            "CREATE TRIGGER messages_ad\nAFTER DELETE ON messages BEGIN\n  INSERT INTO messages_fts(messages_fts,rowid,content)\n  SELECT 'delete',old.rowid,old.content\n  WHERE EXISTS (SELECT 1 FROM messages_fts_docsize WHERE rowid = old.rowid);\nEND",
            "CREATE TRIGGER messages_ai\nAFTER INSERT ON messages BEGIN\n  INSERT INTO messages_fts(rowid,content)\n  SELECT new.rowid,new.content\n  WHERE new.deleted = 0;\nEND",
            "CREATE TRIGGER messages_au\nAFTER UPDATE OF content, deleted ON messages BEGIN\n  INSERT INTO messages_fts(messages_fts,rowid,content)\n  SELECT 'delete',old.rowid,old.content\n  WHERE old.deleted = 0\n    AND EXISTS (SELECT 1 FROM messages_fts_docsize WHERE rowid = old.rowid);\n\n  INSERT INTO messages_fts(rowid,content)\n  SELECT new.rowid,new.content\n  WHERE new.deleted = 0;\nEND",
            "CREATE TRIGGER messages_semantic_delete_guard\nBEFORE DELETE ON messages\nWHEN EXISTS (\n  SELECT 1\n    FROM console_trace_semantic_revisions AS revision\n   WHERE revision.live_message_id = OLD.id\n) AND console_semantic_mutation_authorized(OLD.id, 'message_delete') <> 1\nBEGIN\n  SELECT RAISE(ABORT, 'semantic mutation authorization required for message delete');\nEND",
            "CREATE TRIGGER messages_semantic_update_guard\nBEFORE UPDATE OF\n  id, conversation_id, parent_message_id, sender, role, content, image_data,\n  image_mime_type, provider_continuation_json, thinking_blocks_json,\n  assistant_generation_state\nON messages\nWHEN EXISTS (\n  SELECT 1\n    FROM console_trace_semantic_revisions AS revision\n   WHERE revision.live_message_id = OLD.id\n) AND (\n  OLD.id IS NOT NEW.id OR\n  OLD.conversation_id IS NOT NEW.conversation_id OR\n  OLD.parent_message_id IS NOT NEW.parent_message_id OR\n  OLD.sender IS NOT NEW.sender OR\n  OLD.role IS NOT NEW.role OR\n  OLD.content IS NOT NEW.content OR\n  OLD.image_data IS NOT NEW.image_data OR\n  OLD.image_mime_type IS NOT NEW.image_mime_type OR\n  OLD.provider_continuation_json IS NOT NEW.provider_continuation_json OR\n  OLD.thinking_blocks_json IS NOT NEW.thinking_blocks_json OR\n  OLD.assistant_generation_state IS NOT NEW.assistant_generation_state\n) AND console_semantic_mutation_authorized(OLD.id, 'message_update') <> 1\nBEGIN\n  SELECT RAISE(ABORT, 'semantic mutation authorization required for message update');\nEND",
            "CREATE TRIGGER messages_sync_create\nAFTER INSERT ON messages BEGIN\n  INSERT INTO sync_log(entity,entity_id,operation,timestamp,client_id,version,payload)\n  VALUES('messages',NEW.id,'create',NEW.last_modified,NEW.client_id,NEW.version,\n         json_object('id',NEW.id,'conversation_id',NEW.conversation_id,'parent_message_id',NEW.parent_message_id,\n                     'sender',NEW.sender,'content',NEW.content,\n                     'image_mime_type',NEW.image_mime_type,\n                     'provider_continuation_json',NEW.provider_continuation_json,\n                     'thinking_blocks_json',NEW.thinking_blocks_json,\n                     'assistant_generation_state',NEW.assistant_generation_state,\n                     'timestamp',NEW.timestamp,'ranking',NEW.ranking,\n                     'last_modified',NEW.last_modified,'deleted',NEW.deleted,'client_id',NEW.client_id,'version',NEW.version));\nEND",
            "CREATE TRIGGER messages_sync_delete\nAFTER UPDATE ON messages\nWHEN OLD.deleted = 0 AND NEW.deleted = 1\nBEGIN\n  INSERT INTO sync_log(entity,entity_id,operation,timestamp,client_id,version,payload)\n  VALUES('messages',NEW.id,'delete',NEW.last_modified,NEW.client_id,NEW.version,\n         json_object('id',NEW.id,'deleted',NEW.deleted,'last_modified',NEW.last_modified,\n                     'assistant_generation_state',NEW.assistant_generation_state,\n                     'version',NEW.version,'client_id',NEW.client_id));\nEND",
            "CREATE TRIGGER messages_sync_undelete\nAFTER UPDATE ON messages\nWHEN OLD.deleted = 1 AND NEW.deleted = 0\nBEGIN\n  INSERT INTO sync_log(entity,entity_id,operation,timestamp,client_id,version,payload)\n  VALUES('messages',NEW.id,'update',NEW.last_modified,NEW.client_id,NEW.version,\n         json_object('id',NEW.id,'conversation_id',NEW.conversation_id,'parent_message_id',NEW.parent_message_id,\n                     'sender',NEW.sender,'content',NEW.content,\n                     'image_mime_type',NEW.image_mime_type,\n                     'provider_continuation_json',NEW.provider_continuation_json,\n                     'thinking_blocks_json',NEW.thinking_blocks_json,\n                     'assistant_generation_state',NEW.assistant_generation_state,\n                     'timestamp',NEW.timestamp,'ranking',NEW.ranking,\n                     'last_modified',NEW.last_modified,'deleted',NEW.deleted,'client_id',NEW.client_id,'version',NEW.version));\nEND",
            "CREATE TRIGGER messages_sync_update\nAFTER UPDATE ON messages\nWHEN OLD.deleted = NEW.deleted AND (\n     OLD.content IS NOT NEW.content OR\n     OLD.image_data IS NOT NEW.image_data OR\n     OLD.image_mime_type IS NOT NEW.image_mime_type OR\n     OLD.provider_continuation_json IS NOT NEW.provider_continuation_json OR\n     OLD.thinking_blocks_json IS NOT NEW.thinking_blocks_json OR\n     OLD.assistant_generation_state IS NOT NEW.assistant_generation_state OR\n     OLD.ranking IS NOT NEW.ranking OR\n     OLD.parent_message_id IS NOT NEW.parent_message_id OR\n     OLD.last_modified IS NOT NEW.last_modified OR\n     OLD.version IS NOT NEW.version)\nBEGIN\n  INSERT INTO sync_log(entity,entity_id,operation,timestamp,client_id,version,payload)\n  VALUES('messages',NEW.id,'update',NEW.last_modified,NEW.client_id,NEW.version,\n         json_object('id',NEW.id,'conversation_id',NEW.conversation_id,'parent_message_id',NEW.parent_message_id,\n                     'sender',NEW.sender,'content',NEW.content,\n                     'image_mime_type',NEW.image_mime_type,\n                     'provider_continuation_json',NEW.provider_continuation_json,\n                     'thinking_blocks_json',NEW.thinking_blocks_json,\n                     'assistant_generation_state',NEW.assistant_generation_state,\n                     'timestamp',NEW.timestamp,'ranking',NEW.ranking,\n                     'last_modified',NEW.last_modified,'deleted',NEW.deleted,'client_id',NEW.client_id,'version',NEW.version));\nEND",
            "CREATE TRIGGER mindmap_nodes_ad AFTER DELETE ON mindmap_nodes BEGIN\n    DELETE FROM mindmap_nodes_fts WHERE rowid = old.rowid;\nEND",
            "CREATE TRIGGER mindmap_nodes_ai AFTER INSERT ON mindmap_nodes BEGIN\n    INSERT INTO mindmap_nodes_fts(rowid, text) \n    VALUES (new.rowid, new.text);\nEND",
            "CREATE TRIGGER mindmap_nodes_au AFTER UPDATE ON mindmap_nodes BEGIN\n    DELETE FROM mindmap_nodes_fts WHERE rowid = old.rowid;\n    INSERT INTO mindmap_nodes_fts(rowid, text) \n    VALUES (new.rowid, new.text);\nEND",
            "CREATE TRIGGER notes_ad\nAFTER DELETE ON notes BEGIN\n  INSERT INTO notes_fts(notes_fts,rowid,title,content)\n  VALUES('delete',old.rowid,old.title,old.content);\nEND",
            "CREATE TRIGGER notes_ai\nAFTER INSERT ON notes BEGIN\n  INSERT INTO notes_fts(rowid,title,content)\n  SELECT new.rowid,new.title,new.content\n  WHERE new.deleted = 0;\nEND",
            "CREATE TRIGGER notes_au\nAFTER UPDATE ON notes BEGIN\n  INSERT INTO notes_fts(notes_fts,rowid,title,content)\n  SELECT 'delete',old.rowid,old.title,old.content\n  WHERE old.deleted = 0;\n\n  INSERT INTO notes_fts(rowid,title,content)\n  SELECT new.rowid,new.title,new.content\n  WHERE new.deleted = 0;\nEND",
            "CREATE TRIGGER notes_sync_create\nAFTER INSERT ON notes BEGIN\n  INSERT INTO sync_log(entity,entity_id,operation,timestamp,client_id,version,payload)\n  VALUES('notes',NEW.id,'create',NEW.last_modified,NEW.client_id,NEW.version,\n         json_object('id',NEW.id,'title',NEW.title,'content',NEW.content,'created_at',NEW.created_at,\n                     'last_modified',NEW.last_modified,'deleted',NEW.deleted,'client_id',NEW.client_id,'version',NEW.version));\nEND",
            "CREATE TRIGGER notes_sync_delete\nAFTER UPDATE ON notes\nWHEN OLD.deleted = 0 AND NEW.deleted = 1\nBEGIN\n  INSERT INTO sync_log(entity,entity_id,operation,timestamp,client_id,version,payload)\n  VALUES('notes',NEW.id,'delete',NEW.last_modified,NEW.client_id,NEW.version,\n         json_object('id',NEW.id,'deleted',NEW.deleted,'last_modified',NEW.last_modified,\n                     'version',NEW.version,'client_id',NEW.client_id));\nEND",
            "CREATE TRIGGER notes_sync_undelete\nAFTER UPDATE ON notes\nWHEN OLD.deleted = 1 AND NEW.deleted = 0\nBEGIN\n  INSERT INTO sync_log(entity,entity_id,operation,timestamp,client_id,version,payload)\n  VALUES('notes',NEW.id,'update',NEW.last_modified,NEW.client_id,NEW.version,\n         json_object('id',NEW.id,'title',NEW.title,'content',NEW.content,'created_at',NEW.created_at,\n                     'last_modified',NEW.last_modified,'deleted',NEW.deleted,'client_id',NEW.client_id,'version',NEW.version));\nEND",
            "CREATE TRIGGER notes_sync_update\nAFTER UPDATE ON notes\nWHEN OLD.deleted = NEW.deleted AND (\n     OLD.title IS NOT NEW.title OR\n     OLD.content IS NOT NEW.content OR\n     OLD.last_modified IS NOT NEW.last_modified OR\n     OLD.version IS NOT NEW.version)\nBEGIN\n  INSERT INTO sync_log(entity,entity_id,operation,timestamp,client_id,version,payload)\n  VALUES('notes',NEW.id,'update',NEW.last_modified,NEW.client_id,NEW.version,\n         json_object('id',NEW.id,'title',NEW.title,'content',NEW.content,'created_at',NEW.created_at,\n                     'last_modified',NEW.last_modified,'deleted',NEW.deleted,'client_id',NEW.client_id,'version',NEW.version));\nEND",
            "CREATE TRIGGER sync_log_prune_character_cards\nAFTER UPDATE ON character_cards\nWHEN NEW.version > 1\nBEGIN\n  DELETE FROM sync_log\n   WHERE entity = 'character_cards'\n     AND entity_id = CAST(NEW.id AS TEXT)\n     AND version < NEW.version;\nEND",
            "CREATE TRIGGER sync_log_prune_character_cards_hard\nAFTER DELETE ON character_cards\nBEGIN\n  DELETE FROM sync_log\n   WHERE entity = 'character_cards' AND entity_id = CAST(OLD.id AS TEXT);\nEND",
            "CREATE TRIGGER sync_log_prune_chat_dictionaries\nAFTER INSERT ON sync_log\nWHEN NEW.entity = 'chat_dictionaries'\nBEGIN\n  DELETE FROM sync_log\n   WHERE entity = 'chat_dictionaries'\n     AND entity_id = NEW.entity_id\n     AND (version < NEW.version\n          OR (operation <> 'delete'\n              AND (change_id < NEW.change_id\n                   OR NOT EXISTS (SELECT 1 FROM chat_dictionaries AS src\n                                   WHERE CAST(src.id AS TEXT) = NEW.entity_id\n                                     AND src.deleted = 0))));\nEND",
            "CREATE TRIGGER sync_log_prune_chat_dictionaries_hard\nAFTER DELETE ON chat_dictionaries\nBEGIN\n  DELETE FROM sync_log\n   WHERE entity = 'chat_dictionaries' AND entity_id = CAST(OLD.id AS TEXT);\nEND",
            "CREATE TRIGGER sync_log_prune_conversations\nAFTER INSERT ON sync_log\nWHEN NEW.entity = 'conversations'\nBEGIN\n  DELETE FROM sync_log\n   WHERE entity = 'conversations'\n     AND entity_id = NEW.entity_id\n     AND version < (\n         SELECT MAX(frontier.version) FROM sync_log AS frontier\n          WHERE frontier.entity = 'conversations'\n            AND frontier.entity_id = NEW.entity_id);\nEND",
            "CREATE TRIGGER sync_log_prune_conversations_hard\nAFTER DELETE ON conversations\nBEGIN\n  DELETE FROM sync_log\n   WHERE entity = 'conversations' AND entity_id = OLD.id;\nEND",
            "CREATE TRIGGER sync_log_prune_keyword_collections\nAFTER UPDATE ON keyword_collections\nWHEN NEW.version > 1\nBEGIN\n  DELETE FROM sync_log\n   WHERE entity = 'keyword_collections'\n     AND entity_id = CAST(NEW.id AS TEXT)\n     AND version < NEW.version;\nEND",
            "CREATE TRIGGER sync_log_prune_keyword_collections_hard\nAFTER DELETE ON keyword_collections\nBEGIN\n  DELETE FROM sync_log\n   WHERE entity = 'keyword_collections' AND entity_id = CAST(OLD.id AS TEXT);\nEND",
            "CREATE TRIGGER sync_log_prune_keywords\nAFTER UPDATE ON keywords\nWHEN NEW.version > 1\nBEGIN\n  DELETE FROM sync_log\n   WHERE entity = 'keywords'\n     AND entity_id = CAST(NEW.id AS TEXT)\n     AND version < NEW.version;\nEND",
            "CREATE TRIGGER sync_log_prune_keywords_hard\nAFTER DELETE ON keywords\nBEGIN\n  DELETE FROM sync_log\n   WHERE entity = 'keywords' AND entity_id = CAST(OLD.id AS TEXT);\nEND",
            "CREATE TRIGGER sync_log_prune_messages\nAFTER UPDATE ON messages\nWHEN NEW.version > 1\nBEGIN\n  DELETE FROM sync_log\n   WHERE entity = 'messages'\n     AND entity_id = NEW.id\n     AND version < (CASE WHEN NEW.deleted = 1\n                         THEN NEW.version\n                         ELSE NEW.version - 1 END);\nEND",
            "CREATE TRIGGER sync_log_prune_messages_hard\nAFTER DELETE ON messages\nBEGIN\n  DELETE FROM sync_log\n   WHERE entity = 'messages' AND entity_id = OLD.id;\nEND",
            "CREATE TRIGGER sync_log_prune_notes\nAFTER UPDATE ON notes\nWHEN NEW.version > 1\nBEGIN\n  DELETE FROM sync_log\n   WHERE entity = 'notes'\n     AND entity_id = NEW.id\n     AND version < NEW.version;\nEND",
            "CREATE TRIGGER sync_log_prune_notes_hard\nAFTER DELETE ON notes\nBEGIN\n  DELETE FROM sync_log\n   WHERE entity = 'notes' AND entity_id = OLD.id;\nEND",
            "CREATE TRIGGER sync_log_prune_world_book_entries\nAFTER INSERT ON sync_log\nWHEN NEW.entity = 'world_book_entries'\nBEGIN\n  DELETE FROM sync_log\n   WHERE entity = 'world_book_entries'\n     AND entity_id = NEW.entity_id\n     AND operation <> 'delete'\n     AND (change_id < NEW.change_id\n          OR NOT EXISTS (SELECT 1 FROM world_book_entries AS src\n                          WHERE CAST(src.id AS TEXT) = NEW.entity_id));\nEND",
            "CREATE TRIGGER sync_log_prune_world_book_entries_hard\nAFTER DELETE ON world_book_entries\nBEGIN\n  DELETE FROM sync_log\n   WHERE entity = 'world_book_entries'\n     AND entity_id = CAST(OLD.id AS TEXT)\n     AND operation <> 'delete';\nEND",
            "CREATE TRIGGER sync_log_prune_world_books\nAFTER INSERT ON sync_log\nWHEN NEW.entity = 'world_books'\nBEGIN\n  DELETE FROM sync_log\n   WHERE entity = 'world_books'\n     AND entity_id = NEW.entity_id\n     AND (version < NEW.version\n          OR (operation <> 'delete'\n              AND (change_id < NEW.change_id\n                   OR NOT EXISTS (SELECT 1 FROM world_books AS src\n                                   WHERE CAST(src.id AS TEXT) = NEW.entity_id\n                                     AND src.deleted = 0))));\nEND",
            "CREATE TRIGGER sync_log_prune_world_books_hard\nAFTER DELETE ON world_books\nBEGIN\n  DELETE FROM sync_log\n   WHERE entity = 'world_books' AND entity_id = CAST(OLD.id AS TEXT);\nEND",
            "CREATE TRIGGER topics_ad AFTER DELETE ON topics BEGIN\n    DELETE FROM topics_fts WHERE rowid = old.rowid;\nEND",
            "CREATE TRIGGER topics_ai AFTER INSERT ON topics BEGIN\n    INSERT INTO topics_fts(rowid, title, content) \n    VALUES (new.rowid, new.title, new.content);\nEND",
            "CREATE TRIGGER topics_au AFTER UPDATE ON topics BEGIN\n    DELETE FROM topics_fts WHERE rowid = old.rowid;\n    INSERT INTO topics_fts(rowid, title, content) \n    VALUES (new.rowid, new.title, new.content);\nEND",
            "CREATE TRIGGER world_book_entries_ad\nAFTER DELETE ON world_book_entries BEGIN\n  DELETE FROM world_book_entries_fts WHERE rowid = OLD.id;\nEND",
            "CREATE TRIGGER world_book_entries_ai\nAFTER INSERT ON world_book_entries BEGIN\n  INSERT INTO world_book_entries_fts(rowid, keys, content)\n  VALUES(NEW.id, NEW.keys, NEW.content);\nEND",
            "CREATE TRIGGER world_book_entries_au\nAFTER UPDATE ON world_book_entries BEGIN\n  INSERT INTO world_book_entries_fts(world_book_entries_fts, rowid, keys, content)\n  VALUES('delete', OLD.id, OLD.keys, OLD.content);\n  \n  INSERT INTO world_book_entries_fts(rowid, keys, content)\n  VALUES(NEW.id, NEW.keys, NEW.content);\nEND",
            "CREATE TRIGGER world_book_entries_sync_create\nAFTER INSERT ON world_book_entries BEGIN\n  INSERT INTO sync_log(entity, entity_id, operation, timestamp, client_id, version, payload)\n  VALUES('world_book_entries', CAST(NEW.id AS TEXT), 'create', NEW.last_modified,\n         (SELECT client_id FROM world_books WHERE id = NEW.world_book_id), 1,\n         json_object('id', NEW.id, 'world_book_id', NEW.world_book_id, 'keys', NEW.keys,\n                     'content', NEW.content, 'enabled', NEW.enabled, 'position', NEW.position,\n                     'insertion_order', NEW.insertion_order, 'priority', NEW.priority,\n                     'selective', NEW.selective, 'secondary_keys', NEW.secondary_keys,\n                     'case_sensitive', NEW.case_sensitive, 'regex', NEW.regex,\n                     'extensions', NEW.extensions,\n                     'created_at', NEW.created_at, 'last_modified', NEW.last_modified));\nEND",
            "CREATE TRIGGER world_book_entries_sync_delete\nAFTER DELETE ON world_book_entries BEGIN\n  INSERT INTO sync_log(entity, entity_id, operation, timestamp, client_id, version, payload)\n  VALUES('world_book_entries', CAST(OLD.id AS TEXT), 'delete', datetime('now'),\n         (SELECT client_id FROM world_books WHERE id = OLD.world_book_id), 1,\n         json_object('id', OLD.id, 'world_book_id', OLD.world_book_id));\nEND",
            "CREATE TRIGGER world_book_entries_sync_update\nAFTER UPDATE ON world_book_entries\nWHEN OLD.keys IS NOT NEW.keys OR\n     OLD.content IS NOT NEW.content OR\n     OLD.enabled IS NOT NEW.enabled OR\n     OLD.position IS NOT NEW.position OR\n     OLD.insertion_order IS NOT NEW.insertion_order OR\n     OLD.priority IS NOT NEW.priority OR\n     OLD.selective IS NOT NEW.selective OR\n     OLD.secondary_keys IS NOT NEW.secondary_keys OR\n     OLD.case_sensitive IS NOT NEW.case_sensitive OR\n     OLD.regex IS NOT NEW.regex OR\n     OLD.extensions IS NOT NEW.extensions\nBEGIN\n  INSERT INTO sync_log(entity, entity_id, operation, timestamp, client_id, version, payload)\n  VALUES('world_book_entries', CAST(NEW.id AS TEXT), 'update', NEW.last_modified,\n         (SELECT client_id FROM world_books WHERE id = NEW.world_book_id), 1,\n         json_object('id', NEW.id, 'world_book_id', NEW.world_book_id, 'keys', NEW.keys,\n                     'content', NEW.content, 'enabled', NEW.enabled, 'position', NEW.position,\n                     'insertion_order', NEW.insertion_order, 'priority', NEW.priority,\n                     'selective', NEW.selective, 'secondary_keys', NEW.secondary_keys,\n                     'case_sensitive', NEW.case_sensitive, 'regex', NEW.regex,\n                     'extensions', NEW.extensions,\n                     'created_at', NEW.created_at, 'last_modified', NEW.last_modified));\nEND",
            "CREATE TRIGGER world_books_ad\nAFTER DELETE ON world_books BEGIN\n  DELETE FROM world_books_fts WHERE rowid = OLD.id;\nEND",
            "CREATE TRIGGER world_books_ai\nAFTER INSERT ON world_books BEGIN\n  INSERT INTO world_books_fts(rowid, name, description)\n  VALUES(NEW.id, NEW.name, NEW.description);\nEND",
            "CREATE TRIGGER world_books_au\nAFTER UPDATE ON world_books BEGIN\n  INSERT INTO world_books_fts(world_books_fts, rowid, name, description)\n  SELECT 'delete', OLD.id, OLD.name, OLD.description\n  WHERE OLD.deleted = 0;\n\n  INSERT INTO world_books_fts(rowid, name, description)\n  SELECT NEW.id, NEW.name, NEW.description\n  WHERE NEW.deleted = 0;\nEND",
            "CREATE TRIGGER world_books_sync_create\nAFTER INSERT ON world_books BEGIN\n  INSERT INTO sync_log(entity, entity_id, operation, timestamp, client_id, version, payload)\n  VALUES('world_books', CAST(NEW.id AS TEXT), 'create', NEW.last_modified, NEW.client_id, NEW.version,\n         json_object('id', NEW.id, 'name', NEW.name, 'description', NEW.description,\n                     'scan_depth', NEW.scan_depth, 'token_budget', NEW.token_budget,\n                     'recursive_scanning', NEW.recursive_scanning, 'enabled', NEW.enabled,\n                     'created_at', NEW.created_at, 'last_modified', NEW.last_modified,\n                     'deleted', NEW.deleted, 'client_id', NEW.client_id, 'version', NEW.version));\nEND",
            "CREATE TRIGGER world_books_sync_delete\nAFTER UPDATE ON world_books\nWHEN OLD.deleted = 0 AND NEW.deleted = 1\nBEGIN\n  INSERT INTO sync_log(entity, entity_id, operation, timestamp, client_id, version, payload)\n  VALUES('world_books', CAST(NEW.id AS TEXT), 'delete', NEW.last_modified, NEW.client_id, NEW.version,\n         json_object('id', NEW.id, 'deleted', NEW.deleted, 'last_modified', NEW.last_modified,\n                     'version', NEW.version, 'client_id', NEW.client_id));\nEND",
            "CREATE TRIGGER world_books_sync_undelete\nAFTER UPDATE ON world_books\nWHEN OLD.deleted = 1 AND NEW.deleted = 0\nBEGIN\n  INSERT INTO sync_log(entity, entity_id, operation, timestamp, client_id, version, payload)\n  VALUES('world_books', CAST(NEW.id AS TEXT), 'update', NEW.last_modified, NEW.client_id, NEW.version,\n         json_object('id', NEW.id, 'name', NEW.name, 'description', NEW.description,\n                     'scan_depth', NEW.scan_depth, 'token_budget', NEW.token_budget,\n                     'recursive_scanning', NEW.recursive_scanning, 'enabled', NEW.enabled,\n                     'created_at', NEW.created_at, 'last_modified', NEW.last_modified,\n                     'deleted', NEW.deleted, 'client_id', NEW.client_id, 'version', NEW.version));\nEND",
            "CREATE TRIGGER world_books_sync_update\nAFTER UPDATE ON world_books\nWHEN OLD.deleted = NEW.deleted AND (\n     OLD.name IS NOT NEW.name OR\n     OLD.description IS NOT NEW.description OR\n     OLD.scan_depth IS NOT NEW.scan_depth OR\n     OLD.token_budget IS NOT NEW.token_budget OR\n     OLD.recursive_scanning IS NOT NEW.recursive_scanning OR\n     OLD.enabled IS NOT NEW.enabled OR\n     OLD.last_modified IS NOT NEW.last_modified OR\n     OLD.version IS NOT NEW.version)\nBEGIN\n  INSERT INTO sync_log(entity, entity_id, operation, timestamp, client_id, version, payload)\n  VALUES('world_books', CAST(NEW.id AS TEXT), 'update', NEW.last_modified, NEW.client_id, NEW.version,\n         json_object('id', NEW.id, 'name', NEW.name, 'description', NEW.description,\n                     'scan_depth', NEW.scan_depth, 'token_budget', NEW.token_budget,\n                     'recursive_scanning', NEW.recursive_scanning, 'enabled', NEW.enabled,\n                     'created_at', NEW.created_at, 'last_modified', NEW.last_modified,\n                     'deleted', NEW.deleted, 'client_id', NEW.client_id, 'version', NEW.version));\nEND",
            "CREATE VIEW visual_owner_bindings AS\n    SELECT id,persona_id,persona_revision,NULL AS buddy_id,NULL AS buddy_revision,\n           pack_id,active_version_id,status,created_at,updated_at,version\n      FROM persona_visual_bindings\n    UNION ALL\n    SELECT binding.id,NULL,0,binding.buddy_id,binding.buddy_revision,\n           binding.pack_id,binding.active_version_id,binding.status,\n           binding.created_at,binding.updated_at,binding.version\n      FROM buddy_visual_bindings AS binding JOIN buddy_profiles AS buddy ON buddy.id=binding.buddy_id\n     WHERE buddy.status='active' AND buddy.version=binding.buddy_revision",
        ),
    ),
    (
        "db.media.primary",
        9,
        (
            "CREATE INDEX idx_chunking_templates_deleted\n            ON ChunkingTemplates(deleted)",
            "CREATE INDEX idx_chunking_templates_is_builtin\n            ON ChunkingTemplates(is_builtin)",
            "CREATE UNIQUE INDEX idx_chunking_templates_name_live\n            ON ChunkingTemplates(name) WHERE deleted = 0",
            "CREATE INDEX idx_document_versions_media_id ON DocumentVersions(media_id)",
            "CREATE INDEX idx_document_versions_version_number ON DocumentVersions(version_number)",
            "CREATE INDEX idx_documentversions_deleted ON DocumentVersions(deleted)",
            "CREATE INDEX idx_documentversions_last_modified ON DocumentVersions(last_modified)",
            "CREATE INDEX idx_documentversions_merge_parent_uuid ON DocumentVersions(merge_parent_uuid)",
            "CREATE INDEX idx_documentversions_prev_version ON DocumentVersions(prev_version)",
            "CREATE UNIQUE INDEX idx_documentversions_uuid ON DocumentVersions(uuid)",
            "CREATE INDEX idx_keywords_deleted ON Keywords(deleted)",
            "CREATE INDEX idx_keywords_last_modified ON Keywords(last_modified)",
            "CREATE INDEX idx_keywords_merge_parent_uuid ON Keywords(merge_parent_uuid)",
            "CREATE INDEX idx_keywords_prev_version ON Keywords(prev_version)",
            "CREATE UNIQUE INDEX idx_keywords_uuid ON Keywords(uuid)",
            "CREATE INDEX idx_media_active_ingested\n            ON Media(deleted, is_trash, ingestion_date DESC, id DESC)\n            WHERE deleted = 0 AND is_trash = 0",
            "CREATE INDEX idx_media_active_recent\n            ON Media(deleted, is_trash, last_modified DESC, id DESC)\n            WHERE deleted = 0 AND is_trash = 0",
            "CREATE INDEX idx_media_active_title\n            ON Media(deleted, is_trash, title COLLATE NOCASE, id)\n            WHERE deleted = 0 AND is_trash = 0",
            "CREATE INDEX idx_media_active_type\n            ON Media(deleted, is_trash, type)\n            WHERE deleted = 0 AND is_trash = 0",
            "CREATE INDEX idx_media_author ON Media(author)",
            "CREATE INDEX idx_media_chunking_status ON Media(chunking_status)",
            "CREATE UNIQUE INDEX idx_media_content_hash ON Media(content_hash)",
            "CREATE INDEX idx_media_deleted ON Media(deleted)",
            "CREATE INDEX idx_media_ingestion_date ON Media(ingestion_date)",
            "CREATE INDEX idx_media_is_trash ON Media(is_trash)",
            "CREATE INDEX idx_media_last_modified ON Media(last_modified)",
            "CREATE INDEX idx_media_merge_parent_uuid ON Media(merge_parent_uuid)",
            "CREATE INDEX idx_media_prev_version ON Media(prev_version)",
            "CREATE INDEX idx_media_title ON Media(title)",
            "CREATE INDEX idx_media_type ON Media(type)",
            "CREATE UNIQUE INDEX idx_media_uuid ON Media(uuid)",
            "CREATE INDEX idx_media_vector_processing ON Media(vector_processing)",
            "CREATE INDEX idx_mediachunks_deleted ON MediaChunks(deleted)",
            "CREATE INDEX idx_mediachunks_last_modified ON MediaChunks(last_modified)",
            "CREATE INDEX idx_mediachunks_media_id ON MediaChunks(media_id)",
            "CREATE INDEX idx_mediachunks_merge_parent_uuid ON MediaChunks(merge_parent_uuid)",
            "CREATE INDEX idx_mediachunks_prev_version ON MediaChunks(prev_version)",
            "CREATE UNIQUE INDEX idx_mediachunks_uuid ON MediaChunks(uuid)",
            "CREATE INDEX idx_mediakeywords_keyword_id ON MediaKeywords(keyword_id)",
            "CREATE INDEX idx_mediakeywords_media_id ON MediaKeywords(media_id)",
            "CREATE INDEX idx_sync_log_client_id ON sync_log(client_id)",
            "CREATE INDEX idx_sync_log_entity_uuid ON sync_log(entity_uuid)",
            "CREATE INDEX idx_sync_log_ts ON sync_log(timestamp)",
            "CREATE INDEX idx_transcripts_deleted ON Transcripts(deleted)",
            "CREATE INDEX idx_transcripts_last_modified ON Transcripts(last_modified)",
            "CREATE INDEX idx_transcripts_media_id ON Transcripts(media_id)",
            "CREATE INDEX idx_transcripts_merge_parent_uuid ON Transcripts(merge_parent_uuid)",
            "CREATE INDEX idx_transcripts_prev_version ON Transcripts(prev_version)",
            "CREATE UNIQUE INDEX idx_transcripts_uuid ON Transcripts(uuid)",
            "CREATE INDEX idx_unvectorized_media_chunks_chunk_type ON UnvectorizedMediaChunks(chunk_type)",
            "CREATE INDEX idx_unvectorized_media_chunks_is_processed ON UnvectorizedMediaChunks(is_processed)",
            "CREATE INDEX idx_unvectorized_media_chunks_media_id ON UnvectorizedMediaChunks(media_id)",
            "CREATE INDEX idx_unvectorizedmediachunks_deleted ON UnvectorizedMediaChunks(deleted)",
            "CREATE INDEX idx_unvectorizedmediachunks_engine_census\n            ON UnvectorizedMediaChunks(deleted, chunk_engine_version, media_id)\n            WHERE deleted = 0",
            "CREATE INDEX idx_unvectorizedmediachunks_last_modified ON UnvectorizedMediaChunks(last_modified)",
            "CREATE INDEX idx_unvectorizedmediachunks_merge_parent_uuid ON UnvectorizedMediaChunks(merge_parent_uuid)",
            "CREATE INDEX idx_unvectorizedmediachunks_prev_version ON UnvectorizedMediaChunks(prev_version)",
            "CREATE UNIQUE INDEX idx_unvectorizedmediachunks_uuid ON UnvectorizedMediaChunks(uuid)",
            'CREATE TABLE "ChunkingTemplates" (\n            id INTEGER PRIMARY KEY AUTOINCREMENT,\n            uuid TEXT NOT NULL UNIQUE,\n            name TEXT NOT NULL,\n            description TEXT,\n            template_json TEXT NOT NULL,\n            tags TEXT,\n            is_builtin BOOLEAN NOT NULL DEFAULT 0,\n            version INTEGER NOT NULL DEFAULT 1,\n            deleted BOOLEAN NOT NULL DEFAULT 0,\n            created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n            updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP\n        )',
            "CREATE TABLE DocumentVersions (\n        id INTEGER PRIMARY KEY AUTOINCREMENT,\n        media_id INTEGER NOT NULL,\n        version_number INTEGER NOT NULL,\n        prompt TEXT,\n        analysis_content TEXT,\n        content TEXT NOT NULL,\n        created_at DATETIME,\n        uuid TEXT UNIQUE NOT NULL,\n        last_modified DATETIME NOT NULL,\n        version INTEGER NOT NULL DEFAULT 1,\n        client_id TEXT NOT NULL,\n        deleted BOOLEAN NOT NULL DEFAULT 0,\n        prev_version INTEGER,\n        merge_parent_uuid TEXT,\n        FOREIGN KEY (media_id) REFERENCES Media(id) ON DELETE CASCADE,\n        UNIQUE (media_id, version_number)\n    )",
            "CREATE TABLE Keywords (\n        id INTEGER PRIMARY KEY AUTOINCREMENT,\n        keyword TEXT NOT NULL UNIQUE COLLATE NOCASE,\n        uuid TEXT UNIQUE NOT NULL,\n        last_modified DATETIME NOT NULL,\n        version INTEGER NOT NULL DEFAULT 1,\n        client_id TEXT NOT NULL,\n        deleted BOOLEAN NOT NULL DEFAULT 0,\n        prev_version INTEGER,\n        merge_parent_uuid TEXT\n    )",
            "CREATE TABLE Media (\n        id INTEGER PRIMARY KEY AUTOINCREMENT,\n        url TEXT UNIQUE,\n        title TEXT NOT NULL,\n        type TEXT NOT NULL,\n        content TEXT,\n        author TEXT,\n        ingestion_date DATETIME,\n        transcription_model TEXT,\n        is_trash BOOLEAN DEFAULT 0 NOT NULL,\n        trash_date DATETIME,\n        vector_embedding BLOB,\n        chunking_status TEXT DEFAULT 'pending' NOT NULL,\n        vector_processing INTEGER DEFAULT 0 NOT NULL,\n        content_hash TEXT UNIQUE NOT NULL,\n        uuid TEXT UNIQUE NOT NULL,\n        last_modified DATETIME NOT NULL,\n        version INTEGER NOT NULL DEFAULT 1,\n        client_id TEXT NOT NULL,\n        deleted BOOLEAN NOT NULL DEFAULT 0,\n        prev_version INTEGER,\n        merge_parent_uuid TEXT\n    , chunking_config TEXT, transcription_provenance_json TEXT DEFAULT NULL)",
            "CREATE TABLE MediaChunks (\n        id INTEGER PRIMARY KEY AUTOINCREMENT,\n        media_id INTEGER NOT NULL,\n        chunk_text TEXT NOT NULL,\n        start_index INTEGER,\n        end_index INTEGER,\n        chunk_id TEXT UNIQUE,\n        uuid TEXT UNIQUE NOT NULL,\n        last_modified DATETIME NOT NULL,\n        version INTEGER NOT NULL DEFAULT 1,\n        client_id TEXT NOT NULL,\n        deleted BOOLEAN NOT NULL DEFAULT 0,\n        prev_version INTEGER,\n        merge_parent_uuid TEXT, chunking_template TEXT, chunking_params TEXT,\n        FOREIGN KEY (media_id) REFERENCES Media(id) ON DELETE CASCADE\n    )",
            "CREATE TABLE MediaKeywords (\n        id INTEGER PRIMARY KEY AUTOINCREMENT,\n        media_id INTEGER NOT NULL,\n        keyword_id INTEGER NOT NULL,\n        UNIQUE (media_id, keyword_id),\n        FOREIGN KEY (media_id) REFERENCES Media(id) ON DELETE CASCADE,\n        FOREIGN KEY (keyword_id) REFERENCES Keywords(id) ON DELETE CASCADE\n    )",
            "CREATE TABLE MediaReadItLaterState (\n        media_id INTEGER PRIMARY KEY,\n        is_read_it_later BOOLEAN NOT NULL DEFAULT 1,\n        saved_at DATETIME NOT NULL,\n        updated_at DATETIME NOT NULL,\n        FOREIGN KEY (media_id) REFERENCES Media(id) ON DELETE CASCADE\n    )",
            "CREATE TABLE ReadingProgress (\n        media_id INTEGER PRIMARY KEY,\n        progress_json TEXT NOT NULL,\n        last_modified DATETIME NOT NULL,\n        FOREIGN KEY (media_id) REFERENCES Media(id) ON DELETE CASCADE\n    )",
            "CREATE TABLE Transcripts (\n        id INTEGER PRIMARY KEY AUTOINCREMENT,\n        media_id INTEGER NOT NULL,\n        whisper_model TEXT,\n        transcription TEXT,\n        created_at DATETIME,\n        uuid TEXT UNIQUE NOT NULL,\n        last_modified DATETIME NOT NULL,\n        version INTEGER NOT NULL DEFAULT 1,\n        client_id TEXT NOT NULL,\n        deleted BOOLEAN NOT NULL DEFAULT 0,\n        prev_version INTEGER,\n        merge_parent_uuid TEXT,\n        UNIQUE (media_id, whisper_model),\n        FOREIGN KEY (media_id) REFERENCES Media(id) ON DELETE CASCADE\n    )",
            "CREATE TABLE UnvectorizedMediaChunks (\n        id INTEGER PRIMARY KEY AUTOINCREMENT,\n        media_id INTEGER NOT NULL,\n        chunk_text TEXT NOT NULL,\n        chunk_index INTEGER NOT NULL,\n        start_char INTEGER,\n        end_char INTEGER,\n        chunk_type TEXT,\n        creation_date DATETIME,\n        last_modified_orig DATETIME,\n        is_processed BOOLEAN DEFAULT FALSE NOT NULL,\n        metadata TEXT,\n        uuid TEXT UNIQUE NOT NULL,\n        last_modified DATETIME NOT NULL,\n        version INTEGER NOT NULL DEFAULT 1,\n        client_id TEXT NOT NULL,\n        deleted BOOLEAN NOT NULL DEFAULT 0,\n        prev_version INTEGER,\n        merge_parent_uuid TEXT, chunking_template TEXT, chunking_params TEXT, chunk_engine_version TEXT DEFAULT NULL,\n        UNIQUE (media_id, chunk_index, chunk_type),\n        FOREIGN KEY (media_id) REFERENCES Media(id) ON DELETE CASCADE\n    )",
            "CREATE VIRTUAL TABLE keyword_fts USING fts5(\n        keyword,\n        content='Keywords',    -- Keep reference to source table\n        content_rowid='id'  -- Link to Keywords.id\n    )",
            "CREATE TABLE 'keyword_fts_config'(k PRIMARY KEY, v) WITHOUT ROWID",
            "CREATE TABLE 'keyword_fts_data'(id INTEGER PRIMARY KEY, block BLOB)",
            "CREATE TABLE 'keyword_fts_docsize'(id INTEGER PRIMARY KEY, sz BLOB)",
            "CREATE TABLE 'keyword_fts_idx'(segid, term, pgno, PRIMARY KEY(segid, term)) WITHOUT ROWID",
            "CREATE VIRTUAL TABLE media_fts USING fts5(\n        title,\n        content,\n        content='Media',    -- Keep reference to source table\n        content_rowid='id' -- Link to Media.id\n    )",
            "CREATE TABLE 'media_fts_config'(k PRIMARY KEY, v) WITHOUT ROWID",
            "CREATE TABLE 'media_fts_data'(id INTEGER PRIMARY KEY, block BLOB)",
            "CREATE TABLE 'media_fts_docsize'(id INTEGER PRIMARY KEY, sz BLOB)",
            "CREATE TABLE 'media_fts_idx'(segid, term, pgno, PRIMARY KEY(segid, term)) WITHOUT ROWID",
            "CREATE TABLE schema_version (\n        version INTEGER PRIMARY KEY NOT NULL\n    )",
            "CREATE TABLE sqlite_sequence(name,seq)",
            "CREATE TABLE sync_log (\n        change_id INTEGER PRIMARY KEY AUTOINCREMENT,\n        entity TEXT NOT NULL,\n        entity_uuid TEXT NOT NULL,\n        operation TEXT NOT NULL CHECK(operation IN ('create','update','delete', 'link', 'unlink')),\n        timestamp DATETIME NOT NULL,\n        client_id TEXT NOT NULL,\n        version INTEGER NOT NULL,\n        payload TEXT\n    )",
            "CREATE TRIGGER documentversions_validate_sync_update BEFORE UPDATE ON DocumentVersions\n    BEGIN\n        SELECT RAISE(ABORT, 'Sync Error (DocumentVersions): Version must increment by exactly 1.')\n        WHERE NEW.version IS NOT OLD.version + 1;\n        SELECT RAISE(ABORT, 'Sync Error (DocumentVersions): Client ID cannot be NULL or empty.')\n        WHERE NEW.client_id IS NULL OR NEW.client_id = '';\n        SELECT RAISE(ABORT, 'Sync Error (DocumentVersions): UUID cannot be changed.')\n        WHERE NEW.uuid IS NOT OLD.uuid;\n    END",
            "CREATE TRIGGER keywords_validate_sync_update BEFORE UPDATE ON Keywords\n    BEGIN\n        SELECT RAISE(ABORT, 'Sync Error (Keywords): Version must increment by exactly 1.')\n        WHERE NEW.version IS NOT OLD.version + 1;\n        SELECT RAISE(ABORT, 'Sync Error (Keywords): Client ID cannot be NULL or empty.')\n        WHERE NEW.client_id IS NULL OR NEW.client_id = '';\n        SELECT RAISE(ABORT, 'Sync Error (Keywords): UUID cannot be changed.')\n        WHERE NEW.uuid IS NOT OLD.uuid;\n    END",
            "CREATE TRIGGER media_validate_sync_update BEFORE UPDATE ON Media\n    BEGIN\n        SELECT RAISE(ABORT, 'Sync Error (Media): Version must increment by exactly 1.')\n        WHERE NEW.version IS NOT OLD.version + 1;\n        SELECT RAISE(ABORT, 'Sync Error (Media): Client ID cannot be NULL or empty.')\n        WHERE NEW.client_id IS NULL OR NEW.client_id = '';\n        -- Add more checks if needed (e.g., UUID modification)\n        SELECT RAISE(ABORT, 'Sync Error (Media): UUID cannot be changed.')\n        WHERE NEW.uuid IS NOT OLD.uuid;\n    END",
            "CREATE TRIGGER mediachunks_validate_sync_update BEFORE UPDATE ON MediaChunks\n    BEGIN\n        SELECT RAISE(ABORT, 'Sync Error (MediaChunks): Version must increment by exactly 1.')\n        WHERE NEW.version IS NOT OLD.version + 1;\n        SELECT RAISE(ABORT, 'Sync Error (MediaChunks): Client ID cannot be NULL or empty.')\n        WHERE NEW.client_id IS NULL OR NEW.client_id = '';\n        SELECT RAISE(ABORT, 'Sync Error (MediaChunks): UUID cannot be changed.')\n        WHERE NEW.uuid IS NOT OLD.uuid;\n    END",
            "CREATE TRIGGER transcripts_validate_sync_update BEFORE UPDATE ON Transcripts\n    BEGIN\n        SELECT RAISE(ABORT, 'Sync Error (Transcripts): Version must increment by exactly 1.')\n        WHERE NEW.version IS NOT OLD.version + 1;\n        SELECT RAISE(ABORT, 'Sync Error (Transcripts): Client ID cannot be NULL or empty.')\n        WHERE NEW.client_id IS NULL OR NEW.client_id = '';\n        SELECT RAISE(ABORT, 'Sync Error (Transcripts): UUID cannot be changed.')\n        WHERE NEW.uuid IS NOT OLD.uuid;\n    END",
            "CREATE TRIGGER unvectorizedmediachunks_validate_sync_update BEFORE UPDATE ON UnvectorizedMediaChunks\n    BEGIN\n        SELECT RAISE(ABORT, 'Sync Error (UnvectorizedMediaChunks): Version must increment by exactly 1.')\n        WHERE NEW.version IS NOT OLD.version + 1;\n        SELECT RAISE(ABORT, 'Sync Error (UnvectorizedMediaChunks): Client ID cannot be NULL or empty.')\n        WHERE NEW.client_id IS NULL OR NEW.client_id = '';\n        SELECT RAISE(ABORT, 'Sync Error (UnvectorizedMediaChunks): UUID cannot be changed.')\n        WHERE NEW.uuid IS NOT OLD.uuid;\n    END",
            "CREATE TRIGGER update_chunking_templates_timestamp\n        AFTER UPDATE ON ChunkingTemplates\n        BEGIN\n            UPDATE ChunkingTemplates SET updated_at = CURRENT_TIMESTAMP\n            WHERE id = NEW.id;\n        END",
        ),
    ),
    (
        "db.prompts.primary",
        5,
        (
            PROMPTS_DRAFTS_INDEX_SQL,
            "CREATE INDEX idx_promptkeywordlinks_keyword_id ON PromptKeywordLinks(keyword_id)",
            "CREATE INDEX idx_promptkeywordlinks_prompt_id ON PromptKeywordLinks(prompt_id)",
            "CREATE INDEX idx_promptkeywordstable_deleted ON PromptKeywordsTable(deleted)",
            "CREATE UNIQUE INDEX idx_promptkeywordstable_keyword ON PromptKeywordsTable(keyword)",
            "CREATE INDEX idx_promptkeywordstable_last_modified ON PromptKeywordsTable(last_modified)",
            "CREATE UNIQUE INDEX idx_promptkeywordstable_uuid ON PromptKeywordsTable(uuid)",
            "CREATE INDEX idx_prompts_author ON Prompts(author)",
            "CREATE INDEX idx_prompts_deleted ON Prompts(deleted)",
            "CREATE INDEX idx_prompts_last_modified ON Prompts(last_modified)",
            "CREATE INDEX idx_prompts_name ON Prompts(name)",
            "CREATE UNIQUE INDEX idx_prompts_uuid ON Prompts(uuid)",
            "CREATE INDEX idx_sync_log_client_id ON sync_log(client_id)",
            "CREATE INDEX idx_sync_log_entity_uuid ON sync_log(entity_uuid)",
            "CREATE INDEX idx_sync_log_prompt_history\n        ON sync_log (\n            entity,\n            entity_uuid,\n            change_id DESC,\n            operation\n        )\n        WHERE entity = 'Prompts'\n          AND operation IN ('create', 'update')\n    ",
            "CREATE INDEX idx_sync_log_ts ON sync_log(timestamp)",
            PROMPTS_DRAFTS_TABLE_SQL,
            "CREATE TABLE PromptKeywordLinks ( -- Renamed from PromptKeywords for clarity\n        id INTEGER PRIMARY KEY AUTOINCREMENT,\n        prompt_id INTEGER NOT NULL,\n        keyword_id INTEGER NOT NULL,\n        UNIQUE (prompt_id, keyword_id),\n        FOREIGN KEY (prompt_id) REFERENCES Prompts(id) ON DELETE CASCADE,\n        FOREIGN KEY (keyword_id) REFERENCES PromptKeywordsTable(id) ON DELETE CASCADE\n    )",
            "CREATE TABLE PromptKeywordsTable ( -- Renamed from Keywords to avoid clash if in same scope\n        id INTEGER PRIMARY KEY AUTOINCREMENT,\n        keyword TEXT NOT NULL UNIQUE COLLATE NOCASE,\n        uuid TEXT UNIQUE NOT NULL,\n        last_modified DATETIME NOT NULL,\n        version INTEGER NOT NULL DEFAULT 1,\n        client_id TEXT NOT NULL,\n        deleted BOOLEAN NOT NULL DEFAULT 0,\n        prev_version INTEGER,\n        merge_parent_uuid TEXT\n    )",
            "CREATE TABLE Prompts (\n        id INTEGER PRIMARY KEY AUTOINCREMENT,\n        name TEXT NOT NULL UNIQUE,\n        author TEXT,\n        details TEXT,\n        system_prompt TEXT, -- Renamed from 'system'\n        user_prompt TEXT,   -- Renamed from 'user'\n        uuid TEXT UNIQUE NOT NULL,\n        last_modified DATETIME NOT NULL,\n        version INTEGER NOT NULL DEFAULT 1,\n        client_id TEXT NOT NULL,\n        deleted BOOLEAN NOT NULL DEFAULT 0,\n        prev_version INTEGER,\n        merge_parent_uuid TEXT\n    , prompt_format TEXT NOT NULL DEFAULT 'legacy', prompt_schema_version INTEGER, prompt_definition TEXT, artifact_type TEXT NOT NULL DEFAULT 'prompt'\n                    CHECK(artifact_type IN ('prompt', 'recipe')))",
            "CREATE VIRTUAL TABLE prompt_keywords_fts USING fts5(\n        keyword,\n        content='PromptKeywordsTable',\n        content_rowid='id'\n    )",
            "CREATE TABLE 'prompt_keywords_fts_config'(k PRIMARY KEY, v) WITHOUT ROWID",
            "CREATE TABLE 'prompt_keywords_fts_data'(id INTEGER PRIMARY KEY, block BLOB)",
            "CREATE TABLE 'prompt_keywords_fts_docsize'(id INTEGER PRIMARY KEY, sz BLOB)",
            "CREATE TABLE 'prompt_keywords_fts_idx'(segid, term, pgno, PRIMARY KEY(segid, term)) WITHOUT ROWID",
            "CREATE VIRTUAL TABLE prompts_fts USING fts5(\n        name,\n        author,\n        details,\n        system_prompt,\n        user_prompt,\n        content='Prompts',\n        content_rowid='id'\n    )",
            "CREATE TABLE 'prompts_fts_config'(k PRIMARY KEY, v) WITHOUT ROWID",
            "CREATE TABLE 'prompts_fts_data'(id INTEGER PRIMARY KEY, block BLOB)",
            "CREATE TABLE 'prompts_fts_docsize'(id INTEGER PRIMARY KEY, sz BLOB)",
            "CREATE TABLE 'prompts_fts_idx'(segid, term, pgno, PRIMARY KEY(segid, term)) WITHOUT ROWID",
            "CREATE TABLE schema_version (\n        version INTEGER PRIMARY KEY NOT NULL\n    )",
            "CREATE TABLE sqlite_sequence(name,seq)",
            "CREATE TABLE sync_log (\n        change_id INTEGER PRIMARY KEY AUTOINCREMENT,\n        entity TEXT NOT NULL,\n        entity_uuid TEXT NOT NULL,\n        operation TEXT NOT NULL CHECK(operation IN ('create','update','delete', 'link', 'unlink')),\n        timestamp DATETIME NOT NULL,\n        client_id TEXT NOT NULL,\n        version INTEGER NOT NULL,\n        payload TEXT\n    )",
            "CREATE TRIGGER promptkeywordstable_validate_sync_update BEFORE UPDATE ON PromptKeywordsTable\n    BEGIN\n        SELECT RAISE(ABORT, 'Sync Error (PromptKeywordsTable): Version must increment by exactly 1.')\n        WHERE NEW.version IS NOT OLD.version + 1;\n        SELECT RAISE(ABORT, 'Sync Error (PromptKeywordsTable): Client ID cannot be NULL or empty.')\n        WHERE NEW.client_id IS NULL OR NEW.client_id = '';\n        SELECT RAISE(ABORT, 'Sync Error (PromptKeywordsTable): UUID cannot be changed.')\n        WHERE NEW.uuid IS NOT OLD.uuid;\n    END",
            "CREATE TRIGGER prompts_validate_sync_update BEFORE UPDATE ON Prompts\n    BEGIN\n        SELECT RAISE(ABORT, 'Sync Error (Prompts): Version must increment by exactly 1.')\n        WHERE NEW.version IS NOT OLD.version + 1;\n        SELECT RAISE(ABORT, 'Sync Error (Prompts): Client ID cannot be NULL or empty.')\n        WHERE NEW.client_id IS NULL OR NEW.client_id = '';\n        SELECT RAISE(ABORT, 'Sync Error (Prompts): UUID cannot be changed.')\n        WHERE NEW.uuid IS NOT OLD.uuid;\n    END",
        ),
    ),
    (
        "db.library_collections",
        4,
        (
            "CREATE INDEX idx_collection_capture_highlights_by_item\n        ON collection_capture_highlights(authority_key, capture_id, created_at, highlight_id)\n        ",
            "CREATE INDEX idx_collection_capture_item_tags_by_tag\n        ON collection_capture_item_tags(authority_key, tag_id, capture_id)\n        ",
            "CREATE INDEX idx_collection_capture_items_created_page\n        ON collection_capture_items(authority_key, created_at DESC, capture_id DESC)\n        ",
            "CREATE INDEX idx_collection_capture_items_domain_page\n        ON collection_capture_items(authority_key, domain, updated_at DESC, capture_id DESC)\n        ",
            "CREATE INDEX idx_collection_capture_items_favorite_page\n        ON collection_capture_items(authority_key, favorite, updated_at DESC, capture_id DESC)\n        ",
            "CREATE INDEX idx_collection_capture_items_published_page\n        ON collection_capture_items(authority_key, published_at DESC, capture_id DESC)\n        ",
            "CREATE INDEX idx_collection_capture_items_status_page\n        ON collection_capture_items(authority_key, status, updated_at DESC, capture_id DESC)\n        ",
            "CREATE INDEX idx_collection_capture_items_title_page\n        ON collection_capture_items(authority_key, title COLLATE NOCASE, capture_id)\n        ",
            "CREATE INDEX idx_collection_capture_items_updated_page\n        ON collection_capture_items(authority_key, updated_at DESC, capture_id DESC)\n        ",
            "CREATE INDEX idx_collection_capture_note_links_by_item\n        ON collection_capture_note_links(authority_key, capture_id, created_at, link_id)\n        ",
            "CREATE INDEX idx_collection_capture_offline_by_item\n        ON collection_capture_offline_files(authority_key, capture_id, updated_at, file_id)\n        ",
            "CREATE INDEX idx_collection_capture_offline_by_state\n        ON collection_capture_offline_files(authority_key, state, updated_at, file_id)\n        ",
            "CREATE UNIQUE INDEX review_sets_one_active\n            ON review_sets(active)\n            WHERE active = 1 AND deleted_at IS NULL\n        ",
            "CREATE TABLE collection_capture_highlights (\n            authority_key TEXT NOT NULL,\n            highlight_id TEXT NOT NULL,\n            capture_id TEXT NOT NULL,\n            quote TEXT NOT NULL,\n            note TEXT,\n            anchor_json TEXT,\n            detached INTEGER NOT NULL DEFAULT 0 CHECK(detached IN (0, 1)),\n            created_at TEXT NOT NULL,\n            updated_at TEXT NOT NULL,\n            revision INTEGER NOT NULL DEFAULT 1 CHECK(revision > 0),\n            PRIMARY KEY(authority_key, highlight_id),\n            FOREIGN KEY(authority_key, capture_id)\n                REFERENCES collection_capture_items(authority_key, capture_id)\n                ON DELETE CASCADE\n        )",
            "CREATE TABLE collection_capture_item_tags (\n            authority_key TEXT NOT NULL,\n            capture_id TEXT NOT NULL,\n            tag_id INTEGER NOT NULL,\n            PRIMARY KEY(authority_key, capture_id, tag_id),\n            FOREIGN KEY(authority_key, capture_id)\n                REFERENCES collection_capture_items(authority_key, capture_id)\n                ON DELETE CASCADE,\n            FOREIGN KEY(authority_key, tag_id)\n                REFERENCES collection_capture_tags(authority_key, tag_id)\n                ON DELETE CASCADE\n        )",
            "CREATE TABLE collection_capture_items (\n            authority_key TEXT NOT NULL,\n            capture_id TEXT NOT NULL,\n            submitted_url TEXT NOT NULL,\n            canonical_url TEXT NOT NULL,\n            domain TEXT NOT NULL DEFAULT '',\n            title TEXT,\n            summary TEXT,\n            freeform_note TEXT,\n            text_content TEXT,\n            clean_html TEXT,\n            byline TEXT,\n            published_at TEXT,\n            read_at TEXT,\n            content_hash TEXT,\n            word_count INTEGER,\n            status TEXT NOT NULL CHECK(status IN ('saved', 'reading', 'read', 'archived')),\n            favorite INTEGER NOT NULL CHECK(favorite IN (0, 1)),\n            processing_state TEXT NOT NULL\n                CHECK(processing_state IN ('queued', 'processing', 'ready', 'failed', 'interrupted')),\n            last_fetch_error TEXT,\n            extraction_owner_token TEXT,\n            extraction_lease_expires_at TEXT,\n            media_authority_key TEXT,\n            media_item_id TEXT,\n            created_at TEXT NOT NULL,\n            updated_at TEXT NOT NULL,\n            revision INTEGER NOT NULL DEFAULT 1 CHECK(revision > 0),\n            purge_state TEXT,\n            PRIMARY KEY(authority_key, capture_id),\n            UNIQUE(authority_key, canonical_url)\n        )",
            "CREATE TABLE collection_capture_note_links (\n            authority_key TEXT NOT NULL,\n            link_id TEXT NOT NULL,\n            capture_id TEXT NOT NULL,\n            note_authority_key TEXT NOT NULL,\n            note_id TEXT NOT NULL,\n            created_at TEXT NOT NULL,\n            PRIMARY KEY(authority_key, link_id),\n            UNIQUE(authority_key, capture_id, note_authority_key, note_id),\n            FOREIGN KEY(authority_key, capture_id)\n                REFERENCES collection_capture_items(authority_key, capture_id)\n                ON DELETE CASCADE\n        )",
            "CREATE TABLE collection_capture_offline_files (\n            authority_key TEXT NOT NULL,\n            file_id TEXT NOT NULL,\n            capture_id TEXT NOT NULL,\n            relative_path TEXT NOT NULL,\n            content_hash TEXT,\n            reserved_size INTEGER NOT NULL CHECK(reserved_size >= 0),\n            actual_size INTEGER CHECK(actual_size IS NULL OR actual_size >= 0),\n            media_type TEXT,\n            state TEXT NOT NULL CHECK(state IN ('staging', 'ready', 'failed', 'purging')),\n            failure_reason TEXT,\n            temporary_name TEXT,\n            created_at TEXT NOT NULL,\n            updated_at TEXT NOT NULL,\n            revision INTEGER NOT NULL DEFAULT 1 CHECK(revision > 0),\n            PRIMARY KEY(authority_key, file_id),\n            FOREIGN KEY(authority_key, capture_id)\n                REFERENCES collection_capture_items(authority_key, capture_id)\n                ON DELETE CASCADE\n        )",
            "CREATE TABLE collection_capture_saved_searches (\n            authority_key TEXT NOT NULL,\n            search_id TEXT NOT NULL,\n            name TEXT NOT NULL,\n            query_json TEXT NOT NULL,\n            created_at TEXT NOT NULL,\n            updated_at TEXT NOT NULL,\n            revision INTEGER NOT NULL DEFAULT 1 CHECK(revision > 0),\n            PRIMARY KEY(authority_key, search_id),\n            UNIQUE(authority_key, name)\n        )",
            "CREATE TABLE collection_capture_scavenge_state (\n            authority_key TEXT PRIMARY KEY,\n            authority_fingerprint TEXT,\n            cursor_kind TEXT,\n            cursor_value TEXT,\n            updated_at TEXT NOT NULL\n        )",
            "CREATE VIRTUAL TABLE collection_capture_search USING fts5(\n            authority_key UNINDEXED,\n            capture_id UNINDEXED,\n            title,\n            summary,\n            freeform_note,\n            text_content,\n            tag_text\n        )",
            "CREATE TABLE 'collection_capture_search_config'(k PRIMARY KEY, v) WITHOUT ROWID",
            "CREATE TABLE 'collection_capture_search_content'(id INTEGER PRIMARY KEY, c0, c1, c2, c3, c4, c5, c6)",
            "CREATE TABLE 'collection_capture_search_data'(id INTEGER PRIMARY KEY, block BLOB)",
            "CREATE TABLE 'collection_capture_search_docsize'(id INTEGER PRIMARY KEY, sz BLOB)",
            "CREATE TABLE 'collection_capture_search_idx'(segid, term, pgno, PRIMARY KEY(segid, term)) WITHOUT ROWID",
            "CREATE TABLE collection_capture_tags (\n            authority_key TEXT NOT NULL,\n            tag_id INTEGER NOT NULL,\n            normalized_name TEXT NOT NULL,\n            display_name TEXT NOT NULL,\n            PRIMARY KEY(authority_key, tag_id),\n            UNIQUE(authority_key, normalized_name)\n        )",
            "CREATE TABLE library_collection_items (\n            membership_id TEXT PRIMARY KEY,\n            collection_id TEXT NOT NULL,\n            source_type TEXT NOT NULL,\n            source_id TEXT NOT NULL,\n            title TEXT NOT NULL DEFAULT '',\n            created_at TEXT NOT NULL,\n            FOREIGN KEY(collection_id)\n                REFERENCES library_collections(collection_id)\n                ON DELETE CASCADE,\n            UNIQUE(collection_id, source_type, source_id)\n        )",
            "CREATE TABLE library_collections (\n            collection_id TEXT PRIMARY KEY,\n            name TEXT NOT NULL UNIQUE,\n            description TEXT NOT NULL DEFAULT '',\n            created_at TEXT NOT NULL,\n            updated_at TEXT NOT NULL,\n            deleted_at TEXT\n        )",
            "CREATE TABLE review_set_items (\n            set_id TEXT NOT NULL,\n            position INTEGER NOT NULL,\n            backing_media_id INTEGER NOT NULL,\n            title_snapshot TEXT NOT NULL,\n            done INTEGER NOT NULL DEFAULT 0,\n            done_at TEXT,\n            PRIMARY KEY (set_id, position),\n            FOREIGN KEY(set_id)\n                REFERENCES review_sets(set_id)\n                ON DELETE CASCADE\n        )",
            "CREATE TABLE review_sets (\n            set_id TEXT PRIMARY KEY,\n            name TEXT NOT NULL,\n            origin TEXT NOT NULL,\n            cursor INTEGER NOT NULL DEFAULT 0,\n            active INTEGER NOT NULL DEFAULT 0,\n            completed_at TEXT,\n            created_at TEXT NOT NULL,\n            updated_at TEXT NOT NULL,\n            deleted_at TEXT\n        )",
            "CREATE TABLE schema_version (\n            version INTEGER PRIMARY KEY NOT NULL\n        )",
            "CREATE TRIGGER collection_capture_item_tags_search_ad\n        AFTER DELETE ON collection_capture_item_tags\n        BEGIN\n            UPDATE collection_capture_search\n            SET tag_text = COALESCE((\n                SELECT group_concat(tag.display_name, ' ')\n                FROM collection_capture_item_tags AS item_tag\n                JOIN collection_capture_tags AS tag\n                  ON tag.authority_key = item_tag.authority_key\n                 AND tag.tag_id = item_tag.tag_id\n                WHERE item_tag.authority_key = old.authority_key\n                  AND item_tag.capture_id = old.capture_id\n            ), '')\n            WHERE authority_key = old.authority_key\n              AND capture_id = old.capture_id;\n        END",
            "CREATE TRIGGER collection_capture_item_tags_search_ai\n        AFTER INSERT ON collection_capture_item_tags\n        BEGIN\n            UPDATE collection_capture_search\n            SET tag_text = COALESCE((\n                SELECT group_concat(tag.display_name, ' ')\n                FROM collection_capture_item_tags AS item_tag\n                JOIN collection_capture_tags AS tag\n                  ON tag.authority_key = item_tag.authority_key\n                 AND tag.tag_id = item_tag.tag_id\n                WHERE item_tag.authority_key = new.authority_key\n                  AND item_tag.capture_id = new.capture_id\n            ), '')\n            WHERE authority_key = new.authority_key\n              AND capture_id = new.capture_id;\n        END",
            "CREATE TRIGGER collection_capture_items_search_ad\n        AFTER DELETE ON collection_capture_items\n        BEGIN\n            DELETE FROM collection_capture_search WHERE rowid = old.rowid;\n        END",
            "CREATE TRIGGER collection_capture_items_search_ai\n        AFTER INSERT ON collection_capture_items\n        BEGIN\n            INSERT INTO collection_capture_search(\n                rowid, authority_key, capture_id, title, summary,\n                freeform_note, text_content, tag_text\n            ) VALUES (\n                new.rowid, new.authority_key, new.capture_id,\n                COALESCE(new.title, ''), COALESCE(new.summary, ''),\n                COALESCE(new.freeform_note, ''), COALESCE(new.text_content, ''), ''\n            );\n        END",
            "CREATE TRIGGER collection_capture_items_search_au\n        AFTER UPDATE OF authority_key, capture_id, title, summary, freeform_note, text_content\n        ON collection_capture_items\n        BEGIN\n            DELETE FROM collection_capture_search WHERE rowid = old.rowid;\n            INSERT INTO collection_capture_search(\n                rowid, authority_key, capture_id, title, summary,\n                freeform_note, text_content, tag_text\n            ) VALUES (\n                new.rowid, new.authority_key, new.capture_id,\n                COALESCE(new.title, ''), COALESCE(new.summary, ''),\n                COALESCE(new.freeform_note, ''), COALESCE(new.text_content, ''),\n                COALESCE((\n                    SELECT group_concat(tag.display_name, ' ')\n                    FROM collection_capture_item_tags AS item_tag\n                    JOIN collection_capture_tags AS tag\n                      ON tag.authority_key = item_tag.authority_key\n                     AND tag.tag_id = item_tag.tag_id\n                    WHERE item_tag.authority_key = new.authority_key\n                      AND item_tag.capture_id = new.capture_id\n                ), '')\n            );\n        END",
            "CREATE TRIGGER collection_capture_tags_search_au\n        AFTER UPDATE OF display_name ON collection_capture_tags\n        BEGIN\n            UPDATE collection_capture_search\n            SET tag_text = COALESCE((\n                SELECT group_concat(tag.display_name, ' ')\n                FROM collection_capture_item_tags AS item_tag\n                JOIN collection_capture_tags AS tag\n                  ON tag.authority_key = item_tag.authority_key\n                 AND tag.tag_id = item_tag.tag_id\n                WHERE item_tag.authority_key = collection_capture_search.authority_key\n                  AND item_tag.capture_id = collection_capture_search.capture_id\n            ), '')\n            WHERE authority_key = new.authority_key\n              AND capture_id IN (\n                  SELECT capture_id\n                  FROM collection_capture_item_tags\n                  WHERE authority_key = new.authority_key\n                    AND tag_id = new.tag_id\n              );\n        END",
        ),
    ),
    (
        "db.library_ingest_jobs",
        7,
        (
            "CREATE TABLE \"ingest_jobs\" (\n                    seq INTEGER PRIMARY KEY,\n                    job_id TEXT UNIQUE NOT NULL,\n                    source_path TEXT NOT NULL,\n                    title TEXT NOT NULL DEFAULT '',\n                    author TEXT NOT NULL DEFAULT '',\n                    keywords TEXT NOT NULL DEFAULT '[]',\n                    perform_analysis INTEGER NOT NULL DEFAULT 0,\n                    chunk_enabled INTEGER NOT NULL DEFAULT 0,\n                    chunk_size INTEGER NOT NULL DEFAULT 0,\n                    state TEXT NOT NULL CHECK (state IN ('queued','parsing','writing','done','failed','cancelled')),\n                    retry_count INTEGER NOT NULL DEFAULT 0,\n                    detected_type TEXT NOT NULL DEFAULT '',\n                    error TEXT NOT NULL DEFAULT '',\n                    finished_at_wall TEXT NOT NULL DEFAULT '',\n                    media_id INTEGER,\n                    superseded INTEGER NOT NULL DEFAULT 0,\n                    dismissed INTEGER NOT NULL DEFAULT 0,\n                    permanent INTEGER NOT NULL DEFAULT 0,\n                    ingest_options TEXT DEFAULT '{}',\n                    error_detail TEXT DEFAULT NULL,\n                    progress TEXT DEFAULT NULL,\n                    content_hash TEXT DEFAULT NULL,\n                    origin TEXT NOT NULL DEFAULT 'local' CHECK (origin IN ('local','server')),\n                    remote_job_id TEXT DEFAULT NULL,\n                    batch_id TEXT DEFAULT NULL\n                , remote_media_id TEXT DEFAULT NULL, retry_of_job_id TEXT DEFAULT NULL, stt_failure_provenance_json TEXT DEFAULT NULL, retry_source_failure_provenance_json TEXT DEFAULT NULL, research_source_operation_id TEXT DEFAULT NULL, dispatch_held INTEGER NOT NULL DEFAULT 0\n                    CHECK (dispatch_held IN (0, 1)))",
            "CREATE TABLE schema_version (version INTEGER PRIMARY KEY NOT NULL)",
        ),
    ),
)


# TASK-33422: retain the previously accepted exact v4 catalog for old archives.
PROMPTS_V4_SCHEMA = tuple(
    sql
    for sql in next(row[2] for row in CORE_SCHEMAS if row[0] == "db.prompts.primary")
    if sql not in (PROMPTS_DRAFTS_TABLE_SQL, PROMPTS_DRAFTS_INDEX_SQL)
)

# TASK-31989: the shipped native dictionary updater recreates this one trigger
# with fixed indentation. Retain both exact full schemas; never normalize SQL
# supplied by a source/archive or import the ordinary chat runtime here.
_CHAT_DICTIONARIES_INITIAL_TRIGGER = "CREATE TRIGGER chat_dictionaries_au\nAFTER UPDATE ON chat_dictionaries BEGIN\n  INSERT INTO chat_dictionaries_fts(chat_dictionaries_fts, rowid, name, description, content)\n  SELECT 'delete', OLD.id, OLD.name, OLD.description, OLD.content\n  WHERE OLD.deleted = 0;\n\n  INSERT INTO chat_dictionaries_fts(rowid, name, description, content)\n  SELECT NEW.id, NEW.name, NEW.description, NEW.content\n  WHERE NEW.deleted = 0;\nEND"
_CHAT_DICTIONARIES_UPDATED_TRIGGER = "CREATE TRIGGER chat_dictionaries_au\n        AFTER UPDATE ON chat_dictionaries BEGIN\n          INSERT INTO chat_dictionaries_fts(chat_dictionaries_fts, rowid, name, description, content)\n          SELECT 'delete', OLD.id, OLD.name, OLD.description, OLD.content\n          WHERE OLD.deleted = 0;\n\n          INSERT INTO chat_dictionaries_fts(rowid, name, description, content)\n          SELECT NEW.id, NEW.name, NEW.description, NEW.content\n          WHERE NEW.deleted = 0;\n        END"
CHACHANOTES_DICTIONARY_UPDATE_SCHEMA = tuple(
    _CHAT_DICTIONARIES_UPDATED_TRIGGER
    if sql == _CHAT_DICTIONARIES_INITIAL_TRIGGER
    else sql
    for sql in next(
        row[2] for row in CORE_SCHEMAS if row[0] == "db.chachanotes.primary"
    )
)


# ADR-219: exact constructor-captured v76 deltas; retain both qualified v75 catalogs.
CHACHANOTES_V75_SCHEMA = next(
    row[2] for row in CORE_SCHEMAS if row[0] == "db.chachanotes.primary"
)
CHACHANOTES_V75_DICTIONARY_UPDATE_SCHEMA = CHACHANOTES_DICTIONARY_UPDATE_SCHEMA
_CHACHANOTES_V76_REPLACEMENTS = {
    "CREATE INDEX idx_console_dispatch_checkpoints_user_message\n  ON console_dispatch_checkpoints(user_message_id)": "CREATE INDEX idx_console_dispatch_checkpoints_user_message\n    ON console_dispatch_checkpoints(user_message_id)",
    "CREATE TABLE console_dispatch_checkpoints (\n    assistant_message_id TEXT PRIMARY KEY\n        REFERENCES messages(id) ON DELETE CASCADE,\n    user_message_id TEXT NOT NULL\n        REFERENCES messages(id) ON DELETE CASCADE,\n    conversation_id TEXT NOT NULL\n        REFERENCES conversations(id) ON DELETE CASCADE,\n    schema_version INTEGER NOT NULL DEFAULT 1\n        CHECK(schema_version > 0),\n    preparation_id TEXT NOT NULL UNIQUE,\n    attempt_id TEXT NOT NULL,\n    state TEXT NOT NULL\n        CHECK(state IN ('accepted', 'dispatch_started')),\n    checkpoint_revision INTEGER NOT NULL DEFAULT 1\n        CHECK(checkpoint_revision > 0),\n    user_message_version INTEGER NOT NULL\n        CHECK(user_message_version > 0),\n    assistant_message_version INTEGER NOT NULL\n        CHECK(assistant_message_version > 0),\n    origin TEXT NOT NULL CHECK(origin IN ('manual', 'queued')),\n    queue_entry_id TEXT,\n    frozen_authority_json TEXT NOT NULL,\n    resolved_destination_json TEXT NOT NULL,\n    reconstructability_json TEXT NOT NULL,\n    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n    updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP\n)": "CREATE TABLE \"console_dispatch_checkpoints\" (\n    assistant_message_id TEXT PRIMARY KEY\n        REFERENCES messages(id) ON DELETE CASCADE,\n    user_message_id TEXT NOT NULL\n        REFERENCES messages(id) ON DELETE CASCADE,\n    conversation_id TEXT NOT NULL\n        REFERENCES conversations(id) ON DELETE CASCADE,\n    schema_version INTEGER NOT NULL DEFAULT 1\n        CHECK(schema_version > 0),\n    preparation_id TEXT NOT NULL UNIQUE,\n    attempt_id TEXT NOT NULL,\n    state TEXT NOT NULL\n        CHECK(state IN ('accepted', 'dispatch_started')),\n    checkpoint_revision INTEGER NOT NULL DEFAULT 1\n        CHECK(checkpoint_revision > 0),\n    user_message_version INTEGER NOT NULL\n        CHECK(user_message_version > 0),\n    assistant_message_version INTEGER NOT NULL\n        CHECK(assistant_message_version > 0),\n    origin TEXT NOT NULL CHECK(origin IN ('manual', 'queued', 'agent_chat_start')),\n    queue_entry_id TEXT,\n    agent_chat_start_attempt_id TEXT UNIQUE,\n    frozen_authority_json TEXT NOT NULL,\n    resolved_destination_json TEXT NOT NULL,\n    reconstructability_json TEXT NOT NULL,\n    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n    updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n    CHECK ((origin = 'queued' AND queue_entry_id IS NOT NULL)\n        OR (origin IN ('manual', 'agent_chat_start') AND queue_entry_id IS NULL)),\n    CHECK ((origin = 'agent_chat_start' AND agent_chat_start_attempt_id IS NOT NULL\n            AND length(agent_chat_start_attempt_id) BETWEEN 1 AND 200)\n        OR (origin IN ('manual', 'queued') AND agent_chat_start_attempt_id IS NULL))\n)",
}
CHACHANOTES_V76_SCHEMA = tuple(
    _CHACHANOTES_V76_REPLACEMENTS.get(sql, sql) for sql in CHACHANOTES_V75_SCHEMA
)
# Freeze the earlier strong native76/77 catalogs before deriving repaired77.
CHACHANOTES_V76_NATIVE_SCHEMAS = (
    CHACHANOTES_V76_SCHEMA,
    tuple(
        _CHACHANOTES_V76_REPLACEMENTS.get(sql, sql)
        for sql in CHACHANOTES_V75_DICTIONARY_UPDATE_SCHEMA
    ),
)
CHACHANOTES_V76_SHIPPED_SCHEMAS = (
    CHACHANOTES_V75_SCHEMA,
    CHACHANOTES_V75_DICTIONARY_UPDATE_SCHEMA,
)
_CHACHANOTES_V77_QUEUE_CHECK = "CHECK ((origin = 'queued' AND queue_entry_id IS NOT NULL)\n        OR (origin IN ('manual', 'agent_chat_start') AND queue_entry_id IS NULL))"
CHACHANOTES_V77_SCHEMA, CHACHANOTES_DICTIONARY_UPDATE_SCHEMA = (
    tuple(
        sql.replace(
            _CHACHANOTES_V77_QUEUE_CHECK,
            "CHECK (origin != 'agent_chat_start' OR queue_entry_id IS NULL)",
        )
        for sql in schema
    )
    for schema in CHACHANOTES_V76_NATIVE_SCHEMAS
)
CORE_SCHEMAS = tuple(
    (owner, 77, CHACHANOTES_V77_SCHEMA)
    if owner == "db.chachanotes.primary"
    else (owner, version, sql)
    for owner, version, sql in CORE_SCHEMAS
)


CHACHANOTES_NATIVE_V76_TO_V77_SQL = (
    "UPDATE db_schema_version SET version = 77 "
    "WHERE schema_name = 'rag_char_chat_schema' AND version = 76",
)


# ADR-199/219: fleet progress follows shipped native v77; old catalogs stay frozen.
CHACHANOTES_V77_DICTIONARY_UPDATE_SCHEMA = CHACHANOTES_DICTIONARY_UPDATE_SCHEMA
CHACHANOTES_V77_SCHEMAS = (
    CHACHANOTES_V77_SCHEMA,
    CHACHANOTES_V77_DICTIONARY_UPDATE_SCHEMA,
    *CHACHANOTES_V76_NATIVE_SCHEMAS,
)
CHACHANOTES_FLEET_PROGRESS_SQL = (
    "CREATE INDEX idx_fleet_progress_conversation_sequence\n  ON fleet_progress_messages(conversation_id, sequence)",
    "CREATE TABLE fleet_progress_messages (\n  sequence INTEGER PRIMARY KEY AUTOINCREMENT,\n  message_id TEXT NOT NULL UNIQUE CHECK(length(message_id) BETWEEN 1 AND 128),\n  conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,\n  handle_id TEXT NOT NULL CHECK(length(handle_id) BETWEEN 1 AND 128),\n  run_id TEXT NOT NULL CHECK(length(run_id) BETWEEN 1 AND 128),\n  parent_run_id TEXT NOT NULL CHECK(length(parent_run_id) BETWEEN 1 AND 128),\n  chain_id TEXT CHECK(chain_id IS NULL OR length(chain_id) BETWEEN 1 AND 128),\n  agent TEXT NOT NULL CHECK(length(agent) BETWEEN 1 AND 80),\n  body TEXT NOT NULL CHECK(length(body) BETWEEN 1 AND 2000),\n  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP\n)",
)


def _fleet_progress_catalog(schema):
    """Append the two frozen progress objects in sqlite_schema type/name order."""
    import re

    def catalog_key(sql):
        match = re.match(
            r"""CREATE (?:UNIQUE |VIRTUAL )?(INDEX|TABLE|TRIGGER|VIEW) (?:IF NOT EXISTS )?["`']?([^"`' (]+)""",
            sql,
        )
        assert match is not None
        return match[1].lower(), match[2]

    return tuple(sorted(schema + CHACHANOTES_FLEET_PROGRESS_SQL, key=catalog_key))


CHACHANOTES_V78_SCHEMAS = tuple(
    _fleet_progress_catalog(schema) for schema in CHACHANOTES_V77_SCHEMAS
)
CHACHANOTES_DICTIONARY_UPDATE_SCHEMA = CHACHANOTES_V78_SCHEMAS[1]
CORE_SCHEMAS = tuple(
    (owner, 78, CHACHANOTES_V78_SCHEMAS[0])
    if owner == "db.chachanotes.primary"
    else (owner, version, schema)
    for owner, version, schema in CORE_SCHEMAS
)
# The installed .sql file owns DDL; this fixed step owns only its stamp.
CHACHANOTES_FLEET_V77_TO_V78_SQL = (
    "UPDATE db_schema_version SET version=78 WHERE schema_name='rag_char_chat_schema' AND version=77",
)

# ADR-224: sargable timestamp normalization follows fleet v78; old catalogs
# stay frozen. The migration's DDL change is exactly these two indexes (the
# conversations sync trigger is dropped and recreated with identical text,
# so its catalog entry is unchanged); the data normalization UPDATEs do not
# appear in sqlite_schema.
CHACHANOTES_SARGABLE_V79_SQL = (
    "CREATE INDEX idx_character_cards_visible_name\n    ON character_cards(name COLLATE NOCASE)\n    WHERE deleted = 0\n      AND json_extract(CASE WHEN json_valid(extensions) THEN extensions ELSE '{}' END,\n                       '$.actor_pack_persona_portrait_owner') IS NULL",
    "CREATE INDEX idx_conv_char_lm\n    ON conversations(character_id, last_modified DESC, id DESC)",
)


def _sargable_catalog(schema):
    """Append the two frozen ADR-224 indexes in sqlite_schema type/name order."""

    def catalog_key(sql):
        import re

        match = re.match(
            r"""CREATE (?:UNIQUE |VIRTUAL )?(INDEX|TABLE|TRIGGER|VIEW) (?:IF NOT EXISTS )?["`']?([^"`' (]+)""",
            sql,
        )
        assert match is not None
        return match[1].lower(), match[2]

    return tuple(sorted(schema + CHACHANOTES_SARGABLE_V79_SQL, key=catalog_key))


CHACHANOTES_V79_SCHEMAS = tuple(
    _sargable_catalog(schema) for schema in CHACHANOTES_V78_SCHEMAS
)

# ADR-216: v80 appends the two browse-order indexes to every frozen v79
# catalog; old catalogs stay frozen.
CHACHANOTES_BROWSE_ORDER_INDEX_SQL = (
    "CREATE INDEX idx_conversations_last_modified\n  ON conversations(last_modified DESC, id DESC)",
    "CREATE INDEX idx_conversations_archived_browse_order\n  ON conversations(archived, last_modified DESC, id DESC)",
)


def _browse_order_catalog(schema):
    """Merge the two frozen browse-order indexes in sqlite_schema type/name order."""

    def catalog_key(sql):
        import re

        match = re.match(
            r"""CREATE (?:UNIQUE |VIRTUAL )?(INDEX|TABLE|TRIGGER|VIEW) (?:IF NOT EXISTS )?["`']?([^"`' (]+)""",
            sql,
        )
        assert match is not None
        return match[1].lower(), match[2]

    return tuple(sorted(schema + CHACHANOTES_BROWSE_ORDER_INDEX_SQL, key=catalog_key))


CHACHANOTES_V80_SCHEMAS = tuple(
    _browse_order_catalog(schema) for schema in CHACHANOTES_V79_SCHEMAS
)
CHACHANOTES_DICTIONARY_UPDATE_SCHEMA = CHACHANOTES_V80_SCHEMAS[1]
CORE_SCHEMAS = tuple(
    (owner, 80, CHACHANOTES_V80_SCHEMAS[0])
    if owner == "db.chachanotes.primary"
    else (owner, version, schema)
    for owner, version, schema in CORE_SCHEMAS
)
# The installed .sql file owns DDL; this fixed step owns only its stamp.
CHACHANOTES_SARGABLE_V78_TO_V79_SQL = (
    "UPDATE db_schema_version SET version=79 WHERE schema_name='rag_char_chat_schema' AND version=78",
)
# The installed .sql file owns DDL; this fixed step owns only its stamp.
CHACHANOTES_BROWSE_V79_TO_V80_SQL = (
    "UPDATE db_schema_version SET version=80 WHERE schema_name='rag_char_chat_schema' AND version=79",
)


# ADR-207: exact fresh and native v4-to-v5 capture table SQL (PR2921).
COLLECTIONS_V4_SCHEMA = next(schema for owner, _, schema in CORE_SCHEMAS
                             if owner == "db.library_collections")
COLLECTIONS_V5_CAPTURE_TABLES = ("CREATE TABLE collection_capture_items (\n            authority_key TEXT NOT NULL,\n            capture_id TEXT NOT NULL,\n            submitted_url TEXT NOT NULL,\n            canonical_url TEXT NOT NULL,\n            domain TEXT NOT NULL DEFAULT '',\n            title TEXT,\n            summary TEXT,\n            freeform_note TEXT,\n            text_content TEXT,\n            clean_html TEXT,\n            byline TEXT,\n            published_at TEXT,\n            read_at TEXT,\n            content_hash TEXT,\n            word_count INTEGER,\n            status TEXT NOT NULL CHECK(status IN ('saved', 'reading', 'read', 'archived')),\n            favorite INTEGER NOT NULL CHECK(favorite IN (0, 1)),\n            processing_state TEXT NOT NULL\n                CHECK(processing_state IN ('queued', 'processing', 'ready', 'failed', 'interrupted')),\n            last_fetch_error TEXT,\n            extraction_owner_token TEXT,\n            extraction_lease_expires_at TEXT,\n            media_authority_key TEXT,\n            media_item_id TEXT,\n            created_at TEXT NOT NULL,\n            updated_at TEXT NOT NULL,\n            revision INTEGER NOT NULL DEFAULT 1 CHECK(revision > 0),\n            purge_state TEXT,\n            url_provenance TEXT NOT NULL DEFAULT 'unknown'\n                CHECK(url_provenance IN ('unknown', 'user_entered')),\n            PRIMARY KEY(authority_key, capture_id),\n            UNIQUE(authority_key, canonical_url)\n        )", "CREATE TABLE collection_capture_items (\n            authority_key TEXT NOT NULL,\n            capture_id TEXT NOT NULL,\n            submitted_url TEXT NOT NULL,\n            canonical_url TEXT NOT NULL,\n            domain TEXT NOT NULL DEFAULT '',\n            title TEXT,\n            summary TEXT,\n            freeform_note TEXT,\n            text_content TEXT,\n            clean_html TEXT,\n            byline TEXT,\n            published_at TEXT,\n            read_at TEXT,\n            content_hash TEXT,\n            word_count INTEGER,\n            status TEXT NOT NULL CHECK(status IN ('saved', 'reading', 'read', 'archived')),\n            favorite INTEGER NOT NULL CHECK(favorite IN (0, 1)),\n            processing_state TEXT NOT NULL\n                CHECK(processing_state IN ('queued', 'processing', 'ready', 'failed', 'interrupted')),\n            last_fetch_error TEXT,\n            extraction_owner_token TEXT,\n            extraction_lease_expires_at TEXT,\n            media_authority_key TEXT,\n            media_item_id TEXT,\n            created_at TEXT NOT NULL,\n            updated_at TEXT NOT NULL,\n            revision INTEGER NOT NULL DEFAULT 1 CHECK(revision > 0),\n            purge_state TEXT, url_provenance TEXT NOT NULL DEFAULT 'unknown'\nCHECK(url_provenance IN ('unknown', 'user_entered')),\n            PRIMARY KEY(authority_key, capture_id),\n            UNIQUE(authority_key, canonical_url)\n        )")
COLLECTIONS_V5_SCHEMAS = tuple(
    tuple(table if sql.startswith("CREATE TABLE collection_capture_items") else sql
          for sql in COLLECTIONS_V4_SCHEMA)
    for table in COLLECTIONS_V5_CAPTURE_TABLES
)
COLLECTIONS_V4_TO_V5_SQL = (
    "ALTER TABLE collection_capture_items\nADD COLUMN url_provenance TEXT NOT NULL DEFAULT 'unknown'\nCHECK(url_provenance IN ('unknown', 'user_entered'))",
    "DELETE FROM schema_version",
    "INSERT INTO schema_version VALUES (5)",
)


# ADR-232: append fixed rule declarations to all four accepted v80 lineages.
CHACHANOTES_V81_ADDITIONS = (
    "CREATE INDEX idx_machine_followup_receipts_conversation ON console_machine_followup_receipts(conversation_id)",
    "CREATE INDEX idx_response_rule_assessments_source ON console_response_rule_assessments(conversation_id, message_id)",
    "CREATE INDEX idx_response_rule_drafts_scope ON console_response_rule_drafts(scope_kind, scope_id)",
    "CREATE TABLE console_machine_followup_receipts (\n    operation_id TEXT NOT NULL CHECK(length(operation_id) > 0),\n    parent_turn_id TEXT NOT NULL CHECK(length(parent_turn_id) > 0),\n    settlement_id TEXT NOT NULL CHECK(length(settlement_id) > 0),\n    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,\n    parent_assistant_message_id TEXT NOT NULL REFERENCES messages(id) ON DELETE CASCADE,\n    assistant_message_id TEXT NOT NULL,\n    chain_id TEXT NOT NULL CHECK(length(chain_id) > 0),\n    admitted_turns INTEGER NOT NULL CHECK(admitted_turns BETWEEN 1 AND 3),\n    native_turns INTEGER NOT NULL CHECK(native_turns BETWEEN 0 AND 2 AND native_turns <= admitted_turns),\n    contributors_json TEXT NOT NULL CHECK(json_valid(contributors_json) AND length(contributors_json) <= 64),\n    PRIMARY KEY(operation_id, parent_turn_id, settlement_id)\n)",
    "CREATE TABLE console_response_rule_assessments (\n    assessment_id TEXT PRIMARY KEY NOT NULL,\n    conversation_id TEXT REFERENCES conversations(id) ON DELETE CASCADE,\n    message_id TEXT REFERENCES messages(id) ON DELETE CASCADE,\n    state TEXT NOT NULL CHECK(state IN ('pending','completed','cancelled','stale')),\n    assessment_json TEXT NOT NULL CHECK(length(CAST(assessment_json AS BLOB)) <= 65536 AND json_valid(assessment_json))\n)",
    "CREATE TABLE console_response_rule_bindings (\n    scope_kind TEXT NOT NULL CHECK(scope_kind IN ('chat','workspace','global')),\n    scope_id TEXT NOT NULL CHECK(length(scope_id) > 0),\n    rule_id TEXT NOT NULL CHECK(length(rule_id) > 0),\n    revision INTEGER,\n    state TEXT NOT NULL CHECK(state IN ('enabled','disabled','excluded')),\n    binding_revision INTEGER NOT NULL CHECK(binding_revision > 0),\n    conversation_id TEXT REFERENCES conversations(id) ON DELETE CASCADE,\n    PRIMARY KEY(scope_kind, scope_id, rule_id),\n    FOREIGN KEY(rule_id, revision) REFERENCES console_response_rule_revisions(rule_id, revision),\n    CHECK(state = 'excluded' OR revision > 0),\n    CHECK(conversation_id IS NULL OR (scope_kind = 'chat' AND scope_id = conversation_id))\n)",
    "CREATE TABLE console_response_rule_drafts (\n    draft_id TEXT PRIMARY KEY NOT NULL,\n    scope_kind TEXT NOT NULL CHECK(scope_kind IN ('chat','workspace','global')),\n    scope_id TEXT NOT NULL,\n    rule_id TEXT,\n    revision INTEGER,\n    source_json TEXT NOT NULL CHECK(length(CAST(source_json AS BLOB)) <= 8192 AND json_valid(source_json)),\n    result_json TEXT NOT NULL CHECK(length(CAST(result_json AS BLOB)) <= 65536 AND json_valid(result_json)),\n    complaint TEXT NOT NULL CHECK(length(CAST(complaint AS BLOB)) <= 8192),\n    conversation_id TEXT REFERENCES conversations(id) ON DELETE CASCADE,\n    message_id TEXT REFERENCES messages(id) ON DELETE CASCADE,\n    FOREIGN KEY(rule_id, revision) REFERENCES console_response_rule_revisions(rule_id, revision) ON DELETE CASCADE\n)",
    "CREATE TABLE console_response_rule_fixtures (\n    rule_id TEXT NOT NULL,\n    revision INTEGER NOT NULL,\n    case_id TEXT NOT NULL,\n    case_type TEXT NOT NULL CHECK(case_type IN ('recorded_violation','synthetic_violation','synthetic_correction','synthetic_acceptable')),\n    conversation_id TEXT REFERENCES conversations(id) ON DELETE CASCADE,\n    message_id TEXT REFERENCES messages(id) ON DELETE CASCADE,\n    message_version INTEGER NOT NULL CHECK(message_version > 0),\n    input_json TEXT CHECK(input_json IS NULL OR (length(CAST(input_json AS BLOB)) <= 65536 AND json_valid(input_json))),\n    PRIMARY KEY(rule_id, revision, case_id),\n    FOREIGN KEY(rule_id, revision) REFERENCES console_response_rule_revisions(rule_id, revision) ON DELETE CASCADE,\n    CHECK((case_type = 'recorded_violation' AND input_json IS NULL) OR (case_type != 'recorded_violation' AND input_json IS NOT NULL))\n)",
    "CREATE TABLE console_response_rule_revisions (\n    rule_id TEXT NOT NULL CHECK(length(rule_id) > 0),\n    revision INTEGER NOT NULL CHECK(revision > 0),\n    definition_json TEXT NOT NULL CHECK(length(CAST(definition_json AS BLOB)) <= 8192 AND json_valid(definition_json)),\n    schema_version INTEGER NOT NULL CHECK(schema_version = 1),\n    origin_json TEXT NOT NULL CHECK(length(CAST(origin_json AS BLOB)) <= 8192 AND json_valid(origin_json)),\n    created_at TEXT NOT NULL,\n    PRIMARY KEY(rule_id, revision)\n)",
    "CREATE TABLE console_response_rule_validations (\n    rule_id TEXT NOT NULL,\n    revision INTEGER NOT NULL,\n    validation_json TEXT NOT NULL CHECK(length(CAST(validation_json AS BLOB)) <= 32768 AND json_valid(validation_json)),\n    conversation_id TEXT REFERENCES conversations(id) ON DELETE CASCADE,\n    message_id TEXT REFERENCES messages(id) ON DELETE CASCADE,\n    message_version INTEGER NOT NULL CHECK(message_version > 0),\n    PRIMARY KEY(rule_id, revision),\n    FOREIGN KEY(rule_id, revision) REFERENCES console_response_rule_revisions(rule_id, revision) ON DELETE CASCADE\n)",
    "CREATE TRIGGER console_response_rules_conversation_cleanup\nAFTER DELETE ON conversations BEGIN\n    DELETE FROM console_response_rule_revisions\n    WHERE NOT EXISTS (\n        SELECT 1 FROM console_response_rule_bindings b\n        WHERE b.rule_id = console_response_rule_revisions.rule_id\n          AND b.revision = console_response_rule_revisions.revision\n    ) AND NOT EXISTS (\n        SELECT 1 FROM console_response_rule_drafts d\n        WHERE d.rule_id = console_response_rule_revisions.rule_id\n          AND d.revision = console_response_rule_revisions.revision\n    );\nEND",
)

def _installed_schema_order(sql: str) -> tuple[str, str]:
    # Only immutable installed constants enter this ordering function. SQL bodies
    # are never normalized and archive-supplied SQL never enters this catalog.
    import re
    match = re.match(r"CREATE (?:(?:UNIQUE|VIRTUAL) )?(INDEX|TABLE|TRIGGER|VIEW)\s+([^\s(]+)", sql)
    if match is None:
        raise ValueError("installed_schema_declaration_invalid")
    return match[1].lower(), match[2].strip("\"'`[]")

# Keep exact published CREATE text for both supported Collections v5 lineages.
COLLECTIONS_V6_BOOKMARK_TABLES = (
    """CREATE TABLE reading_bookmark_bindings (
    authority_key TEXT PRIMARY KEY NOT NULL,
    binding TEXT NOT NULL
)""",
    """CREATE TABLE reading_bookmark_records (
    authority_key TEXT NOT NULL REFERENCES reading_bookmark_bindings(authority_key),
    local_id TEXT NOT NULL,
    portable_id TEXT NOT NULL,
    head TEXT,
    acknowledged_hash TEXT,
    pending_id TEXT,
    pending_json TEXT,
    PRIMARY KEY (authority_key, local_id),
    UNIQUE (authority_key, portable_id),
    CHECK ((pending_id IS NULL) = (pending_json IS NULL)),
    CHECK (head IS NOT NULL OR acknowledged_hash IS NULL)
)""",
    """CREATE TABLE reading_bookmark_rows (
    authority_key TEXT NOT NULL,
    local_id TEXT NOT NULL,
    PRIMARY KEY (authority_key, local_id),
    FOREIGN KEY (authority_key, local_id) REFERENCES
        reading_bookmark_records(authority_key, local_id) ON DELETE CASCADE,
    FOREIGN KEY (authority_key, local_id) REFERENCES
        collection_capture_items(authority_key, capture_id) ON DELETE CASCADE
)""",
    """CREATE TABLE reading_bookmark_receipts (
    authority_key TEXT NOT NULL,
    portable_id TEXT NOT NULL,
    head TEXT NOT NULL,
    payload_hash TEXT,
    mutation_id TEXT,
    expected_head TEXT,
    PRIMARY KEY (authority_key, portable_id, head),
    FOREIGN KEY (authority_key, portable_id) REFERENCES
        reading_bookmark_records(authority_key, portable_id)
)""",
)
COLLECTIONS_V6_SCHEMAS = tuple(
    tuple(sorted(schema + COLLECTIONS_V6_BOOKMARK_TABLES, key=_installed_schema_order))
    for schema in COLLECTIONS_V5_SCHEMAS
)
COLLECTIONS_V5_TO_V6_SQL = (*COLLECTIONS_V6_BOOKMARK_TABLES, "INSERT INTO schema_version VALUES (6)")

# Exact installed v7 additions, also used by detached restore without opening the product.
COLLECTIONS_V7_CONTENT_TABLES = (
    """CREATE TABLE reading_content_selections (
    authority_key TEXT NOT NULL REFERENCES reading_bookmark_bindings(authority_key),
    selection_key TEXT NOT NULL,
    PRIMARY KEY (authority_key, selection_key)
)""",
    """CREATE TABLE reading_content_records (
    authority_key TEXT NOT NULL REFERENCES reading_bookmark_bindings(authority_key),
    portable_id TEXT NOT NULL,
    local_key TEXT,
    head TEXT,
    acknowledged_json TEXT,
    native_json TEXT,
    pending_id TEXT,
    pending_json TEXT,
    pending_native_json TEXT,
    retired INTEGER NOT NULL DEFAULT 0 CHECK (retired IN (0,1)),
    PRIMARY KEY (authority_key, portable_id),
    UNIQUE (authority_key, local_key),
    CHECK ((pending_id IS NULL) = (pending_json IS NULL)),
    CHECK ((pending_id IS NULL) = (pending_native_json IS NULL))
)""",
    """CREATE TABLE reading_content_rows (
    authority_key TEXT NOT NULL,
    portable_id TEXT NOT NULL,
    highlight_id TEXT,
    search_id TEXT,
    link_id TEXT,
    media_capture_id TEXT,
    copy_capture_id TEXT,
    copy_file_id TEXT,
    PRIMARY KEY (authority_key, portable_id),
    FOREIGN KEY (authority_key, portable_id) REFERENCES reading_content_records(authority_key, portable_id) ON DELETE CASCADE,
    FOREIGN KEY (authority_key, highlight_id) REFERENCES collection_capture_highlights(authority_key, highlight_id) ON DELETE CASCADE,
    FOREIGN KEY (authority_key, search_id) REFERENCES collection_capture_saved_searches(authority_key, search_id) ON DELETE CASCADE,
    FOREIGN KEY (authority_key, link_id) REFERENCES collection_capture_note_links(authority_key, link_id) ON DELETE CASCADE,
    FOREIGN KEY (authority_key, media_capture_id) REFERENCES collection_capture_items(authority_key, capture_id) ON DELETE CASCADE,
    FOREIGN KEY (authority_key, copy_capture_id) REFERENCES collection_capture_items(authority_key, capture_id) ON DELETE CASCADE,
    CHECK ((highlight_id IS NOT NULL) + (search_id IS NOT NULL) + (link_id IS NOT NULL) + (media_capture_id IS NOT NULL) + (copy_capture_id IS NOT NULL) = 1)
)""",
    """CREATE TABLE reading_content_receipts (
    authority_key TEXT NOT NULL,
    portable_id TEXT NOT NULL,
    head TEXT NOT NULL,
    payload_hash TEXT NOT NULL,
    mutation_id TEXT,
    expected_head TEXT,
    PRIMARY KEY (authority_key, portable_id, head),
    FOREIGN KEY (authority_key, portable_id) REFERENCES reading_content_records(authority_key, portable_id)
)""",
    """CREATE TABLE reading_content_reviews (
    authority_key TEXT NOT NULL REFERENCES reading_bookmark_bindings(authority_key),
    portable_id TEXT NOT NULL,
    head TEXT NOT NULL,
    record_json TEXT NOT NULL,
    local_key TEXT,
    witness TEXT NOT NULL,
    reason TEXT NOT NULL,
    PRIMARY KEY (authority_key, portable_id)
)""",
    """CREATE TABLE reading_content_highlight_colors (
    authority_key TEXT NOT NULL,
    highlight_id TEXT NOT NULL,
    color TEXT NOT NULL,
    PRIMARY KEY (authority_key, highlight_id),
    FOREIGN KEY (authority_key, highlight_id) REFERENCES collection_capture_highlights(authority_key, highlight_id) ON DELETE CASCADE
)""",
    """CREATE TABLE reading_bookmark_reviews (
    authority_key TEXT NOT NULL REFERENCES reading_bookmark_bindings(authority_key),
    portable_id TEXT NOT NULL,
    local_id TEXT NOT NULL,
    head TEXT NOT NULL,
    witness TEXT NOT NULL,
    record_json TEXT NOT NULL,
    PRIMARY KEY (authority_key, portable_id)
)""",
)
COLLECTIONS_V7_SCHEMAS = tuple(
    tuple(sorted(schema + COLLECTIONS_V7_CONTENT_TABLES, key=_installed_schema_order))
    for schema in COLLECTIONS_V6_SCHEMAS
)
COLLECTIONS_V6_TO_V7_SQL = (*COLLECTIONS_V7_CONTENT_TABLES, "INSERT INTO schema_version VALUES (7)")

CHACHANOTES_V81_SCHEMAS = tuple(
    tuple(sorted(schema + CHACHANOTES_V81_ADDITIONS, key=_installed_schema_order))
    for schema in CHACHANOTES_V80_SCHEMAS
)
CHACHANOTES_DICTIONARY_UPDATE_SCHEMA = CHACHANOTES_V81_SCHEMAS[1]
CORE_SCHEMAS = tuple(
    (owner, 81, CHACHANOTES_V81_SCHEMAS[0])
    if owner == "db.chachanotes.primary" else (owner, version, sql)
    for owner, version, sql in CORE_SCHEMAS
)
CHACHANOTES_RULES_V80_TO_V81_SQL = (
    "UPDATE db_schema_version SET version=81 WHERE schema_name='rag_char_chat_schema' AND version=80",
)

# ADR-239: fixed successors for every accepted v81 catalog, without SQL normalization.
CHACHANOTES_V82_SCHEMAS = tuple(
    tuple(
        sorted(
            tuple(
                sql
                for sql in schema
                if sql
                != (
                    "CREATE UNIQUE INDEX idx_canvas_revisions_canvas_sequence\n"
                    "  ON canvas_revisions(canvas_id, sequence)"
                )
            )
            + (
                (
                    "CREATE INDEX idx_canvas_revisions_canvas_sequence\n"
                    "  ON canvas_revisions(canvas_id, sequence, id)"
                ),
                (
                    "CREATE UNIQUE INDEX uq_canvas_revisions_single_root\n"
                    "  ON canvas_revisions(canvas_id) WHERE parent_revision_id IS NULL"
                ),
            ),
            key=_installed_schema_order,
        )
    )
    for schema in CHACHANOTES_V81_SCHEMAS
)
CHACHANOTES_DICTIONARY_UPDATE_SCHEMA = CHACHANOTES_V82_SCHEMAS[1]
CORE_SCHEMAS = tuple(
    (owner, 82, CHACHANOTES_V82_SCHEMAS[0])
    if owner == "db.chachanotes.primary"
    else (owner, version, sql)
    for owner, version, sql in CORE_SCHEMAS
)
CHACHANOTES_CANVAS_V81_TO_V82_SQL = (
    "UPDATE db_schema_version SET version=82 WHERE schema_name='rag_char_chat_schema' AND version=81",
)

# ADR-242: fixed installed declarations; never execute archive-supplied SQL.
CHACHANOTES_V83_ADDITIONS = (
    "CREATE TABLE character_portrait_performance_frames (\n    performance_id INTEGER NOT NULL REFERENCES character_portrait_performances(id) ON DELETE CASCADE,\n    role TEXT NOT NULL CHECK(role IN ('rest','small','open','blink_rest','blink_small','blink_open')),\n    png BLOB NOT NULL CHECK(typeof(png) = 'blob' AND length(png) BETWEEN 1 AND 4194304),\n    width INTEGER NOT NULL CHECK(width > 0),\n    height INTEGER NOT NULL CHECK(height > 0 AND width * height <= 1048576),\n    sha256 TEXT NOT NULL CHECK(length(sha256) = 64),\n    PRIMARY KEY(performance_id, role)\n)",
    "CREATE TABLE character_portrait_performances (\n    id INTEGER PRIMARY KEY,\n    character_id INTEGER NOT NULL REFERENCES character_cards(id) ON DELETE CASCADE,\n    expression_key TEXT NOT NULL CHECK(length(expression_key) > 0),\n    source_sha256 TEXT NOT NULL CHECK(length(source_sha256) = 64),\n    source_kind TEXT NOT NULL CHECK(source_kind IN ('portrait','legacy_expression','visual_identity')),\n    source_ref_json TEXT NOT NULL CHECK(json_valid(source_ref_json) AND length(source_ref_json) <= 128),\n    schema_version INTEGER NOT NULL DEFAULT 1 CHECK(schema_version = 1),\n    revision INTEGER NOT NULL CHECK(revision > 0),\n    active INTEGER NOT NULL CHECK(active IN (0,1)),\n    UNIQUE(character_id, expression_key)\n)",
)
CHACHANOTES_V83_SCHEMAS = tuple(
    tuple(sorted(schema + CHACHANOTES_V83_ADDITIONS, key=_installed_schema_order))
    for schema in CHACHANOTES_V82_SCHEMAS
)
CHACHANOTES_DICTIONARY_UPDATE_SCHEMA = CHACHANOTES_V83_SCHEMAS[1]
CORE_SCHEMAS = tuple(
    (owner, 83, CHACHANOTES_V83_SCHEMAS[0])
    if owner == "db.chachanotes.primary"
    else (owner, version, sql)
    for owner, version, sql in CORE_SCHEMAS
)
CHACHANOTES_PORTRAIT_V82_TO_V83_SQL = CHACHANOTES_V83_ADDITIONS + (
    "UPDATE db_schema_version SET version=83 WHERE schema_name='rag_char_chat_schema' AND version=82",
)

# Exact installed v84 declarations, including SQLite's ALTER TABLE rendering.
CHACHANOTES_V84_PARENT = "CREATE TABLE character_portrait_performances (\n    id INTEGER PRIMARY KEY,\n    character_id INTEGER NOT NULL REFERENCES character_cards(id) ON DELETE CASCADE,\n    expression_key TEXT NOT NULL CHECK(length(expression_key) > 0),\n    source_sha256 TEXT NOT NULL CHECK(length(source_sha256) = 64),\n    source_kind TEXT NOT NULL CHECK(source_kind IN ('portrait','legacy_expression','visual_identity')),\n    source_ref_json TEXT NOT NULL CHECK(json_valid(source_ref_json) AND length(source_ref_json) <= 128),\n    schema_version INTEGER NOT NULL DEFAULT 1 CHECK(schema_version = 1),\n    revision INTEGER NOT NULL CHECK(revision > 0),\n    active INTEGER NOT NULL CHECK(active IN (0,1)), composition_recipe_json TEXT\n    CHECK(composition_recipe_json IS NULL OR (json_valid(composition_recipe_json) AND length(CAST(composition_recipe_json AS BLOB)) <= 2048)),\n    UNIQUE(character_id, expression_key)\n)"
CHACHANOTES_V84_REGIONS = "CREATE TABLE character_portrait_regions (\n    character_id INTEGER NOT NULL REFERENCES character_cards(id) ON DELETE CASCADE,\n    expression_key TEXT NOT NULL CHECK(length(expression_key) > 0),\n    source_sha256 TEXT NOT NULL CHECK(length(source_sha256) = 64),\n    source_kind TEXT NOT NULL CHECK(source_kind IN ('portrait','legacy_expression','visual_identity')),\n    source_ref_json TEXT NOT NULL CHECK(json_valid(source_ref_json) AND length(source_ref_json) <= 128),\n    recipe_json TEXT NOT NULL CHECK(json_valid(recipe_json) AND length(CAST(recipe_json AS BLOB)) <= 2048),\n    revision INTEGER NOT NULL CHECK(revision > 0),\n    PRIMARY KEY(character_id, expression_key)\n)"
CHACHANOTES_V84_SCHEMAS = tuple(
    tuple(
        sorted(
            tuple(
                CHACHANOTES_V84_PARENT
                if statement == CHACHANOTES_V83_ADDITIONS[1]
                else statement
                for statement in schema
            )
            + (CHACHANOTES_V84_REGIONS,),
            key=_installed_schema_order,
        )
    )
    for schema in CHACHANOTES_V83_SCHEMAS
)
CHACHANOTES_DICTIONARY_UPDATE_SCHEMA = CHACHANOTES_V84_SCHEMAS[1]
CORE_SCHEMAS = tuple(
    (owner, 84, CHACHANOTES_V84_SCHEMAS[0])
    if owner == "db.chachanotes.primary"
    else (owner, version, sql)
    for owner, version, sql in CORE_SCHEMAS
)
CHACHANOTES_REGIONS_V83_TO_V84_SQL = (
    CHACHANOTES_V84_REGIONS,
    "ALTER TABLE character_portrait_performances ADD COLUMN composition_recipe_json TEXT\n    CHECK(composition_recipe_json IS NULL OR (json_valid(composition_recipe_json) AND length(CAST(composition_recipe_json AS BLOB)) <= 2048))",
    "UPDATE db_schema_version SET version=84 WHERE schema_name='rag_char_chat_schema' AND version=83",
)

# ADR-166: exact successors of every shipped v84 lineage; predecessors stay frozen.
CHACHANOTES_ARCHIVE_INDEX_SQL = "CREATE INDEX idx_conversations_archive_chronology\n    ON conversations(deleted, archived, archived_at DESC, id)"
CHACHANOTES_ARCHIVE_UPDATE_SQL = "CREATE TRIGGER conversations_sync_update\nAFTER UPDATE ON conversations\nWHEN OLD.deleted = NEW.deleted AND (\n     OLD.title IS NOT NEW.title OR\n     OLD.rating IS NOT NEW.rating OR\n     OLD.forked_from_message_id IS NOT NEW.forked_from_message_id OR\n     OLD.parent_conversation_id IS NOT NEW.parent_conversation_id OR\n     OLD.character_id IS NOT NEW.character_id OR\n     OLD.assistant_kind IS NOT NEW.assistant_kind OR\n     OLD.assistant_id IS NOT NEW.assistant_id OR\n     OLD.persona_memory_mode IS NOT NEW.persona_memory_mode OR\n     OLD.scope_type IS NOT NEW.scope_type OR\n     OLD.workspace_id IS NOT NEW.workspace_id OR\n     OLD.state IS NOT NEW.state OR\n     OLD.topic_label IS NOT NEW.topic_label OR\n     OLD.topic_label_source IS NOT NEW.topic_label_source OR\n     OLD.topic_last_tagged_at IS NOT NEW.topic_last_tagged_at OR\n     OLD.topic_last_tagged_message_id IS NOT NEW.topic_last_tagged_message_id OR\n     OLD.cluster_id IS NOT NEW.cluster_id OR\n     OLD.source IS NOT NEW.source OR\n     OLD.external_ref IS NOT NEW.external_ref OR\n     OLD.runtime_backend IS NOT NEW.runtime_backend OR\n     OLD.discovery_owner IS NOT NEW.discovery_owner OR\n     OLD.discovery_entity_id IS NOT NEW.discovery_entity_id OR\n     OLD.system_prompt IS NOT NEW.system_prompt OR\n     OLD.metadata IS NOT NEW.metadata OR\n     OLD.thinking_history_policy IS NOT NEW.thinking_history_policy OR\n     OLD.root_id IS NOT NEW.root_id OR\n     OLD.created_at IS NOT NEW.created_at OR\n     OLD.client_id IS NOT NEW.client_id OR\n     (OLD.archived IS NEW.archived AND OLD.archived_at IS NEW.archived_at AND (\n         OLD.last_modified IS NOT NEW.last_modified OR\n         OLD.version IS NOT NEW.version)))\nBEGIN\n  INSERT INTO sync_log(entity,entity_id,operation,timestamp,client_id,version,payload)\n  VALUES('conversations',NEW.id,'update',NEW.last_modified,NEW.client_id,NEW.version,\n         json_object('id',NEW.id,'root_id',NEW.root_id,'forked_from_message_id',NEW.forked_from_message_id,\n                     'parent_conversation_id',NEW.parent_conversation_id,'character_id',NEW.character_id,\n                     'assistant_kind',NEW.assistant_kind,'assistant_id',NEW.assistant_id,\n                     'persona_memory_mode',NEW.persona_memory_mode,'scope_type',NEW.scope_type,\n                     'workspace_id',NEW.workspace_id,'state',NEW.state,'topic_label',NEW.topic_label,\n                     'topic_label_source',NEW.topic_label_source,'topic_last_tagged_at',NEW.topic_last_tagged_at,\n                     'topic_last_tagged_message_id',NEW.topic_last_tagged_message_id,'cluster_id',NEW.cluster_id,\n                     'source',NEW.source,'external_ref',NEW.external_ref,\n                     'runtime_backend',NEW.runtime_backend,'discovery_owner',NEW.discovery_owner,\n                     'discovery_entity_id',NEW.discovery_entity_id,'system_prompt',NEW.system_prompt,\n                     'metadata',NEW.metadata,'thinking_history_policy',NEW.thinking_history_policy,\n                     'title',NEW.title,'rating',NEW.rating,'created_at',NEW.created_at,'last_modified',NEW.last_modified,\n                     'deleted',NEW.deleted,'client_id',NEW.client_id,'version',NEW.version));\nEND"
CHACHANOTES_ARCHIVE_PRUNE_SQL = "CREATE TRIGGER sync_log_prune_conversations\nAFTER INSERT ON sync_log\nWHEN NEW.entity = 'conversations'\nBEGIN\n  DELETE FROM sync_log\n   WHERE entity = 'conversations'\n     AND entity_id = NEW.entity_id\n     AND version < (\n         SELECT MAX(frontier.version) FROM sync_log AS frontier\n          WHERE frontier.entity = 'conversations'\n            AND frontier.entity_id = NEW.entity_id);\nEND"
CHACHANOTES_V85_SCHEMAS = tuple(
    tuple(
        sorted(
            tuple(
                sql[:-1] + ", archived_at TEXT)"
                if sql.startswith("CREATE TABLE conversations(")
                else CHACHANOTES_ARCHIVE_UPDATE_SQL
                if sql.startswith("CREATE TRIGGER conversations_sync_update\n")
                else CHACHANOTES_ARCHIVE_PRUNE_SQL
                if sql.startswith("CREATE TRIGGER sync_log_prune_conversations\n")
                else sql
                for sql in schema
            )
            + (CHACHANOTES_ARCHIVE_INDEX_SQL,),
            key=_installed_schema_order,
        )
    )
    for schema in CHACHANOTES_V84_SCHEMAS
)
CHACHANOTES_DICTIONARY_UPDATE_SCHEMA = CHACHANOTES_V85_SCHEMAS[1]
CORE_SCHEMAS = tuple(
    (owner, 85, CHACHANOTES_V85_SCHEMAS[0])
    if owner == "db.chachanotes.primary"
    else (owner, version, sql)
    for owner, version, sql in CORE_SCHEMAS
)
CHACHANOTES_ARCHIVE_V84_TO_V85_SQL = (
    "UPDATE db_schema_version SET version=85 WHERE schema_name='rag_char_chat_schema' AND version=84",
)

# Prompt v6 rebuilds only Prompts; retain exact v4/v5 catalogs for archives.
PROMPTS_V5_SCHEMA = next(
    sql for owner, _, sql in CORE_SCHEMAS if owner == "db.prompts.primary"
)
PROMPTS_V6_TABLE_SQL = """CREATE TABLE "Prompts" (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    author TEXT,
    details TEXT,
    system_prompt TEXT,
    user_prompt TEXT,
    uuid TEXT UNIQUE NOT NULL,
    last_modified DATETIME NOT NULL,
    version INTEGER NOT NULL DEFAULT 1,
    client_id TEXT NOT NULL,
    deleted BOOLEAN NOT NULL DEFAULT 0,
    prev_version INTEGER,
    merge_parent_uuid TEXT,
    prompt_format TEXT NOT NULL DEFAULT 'legacy',
    prompt_schema_version INTEGER,
    prompt_definition TEXT,
    artifact_type TEXT NOT NULL DEFAULT 'prompt'
        CHECK(artifact_type IN ('prompt', 'recipe', 'mixin'))
)"""
PROMPTS_V6_SCHEMA = tuple(
    PROMPTS_V6_TABLE_SQL if sql.startswith("CREATE TABLE Prompts (") else sql
    for sql in PROMPTS_V5_SCHEMA
)
CORE_SCHEMAS = tuple(
    (owner, 6, PROMPTS_V6_SCHEMA)
    if owner == "db.prompts.primary"
    else (owner, version, sql)
    for owner, version, sql in CORE_SCHEMAS
)

# ADR-286: exact installed operational mix-in catalog; v85 stays historical.
CHACHANOTES_V86_ADDITIONS = (
    "CREATE TRIGGER console_prompt_mixin_message_marker_preserve\nAFTER UPDATE OF metadata_json ON messages\nWHEN json_valid(OLD.metadata_json)\n AND json_type(OLD.metadata_json, '$.mixin_snapshot_schema_version') IS NOT NULL\n AND (NOT json_valid(NEW.metadata_json)\n      OR json_extract(NEW.metadata_json, '$.mixin_attempt_id') IS NOT json_extract(OLD.metadata_json, '$.mixin_attempt_id')\n      OR json_extract(NEW.metadata_json, '$.mixin_snapshot_schema_version') IS NOT json_extract(OLD.metadata_json, '$.mixin_snapshot_schema_version'))\n AND NOT EXISTS (\n    SELECT 1 FROM console_prompt_mixin_attempts AS successor\n    JOIN console_prompt_mixin_attempts AS predecessor\n      ON predecessor.conversation_id=successor.conversation_id\n     AND predecessor.attempt_id=successor.retry_of_attempt_id\n    WHERE successor.conversation_id=NEW.conversation_id\n      AND successor.assistant_message_id=NEW.id\n      AND predecessor.assistant_message_id=NEW.id\n      AND predecessor.user_message_id=successor.user_message_id\n      AND successor.attempt_id=json_extract(NEW.metadata_json, '$.mixin_attempt_id')\n      AND predecessor.attempt_id=json_extract(OLD.metadata_json, '$.mixin_attempt_id')\n      AND json_type(NEW.metadata_json, '$.mixin_snapshot_schema_version')='integer'\n      AND json_extract(NEW.metadata_json, '$.mixin_snapshot_schema_version')=1\n )\nBEGIN\n    UPDATE messages SET metadata_json=json_set(CASE WHEN json_type(NEW.metadata_json) = 'object' THEN NEW.metadata_json ELSE '{}' END,\n        '$.mixin_attempt_id', json_extract(OLD.metadata_json, '$.mixin_attempt_id'),\n        '$.mixin_snapshot_schema_version', json_extract(OLD.metadata_json, '$.mixin_snapshot_schema_version'))\n    WHERE id=NEW.id;\nEND",
    "CREATE INDEX idx_console_mixin_attempt_assistant ON console_prompt_mixin_attempts(assistant_message_id)",
    "CREATE INDEX idx_console_mixin_attempt_user ON console_prompt_mixin_attempts(user_message_id)",
    "CREATE INDEX idx_console_mixin_revision_digest\nON console_prompt_mixin_revisions(conversation_id, digest)",
    "CREATE TABLE console_prompt_mixin_attempt_items (\n    conversation_id TEXT NOT NULL,\n    attempt_id TEXT NOT NULL,\n    ordinal INTEGER NOT NULL CHECK(ordinal >= 0),\n    snapshot_id TEXT NOT NULL,\n    PRIMARY KEY(conversation_id, attempt_id, ordinal),\n    FOREIGN KEY(conversation_id, attempt_id)\n        REFERENCES console_prompt_mixin_attempts(conversation_id, attempt_id) ON DELETE CASCADE,\n    FOREIGN KEY(conversation_id, snapshot_id)\n        REFERENCES console_prompt_mixin_revisions(conversation_id, snapshot_id)\n)",
    "CREATE TABLE console_prompt_mixin_attempts (\n    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,\n    attempt_id TEXT NOT NULL,\n    schema_version INTEGER NOT NULL CHECK(schema_version = 1),\n    user_message_id TEXT REFERENCES messages(id) ON DELETE SET NULL,\n    assistant_message_id TEXT REFERENCES messages(id) ON DELETE SET NULL,\n    retry_of_attempt_id TEXT,\n    replaces_attempt_id TEXT,\n    result_revision_id TEXT REFERENCES console_trace_semantic_revisions(revision_id) ON DELETE SET NULL,\n    trace_call_id TEXT REFERENCES console_trace_calls(call_id) ON DELETE SET NULL,\n    expected_item_count INTEGER NOT NULL CHECK(expected_item_count >= 0),\n    PRIMARY KEY(conversation_id, attempt_id),\n    FOREIGN KEY(conversation_id, replaces_attempt_id)\n        REFERENCES console_prompt_mixin_attempts(conversation_id, attempt_id)\n        DEFERRABLE INITIALLY DEFERRED,\n    FOREIGN KEY(conversation_id, retry_of_attempt_id)\n        REFERENCES console_prompt_mixin_attempts(conversation_id, attempt_id)\n        DEFERRABLE INITIALLY DEFERRED\n)",
    "CREATE TABLE console_prompt_mixin_preferences (\n    conversation_id TEXT PRIMARY KEY REFERENCES conversations(id) ON DELETE CASCADE,\n    schema_version INTEGER NOT NULL CHECK(schema_version > 0),\n    revision INTEGER NOT NULL CHECK(revision >= 0),\n    selection_json TEXT NOT NULL CHECK(length(CAST(selection_json AS BLOB)) <= 512000)\n)",
    "CREATE TABLE console_prompt_mixin_revisions (\n    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,\n    snapshot_id TEXT NOT NULL,\n    digest TEXT NOT NULL CHECK(length(digest) = 64),\n    authority_key TEXT NOT NULL,\n    backend TEXT NOT NULL CHECK(backend IN ('local', 'server')),\n    record_uuid TEXT NOT NULL,\n    record_version INTEGER NOT NULL CHECK(record_version > 0),\n    name TEXT NOT NULL,\n    placement TEXT NOT NULL CHECK(placement IN ('before', 'after')),\n    body TEXT NOT NULL CHECK(length(body) > 0 AND length(body) <= 20000),\n    PRIMARY KEY(conversation_id, snapshot_id)\n)",
    "CREATE TRIGGER console_prompt_mixin_attempt_anchor_insert\nBEFORE INSERT ON console_prompt_mixin_attempts BEGIN\n    SELECT RAISE(ABORT, 'mixin_anchor_ownership') WHERE\n        NEW.result_revision_id IS NOT NULL OR NEW.trace_call_id IS NOT NULL OR\n        (NEW.replaces_attempt_id IS NOT NULL AND NOT EXISTS (\n            SELECT 1 FROM console_prompt_mixin_attempts p WHERE p.conversation_id=NEW.conversation_id\n              AND p.attempt_id=NEW.replaces_attempt_id AND p.user_message_id=NEW.user_message_id)) OR\n        (NEW.user_message_id IS NOT NULL AND NOT EXISTS (\n            SELECT 1 FROM messages WHERE id=NEW.user_message_id\n              AND conversation_id=NEW.conversation_id AND sender='user')) OR\n        (NEW.assistant_message_id IS NOT NULL AND NOT EXISTS (\n            SELECT 1 FROM messages WHERE id=NEW.assistant_message_id\n              AND conversation_id=NEW.conversation_id AND sender='assistant'));\nEND",
    "CREATE TRIGGER console_prompt_mixin_attempt_immutable\nBEFORE UPDATE ON console_prompt_mixin_attempts BEGIN\n    SELECT RAISE(ABORT, 'mixin_immutable_attempt') WHERE\n        NEW.conversation_id IS NOT OLD.conversation_id OR\n        NEW.attempt_id IS NOT OLD.attempt_id OR\n        NEW.schema_version IS NOT OLD.schema_version OR\n        NEW.retry_of_attempt_id IS NOT OLD.retry_of_attempt_id OR\n        NEW.replaces_attempt_id IS NOT OLD.replaces_attempt_id OR\n        (NEW.result_revision_id IS NOT OLD.result_revision_id AND OLD.result_revision_id IS NOT NULL\n         AND (NEW.result_revision_id IS NOT NULL OR EXISTS (\n             SELECT 1 FROM console_trace_semantic_revisions WHERE revision_id=OLD.result_revision_id))) OR\n        (NEW.trace_call_id IS NOT OLD.trace_call_id AND OLD.trace_call_id IS NOT NULL\n         AND (NEW.trace_call_id IS NOT NULL OR EXISTS (\n             SELECT 1 FROM console_trace_calls WHERE call_id=OLD.trace_call_id))) OR\n        NEW.expected_item_count IS NOT OLD.expected_item_count OR\n        (NEW.user_message_id IS NOT OLD.user_message_id AND NEW.user_message_id IS NOT NULL) OR\n        (NEW.assistant_message_id IS NOT OLD.assistant_message_id AND NEW.assistant_message_id IS NOT NULL);\n    SELECT RAISE(ABORT, 'mixin_result_seal_ownership') WHERE\n        NEW.result_revision_id IS NOT OLD.result_revision_id AND NEW.result_revision_id IS NOT NULL\n        AND NOT EXISTS (\n            SELECT 1 FROM console_trace_semantic_revisions r\n            JOIN messages m ON m.id=r.live_message_id\n            WHERE r.revision_id=NEW.result_revision_id AND r.source_message_id=NEW.assistant_message_id\n              AND r.source_conversation_id=NEW.conversation_id AND r.normalized_role='assistant'\n              AND m.conversation_id=NEW.conversation_id AND m.deleted=0\n              AND m.assistant_generation_state='complete' AND NEW.replaces_attempt_id IS NOT NULL\n              AND json_extract(m.metadata_json,'$.mixin_attempt_id')=NEW.attempt_id\n              AND json_extract(m.metadata_json,'$.mixin_snapshot_schema_version')=1\n              AND r.revision_sequence=(SELECT MAX(revision_sequence) FROM console_trace_semantic_revisions\n                  WHERE live_message_id=m.id));\n    SELECT RAISE(ABORT, 'mixin_trace_seal_ownership') WHERE\n        NEW.trace_call_id IS NOT OLD.trace_call_id AND NEW.trace_call_id IS NOT NULL\n        AND NOT EXISTS (\n            SELECT 1 FROM console_trace_calls c\n            JOIN console_trace_owners o ON o.owner_id=c.owner_id\n            JOIN console_dispatch_checkpoints d ON d.conversation_id=o.conversation_id\n            WHERE c.call_id=NEW.trace_call_id AND c.turn_id=NEW.user_message_id\n              AND c.call_sequence=0 AND o.conversation_id=NEW.conversation_id\n              AND d.attempt_id=NEW.attempt_id AND d.assistant_message_id=NEW.assistant_message_id\n              AND d.user_message_id=NEW.user_message_id AND d.mixin_snapshot_schema_version=1);\nEND",
    "CREATE TRIGGER console_prompt_mixin_item_immutable\nBEFORE UPDATE ON console_prompt_mixin_attempt_items BEGIN\n    SELECT RAISE(ABORT, 'mixin_immutable_item');\nEND",
    "CREATE TRIGGER console_prompt_mixin_revision_immutable\nBEFORE UPDATE ON console_prompt_mixin_revisions BEGIN\n    SELECT RAISE(ABORT, 'mixin_immutable_revision');\nEND",
)


def _mixin_checkpoint_schema(schema):
    return tuple(
        sql.replace(
            "updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP",
            "updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP, mixin_snapshot_schema_version INTEGER",
        )
        if sql.startswith(
            (
                'CREATE TABLE "console_dispatch_checkpoints" (',
                "CREATE TABLE console_dispatch_checkpoints (",
            )
        )
        else sql.replace(
            "WHERE old.title IS NOT NULL;",
            "WHERE old.deleted = 0 AND old.title IS NOT NULL;",
        )
        if sql.startswith("CREATE TRIGGER conversations_ad\n")
        else sql
        for sql in schema
    )


CHACHANOTES_V86_SCHEMAS = tuple(
    tuple(
        sorted(
            _mixin_checkpoint_schema(schema) + CHACHANOTES_V86_ADDITIONS,
            key=_installed_schema_order,
        )
    )
    for schema in CHACHANOTES_V85_SCHEMAS
)
CHACHANOTES_DICTIONARY_UPDATE_SCHEMA = CHACHANOTES_V86_SCHEMAS[1]
CORE_SCHEMAS = tuple(
    (owner, 86, CHACHANOTES_V86_SCHEMAS[0])
    if owner == "db.chachanotes.primary"
    else (owner, version, sql)
    for owner, version, sql in CORE_SCHEMAS
)
CHACHANOTES_MIXINS_V85_TO_V86_SQL = (
    "UPDATE db_schema_version SET version=86 WHERE schema_name='rag_char_chat_schema' AND version=85",
)


# ADR-337 amendment (TASK-41310): a spawned child run's own trace segment.
# Exact installed v87 declarations, captured from a fresh constructor; v86
# stays historical. Seven owner guards are recreated with the child link.
CHACHANOTES_V87_ADDITIONS = (
    'CREATE TABLE console_trace_child_segments(\n  segment_id TEXT PRIMARY KEY NOT NULL\n    REFERENCES console_trace_segments(segment_id),\n  owner_id TEXT NOT NULL REFERENCES console_trace_owners(owner_id),\n  turn_id TEXT NOT NULL CHECK(length(turn_id) > 0),\n  run_id TEXT NOT NULL UNIQUE CHECK(length(run_id) > 0),\n  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP\n)',
    "CREATE TRIGGER console_trace_child_segments_insert_guard\nBEFORE INSERT ON console_trace_child_segments\nWHEN NOT EXISTS (\n  SELECT 1 FROM console_trace_owners AS owner\n   WHERE owner.owner_id = NEW.owner_id AND owner.attached = 1\n) OR NOT EXISTS (\n  SELECT 1 FROM console_trace_segments AS segment\n   WHERE segment.segment_id = NEW.segment_id\n     AND segment.parent_segment_id IS NULL\n) OR EXISTS (\n  SELECT 1 FROM console_trace_owners WHERE root_segment_id = NEW.segment_id\n) OR EXISTS (\n  SELECT 1 FROM console_trace_segments WHERE parent_segment_id = NEW.segment_id\n) OR EXISTS (\n  SELECT 1 FROM console_trace_surface_nodes WHERE segment_id = NEW.segment_id\n) OR EXISTS (\n  SELECT 1 FROM console_trace_calls WHERE segment_id = NEW.segment_id\n) OR EXISTS (\n  SELECT 1 FROM console_trace_events WHERE segment_id = NEW.segment_id\n)\nBEGIN\n  SELECT RAISE(\n    ABORT,\n    'child segment must link an empty root-less segment to an active owner'\n  );\nEND",
    "CREATE TRIGGER console_trace_child_segments_no_delete\nBEFORE DELETE ON console_trace_child_segments\nWHEN console_trace_gc_delete_authorized('console_trace_child_segments') <> 1\nBEGIN SELECT RAISE(ABORT, 'trace GC deletion authorization required'); END",
    "CREATE TRIGGER console_trace_child_segments_no_update\nBEFORE UPDATE ON console_trace_child_segments BEGIN\n  SELECT RAISE(ABORT, 'console_trace_child_segments is append-only');\nEND",
)
CHACHANOTES_V87_OWNER_GUARDS = {
    'console_trace_calls_owner_lineage': "CREATE TRIGGER console_trace_calls_owner_lineage\nBEFORE INSERT ON console_trace_calls\nWHEN NOT EXISTS (\n  WITH RECURSIVE segment_ancestry(segment_id, depth) AS (\n    SELECT COALESCE((\n      SELECT owner.root_segment_id\n        FROM console_trace_child_segments AS link\n        JOIN console_trace_owners AS owner\n          ON owner.owner_id = link.owner_id\n       WHERE link.segment_id = NEW.segment_id\n    ), NEW.segment_id), 0\n    UNION ALL\n    SELECT segment.parent_segment_id, child.depth + 1\n      FROM console_trace_segments AS segment\n      JOIN segment_ancestry AS child\n        ON child.segment_id = segment.segment_id\n     WHERE segment.parent_segment_id IS NOT NULL\n  ),\n  effective_owner AS (\n    SELECT owner.owner_id, owner.attached\n      FROM segment_ancestry AS owned\n      JOIN console_trace_owners AS owner\n        ON owner.root_segment_id = owned.segment_id\n     ORDER BY owned.depth\n     LIMIT 1\n  )\n  SELECT 1\n    FROM effective_owner AS owner\n   WHERE owner.owner_id = NEW.owner_id\n     AND owner.attached = 1\n) OR EXISTS (\n  SELECT 1 FROM console_trace_child_segments AS link\n   WHERE link.segment_id = NEW.segment_id\n     AND (link.turn_id <> NEW.turn_id OR link.run_id <> NEW.run_id)\n)\nBEGIN\n  SELECT RAISE(ABORT, 'provider call must use the active effective owner');\nEND",
    'console_trace_events_owner_guard': "CREATE TRIGGER console_trace_events_owner_guard\nBEFORE INSERT ON console_trace_events\nWHEN NOT EXISTS (\n  WITH RECURSIVE segment_ancestry(segment_id, depth) AS (\n    SELECT COALESCE((\n      SELECT owner.root_segment_id\n        FROM console_trace_child_segments AS link\n        JOIN console_trace_owners AS owner\n          ON owner.owner_id = link.owner_id\n       WHERE link.segment_id = NEW.segment_id\n    ), NEW.segment_id), 0\n    UNION ALL\n    SELECT segment.parent_segment_id, child.depth + 1\n      FROM console_trace_segments AS segment\n      JOIN segment_ancestry AS child\n        ON child.segment_id = segment.segment_id\n     WHERE segment.parent_segment_id IS NOT NULL\n  ),\n  effective_owner AS (\n    SELECT owner.conversation_id, owner.attached\n      FROM segment_ancestry AS owned\n      JOIN console_trace_owners AS owner\n        ON owner.root_segment_id = owned.segment_id\n     ORDER BY owned.depth\n     LIMIT 1\n  )\n  SELECT 1\n    FROM effective_owner AS owner\n   WHERE owner.attached = 1\n     AND (\n       NEW.semantic_revision_id IS NULL OR EXISTS (\n         SELECT 1\n           FROM console_trace_semantic_revisions AS revision\n          WHERE revision.revision_id = NEW.semantic_revision_id\n            AND revision.source_conversation_id = owner.conversation_id\n       )\n     )\n)\nBEGIN\n  SELECT RAISE(\n    ABORT,\n    'trace event requires one active effective owner and matching revision domain'\n  );\nEND",
    'console_trace_response_links_owner_guard': "CREATE TRIGGER console_trace_response_links_owner_guard\nBEFORE INSERT ON console_trace_response_links\nWHEN NOT EXISTS (\n  WITH RECURSIVE segment_ancestry(segment_id, depth) AS (\n    SELECT COALESCE((\n      SELECT owner.root_segment_id\n        FROM console_trace_child_segments AS link\n        JOIN console_trace_owners AS owner\n          ON owner.owner_id = link.owner_id\n       WHERE link.segment_id = call.segment_id\n    ), call.segment_id), 0\n      FROM console_trace_calls AS call\n     WHERE call.call_id = NEW.call_id\n    UNION ALL\n    SELECT segment.parent_segment_id, child.depth + 1\n      FROM console_trace_segments AS segment\n      JOIN segment_ancestry AS child\n        ON child.segment_id = segment.segment_id\n     WHERE segment.parent_segment_id IS NOT NULL\n  ),\n  effective_owner AS (\n    SELECT owner.owner_id, owner.conversation_id, owner.attached\n      FROM segment_ancestry AS owned\n      JOIN console_trace_owners AS owner\n        ON owner.root_segment_id = owned.segment_id\n     ORDER BY owned.depth\n     LIMIT 1\n  )\n  SELECT 1\n    FROM console_trace_calls AS call\n    JOIN effective_owner AS owner\n      ON owner.owner_id = call.owner_id\n   WHERE call.call_id = NEW.call_id\n     AND owner.attached = 1\n     AND (\n       NEW.semantic_revision_id IS NULL OR EXISTS (\n         SELECT 1\n           FROM console_trace_semantic_revisions AS revision\n          WHERE revision.revision_id = NEW.semantic_revision_id\n            AND revision.source_conversation_id = owner.conversation_id\n       )\n     )\n)\nBEGIN\n  SELECT RAISE(\n    ABORT,\n    'response link requires one active effective owner and matching revision domain'\n  );\nEND",
    'console_trace_surface_nodes_owner_guard': "CREATE TRIGGER console_trace_surface_nodes_owner_guard\nBEFORE INSERT ON console_trace_surface_nodes\nWHEN NOT EXISTS (\n  WITH RECURSIVE segment_ancestry(segment_id, depth) AS (\n    SELECT COALESCE((\n      SELECT owner.root_segment_id\n        FROM console_trace_child_segments AS link\n        JOIN console_trace_owners AS owner\n          ON owner.owner_id = link.owner_id\n       WHERE link.segment_id = NEW.segment_id\n    ), NEW.segment_id), 0\n    UNION ALL\n    SELECT segment.parent_segment_id, child.depth + 1\n      FROM console_trace_segments AS segment\n      JOIN segment_ancestry AS child\n        ON child.segment_id = segment.segment_id\n     WHERE segment.parent_segment_id IS NOT NULL\n  ),\n  effective_owner AS (\n    SELECT owner.conversation_id, owner.attached\n      FROM segment_ancestry AS owned\n      JOIN console_trace_owners AS owner\n        ON owner.root_segment_id = owned.segment_id\n     ORDER BY owned.depth\n     LIMIT 1\n  )\n  SELECT 1\n    FROM effective_owner AS owner\n   WHERE owner.attached = 1\n     AND (\n       NEW.semantic_revision_id IS NULL OR EXISTS (\n         SELECT 1\n           FROM console_trace_semantic_revisions AS revision\n          WHERE revision.revision_id = NEW.semantic_revision_id\n            AND revision.source_conversation_id = owner.conversation_id\n       )\n     )\n)\nBEGIN\n  SELECT RAISE(\n    ABORT,\n    'surface node requires one active effective owner and matching revision domain'\n  );\nEND",
    'console_trace_surface_replacements_owner_guard': "CREATE TRIGGER console_trace_surface_replacements_owner_guard\nBEFORE INSERT ON console_trace_surface_replacements\nWHEN NOT EXISTS (\n  WITH RECURSIVE segment_ancestry(segment_id, depth) AS (\n    SELECT COALESCE((\n      SELECT owner.root_segment_id\n        FROM console_trace_child_segments AS link\n        JOIN console_trace_owners AS owner\n          ON owner.owner_id = link.owner_id\n       WHERE link.segment_id = NEW.segment_id\n    ), NEW.segment_id), 0\n    UNION ALL\n    SELECT segment.parent_segment_id, child.depth + 1\n      FROM console_trace_segments AS segment\n      JOIN segment_ancestry AS child\n        ON child.segment_id = segment.segment_id\n     WHERE segment.parent_segment_id IS NOT NULL\n  ),\n  effective_owner AS (\n    SELECT owner.attached\n      FROM segment_ancestry AS owned\n      JOIN console_trace_owners AS owner\n        ON owner.root_segment_id = owned.segment_id\n     ORDER BY owned.depth\n     LIMIT 1\n  )\n  SELECT 1 FROM effective_owner WHERE attached = 1\n)\nBEGIN\n  SELECT RAISE(\n    ABORT,\n    'surface replacement requires one active effective owner'\n  );\nEND",
    'console_trace_owners_empty_root_guard': "CREATE TRIGGER console_trace_owners_empty_root_guard\nBEFORE INSERT ON console_trace_owners\nWHEN\n  EXISTS (\n    SELECT 1 FROM console_trace_surface_nodes\n     WHERE segment_id = NEW.root_segment_id\n  ) OR\n  EXISTS (\n    SELECT 1 FROM console_trace_surface_replacements\n     WHERE segment_id = NEW.root_segment_id\n  ) OR\n  EXISTS (\n    SELECT 1 FROM console_trace_calls\n     WHERE segment_id = NEW.root_segment_id\n  ) OR\n  EXISTS (\n    SELECT 1 FROM console_trace_events\n     WHERE segment_id = NEW.root_segment_id\n  ) OR\n  EXISTS (\n    SELECT 1 FROM console_trace_segments\n     WHERE parent_segment_id = NEW.root_segment_id\n  ) OR\n  EXISTS (\n    SELECT 1 FROM console_trace_child_segments\n     WHERE segment_id = NEW.root_segment_id\n  )\nBEGIN\n  SELECT RAISE(ABORT, 'trace owner must attach to a distinct empty root segment');\nEND",
    'console_trace_segments_parent_owner_guard': "CREATE TRIGGER console_trace_segments_parent_owner_guard\nBEFORE INSERT ON console_trace_segments\nWHEN NEW.parent_segment_id IS NOT NULL AND (\n  EXISTS (\n    SELECT 1 FROM console_trace_child_segments\n     WHERE segment_id = NEW.parent_segment_id\n  ) OR EXISTS (\n  WITH RECURSIVE segment_ancestry(segment_id, depth) AS (\n    SELECT NEW.parent_segment_id, 0\n    UNION ALL\n    SELECT segment.parent_segment_id, child.depth + 1\n      FROM console_trace_segments AS segment\n      JOIN segment_ancestry AS child\n        ON child.segment_id = segment.segment_id\n     WHERE segment.parent_segment_id IS NOT NULL\n  ),\n  effective_owner AS (\n    SELECT owner.attached\n      FROM segment_ancestry AS owned\n      JOIN console_trace_owners AS owner\n        ON owner.root_segment_id = owned.segment_id\n     ORDER BY owned.depth\n     LIMIT 1\n  )\n  SELECT 1 FROM effective_owner WHERE attached = 0\n))\nBEGIN\n  SELECT RAISE(ABORT, 'child segment cannot extend a detached owner prefix');\nEND",
}


def _child_segment_schema(schema):
    """Replace the five owner guards by name and add the v87 objects."""
    import re

    def guard(sql):
        match = re.match(r"CREATE TRIGGER (\w+)\n", sql)
        return CHACHANOTES_V87_OWNER_GUARDS.get(match[1], sql) if match else sql

    replaced = tuple(guard(sql) for sql in schema)
    assert sum(a != b for a, b in zip(schema, replaced, strict=True)) == len(
        CHACHANOTES_V87_OWNER_GUARDS
    )
    return tuple(
        sorted(replaced + CHACHANOTES_V87_ADDITIONS, key=_installed_schema_order)
    )


CHACHANOTES_V87_SCHEMAS = tuple(
    _child_segment_schema(schema) for schema in CHACHANOTES_V86_SCHEMAS
)
CHACHANOTES_DICTIONARY_UPDATE_SCHEMA = CHACHANOTES_V87_SCHEMAS[1]
CORE_SCHEMAS = tuple(
    (owner, 87, CHACHANOTES_V87_SCHEMAS[0])
    if owner == "db.chachanotes.primary"
    else (owner, version, sql)
    for owner, version, sql in CORE_SCHEMAS
)
CHACHANOTES_CHILD_SEGMENTS_V86_TO_V87_SQL = (
    "UPDATE db_schema_version SET version=87 WHERE schema_name='rag_char_chat_schema' AND version=86",
)



# TASK-42517: v88 indexes the voice-promotion locators that joined the
# census after schema 72 (chachanotes_v87_to_v88_message_locator_indexes.sql).
# Exact installed declarations, as a fresh constructor writes them
# (Tests/Backup_Recovery/test_core_owners.py compares them); v87 stays
# historical.
CHACHANOTES_V88_ADDITIONS = (
    "CREATE INDEX idx_hook_continuation_receipts_assistant_message\n  ON console_hook_continuation_receipts(assistant_message_id)",
    "CREATE INDEX idx_hook_continuation_receipts_parent_assistant_message\n  ON console_hook_continuation_receipts(parent_assistant_message_id)",
    "CREATE INDEX idx_machine_followup_receipts_assistant_message\n  ON console_machine_followup_receipts(assistant_message_id)",
    "CREATE INDEX idx_machine_followup_receipts_parent_assistant_message\n  ON console_machine_followup_receipts(parent_assistant_message_id)",
    "CREATE INDEX idx_response_rule_assessments_message\n  ON console_response_rule_assessments(message_id)",
    "CREATE INDEX idx_response_rule_drafts_message\n  ON console_response_rule_drafts(message_id)",
    "CREATE INDEX idx_response_rule_fixtures_message\n  ON console_response_rule_fixtures(message_id)",
    "CREATE INDEX idx_response_rule_validations_message\n  ON console_response_rule_validations(message_id)",
    "CREATE INDEX idx_console_mixin_attempt_result_revision\n  ON console_prompt_mixin_attempts(result_revision_id)",
)
#: Index name -> table for the restore sandbox's v87->v88 step. The
#: authorizer checks only that pair; the columns are fixed by the installed
#: .sql and by the exact post-step catalog check against the V88 schemas.
CHACHANOTES_V88_LOCATOR_INDEXES = {
    sql.split()[2]: sql.split()[4].split("(")[0] for sql in CHACHANOTES_V88_ADDITIONS
}
CHACHANOTES_V88_SCHEMAS = tuple(
    tuple(sorted(schema + CHACHANOTES_V88_ADDITIONS, key=_installed_schema_order))
    for schema in CHACHANOTES_V87_SCHEMAS
)
CHACHANOTES_DICTIONARY_UPDATE_SCHEMA = CHACHANOTES_V88_SCHEMAS[1]
CORE_SCHEMAS = tuple(
    (owner, 88, CHACHANOTES_V88_SCHEMAS[0])
    if owner == "db.chachanotes.primary"
    else (owner, version, sql)
    for owner, version, sql in CORE_SCHEMAS
)
CHACHANOTES_LOCATOR_INDEXES_V87_TO_V88_SQL = (
    "UPDATE db_schema_version SET version=88 WHERE schema_name='rag_char_chat_schema' AND version=87",
)


# TASK-42544: v89 drops v56's partial response-revision index, superseded by
# v72's exact index on the same column
# (chachanotes_v88_to_v89_drop_superseded_response_revision_index.sql). The
# removed declaration is exactly as every v88 catalog holds it; v88 stays
# historical.
CHACHANOTES_V89_REMOVALS = (
    "CREATE INDEX idx_console_trace_response_revision\n  ON console_trace_response_links(semantic_revision_id)\n  WHERE semantic_revision_id IS NOT NULL",
)
#: Index name -> table for the restore sandbox's v88->v89 step, the only
#: DROP INDEX it admits.
CHACHANOTES_V89_DROPPED_INDEXES = {
    sql.split()[2]: sql.split()[4].split("(")[0] for sql in CHACHANOTES_V89_REMOVALS
}
assert all(
    set(CHACHANOTES_V89_REMOVALS) <= set(schema) for schema in CHACHANOTES_V88_SCHEMAS
)
CHACHANOTES_V89_SCHEMAS = tuple(
    tuple(sql for sql in schema if sql not in CHACHANOTES_V89_REMOVALS)
    for schema in CHACHANOTES_V88_SCHEMAS
)
CHACHANOTES_DICTIONARY_UPDATE_SCHEMA = CHACHANOTES_V89_SCHEMAS[1]
CORE_SCHEMAS = tuple(
    (owner, 89, CHACHANOTES_V89_SCHEMAS[0])
    if owner == "db.chachanotes.primary"
    else (owner, version, sql)
    for owner, version, sql in CORE_SCHEMAS
)
CHACHANOTES_DROP_RESPONSE_REVISION_V88_TO_V89_SQL = (
    "UPDATE db_schema_version SET version=89 WHERE schema_name='rag_char_chat_schema' AND version=88",
)


# TASK-42857: v90 indexes provider-call chains by run_id
# (chachanotes_v89_to_v90_trace_call_run_index.sql). The exact installed
# declaration, as a fresh constructor writes it; v89 stays historical.
CHACHANOTES_V90_ADDITIONS = (
    "CREATE INDEX idx_console_trace_calls_run_sequence\n  ON console_trace_calls(run_id, call_sequence)",
)
#: Index name -> table for the restore sandbox's v89->v90 step, the only
#: CREATE INDEX it admits.
CHACHANOTES_V90_RUN_INDEXES = {
    sql.split()[2]: sql.split()[4].split("(")[0] for sql in CHACHANOTES_V90_ADDITIONS
}
CHACHANOTES_V90_SCHEMAS = tuple(
    tuple(sorted(schema + CHACHANOTES_V90_ADDITIONS, key=_installed_schema_order))
    for schema in CHACHANOTES_V89_SCHEMAS
)
CHACHANOTES_TRACE_CALL_RUN_INDEX_V89_TO_V90_SQL = (
    "UPDATE db_schema_version SET version=90 WHERE schema_name='rag_char_chat_schema' AND version=89",
)


# TASK-42130: v91 rewrites the replacement lineage trigger to decide lineage
# from stored sequences (chachanotes_v90_to_v91_replacement_lineage_by_sequence.sql)
# and recreates the replacement owner guard unchanged after it, so the guard
# still fires first. Only the lineage trigger's text changes in each catalog;
# v90 stays historical.
CHACHANOTES_V91_LINEAGE_TRIGGER = "CREATE TRIGGER console_trace_surface_replacements_lineage\nBEFORE INSERT ON console_trace_surface_replacements\nWHEN NOT EXISTS (\n  WITH RECURSIVE\n  inherited_lineage(segment_id, through_sequence) AS (\n    SELECT node.segment_id, node.sequence\n      FROM console_trace_segments AS segment\n      JOIN console_trace_surface_nodes AS node\n        ON node.node_id = segment.inherited_surface_head_id\n     WHERE segment.segment_id = NEW.segment_id\n    UNION ALL\n    SELECT head.segment_id, head.sequence\n      FROM inherited_lineage AS level\n      JOIN console_trace_segments AS segment\n        ON segment.segment_id = level.segment_id\n      JOIN console_trace_surface_nodes AS head\n        ON head.node_id = segment.inherited_surface_head_id\n     WHERE head.sequence < level.through_sequence\n  ),\n  predecessor_lineage(segment_id, through_sequence) AS (\n    SELECT node.segment_id, node.sequence\n      FROM console_trace_surface_nodes AS node\n     WHERE node.node_id = NEW.predecessor_head_id\n    UNION ALL\n    SELECT head.segment_id, head.sequence\n      FROM predecessor_lineage AS level\n      JOIN console_trace_segments AS segment\n        ON segment.segment_id = level.segment_id\n      JOIN console_trace_surface_nodes AS head\n        ON head.node_id = segment.inherited_surface_head_id\n     WHERE head.sequence < level.through_sequence\n  ),\n  replacement_lineage(segment_id, through_sequence) AS (\n    SELECT node.segment_id, node.sequence\n      FROM console_trace_surface_nodes AS node\n     WHERE node.node_id = NEW.replacement_node_id\n    UNION ALL\n    SELECT head.segment_id, head.sequence\n      FROM replacement_lineage AS level\n      JOIN console_trace_segments AS segment\n        ON segment.segment_id = level.segment_id\n      JOIN console_trace_surface_nodes AS head\n        ON head.node_id = segment.inherited_surface_head_id\n     WHERE head.sequence < level.through_sequence\n  )\n  SELECT 1\n    FROM console_trace_segments AS segment\n    JOIN console_trace_surface_nodes AS predecessor_head\n      ON predecessor_head.node_id = NEW.predecessor_head_id\n    JOIN console_trace_surface_nodes AS replacement\n      ON replacement.node_id = NEW.replacement_node_id\n    JOIN console_trace_surface_nodes AS range_start\n      ON range_start.node_id = NEW.start_node_id\n    JOIN console_trace_surface_nodes AS range_end\n      ON range_end.node_id = NEW.end_node_id\n   WHERE segment.segment_id = NEW.segment_id\n     AND (\n       (segment.parent_segment_id IS NULL AND\n        predecessor_head.segment_id = NEW.segment_id) OR\n       (segment.parent_segment_id IS NOT NULL AND (\n         (predecessor_head.segment_id = NEW.segment_id AND EXISTS (\n           SELECT 1\n             FROM predecessor_lineage AS level\n             JOIN console_trace_surface_nodes AS inherited_head\n               ON inherited_head.node_id = segment.inherited_surface_head_id\n            WHERE level.segment_id = inherited_head.segment_id\n              AND level.through_sequence >= inherited_head.sequence\n         )) OR\n         EXISTS (\n           SELECT 1 FROM inherited_lineage AS level\n            WHERE level.segment_id = predecessor_head.segment_id\n              AND level.through_sequence >= predecessor_head.sequence\n         )\n       ))\n     )\n     AND replacement.segment_id = NEW.segment_id\n     AND replacement.node_id <> predecessor_head.node_id\n     AND EXISTS (\n       SELECT 1 FROM predecessor_lineage AS level\n        WHERE level.segment_id = range_start.segment_id\n          AND level.through_sequence >= range_start.sequence\n     )\n     AND EXISTS (\n       SELECT 1 FROM predecessor_lineage AS level\n        WHERE level.segment_id = range_end.segment_id\n          AND level.through_sequence >= range_end.sequence\n     )\n     AND EXISTS (\n       SELECT 1 FROM replacement_lineage AS level\n        WHERE level.segment_id = predecessor_head.segment_id\n          AND level.through_sequence >= predecessor_head.sequence\n     )\n)\nBEGIN\n  SELECT RAISE(ABORT, 'surface replacement references must remain within lineage');\nEND"
CHACHANOTES_V90_LINEAGE_TRIGGER = "CREATE TRIGGER console_trace_surface_replacements_lineage\nBEFORE INSERT ON console_trace_surface_replacements\nWHEN NOT EXISTS (\n  WITH RECURSIVE\n  inherited_chain(node_id, predecessor_node_id) AS (\n    SELECT node.node_id, node.predecessor_node_id\n      FROM console_trace_segments AS segment\n      JOIN console_trace_surface_nodes AS node\n        ON node.node_id = segment.inherited_surface_head_id\n     WHERE segment.segment_id = NEW.segment_id\n    UNION ALL\n    SELECT node.node_id, node.predecessor_node_id\n      FROM console_trace_surface_nodes AS node\n      JOIN inherited_chain AS successor\n        ON successor.predecessor_node_id = node.node_id\n  ),\n  predecessor_chain(node_id, predecessor_node_id) AS (\n    SELECT node.node_id, node.predecessor_node_id\n      FROM console_trace_surface_nodes AS node\n     WHERE node.node_id = NEW.predecessor_head_id\n    UNION ALL\n    SELECT node.node_id, node.predecessor_node_id\n      FROM console_trace_surface_nodes AS node\n      JOIN predecessor_chain AS successor\n        ON successor.predecessor_node_id = node.node_id\n  ),\n  replacement_chain(node_id, predecessor_node_id) AS (\n    SELECT node.node_id, node.predecessor_node_id\n      FROM console_trace_surface_nodes AS node\n     WHERE node.node_id = NEW.replacement_node_id\n    UNION ALL\n    SELECT node.node_id, node.predecessor_node_id\n      FROM console_trace_surface_nodes AS node\n      JOIN replacement_chain AS successor\n        ON successor.predecessor_node_id = node.node_id\n  )\n  SELECT 1\n    FROM console_trace_segments AS segment\n    JOIN console_trace_surface_nodes AS predecessor_head\n      ON predecessor_head.node_id = NEW.predecessor_head_id\n    JOIN console_trace_surface_nodes AS replacement\n      ON replacement.node_id = NEW.replacement_node_id\n   WHERE segment.segment_id = NEW.segment_id\n     AND (\n       (segment.parent_segment_id IS NULL AND\n        predecessor_head.segment_id = NEW.segment_id) OR\n       (segment.parent_segment_id IS NOT NULL AND (\n         (predecessor_head.segment_id = NEW.segment_id AND EXISTS (\n           SELECT 1 FROM predecessor_chain\n            WHERE node_id = segment.inherited_surface_head_id\n         )) OR\n         EXISTS (\n           SELECT 1 FROM inherited_chain\n            WHERE node_id = predecessor_head.node_id\n         )\n       ))\n     )\n     AND replacement.segment_id = NEW.segment_id\n     AND replacement.node_id <> predecessor_head.node_id\n     AND EXISTS (\n       SELECT 1 FROM predecessor_chain\n        WHERE node_id = NEW.start_node_id\n     )\n     AND EXISTS (\n       SELECT 1 FROM predecessor_chain\n        WHERE node_id = NEW.end_node_id\n     )\n     AND EXISTS (\n       SELECT 1 FROM replacement_chain\n        WHERE node_id = NEW.predecessor_head_id\n     )\n)\nBEGIN\n  SELECT RAISE(ABORT, 'surface replacement references must remain within lineage');\nEND"


def _sequence_lineage_schema(schema):
    """Replace the v56 lineage trigger, which every v90 catalog holds once."""

    assert schema.count(CHACHANOTES_V90_LINEAGE_TRIGGER) == 1
    return tuple(
        CHACHANOTES_V91_LINEAGE_TRIGGER
        if sql == CHACHANOTES_V90_LINEAGE_TRIGGER
        else sql
        for sql in schema
    )


CHACHANOTES_V91_SCHEMAS = tuple(
    _sequence_lineage_schema(schema) for schema in CHACHANOTES_V90_SCHEMAS
)
#: Trigger name -> table for the restore sandbox's v90->v91 step, the only
#: triggers it may drop and create.
CHACHANOTES_V91_RECREATED_TRIGGERS = {
    "console_trace_surface_replacements_lineage": "console_trace_surface_replacements",
    "console_trace_surface_replacements_owner_guard": (
        "console_trace_surface_replacements"
    ),
}
CHACHANOTES_DICTIONARY_UPDATE_SCHEMA = CHACHANOTES_V91_SCHEMAS[1]
CORE_SCHEMAS = tuple(
    (owner, 91, CHACHANOTES_V91_SCHEMAS[0])
    if owner == "db.chachanotes.primary"
    else (owner, version, sql)
    for owner, version, sql in CORE_SCHEMAS
)
CHACHANOTES_SEQUENCE_LINEAGE_V90_TO_V91_SQL = (
    "UPDATE db_schema_version SET version=91 WHERE schema_name='rag_char_chat_schema' AND version=90",
)

INGEST_JOBS_V8_TABLE_SQL = """CREATE TABLE ingest_jobs (
    seq INTEGER PRIMARY KEY,
    job_id TEXT UNIQUE NOT NULL,
    source_path TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    author TEXT NOT NULL DEFAULT '',
    keywords TEXT NOT NULL DEFAULT '[]',
    perform_analysis INTEGER NOT NULL DEFAULT 0,
    chunk_enabled INTEGER NOT NULL DEFAULT 0,
    chunk_size INTEGER NOT NULL DEFAULT 0,
    state TEXT NOT NULL CHECK (state IN ('queued','parsing','writing','done','failed','cancelled','skipped')),
    retry_count INTEGER NOT NULL DEFAULT 0,
    detected_type TEXT NOT NULL DEFAULT '',
    error TEXT NOT NULL DEFAULT '',
    finished_at_wall TEXT NOT NULL DEFAULT '',
    media_id INTEGER,
    superseded INTEGER NOT NULL DEFAULT 0,
    dismissed INTEGER NOT NULL DEFAULT 0,
    permanent INTEGER NOT NULL DEFAULT 0,
    ingest_options TEXT DEFAULT '{}',
    error_detail TEXT DEFAULT NULL,
    progress TEXT DEFAULT NULL,
    content_hash TEXT DEFAULT NULL,
    origin TEXT NOT NULL DEFAULT 'local' CHECK (origin IN ('local','server')),
    remote_job_id TEXT DEFAULT NULL,
    batch_id TEXT DEFAULT NULL,
    remote_media_id TEXT DEFAULT NULL,
    retry_of_job_id TEXT DEFAULT NULL,
    stt_failure_provenance_json TEXT DEFAULT NULL,
    retry_source_failure_provenance_json TEXT DEFAULT NULL,
    research_source_operation_id TEXT DEFAULT NULL,
    dispatch_held INTEGER NOT NULL DEFAULT 0
        CHECK (dispatch_held IN (0, 1))
)"""

_INGEST_JOBS_V8_COLUMNS = (
    "seq",
    "job_id",
    "source_path",
    "title",
    "author",
    "keywords",
    "perform_analysis",
    "chunk_enabled",
    "chunk_size",
    "state",
    "retry_count",
    "detected_type",
    "error",
    "finished_at_wall",
    "media_id",
    "superseded",
    "dismissed",
    "permanent",
    "ingest_options",
    "error_detail",
    "progress",
    "content_hash",
    "origin",
    "remote_job_id",
    "batch_id",
    "remote_media_id",
    "retry_of_job_id",
    "stt_failure_provenance_json",
    "retry_source_failure_provenance_json",
    "research_source_operation_id",
    "dispatch_held",
)
_INGEST_JOBS_V8_COLUMN_LIST = ", ".join(_INGEST_JOBS_V8_COLUMNS)
INGEST_JOBS_V7_TO_V8_SQL = (
    f"CREATE TABLE ingest_jobs_v7_transfer AS SELECT {_INGEST_JOBS_V8_COLUMN_LIST} FROM ingest_jobs",
    "DROP TABLE ingest_jobs",
    INGEST_JOBS_V8_TABLE_SQL,
    f"INSERT INTO ingest_jobs ({_INGEST_JOBS_V8_COLUMN_LIST}) SELECT {_INGEST_JOBS_V8_COLUMN_LIST} FROM ingest_jobs_v7_transfer",
    "DROP TABLE ingest_jobs_v7_transfer",
    "UPDATE schema_version SET version = 8",
)


# ADR-375: Local-only Console session tool override preferences (v92);
# v91 stays historical.
CHACHANOTES_V92_ADDITIONS = (
    "CREATE TABLE console_tool_override_preferences (\n"
    "    conversation_id TEXT PRIMARY KEY REFERENCES conversations(id) ON DELETE CASCADE,\n"
    "    schema_version INTEGER NOT NULL CHECK(schema_version = 1),\n"
    "    revision INTEGER NOT NULL CHECK(revision >= 0),\n"
    "    overrides_json TEXT NOT NULL CHECK(length(CAST(overrides_json AS BLOB)) <= 131072)\n"
    ")",
)
CHACHANOTES_V92_SCHEMAS = tuple(
    tuple(
        sorted(
            schema + CHACHANOTES_V92_ADDITIONS,
            key=_installed_schema_order,
        )
    )
    for schema in CHACHANOTES_V91_SCHEMAS
)
CHACHANOTES_DICTIONARY_UPDATE_SCHEMA = CHACHANOTES_V92_SCHEMAS[1]
CORE_SCHEMAS = tuple(
    (owner, 92, CHACHANOTES_V92_SCHEMAS[0])
    if owner == "db.chachanotes.primary"
    else (owner, version, sql)
    for owner, version, sql in CORE_SCHEMAS
)
CHACHANOTES_TOOL_OVERRIDES_V91_TO_V92_SQL = (
    "UPDATE db_schema_version SET version=92 WHERE schema_name='rag_char_chat_schema' AND version=91",
)


# ADR-414: exact installed v91 declarations. All existing catalog lineages
# gain the two nullable associations and empty owner tables.
CHACHANOTES_V91_OWNER_TABLES = (
    """CREATE TABLE note_sync_replica_heads (
    server_profile_id TEXT NOT NULL,
    authenticated_principal_id TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    object_id TEXT NOT NULL,
    local_note_id TEXT NOT NULL UNIQUE,
    synced_local_version INTEGER NOT NULL CHECK (synced_local_version >= 0),
    object_revision INTEGER NOT NULL CHECK (object_revision > 0),
    object_hash TEXT NOT NULL,
    server_cursor INTEGER NOT NULL CHECK (server_cursor > 0),
    deleted INTEGER NOT NULL CHECK (deleted IN (0, 1)),
    PRIMARY KEY (server_profile_id, authenticated_principal_id, dataset_id, object_id)
)""",
    """CREATE TABLE note_sync_replica_receipts (
    server_profile_id TEXT NOT NULL,
    authenticated_principal_id TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    server_cursor INTEGER NOT NULL CHECK (server_cursor > 0),
    client_envelope_id TEXT NOT NULL,
    object_id TEXT NOT NULL,
    object_revision INTEGER NOT NULL CHECK (object_revision > 0),
    envelope_fingerprint TEXT NOT NULL,
    PRIMARY KEY (server_profile_id, authenticated_principal_id, dataset_id, server_cursor),
    UNIQUE (server_profile_id, authenticated_principal_id, dataset_id, client_envelope_id),
    UNIQUE (server_profile_id, authenticated_principal_id, dataset_id, object_id, object_revision)
)""",
    """CREATE TABLE note_sync_replica_rows (
    local_note_id TEXT PRIMARY KEY NOT NULL REFERENCES notes(id) ON DELETE CASCADE
)""",
)
CHACHANOTES_CHECKPOINT_V91_SCHEMAS = tuple(
    tuple(sorted(
        tuple(
            sql[:-1] + ", conversation_id TEXT, message_id TEXT)"
            if sql.startswith("CREATE TABLE notes(") else sql
            for sql in schema
        ) + CHACHANOTES_V91_OWNER_TABLES,
        key=_installed_schema_order,
    ))
    for schema in CHACHANOTES_V90_SCHEMAS
)
CHACHANOTES_NOTES_REPLICA_V90_TO_V91_SQL = (
    "ALTER TABLE notes ADD COLUMN conversation_id TEXT",
    "ALTER TABLE notes ADD COLUMN message_id TEXT",
    *CHACHANOTES_V91_OWNER_TABLES,
    "UPDATE db_schema_version SET version=91 WHERE schema_name='rag_char_chat_schema' AND version=90",
)


# ADR-414: copied publication requests retain the source database generation.
# Staged migration installs empty owner tables for each supported v91 lineage.
CHACHANOTES_V92_PUBLICATION_TABLES = (
    """CREATE TABLE note_sync_publish_bindings (
    binding_id INTEGER PRIMARY KEY,
    server_profile_id TEXT NOT NULL,
    authenticated_principal_id TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    device_id TEXT NOT NULL,
    source_dev INTEGER NOT NULL,
    source_ino INTEGER NOT NULL,
    last_sequence INTEGER NOT NULL CHECK (last_sequence >= 0),
    UNIQUE (server_profile_id, authenticated_principal_id, dataset_id, device_id)
)""",
    """CREATE TABLE note_sync_publish_objects (
    local_note_id TEXT PRIMARY KEY NOT NULL,
    binding_id INTEGER NOT NULL REFERENCES note_sync_publish_bindings(binding_id),
    object_id TEXT NOT NULL,
    purged INTEGER NOT NULL DEFAULT 0 CHECK (purged IN (0, 1)),
    UNIQUE (binding_id, object_id)
)""",
    """CREATE TABLE note_sync_publish_intents (
    binding_id INTEGER NOT NULL REFERENCES note_sync_publish_bindings(binding_id),
    client_sequence INTEGER NOT NULL CHECK (client_sequence > 0),
    local_note_id TEXT NOT NULL REFERENCES note_sync_publish_objects(local_note_id),
    local_version INTEGER NOT NULL CHECK (local_version > 0),
    operation TEXT NOT NULL CHECK (operation IN ('create','edit','trash','restore')),
    payload_json TEXT NOT NULL,
    request_json TEXT,
    blocked_reason TEXT,
    PRIMARY KEY (binding_id, client_sequence),
    UNIQUE (local_note_id, local_version)
)""",
)
CHACHANOTES_CHECKPOINT_V92_SCHEMAS = tuple(
    tuple(sorted(schema + CHACHANOTES_V92_PUBLICATION_TABLES, key=_installed_schema_order))
    for schema in CHACHANOTES_CHECKPOINT_V91_SCHEMAS
)
CHACHANOTES_PUBLICATION_V91_TO_V92_SQL = (
    *CHACHANOTES_V92_PUBLICATION_TABLES,
    "UPDATE db_schema_version SET version=92 WHERE schema_name='rag_char_chat_schema' AND version=91",
)


# First-link review contains opaque decision witnesses bound to existing rows.
CHACHANOTES_V93_REVIEW_TABLE = """CREATE TABLE note_sync_collision_reviews (
    review_id TEXT PRIMARY KEY NOT NULL,
    binding_id INTEGER NOT NULL REFERENCES note_sync_publish_bindings(binding_id),
    local_note_id TEXT NOT NULL REFERENCES notes(id) ON DELETE CASCADE,
    object_id TEXT NOT NULL,
    frontier INTEGER NOT NULL CHECK (frontier > 0),
    local_version INTEGER NOT NULL CHECK (local_version > 0),
    local_hash TEXT NOT NULL,
    remote_fingerprint TEXT NOT NULL,
    choice TEXT CHECK (choice IN ('adopt', 'keep_both')),
    incoming_local_id TEXT,
    local_object_id TEXT,
    UNIQUE (binding_id, object_id)
)"""
CHACHANOTES_V93_SCHEMAS = tuple(
    tuple(sorted(schema + (CHACHANOTES_V93_REVIEW_TABLE,), key=_installed_schema_order))
    for schema in CHACHANOTES_CHECKPOINT_V92_SCHEMAS
)
CHACHANOTES_REVIEW_V92_TO_V93_SQL = (
    CHACHANOTES_V93_REVIEW_TABLE,
    "UPDATE db_schema_version SET version=93 WHERE schema_name='rag_char_chat_schema' AND version=92",
)


# Installed-only declarations used when validating untrusted recovered candidates.
CHACHANOTES_V94_FIRST_LINK_TABLES = (
    """CREATE TABLE note_sync_first_links (
    binding_id INTEGER PRIMARY KEY REFERENCES note_sync_publish_bindings(binding_id),
    enrollment_revision TEXT NOT NULL,
    server_owner_user_id TEXT,
    adapter_filter TEXT NOT NULL CHECK (adapter_filter = 'notes.note:v1'),
    phase TEXT NOT NULL CHECK (phase IN ('capture','remote','local','publish','catch_up','recapture','complete')),
    capture_after TEXT,
    frontier INTEGER CHECK (frontier >= 0),
    remote_cursor INTEGER NOT NULL DEFAULT 0 CHECK (remote_cursor >= 0),
    local_through TEXT,
    local_after TEXT,
    local_hold TEXT,
    catch_up_frontier INTEGER CHECK (catch_up_frontier >= 0),
    inventory_offset INTEGER DEFAULT 0 CHECK (inventory_offset >= 0),
    inventory_projected INTEGER NOT NULL DEFAULT 0 CHECK (inventory_projected >= 0),
    inventory_trashed INTEGER NOT NULL DEFAULT 0 CHECK (inventory_trashed >= 0),
    checkpoint_revision INTEGER NOT NULL DEFAULT 0 CHECK (checkpoint_revision >= 0),
    review_object_id TEXT
)""",
    """CREATE TABLE note_sync_first_link_changes (
    binding_id INTEGER NOT NULL REFERENCES note_sync_first_links(binding_id),
    local_note_id TEXT NOT NULL REFERENCES notes(id) ON DELETE CASCADE,
    local_version INTEGER NOT NULL CHECK (local_version > 0),
    operation TEXT NOT NULL CHECK (operation IN ('baseline','create','edit','trash','restore','unverified')),
    deleted INTEGER NOT NULL CHECK (deleted IN (0,1)),
    payload_json TEXT NOT NULL,
    PRIMARY KEY (binding_id,local_note_id,local_version)
)""",
    """CREATE TABLE note_sync_first_link_purges (
    binding_id INTEGER NOT NULL REFERENCES note_sync_first_links(binding_id),
    local_note_id TEXT NOT NULL,
    PRIMARY KEY (binding_id,local_note_id)
)""",
)
CHACHANOTES_V94_SCHEMAS = tuple(
    tuple(sorted(schema + CHACHANOTES_V94_FIRST_LINK_TABLES, key=_installed_schema_order))
    for schema in CHACHANOTES_V93_SCHEMAS
)
CHACHANOTES_FIRST_LINK_V93_TO_V94_SQL = (
    *CHACHANOTES_V94_FIRST_LINK_TABLES,
    "UPDATE db_schema_version SET version=94 WHERE schema_name='rag_char_chat_schema' AND version=93",
)


# Installed v95 declarations for validating exact recovered SQLite catalogs.
CHACHANOTES_V95_PURGE_TABLES = (
    """CREATE TABLE note_sync_purge_scopes (
    scope_id INTEGER PRIMARY KEY,
    server_profile_id TEXT NOT NULL,
    authenticated_principal_id TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    authority_id TEXT NOT NULL,
    owner_id TEXT NOT NULL,
    dataset_generation TEXT NOT NULL,
    verified_dev INTEGER NOT NULL,
    verified_ino INTEGER NOT NULL,
    verified_generation TEXT NOT NULL,
    verified_device_id TEXT NOT NULL,
    rebind_from INTEGER REFERENCES note_sync_publish_bindings(binding_id),
    watermark INTEGER NOT NULL DEFAULT 0 CHECK (watermark >= 0),
    UNIQUE (server_profile_id, authenticated_principal_id, dataset_id)
)""",
    """CREATE TABLE note_sync_purge_decisions (
    binding_id INTEGER NOT NULL REFERENCES note_sync_publish_bindings(binding_id),
    scope_id INTEGER NOT NULL REFERENCES note_sync_purge_scopes(scope_id),
    idempotency_key TEXT NOT NULL,
    plan_id TEXT NOT NULL,
    consent_id TEXT NOT NULL,
    needs_review INTEGER NOT NULL DEFAULT 0 CHECK (needs_review IN (0, 1)),
    PRIMARY KEY (scope_id, idempotency_key)
)""",
    """CREATE TABLE note_sync_purge_pending_items (
    scope_id INTEGER NOT NULL,
    idempotency_key TEXT NOT NULL,
    object_id TEXT NOT NULL,
    incarnation_id TEXT NOT NULL,
    server_cursor INTEGER NOT NULL CHECK (server_cursor > 0),
    object_revision INTEGER NOT NULL CHECK (object_revision > 0),
    object_hash TEXT NOT NULL,
    PRIMARY KEY (scope_id, object_id),
    FOREIGN KEY (scope_id, idempotency_key) REFERENCES note_sync_purge_decisions(scope_id, idempotency_key) ON DELETE CASCADE
)""",
    """CREATE TABLE note_sync_purges (
    scope_id INTEGER NOT NULL REFERENCES note_sync_purge_scopes(scope_id),
    purge_id TEXT NOT NULL,
    barrier_sequence INTEGER NOT NULL CHECK (barrier_sequence > 0),
    PRIMARY KEY (scope_id, purge_id),
    UNIQUE (scope_id, barrier_sequence)
)""",
    """CREATE TABLE note_sync_purge_items (
    scope_id INTEGER NOT NULL,
    purge_id TEXT NOT NULL,
    object_id TEXT NOT NULL,
    incarnation_id TEXT NOT NULL,
    local_note_id TEXT,
    PRIMARY KEY (scope_id, object_id),
    FOREIGN KEY (scope_id, purge_id) REFERENCES note_sync_purges(scope_id, purge_id)
)""",
    """CREATE INDEX idx_note_sync_purge_batch ON note_sync_purge_items(scope_id, purge_id, object_id)""",
    """CREATE TABLE note_sync_purge_acks (
    scope_id INTEGER NOT NULL,
    purge_id TEXT NOT NULL,
    binding_id INTEGER NOT NULL REFERENCES note_sync_publish_bindings(binding_id),
    PRIMARY KEY (scope_id, purge_id, binding_id),
    FOREIGN KEY (scope_id, purge_id) REFERENCES note_sync_purges(scope_id, purge_id)
)""",
    """CREATE INDEX idx_note_sync_purge_local_id ON note_sync_purge_items(local_note_id)""",
    """CREATE TRIGGER note_sync_purge_guard_insert BEFORE INSERT ON notes
WHEN EXISTS(SELECT 1 FROM note_sync_purge_items WHERE local_note_id = NEW.id)
BEGIN
    SELECT RAISE(ABORT, 'Note identity was permanently deleted');
END""",
    """CREATE TRIGGER note_sync_purge_guard_rename BEFORE UPDATE OF id ON notes
WHEN EXISTS(SELECT 1 FROM note_sync_purge_items WHERE local_note_id = NEW.id)
BEGIN
    SELECT RAISE(ABORT, 'Note identity was permanently deleted');
END""",
)
CHACHANOTES_V95_SCHEMAS = tuple(
    tuple(sorted(schema + CHACHANOTES_V95_PURGE_TABLES, key=_installed_schema_order))
    for schema in CHACHANOTES_V94_SCHEMAS
)
CHACHANOTES_PURGE_V94_TO_V95_SQL = (
    *CHACHANOTES_V95_PURGE_TABLES,
    "UPDATE db_schema_version SET version=95 WHERE schema_name='rag_char_chat_schema' AND version=94",
)

# Immutable native v96 declarations used by detached recovery (ADR-414).
CHACHANOTES_V96_CHAT_OBJECTS = (
    """CREATE TABLE chat_sync_binding (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
    server_profile_id TEXT NOT NULL, authenticated_principal_id TEXT NOT NULL,
    dataset_id TEXT NOT NULL, device_id TEXT NOT NULL,
    source_dev INTEGER NOT NULL, source_ino INTEGER NOT NULL,
    scan_phase TEXT NOT NULL DEFAULT 'chat.conversation',
    scan_after INTEGER NOT NULL DEFAULT 0,
    last_published_cursor INTEGER,
    projecting INTEGER NOT NULL DEFAULT 0 CHECK (projecting IN (0,1))
)""",
    """CREATE TABLE sync_native_device_sequences (
    server_profile_id TEXT NOT NULL, authenticated_principal_id TEXT NOT NULL,
    dataset_id TEXT NOT NULL, device_id TEXT NOT NULL,
    last_sequence INTEGER NOT NULL CHECK(last_sequence >= 0),
    PRIMARY KEY(server_profile_id,authenticated_principal_id,dataset_id,device_id)
)""",
    """CREATE TABLE chat_sync_heads (
    domain TEXT NOT NULL, object_id TEXT NOT NULL,
    object_revision INTEGER NOT NULL, server_cursor INTEGER NOT NULL,
    object_hash TEXT NOT NULL, local_version INTEGER, local_hash TEXT,
    deleted INTEGER NOT NULL, PRIMARY KEY(domain,object_id)
)""",
    """CREATE TABLE chat_sync_receipts (
    server_cursor INTEGER PRIMARY KEY, client_envelope_id TEXT NOT NULL UNIQUE,
    domain TEXT NOT NULL, object_id TEXT NOT NULL, object_revision INTEGER NOT NULL,
    fingerprint TEXT NOT NULL, UNIQUE(domain,object_id,object_revision)
)""",
    """CREATE TABLE chat_sync_review_holds (
    domain TEXT NOT NULL, object_id TEXT NOT NULL, conversation_id TEXT,
    server_cursor INTEGER NOT NULL UNIQUE, reason TEXT NOT NULL, fingerprint TEXT NOT NULL,
    PRIMARY KEY(domain,object_id)
)""",
    """CREATE INDEX chat_sync_review_conversation ON chat_sync_review_holds(conversation_id,server_cursor)""",
    """CREATE TABLE chat_sync_intents (
    intent_id INTEGER PRIMARY KEY AUTOINCREMENT, domain TEXT NOT NULL, object_id TEXT NOT NULL,
    local_version INTEGER NOT NULL, operation TEXT NOT NULL, payload_json TEXT,
    conversation_id TEXT, parent_message_id TEXT, request_json TEXT, client_sequence INTEGER,
    hold_code TEXT DEFAULT 'chat_unverified_writer'
)""",
    """CREATE INDEX chat_sync_intents_object ON chat_sync_intents(domain,object_id,intent_id)""",
    """CREATE TABLE chat_sync_undo_receipts (
    receipt_id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL, anchor_id TEXT NOT NULL,
    previous_active_leaf_id TEXT, previous_active_before_message_id TEXT,
    restore_cursor INTEGER NOT NULL DEFAULT 0
)""",
    """CREATE TABLE chat_sync_undo_items (
    receipt_id TEXT NOT NULL REFERENCES chat_sync_undo_receipts(receipt_id) ON DELETE CASCADE,
    message_id TEXT NOT NULL, tombstone_version INTEGER NOT NULL,
    PRIMARY KEY(receipt_id,message_id)
)""",
    """CREATE INDEX chat_sync_undo_message ON chat_sync_undo_items(message_id,tombstone_version)""",
    """CREATE TRIGGER chat_sync_conversation_insert AFTER INSERT ON conversations
WHEN (SELECT projecting=0 FROM chat_sync_binding)
BEGIN
    INSERT INTO chat_sync_intents(domain,object_id,local_version,operation)
    VALUES('chat.conversation',NEW.id,NEW.version,CASE WHEN NEW.deleted THEN 'tombstone' ELSE 'upsert' END);
END""",
    """CREATE TRIGGER chat_sync_conversation_update AFTER UPDATE OF
  title,root_id,assistant_kind,assistant_id,character_id,persona_memory_mode,state,topic_label,
  cluster_id,source,external_ref,rating,scope_type,workspace_id,deleted,system_prompt,metadata,
  thinking_history_policy,parent_conversation_id,forked_from_message_id,assistant_authority_id,
  runtime_backend,discovery_owner,discovery_entity_id,archived,context_summary,console_project_context_json
ON conversations WHEN (SELECT projecting=0 FROM chat_sync_binding)
BEGIN
    INSERT INTO chat_sync_intents(domain,object_id,local_version,operation)
    VALUES('chat.conversation',NEW.id,NEW.version,CASE WHEN NEW.deleted THEN 'tombstone' ELSE 'upsert' END);
END""",
    """CREATE TRIGGER chat_sync_conversation_remove AFTER DELETE ON conversations
WHEN (SELECT projecting=0 FROM chat_sync_binding)
BEGIN
    INSERT INTO chat_sync_intents(domain,object_id,local_version,operation)
    VALUES('chat.conversation',OLD.id,OLD.version,'removed');
END""",
    """CREATE TRIGGER chat_sync_message_insert AFTER INSERT ON messages
WHEN (SELECT projecting=0 FROM chat_sync_binding)
BEGIN
    INSERT INTO chat_sync_intents(domain,object_id,local_version,operation)
    VALUES('chat.message',NEW.id,NEW.version,CASE WHEN NEW.deleted THEN 'tombstone' ELSE 'append' END);
END""",
    """CREATE TRIGGER chat_sync_message_update AFTER UPDATE OF
  content,sender,role,conversation_id,parent_message_id,timestamp,ranking,deleted,feedback,
  variant_of,variant_number,total_variants,is_selected_variant,metadata_json,
  image_data,image_mime_type,provider_continuation_json,thinking_blocks_json,assistant_generation_state
ON messages WHEN (SELECT projecting=0 FROM chat_sync_binding)
  AND NOT (OLD.deleted=1 AND NEW.deleted=0 AND EXISTS(
    SELECT 1 FROM chat_sync_undo_items WHERE message_id=OLD.id AND tombstone_version=OLD.version))
BEGIN
    INSERT INTO chat_sync_intents(domain,object_id,local_version,operation)
    VALUES('chat.message',NEW.id,NEW.version,CASE WHEN NEW.deleted THEN 'tombstone' ELSE 'append' END);
END""",
    """CREATE TRIGGER chat_sync_message_undo AFTER UPDATE OF deleted ON messages
WHEN OLD.deleted=1 AND NEW.deleted=0 AND (SELECT projecting=0 FROM chat_sync_binding)
  AND EXISTS(SELECT 1 FROM chat_sync_undo_items WHERE message_id=OLD.id AND tombstone_version=OLD.version)
BEGIN
    DELETE FROM chat_sync_intents WHERE domain='chat.message' AND object_id=OLD.id
      AND operation='tombstone' AND local_version=OLD.version AND request_json IS NULL;
    UPDATE chat_sync_heads SET local_version=NEW.version WHERE domain='chat.message'
      AND object_id=NEW.id AND local_version=OLD.version-1 AND deleted=0;
    -- A row already in Undo when enrollment began was invisible to the live scan.
    INSERT INTO chat_sync_intents(domain,object_id,local_version,operation)
    SELECT 'chat.message',NEW.id,NEW.version,'append' WHERE NOT EXISTS(
        SELECT 1 FROM chat_sync_heads WHERE domain='chat.message' AND object_id=NEW.id
        UNION ALL SELECT 1 FROM chat_sync_intents
        WHERE domain='chat.message' AND object_id=NEW.id AND operation='append');
END""",
    """CREATE TRIGGER chat_sync_message_remove AFTER DELETE ON messages
WHEN (SELECT projecting=0 FROM chat_sync_binding)
BEGIN
    INSERT INTO chat_sync_intents(domain,object_id,local_version,operation)
    VALUES('chat.message',OLD.id,OLD.version,'removed');
END""",
    """CREATE TRIGGER chat_sync_attachment_insert AFTER INSERT ON message_attachments
WHEN (SELECT projecting=0 FROM chat_sync_binding)
BEGIN
    INSERT INTO chat_sync_intents(domain,object_id,local_version,operation)
    SELECT 'chat.message',id,version,'append' FROM messages WHERE id=NEW.message_id;
END""",
    """CREATE TRIGGER chat_sync_generation_insert AFTER INSERT ON message_generation_metadata
WHEN (SELECT projecting=0 FROM chat_sync_binding)
BEGIN
    INSERT INTO chat_sync_intents(domain,object_id,local_version,operation)
    SELECT 'chat.message',id,version,'append' FROM messages WHERE id=NEW.message_id;
END""",
    """CREATE TRIGGER chat_sync_canvas_insert AFTER INSERT ON canvas_documents
WHEN (SELECT projecting=0 FROM chat_sync_binding)
BEGIN
    INSERT INTO chat_sync_intents(domain,object_id,local_version,operation)
    SELECT 'chat.conversation',id,version,'upsert' FROM conversations WHERE id=NEW.conversation_id;
END""",
)
CHACHANOTES_V96_CHAT_OBJECTS += (
    """CREATE TRIGGER chat_sync_citation_insert AFTER INSERT ON rag_message_trace_owners
WHEN NEW.state='active' AND (SELECT projecting=0 FROM chat_sync_binding)
BEGIN
    INSERT INTO chat_sync_intents(domain,object_id,local_version,operation)
    SELECT 'chat.message',id,version,'append' FROM messages WHERE id=NEW.message_id;
END""",
)
CHACHANOTES_V96_SCHEMAS = tuple(
    tuple(sorted(schema + CHACHANOTES_V96_CHAT_OBJECTS, key=_installed_schema_order))
    for schema in CHACHANOTES_V95_SCHEMAS
)
CHACHANOTES_CHAT_V95_TO_V96_SQL = (
    *CHACHANOTES_V96_CHAT_OBJECTS,
    "UPDATE db_schema_version SET version=96 WHERE schema_name='rag_char_chat_schema' AND version=95",
)


def _installed_file_migration(path: Path) -> tuple[str, ...]:
    from .sql_identifier_core import split_migration_statements, strip_leading_sql_noise

    sql = path.read_text(encoding="utf-8")
    return tuple(
        strip_leading_sql_noise(statement).strip().removesuffix(";")
        for statement in split_migration_statements(sql, error_type=ValueError)
    )


COLLECTIONS_V8_PERSONAL_TABLES = _installed_file_migration(
    Path(__file__).with_name("migrations") / "library_collections_v7_to_v8_personal_collections.sql"
)
COLLECTIONS_V8_SCHEMAS = tuple(
    tuple(sorted(schema + COLLECTIONS_V8_PERSONAL_TABLES, key=_installed_schema_order))
    for schema in COLLECTIONS_V7_SCHEMAS
)
COLLECTIONS_V7_TO_V8_SQL = (*COLLECTIONS_V8_PERSONAL_TABLES, "INSERT INTO schema_version VALUES (8)")

PROMPTS_V6_TO_V7_SQL = _installed_file_migration(
    Path(__file__).with_name("migrations") / "prompts_v6_to_v7_artifact_sync.sql"
)
PROMPTS_V7_SCHEMA = tuple(sorted(
    PROMPTS_V6_SCHEMA + tuple(sql for sql in PROMPTS_V6_TO_V7_SQL if sql.startswith("CREATE ")),
    key=_installed_schema_order,
))

# LocalPromptService installs these exact declarations on first collection access.
_PROMPT_COLLECTION_SCHEMA = (
    """CREATE TABLE LocalPromptCollections (
                collection_id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE,
                description TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                version INTEGER NOT NULL DEFAULT 1,
                deleted INTEGER NOT NULL DEFAULT 0
            )""",
    """CREATE TABLE LocalPromptCollectionItems (
                collection_id INTEGER NOT NULL,
                prompt_id INTEGER NOT NULL,
                position INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (collection_id, prompt_id),
                FOREIGN KEY (collection_id) REFERENCES LocalPromptCollections(collection_id) ON DELETE CASCADE,
                FOREIGN KEY (prompt_id) REFERENCES Prompts(id) ON DELETE CASCADE
            )""",
    """CREATE INDEX idx_local_prompt_collections_deleted_name
            ON LocalPromptCollections(deleted, name COLLATE NOCASE)""",
)


def with_prompt_collections(schema: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(sorted((*schema, *_PROMPT_COLLECTION_SCHEMA), key=_installed_schema_order))

CHACHANOTES_FILES_V96_TO_V97_SQL = (
    *_installed_file_migration(
        Path(__file__).with_name("migrations") / "chachanotes_v96_to_v97_chat_attachments.sql"
    ),
    "UPDATE db_schema_version SET version=97 WHERE schema_name='rag_char_chat_schema' AND version=96",
)
CHACHANOTES_V97_SCHEMAS = tuple(
    tuple(sorted(
        tuple(sql[:-1] + ", attachment_display_name TEXT)" if sql.startswith("CREATE TABLE messages(") else sql
              for sql in schema) + tuple(sql for sql in CHACHANOTES_FILES_V96_TO_V97_SQL if sql.startswith("CREATE ")),
        key=_installed_schema_order,
    ))
    for schema in CHACHANOTES_V96_SCHEMAS
)
MEDIA_V9_SCHEMA = next(sql for owner, _, sql in CORE_SCHEMAS if owner == "db.media.primary")
MEDIA_FILES_V9_TO_V10_SQL = _installed_file_migration(
    Path(__file__).with_name("migrations") / "media_v9_to_v10_originals.sql"
)
MEDIA_V10_SCHEMA = tuple(sorted(
    MEDIA_V9_SCHEMA + tuple(sql for sql in MEDIA_FILES_V9_TO_V10_SQL if sql.startswith("CREATE ")),
    key=_installed_schema_order,
))
# ADR-401: the December 2 and dev versions 91 and 92 are distinct
# installed schemas. Preserve every published version and native lineage.
CHACHANOTES_CHECKPOINT_SCHEMAS = {
    91: CHACHANOTES_CHECKPOINT_V91_SCHEMAS,
    92: CHACHANOTES_CHECKPOINT_V92_SCHEMAS,
    93: CHACHANOTES_V93_SCHEMAS,
    94: CHACHANOTES_V94_SCHEMAS,
    95: CHACHANOTES_V95_SCHEMAS,
    96: CHACHANOTES_V96_SCHEMAS,
    97: CHACHANOTES_V97_SCHEMAS,
}
CHACHANOTES_V98_SCHEMAS = tuple(
    tuple(sorted(_sequence_lineage_schema(schema) + CHACHANOTES_V92_ADDITIONS,
                 key=_installed_schema_order))
    for schema in CHACHANOTES_V97_SCHEMAS
)
CHACHANOTES_RESEARCH_CHAT_SQL = _installed_file_migration(
    Path(__file__).with_name("migrations") / "chachanotes_v98_to_v99_research_chat.sql"
)
CHACHANOTES_V99_SCHEMAS = tuple(
    tuple(sorted(schema + CHACHANOTES_RESEARCH_CHAT_SQL, key=_installed_schema_order))
    for schema in CHACHANOTES_V98_SCHEMAS
)
CHACHANOTES_CHAT_DETAILS_SQL = _installed_file_migration(
    Path(__file__).with_name("migrations") / "chachanotes_v99_to_v100_research_chat_details.sql"
)
CHACHANOTES_V100_SCHEMAS = tuple(
    tuple(sorted(schema + CHACHANOTES_CHAT_DETAILS_SQL, key=_installed_schema_order))
    for schema in CHACHANOTES_V99_SCHEMAS
)
# ADR-244 consolidation receipts follow both converged schema histories.
CHACHANOTES_MOBILE_SQL = _installed_file_migration(
    Path(__file__).with_name("migrations") / "chachanotes_v100_to_v101_mobile_consolidation.sql"
)
CHACHANOTES_V101_SCHEMAS = tuple(
    tuple(sorted(schema + CHACHANOTES_MOBILE_SQL, key=_installed_schema_order))
    for schema in CHACHANOTES_V100_SCHEMAS
)
CHACHANOTES_MOBILE_V100_TO_V101_SQL = CHACHANOTES_MOBILE_SQL + (
    "UPDATE db_schema_version SET version=101 WHERE schema_name='rag_char_chat_schema' AND version=100",
)
CHACHANOTES_DICTIONARY_UPDATE_SCHEMA = CHACHANOTES_V101_SCHEMAS[1]
CORE_SCHEMAS = tuple(
    (owner, 101, CHACHANOTES_V101_SCHEMAS[0]) if owner == "db.chachanotes.primary" else
    (owner, 7, PROMPTS_V7_SCHEMA) if owner == "db.prompts.primary" else
    (owner, 10, MEDIA_V10_SCHEMA) if owner == "db.media.primary" else (owner, version, sql)
    for owner, version, sql in CORE_SCHEMAS
)


# NotesInteropService has installed this optional local graph since schema 15.
# Even a read of the manual links installs it. Compare all three declarations
# exactly, including original SQL spelling, before separating the core catalog.
_NOTE_GRAPH_SQL = frozenset((
    """CREATE INDEX idx_local_note_graph_links_from
            ON LocalNoteGraphLinks(client_id, from_note_id, deleted)""",
    """CREATE INDEX idx_local_note_graph_links_to
            ON LocalNoteGraphLinks(client_id, to_note_id, deleted)""",
    """CREATE TABLE LocalNoteGraphLinks (
                edge_id TEXT PRIMARY KEY,
                from_note_id TEXT NOT NULL,
                to_note_id TEXT NOT NULL,
                directed INTEGER NOT NULL DEFAULT 0,
                weight REAL NOT NULL DEFAULT 1.0,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                client_id TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                deleted INTEGER NOT NULL DEFAULT 0,
                FOREIGN KEY (from_note_id) REFERENCES notes(id) ON DELETE CASCADE,
                FOREIGN KEY (to_note_id) REFERENCES notes(id) ON DELETE CASCADE
            )""",
))


def with_note_graph(schema: tuple[str, ...]) -> tuple[str, ...]:
    """Compose a frozen catalog with all of the installed manual Notes graph."""
    return tuple(sorted((*schema, *_NOTE_GRAPH_SQL), key=_installed_schema_order))


def without_note_graph(schema: tuple[str, ...]) -> tuple[str, ...]:
    """Remove a complete, exact graph extension for comparison with the core."""
    if not _NOTE_GRAPH_SQL.issubset(schema):
        return schema
    core = tuple(sql for sql in schema if sql not in _NOTE_GRAPH_SQL)
    return core if len(schema) - len(core) == len(_NOTE_GRAPH_SQL) else schema


# TASK-69217: a file created before 2026-08-20 got some columns by ALTER TABLE,
# and SQLite writes such a column at the end of the stored text. The columns are
# the same, so the tables stay as they are. Each whole layout that a real
# creation date leads to is listed here and compared exactly, never a mixture.
_WORLD_BOOK_ENTRIES_SQL = next(
    sql for sql in CHACHANOTES_V75_SCHEMA if sql.startswith("CREATE TABLE world_book_entries(")
)
_WORLD_BOOK_REGEX_LAST_SQL = (
    _WORLD_BOOK_ENTRIES_SQL.replace("  regex           BOOLEAN  DEFAULT 0,\n", "").removesuffix(")")
    + ", regex BOOLEAN DEFAULT 0)"
)
_WORLD_BOOK_PRIORITY_LAST_SQL = (
    _WORLD_BOOK_REGEX_LAST_SQL.replace("  priority        INTEGER  DEFAULT 0,\n", "")
    .replace(", regex BOOLEAN DEFAULT 0)", ", priority INTEGER DEFAULT 0, regex BOOLEAN DEFAULT 0)")
)
_CONVERSATION_WORLD_BOOKS_SQL = next(
    sql for sql in CHACHANOTES_V75_SCHEMA if sql.startswith("CREATE TABLE conversation_world_books(")
)
# v85 added a column to this table, so it has one text before and one after.
_OLD_CONVERSATIONS_SQL = {
    sql: sql.replace("DEFAULT 1,\n  console_project_context_json TEXT\n,", "DEFAULT 1\n,").replace(
        "  ), thinking_history_policy TEXT", "  ), console_project_context_json TEXT, thinking_history_policy TEXT"
    )
    for schema in (CHACHANOTES_V75_SCHEMA, CHACHANOTES_V101_SCHEMAS[0])
    for sql in schema
    if sql.startswith("CREATE TABLE conversations(")
}
CHACHANOTES_OLD_LAYOUTS = (
    _OLD_CONVERSATIONS_SQL,
    # With world books from before 2026-07-17, and from the three days after.
    {**_OLD_CONVERSATIONS_SQL, _WORLD_BOOK_ENTRIES_SQL: _WORLD_BOOK_PRIORITY_LAST_SQL},
    {**_OLD_CONVERSATIONS_SQL, _WORLD_BOOK_ENTRIES_SQL: _WORLD_BOOK_REGEX_LAST_SQL},
    # Files that the build of 2025-07-08 (v9) created or opened.
    {
        **_OLD_CONVERSATIONS_SQL,
        _WORLD_BOOK_ENTRIES_SQL: _WORLD_BOOK_PRIORITY_LAST_SQL,
        _CONVERSATION_WORLD_BOOKS_SQL: _CONVERSATION_WORLD_BOOKS_SQL.replace(
            "conversation_id TEXT", "conversation_id INTEGER"
        ),
    },
)
_CURRENT_TABLE_SQL = {old: sql for layout in CHACHANOTES_OLD_LAYOUTS for sql, old in layout.items()}


def _trigger(name: str) -> str:
    return next(sql for sql in CHACHANOTES_V75_SCHEMA if sql.startswith(f"CREATE TRIGGER {name}\n"))


# Earlier trigger texts, each with the text that replaces it. Three removed a
# deleted row from the search index once more at every change, and SQLite then
# stops a later step with "malformed"; the dictionary trigger miscounted words.
# The second character text is today's with other spacing: restoring a character
# used to install it. The last two are gone today: the build of 2025-07-08 made
# them, and with them SQLite refuses every longer text for a world book.
CHACHANOTES_OLD_TRIGGERS = {
    _trigger("character_cards_au").replace(
        "SELECT 'delete',old.id,old.name,old.description,old.personality,old.scenario,old.system_prompt\n"
        "  WHERE old.deleted = 0;",
        "VALUES('delete',old.id,old.name,old.description,old.personality,old.scenario,old.system_prompt);",
    ): _trigger("character_cards_au"),
    indent(_trigger("character_cards_au"), " " * 12).lstrip(): _trigger("character_cards_au"),
    _trigger("conversations_au").replace(
        "SELECT 'delete',old.rowid,old.title\n  WHERE old.deleted = 0 AND old.title IS NOT NULL;",
        "VALUES('delete',old.rowid,old.title);",
    ): _trigger("conversations_au"),
    _trigger("conversations_ad").replace(
        "SELECT 'delete',old.rowid,old.title\n  WHERE old.title IS NOT NULL;",
        "VALUES('delete',old.rowid,old.title);",
    ): _trigger("conversations_ad"),
    "CREATE TRIGGER messages_au\nAFTER UPDATE ON messages BEGIN\n"
    "  INSERT INTO messages_fts(messages_fts,rowid,content)\n  VALUES('delete',old.rowid,old.content);\n\n"
    "  INSERT INTO messages_fts(rowid,content)\n  SELECT new.rowid,new.content\n  WHERE new.deleted = 0;\nEND"
    : _trigger("messages_au"),
    "CREATE TRIGGER chat_dictionaries_au\nAFTER UPDATE ON chat_dictionaries BEGIN\n"
    "  UPDATE chat_dictionaries_fts \n"
    "  SET name = NEW.name, description = NEW.description, content = NEW.content\n"
    "  WHERE rowid = NEW.id;\nEND": _CHAT_DICTIONARIES_INITIAL_TRIGGER,
    **{
        f"CREATE TRIGGER {table}_update_timestamp\nAFTER UPDATE ON {table}\nBEGIN\n"
        f"  UPDATE {table} SET last_modified = CURRENT_TIMESTAMP WHERE id = NEW.id;\nEND": ""
        for table in ("world_books", "world_book_entries")
    },
}


def with_old_layouts(schema: tuple[str, ...]) -> tuple[tuple[str, ...], ...]:
    """Return a stored catalog once for each table layout of an earlier file."""
    return tuple(tuple(layout.get(sql, sql) for sql in schema) for layout in CHACHANOTES_OLD_LAYOUTS)


def without_old_layout(catalog: tuple[str, ...]) -> tuple[str, ...]:
    """Translate one complete, exact earlier table layout for comparison with the core."""
    current = tuple(_CURRENT_TABLE_SQL.get(sql, sql) for sql in catalog)
    return current if catalog in with_old_layouts(current) else catalog


def chachanotes_history(version: int, catalog: tuple[str, ...]) -> str | None:
    """Identify a primary database only when its stamp and all installed SQL match."""
    catalog = without_old_layout(without_note_graph(catalog))
    if version == 90 and catalog in CHACHANOTES_V90_SCHEMAS:
        return "common"
    if version == 91 and catalog in CHACHANOTES_V91_SCHEMAS:
        return "dev"
    if version == 92 and catalog in CHACHANOTES_V92_SCHEMAS:
        return "dev"
    if catalog in CHACHANOTES_CHECKPOINT_SCHEMAS.get(version, ()):
        return "checkpoint"
    if version == 99 and catalog in CHACHANOTES_V99_SCHEMAS:
        return "merged"
    if version == 100 and catalog in CHACHANOTES_V100_SCHEMAS:
        return "merged"
    if version == 101 and catalog in CHACHANOTES_V101_SCHEMAS:
        return "merged"
    if version == 98 and catalog in CHACHANOTES_V98_SCHEMAS:
        return "merged"
    return None
