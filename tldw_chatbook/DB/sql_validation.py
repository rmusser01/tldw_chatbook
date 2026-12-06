"""
SQL identifier validation module for preventing SQL injection in dynamic queries.

This module provides validation for table names, column names, and other SQL identifiers
to ensure they match expected patterns and are safe to use in dynamic SQL construction.
"""

from typing import Optional

from loguru import logger

from tldw_chatbook.DB import sql_identifier_core as _identifier_core
from tldw_chatbook.DB.sql_identifier_core import (
    escape_identifier as _escape_identifier,
)
from tldw_chatbook.DB.sql_identifier_core import (
    identifier_error,
)

SQL_IDENTIFIER_PATTERN = _identifier_core.SQL_IDENTIFIER_PATTERN
SQL_RESERVED_KEYWORDS = _identifier_core.SQL_RESERVED_KEYWORDS

# Define valid table names for each database
#
# NOTE (TASK-864): the "chachanotes" set below used to only allowlist 9 of the
# ~47 real tables the live schema creates (``ChaChaNotes_DB._FULL_SCHEMA_SQL_V4``
# plus every ``_migrate_from_vX_to_vY`` step run up to
# ``CharactersRAGDB._CURRENT_SCHEMA_VERSION``), which made
# ``update_keyword_collection()`` raise ``ValueError`` unconditionally --
# ``keyword_collections`` itself was one of the omissions. This set is kept
# hand-maintained rather than derived at import time from a live
# ``CharactersRAGDB(":memory:")`` for two reasons: (1) building one runs the
# full schema-creation + every migration step as a side effect of importing a
# lightweight identifier-validation module used by three otherwise-unrelated
# DB modules (chachanotes/media/prompts each have their own schema; deriving
# for just one would be inconsistent), and (2) it would make this module
# depend on ``ChaChaNotes_DB`` at runtime, which itself imports from this
# module -- a lazy in-function import avoids a hard cycle but the
# heavyweight, logging-generating DB construction as a side effect of
# validating a table name is worse than the alternative below.
# Instead, ``Tests/DB/test_sql_validation.py`` asserts this set against
# ``sqlite_master`` of a real, fully-migrated ``CharactersRAGDB(":memory:")``
# (excluding FTS5 shadow/virtual tables and ``sqlite_sequence`` -- see that
# test for the exact filter) so any future migration that adds, renames, or
# removes a table fails the test immediately instead of surfacing as a user
# hitting an unconditional ``ValueError`` the next time they touch the new
# table through a generic CRUD helper.
#
# IF YOU ARE ADDING A TABLE IN A MIGRATION, ADD IT HERE IN THE SAME COMMIT.
# NOTE (TASK-20971): that runtime test is correct and it *has* been repaired
# twice. It is not enough on its own, because it only reports after someone
# runs it, and the full suite has produced no CI verdict since 2026-06-26.
# Timeline: TASK-864 found 9 of ~47 tables listed. TASK-19568 repaired the
# entry at 2026-08-22 00:16 -0700. TASK-19057 added two Actor Pack tables and
# broke it again at 14:51 the same day -- fourteen and a half hours. The
# authoring-time guard is therefore
# ``scripts/check_schema_table_allowlist.py``, run by ``scripts/preflight.sh``
# and by the required ``derived-artifacts`` CI job: it statically scans the
# ``CREATE TABLE`` statements in ``DB/migrations/chachanotes_*.sql`` and in the
# SQL string literals of ``ChaChaNotes_DB.py``, and prints the exact lines to
# paste below. It needs no database, no install, and ~milliseconds. Its
# expectation comes from the migration SQL, never from this set (TASK-19045's
# rule: a census that re-derives its expectation from what it guards is the
# identity function on the defect it exists to catch).
VALID_TABLES = {
    "chachanotes": {
        "console_prompt_mixin_preferences",
        "console_tool_override_preferences",
        "console_prompt_mixin_revisions",
        "console_prompt_mixin_attempts",
        "console_prompt_mixin_attempt_items",
        # TASK-19057 (v44->v45): the two Actor Pack tables. Their absence here
        # is what TASK-20971 was filed for.
        "actor_pack_persona_intents",
        "actor_portable_identities",
        "agent_lessons_seed_state",
        "buddy_profiles",
        "buddy_visual_bindings",
        "canvas_conversation_hints",
        "canvas_documents",
        "canvas_revisions",
        "character_cards",
        "character_conversation_search_dirty",
        "character_conversation_search_documents",
        "character_conversation_search_generations",
        "character_conversation_search_revision",
        "character_conversation_search_state",
        "character_expression_images",
        "character_portrait_performances",
        "character_portrait_performance_frames",
        "character_portrait_regions",
        "chat_dictionaries",
        "collection_keywords",
        "conversation_dictionaries",
        "conversation_dictionary_attachments",
        "conversation_dictionary_unresolved",
        "conversation_keywords",
        "conversation_local_marks",
        "conversation_world_books",
        "conversations",
        "console_auxiliary_attempts",
        "console_conversation_capture_policy",
        "console_conversation_context_policy",
        "console_conversation_library_policy",
        "console_conversation_memories",
        "console_conversation_memory_scopes",
        "console_conversation_memory_selections",
        "console_dispatch_checkpoints",
        "console_hook_continuation_receipts",
        "console_trace_artifacts",
        "console_trace_calls",
        "console_trace_child_segments",
        "console_trace_compaction_state",
        "console_trace_events",
        "console_trace_graph_epoch",
        "console_trace_gc_marks",
        "console_trace_gc_runs",
        "console_trace_gc_segment_scopes",
        "console_trace_header_components",
        "console_trace_maintenance_state",
        "console_trace_migration_state",
        "console_trace_owners",
        "console_trace_policies",
        "console_trace_redaction_spans",
        "console_trace_request_headers",
        "console_trace_response_links",
        "console_trace_retention_roots",
        "console_trace_revision_bindings",
        "console_trace_segments",
        "console_trace_semantic_revisions",
        "console_trace_surface_nodes",
        "console_trace_surface_replacements",
        "db_schema_version",
        "decks",
        "flashcard_assets",
        "flashcard_templates",
        "flashcards",
        "fleet_progress_messages",
        "console_response_rule_revisions",
        "console_response_rule_bindings",
        "console_response_rule_validations",
        "console_response_rule_drafts",
        "console_response_rule_fixtures",
        "console_response_rule_assessments",
        "console_machine_followup_receipts",
        "kept_briefings",
        "kept_scripts",
        "keyword_collections",
        "keywords",
        "learning_paths",
        "message_attachments",
        "message_exchanges",
        "message_generation_metadata",
        "message_trajectory_metadata",
        "transcript_annotations",
        "visual_identity_assets",
        "visual_identity_bindings",
        "visual_identity_pack_versions",
        "visual_identity_packs",
        "messages",
        "mindmap_nodes",
        "mindmaps",
        "note_folder_memberships",
        "note_folder_sync_suppressions",
        "note_folders",
        "note_keywords",
        "note_links",
        "note_organization_receipts",
        "note_sync_publication_intents",
        "notes",
        "notes_organization_adoption_reviews",
        "notes_organization_heads",
        "notes_organization_sync_checkpoints",
        "notes_organization_sync_intents",
        "persona_visual_assets",
        "persona_visual_bindings",
        "persona_visual_pack_versions",
        "persona_visual_packs",
        "quiz_attempts",
        "quiz_questions",
        "quizzes",
        "rag_answer_attempt_payloads",
        "rag_artifact_owner_leases",
        "rag_artifact_owner_operations",
        "rag_citation_traces",
        "rag_evidence_runs",
        "rag_evidence_snapshots",
        "rag_identity_context",
        "rag_legacy_migration_journal",
        "rag_message_trace_owners",
        "rag_payload_tombstones",
        "rag_source_observations",
        "rag_trace_evidence_refs",
        "research_quick_note_owner_proofs",
        "review_history",
        "study_sessions",
        "sync_conflicts",
        "sync_log",
        "sync_sessions",
        "topics",
        "world_book_entries",
        "world_books",
    },
    "media": {
        # task-19867: re-synced against a freshly initialized MediaDatabase
        # (see Tests/DB/test_sql_validation.py's media live-schema guard).
        # Removed as stale: IngestionTriggerTracking, MediaModifications,
        # MediaVersion, and the old FTS names (Keywords_fts / Media_fts /
        # MediaChunks_fts -- the FTS tables are now keyword_fts / media_fts
        # and MediaChunks_fts is gone; FTS tables are trigger-written and
        # excluded from the allowlist by design). Added as missing:
        # MediaReadItLaterState, ReadingProgress, schema_version.
        "Media",
        "Keywords",
        "MediaKeywords",
        "UnvectorizedMediaChunks",
        "DocumentVersions",
        "sync_log",
        "MediaChunks",
        "MediaReadItLaterState",
        "ReadingProgress",
        "Transcripts",
        "schema_version",
        # task-8 (spec §5.2.1/AC 27): without this row, any use of a
        # generic helper for the new v7 columns would raise
        # ``InputError: Invalid table name``.
        "ChunkingTemplates",
    },
    "prompts": {
        # task-19867: re-synced against a freshly initialized PromptsDatabase
        # (see Tests/DB/test_sql_validation.py's prompts live-schema guard).
        # Removed as stale: Keywords, PromptKeywords and the old FTS names
        # (Prompts_fts / Keywords_fts -- the live FTS tables are prompts_fts
        # and prompt_keywords_fts, trigger-written and excluded by design).
        # Added as missing: LocalPromptDrafts, PromptKeywordLinks,
        # PromptKeywordsTable, schema_version.
        "Prompts",
        "sync_log",
        "LocalPromptDrafts",
        "PromptKeywordLinks",
        "PromptKeywordsTable",
        "schema_version",
    },
}

# Define valid columns for each table (for most commonly used tables)
VALID_COLUMNS = {
    # Research interop DB (task-16814: registered so engine-controlled
    # UPDATE columns can be schema-validated rather than trusted)
    "research_runs": {
        "id",
        "session_id",
        "query",
        "status",
        "phase",
        "control_state",
        "progress_percent",
        "progress_message",
        "source_policy",
        "autonomy_mode",
        "limits_json",
        "provider_overrides_json",
        "chat_handoff_json",
        "follow_up_json",
        "created_at",
        "updated_at",
        "deleted",
        "client_id",
        "version",
    },
    # ChaChaNotes DB
    "character_cards": {
        "id",
        "uuid",
        "name",
        "alternate_greetings",
        "description",
        "personality",
        "post_history_instructions",
        "first_mes",
        "mes_example",
        "scenario",
        "system_prompt",
        "creator_notes",
        "creator",
        "character_version",
        "avatar",
        "extensions",
        "tags",
        "created_at",
        "last_modified",
        "deleted",
        "version",
        "deleted_at",
        "client_id",
    },
    "conversations": {
        "id",
        "uuid",
        "character_id",
        "title",
        "deleted",
        "created_at",
        "last_modified",
        "version",
        "deleted_at",
        "client_id",
    },
    "messages": {
        "id",
        "uuid",
        "conversation_id",
        "sender",
        "content",
        "created_at",
        "last_modified",
        "deleted",
        "version",
        "deleted_at",
        "client_id",
    },
    "notes": {
        "id",
        "uuid",
        "title",
        "content",
        "created_at",
        "last_modified",
        "deleted",
        "version",
        "deleted_at",
        "client_id",
    },
    "keywords": {
        "id",
        "uuid",
        "keyword",
        "deleted",
        "created_at",
        "last_modified",
        "version",
        "deleted_at",
        "client_id",
    },
    # TASK-864: real caller is ChaChaNotes_DB.update_keyword_collection() /
    # soft_delete_keyword_collection() via _update_generic_item /
    # _soft_delete_generic_item, both passing pk_col_name="id". Columns
    # verified against ``PRAGMA table_info(keyword_collections)`` on a live
    # migrated DB -- note there is deliberately no ``uuid``/``deleted_at``
    # here, unlike the sibling tables above.
    "keyword_collections": {
        "id",
        "name",
        "parent_id",
        "created_at",
        "last_modified",
        "deleted",
        "client_id",
        "version",
    },
    # task-19564: registered so ``CharactersRAGDB.prune_sync_log()`` can route
    # its retention-scope identifiers through ``validate_column_name`` for the
    # three ``sync_log`` writers v46 covers with the latest-only rule. Without
    # an entry here that call fails CLOSED (see this function's TASK-864 note),
    # so these three sets are load-bearing, not decorative. Columns verified
    # against ``PRAGMA table_info`` on a live fully-migrated database and
    # pinned there by
    # ``Tests/DB/test_sql_validation.py::test_sync_log_latest_only_table_columns_are_live``.
    "chat_dictionaries": {
        "id",
        "name",
        "description",
        "file_path",
        "content",
        "entries_json",
        "strategy",
        "max_tokens",
        "enabled",
        "created_at",
        "last_modified",
        "deleted",
        "client_id",
        "version",
    },
    "world_books": {
        "id",
        "name",
        "description",
        "scan_depth",
        "token_budget",
        "recursive_scanning",
        "enabled",
        "created_at",
        "last_modified",
        "deleted",
        "client_id",
        "version",
    },
    # Note there is deliberately no ``deleted``/``version``/``client_id`` here:
    # ``world_book_entries`` is hard-delete-only and unversioned, which is why
    # its retention rule cannot key on either (see the v45 migration header).
    "world_book_entries": {
        "id",
        "world_book_id",
        "keys",
        "content",
        "enabled",
        "position",
        "insertion_order",
        "priority",
        "selective",
        "secondary_keys",
        "case_sensitive",
        "regex",
        "extensions",
        "created_at",
        "last_modified",
    },
    # Media DB
    "Media": {
        "id",
        "uuid",
        "title",
        "type",
        "url",
        "content",
        "author",
        "ingestion_date",
        "last_modified",
        "deleted",
        "is_trash",
        "trash_date",
        "transcription_model",
        "transcription_provenance_json",
        "vector_processing",
        "vector_id",
        "book_cover",
        "file_hash",
        "version",
        "deleted_at",
        "client_id",
    },
    # TASK-34903: re-synced with the live Keywords DDL (the old set listed
    # a never-existing deleted_at and lacked the sync-replica columns).
    "Keywords": {
        "id",
        "uuid",
        "keyword",
        "deleted",
        "last_modified",
        "version",
        "client_id",
        "prev_version",
        "merge_parent_uuid",
    },
    "PromptKeywordsTable": {
        "id",
        "uuid",
        "keyword",
        "deleted",
        "last_modified",
        "version",
        "client_id",
        "prev_version",
        "merge_parent_uuid",
    },
    # TASK-864: these four are Media's soft-delete/undelete cascade child
    # tables (Client_Media_DB_v2.py, ``child_tables`` cascade loops in
    # ``soft_delete_media``/``undelete_media``), which always validate
    # ``fk_col="media_id"``/``uuid_col="uuid"``. Columns verified against
    # each table's own ``CREATE TABLE`` in Client_Media_DB_v2.py.
    "Transcripts": {
        "id",
        "media_id",
        "whisper_model",
        "transcription",
        "created_at",
        "uuid",
        "last_modified",
        "version",
        "client_id",
        "deleted",
        "prev_version",
        "merge_parent_uuid",
    },
    "MediaChunks": {
        "id",
        "media_id",
        "chunk_text",
        "start_index",
        "end_index",
        "chunk_id",
        "uuid",
        "last_modified",
        "version",
        "client_id",
        "deleted",
        "prev_version",
        "merge_parent_uuid",
    },
    "UnvectorizedMediaChunks": {
        "id",
        "media_id",
        "chunk_text",
        "chunk_index",
        "start_char",
        "end_char",
        "chunk_type",
        "creation_date",
        "last_modified_orig",
        "is_processed",
        "metadata",
        "uuid",
        "last_modified",
        "version",
        "client_id",
        "deleted",
        "prev_version",
        "merge_parent_uuid",
    },
    "DocumentVersions": {
        "id",
        "media_id",
        "version_number",
        "prompt",
        "analysis_content",
        "content",
        "created_at",
        "uuid",
        "last_modified",
        "version",
        "client_id",
        "deleted",
        "prev_version",
        "merge_parent_uuid",
    },
    # task-8 (spec §5.2.1/AC 27): the Media DB's v7 ChunkingTemplates column
    # set (Client_Media_DB_v2 ``_CHUNKING_TEMPLATES_V7_CREATE_SQL``). Pinned
    # against a live fresh database by
    # ``Tests/DB/test_sql_validation.py::test_chunking_templates_columns_accepted_and_live``.
    "ChunkingTemplates": {
        "id",
        "uuid",
        "name",
        "description",
        "template_json",
        "tags",
        "is_builtin",
        "version",
        "deleted",
        "created_at",
        "updated_at",
    },
    # Prompts DB
    "Prompts": {
        "id",
        "uuid",
        "name",
        "system_prompt",
        "user_prompt",
        "created_at",
        "last_modified",
        "deleted",
        "version",
        "deleted_at",
        "client_id",
    },
    # TASK-864: real caller is Sync_Interop/sync_state_repository.py's
    # ``_ensure_sync_v2_profile_columns``, immediately before an
    # ``ALTER TABLE ... ADD COLUMN`` f-string. Columns verified against that
    # module's own ``CREATE TABLE IF NOT EXISTS sync_profile_state`` (not a
    # ChaChaNotes/Media/Prompts DB table, but sharing this module's
    # allow-list is simplest -- ``validate_column_name`` takes no db_type).
    "sync_profile_state": {
        "source_authority",
        "server_profile_id",
        "authenticated_principal_id",
        "workspace_scope",
        "profile_mode",
        "device_id",
        "dataset_id",
        "dataset_cursors",
        "capabilities",
        "dry_run_metadata",
        "last_error",
        "last_mirror_report_id",
        "updated_at",
    },
}

# Link table columns
LINK_TABLE_COLUMNS = {
    "conversation_keywords": {"conversation_id", "keyword_id", "created_at"},
    "collection_keywords": {"collection_id", "keyword_id", "created_at"},
    "note_keywords": {"note_id", "keyword_id", "created_at"},
    "MediaKeywords": {"media_id", "keyword_id"},
    "PromptKeywordLinks": {"prompt_id", "keyword_id"},
}


# SQL identifier pattern - allows alphanumeric, underscore, and supports Unicode
def validate_identifier(identifier: str, identifier_type: str = "identifier") -> bool:
    """
    Validates a SQL identifier (table name, column name, etc.) for safety.

    Args:
        identifier: The SQL identifier to validate
        identifier_type: Type of identifier for logging (e.g., "table", "column")

    Returns:
        bool: True if valid, False otherwise
    """
    reason = identifier_error(identifier)
    if reason == "empty":
        logger.warning(f"Empty {identifier_type} provided")
        return False

    # Check length limits
    if reason == "length":
        logger.warning(f"{identifier_type} '{identifier}' exceeds maximum length")
        return False

    # Check against pattern
    if reason == "characters":
        logger.warning(f"{identifier_type} '{identifier}' contains invalid characters")
        return False

    # Check against reserved keywords
    if reason == "reserved":
        logger.warning(f"{identifier_type} '{identifier}' is a reserved SQL keyword")
        return False

    return True


_SAFE_ORDER_BY_PROFILES = {
    "subscription_items_agent": (
        ("i", "effective_date", "DESC"),
        ("i", "id", "ASC"),
    ),
    "subscription_items_reader": (
        ("i", "effective_date", "DESC"),
        ("i", "id", "DESC"),
    ),
}


def get_safe_order_by_clause(profile: str) -> str:
    """Return a centrally allow-listed and identifier-validated ORDER BY body.

    Args:
        profile: Stable name of a registered ordering profile.

    Returns:
        A validated SQL fragment containing only identifier and direction terms.

    Raises:
        ValueError: If the profile or any registered term is invalid.
    """
    terms = _SAFE_ORDER_BY_PROFILES.get(profile)
    if terms is None:
        raise ValueError("Unsupported SQL ordering profile")
    rendered = []
    for qualifier, column, direction in terms:
        if (
            not validate_identifier(qualifier, "ORDER BY qualifier")
            or not validate_identifier(column, "ORDER BY column")
            or direction not in {"ASC", "DESC"}
        ):
            raise ValueError("Invalid registered SQL ordering profile")
        rendered.append(f"{qualifier}.{column} {direction}")
    return ", ".join(rendered)


def validate_table_name(table_name: str, db_type: str) -> bool:
    """
    Validates a table name against the whitelist for a specific database type.

    Args:
        table_name: The table name to validate
        db_type: The database type ('chachanotes', 'media', or 'prompts')

    Returns:
        bool: True if valid, False otherwise
    """
    if not validate_identifier(table_name, "table name"):
        return False

    valid_tables = VALID_TABLES.get(db_type, set())
    if table_name not in valid_tables:
        logger.warning(f"Table '{table_name}' not in whitelist for {db_type} database")
        return False

    return True


def validate_column_name(column_name: str, table_name: Optional[str] = None) -> bool:
    """
    Validates a column name, optionally against a specific table's schema.

    TASK-864: when ``table_name`` is given, this fails CLOSED for a table
    that has no entry in ``VALID_COLUMNS`` -- it used to silently no-op
    (returning whatever ``validate_identifier`` alone decided) for any
    table not among that dict's keys, so a caller documenting "validated
    against this table's schema" wasn't actually getting that check for
    ``sync_profile_state`` or the Media cascade child tables (Transcripts,
    MediaChunks, UnvectorizedMediaChunks, DocumentVersions) -- not
    exploitable at the time (every real caller passed in-file literals),
    but the promised validation wasn't being delivered. Every real caller
    that passes a concrete ``table_name`` now has a matching
    ``VALID_COLUMNS`` entry (see the table-specific comments above), so
    this tightening does not change behavior for any of them; a future
    caller that introduces a new table must add its columns here first,
    the same way ``validate_table_name`` already requires a
    ``VALID_TABLES`` entry.

    Passing ``table_name=None`` (the "no schema context" case, e.g.
    generic identifier checks with no specific table in scope) is
    unaffected and still skips the per-table check entirely.

    Args:
        column_name: The column name to validate
        table_name: Optional table name to validate against specific schema

    Returns:
        bool: True if valid, False otherwise
    """
    if not validate_identifier(column_name, "column name"):
        return False

    if table_name:
        if table_name not in VALID_COLUMNS:
            logger.warning(
                f"No column allow-list registered for table '{table_name}'; "
                f"rejecting column '{column_name}' (fail-closed)"
            )
            return False
        if column_name not in VALID_COLUMNS[table_name]:
            logger.warning(
                f"Column '{column_name}' not in schema for table '{table_name}'"
            )
            return False

    return True


def validate_column_list(columns: list[str], table_name: Optional[str] = None) -> bool:
    """
    Validates a list of column names.

    Args:
        columns: List of column names to validate
        table_name: Optional table name to validate against specific schema

    Returns:
        bool: True if all columns are valid, False otherwise
    """
    for column in columns:
        if not validate_column_name(column, table_name):
            return False
    return True


def validate_link_table(table_name: str, col1_name: str, col2_name: str) -> bool:
    """
    Validates a link table and its column names.

    Args:
        table_name: The link table name
        col1_name: First column name
        col2_name: Second column name

    Returns:
        bool: True if valid, False otherwise
    """
    if table_name not in LINK_TABLE_COLUMNS:
        logger.warning(f"Link table '{table_name}' not recognized")
        return False

    valid_columns = LINK_TABLE_COLUMNS[table_name]
    if col1_name not in valid_columns or col2_name not in valid_columns:
        logger.warning(
            f"Invalid columns for link table '{table_name}': {col1_name}, {col2_name}"
        )
        return False

    return True


def get_safe_table_name(table_name: str, db_type: str) -> Optional[str]:
    """
    Returns a validated table name or None if invalid.

    Args:
        table_name: The table name to validate
        db_type: The database type

    Returns:
        Optional[str]: The table name if valid, None otherwise
    """
    if validate_table_name(table_name, db_type):
        return table_name
    return None


def get_safe_column_name(
    column_name: str, table_name: Optional[str] = None
) -> Optional[str]:
    """
    Returns a validated column name or None if invalid.

    Args:
        column_name: The column name to validate
        table_name: Optional table name for schema validation

    Returns:
        Optional[str]: The column name if valid, None otherwise
    """
    if validate_column_name(column_name, table_name):
        return column_name
    return None


# Helper function to escape identifiers (as a last resort)
def escape_identifier(identifier: str) -> str:
    """
    Escapes a SQL identifier by wrapping it in double quotes.
    Note: This should only be used after validation, not as a replacement for validation.

    Args:
        identifier: The identifier to escape

    Returns:
        str: The escaped identifier
    """
    return _escape_identifier(identifier)


def split_migration_statements(script: str, *, error_type: type[Exception]) -> list[str]:
    """Split a migration script into complete statements.

    Uses ``sqlite3.complete_statement`` over accumulated lines -- the same
    splitter the new-style migration steps already use for their on-disk
    ``.sql`` files -- so trigger bodies containing ``;`` stay intact.

    Args:
        script: The full migration script text.
        error_type: The caller's schema exception class for incomplete SQL.

    Returns:
        The statements in source order, each keeping its original text
        (leading comments included).

    Raises:
        Exception: The supplied error type if the script ends with an incomplete statement.
    """

    import sqlite3
    statements: list[str] = []
    pending = ""
    for line in script.splitlines(keepends=True):
        pending += line
        if sqlite3.complete_statement(pending):
            statements.append(pending)
            pending = ""
    if pending.strip():
        raise error_type("Migration script contains an incomplete SQL statement")
    return statements


def strip_leading_sql_noise(statement: str) -> str:
    """Return ``statement`` without its leading whitespace and comments.

    The migration scripts attach a header comment to the statement that
    follows it, so the raw chunk cannot be pattern-matched directly. Only the
    HEAD is trimmed; the statement handed to SQLite is always the original
    text, so ``sqlite_master.sql`` is unaffected.

    Args:
        statement: One complete statement, possibly comment-prefixed.

    Returns:
        The statement text starting at its first SQL token, or ``""`` when the
        chunk carries no SQL at all.
    """
    text = statement
    while True:
        text = text.lstrip()
        if text.startswith("--"):
            newline = text.find("\n")
            if newline == -1:
                return ""
            text = text[newline + 1 :]
            continue
        if text.startswith("/*"):
            end = text.find("*/")
            if end == -1:
                return ""
            text = text[end + 2 :]
            continue
        return text
