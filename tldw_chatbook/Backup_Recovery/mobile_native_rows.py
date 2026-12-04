"""Fixed native SQL projections; only the live operation owns their transaction."""

from tldw_chatbook.DB.mobile_import_authority import _TABLES as _INSTALLED_TABLES

# Exact fixed table allowlist; SQL is built solely from the static installed
# catalog above, never from runtime SQLite PRAGMA introspection.
_ROW_WRITER_TABLES = frozenset(
    {
        "actor_portable_identities",
        "agent_definitions",
        "agent_run_steps",
        "agent_runs",
        "agent_worktrees",
        "automatic_chat_start_attempts",
        "automatic_progress_wake_claims",
        "automatic_wake_attempts",
        "automatic_wake_claims",
        "automatic_work_chains",
        "automatic_work_reservations",
        "buddy_profiles",
        "buddy_visual_bindings",
        "canvas_conversation_hints",
        "canvas_documents",
        "canvas_revisions",
        "change_notes",
        "change_snapshots",
        "character_cards",
        "character_conversation_search_dirty",
        "character_conversation_search_documents",
        "character_conversation_search_generations",
        "character_conversation_search_revision",
        "character_conversation_search_state",
        "character_expression_images",
        "chat_dictionaries",
        "collection_keywords",
        "console_activity_receipts",
        "console_auxiliary_attempts",
        "console_conversation_capture_policy",
        "console_conversation_context_policy",
        "console_conversation_library_policy",
        "console_conversation_memories",
        "console_conversation_memory_scopes",
        "console_conversation_memory_selections",
        "console_dispatch_checkpoints",
        "console_hook_continuation_receipts",
        "console_machine_followup_receipts",
        "console_response_rule_assessments",
        "console_response_rule_bindings",
        "console_response_rule_drafts",
        "console_response_rule_fixtures",
        "console_response_rule_revisions",
        "console_response_rule_validations",
        "console_trace_artifacts",
        "console_trace_calls",
        "console_trace_child_segments",
        "console_trace_compaction_state",
        "console_trace_events",
        "console_trace_gc_marks",
        "console_trace_gc_runs",
        "console_trace_gc_segment_scopes",
        "console_trace_graph_epoch",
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
        "conversation_dictionaries",
        "conversation_dictionary_attachments",
        "conversation_dictionary_unresolved",
        "conversation_keywords",
        "conversation_local_marks",
        "conversation_world_books",
        "conversations",
        "fleet_progress_messages",
        "goal_checkpoints",
        "goal_evidence",
        "goal_iterations",
        "goal_payload_reservations",
        "goal_reports",
        "goal_runs",
        "goal_waits",
        "keyword_collections",
        "keywords",
        "message_attachments",
        "message_generation_metadata",
        "message_trajectory_metadata",
        "messages",
        "note_folder_memberships",
        "note_folders",
        "note_keywords",
        "note_links",
        "notes",
        "persona_visual_assets",
        "persona_visual_bindings",
        "persona_visual_pack_versions",
        "persona_visual_packs",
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
        "transcript_annotations",
        "visual_identity_assets",
        "visual_identity_bindings",
        "visual_identity_pack_versions",
        "visual_identity_packs",
        "workspace_agent_backfill",
        "workspace_binding_authority",
        "workspace_change_review",
        "workspace_handoff_audit",
        "workspace_memberships",
        "workspace_rag_scopes",
        "workspace_records",
        "workspace_runtime_bindings",
        "world_book_entries",
        "world_books",
    }
)


def _build_row_sql():
    """Build fixed INSERT and scalar-match SQL from the static catalog."""
    inserts = {}
    matches = {}
    for spec in _INSTALLED_TABLES:
        if spec.table not in _ROW_WRITER_TABLES:
            continue
        cols = ", ".join(spec.columns)
        params = ", ".join(":" + col for col in spec.columns)
        inserts[spec.table] = f"INSERT INTO {spec.table} ({cols}) VALUES ({params})"
        predicates = " AND ".join(
            f"({col} IS :{col} COLLATE BINARY AND typeof({col})=typeof(:{col}))"
            for col in spec.columns
        )
        matches[spec.table] = f"SELECT count(*) FROM {spec.table} WHERE {predicates}"
    return inserts, matches


# Literal columns deliberately preserve reserved identities, bytes and timestamps.
# No runtime schema-derived INSERT or recursive payload rewriting is permitted here.
_ROW_INSERTS, _ROW_MATCHES = _build_row_sql()


# Fixed native foreign-key edges, including compound keys.
_ROW_FKS = {
    "agent_run_steps": (("agent_runs", ("run_id",), ("id",)),),
    "agent_runs": (("automatic_work_chains", ("work_chain_id",), ("id",)),),
    "agent_worktrees": (("agent_runs", ("run_id",), ("id",)),),
    "automatic_chat_start_attempts": (
        ("automatic_work_reservations", ("generation_reservation_id",), ("id",)),
        ("automatic_work_chains", ("chain_id",), ("id",)),
        ("automatic_work_chains", ("source_chain_id",), ("id",)),
        ("agent_runs", ("source_run_id",), ("id",)),
    ),
    "automatic_progress_wake_claims": (
        ("automatic_wake_attempts", ("attempt_id",), ("id",)),
        ("agent_runs", ("source_run_id",), ("id",)),
    ),
    "automatic_wake_attempts": (
        ("automatic_work_reservations", ("generation_reservation_id",), ("id",)),
        ("automatic_work_chains", ("chain_id",), ("id",)),
    ),
    "automatic_wake_claims": (
        ("automatic_wake_attempts", ("attempt_id",), ("id",)),
        ("agent_runs", ("run_id",), ("id",)),
    ),
    "automatic_work_chains": (
        ("automatic_work_chains", ("allowance_root_chain_id",), ("id",)),
    ),
    "automatic_work_reservations": (("automatic_work_chains", ("chain_id",), ("id",)),),
    "buddy_visual_bindings": (
        (
            "persona_visual_pack_versions",
            ("pack_id", "active_version_id"),
            ("pack_id", "id"),
        ),
        ("persona_visual_packs", ("pack_id",), ("id",)),
        ("buddy_profiles", ("buddy_id",), ("id",)),
    ),
    "canvas_conversation_hints": (
        (
            "canvas_documents",
            ("last_canvas_id", "conversation_id"),
            ("id", "conversation_id"),
        ),
        ("conversations", ("conversation_id",), ("id",)),
    ),
    "canvas_documents": (("conversations", ("conversation_id",), ("id",)),),
    "canvas_revisions": (
        ("canvas_revisions", ("parent_revision_id", "canvas_id"), ("id", "canvas_id")),
        ("messages", ("origin_message_id",), ("id",)),
        ("canvas_documents", ("canvas_id",), ("id",)),
    ),
    "character_conversation_search_documents": (
        (
            "character_conversation_search_generations",
            ("generation_id",),
            ("generation_id",),
        ),
        ("character_cards", ("character_id",), ("id",)),
        ("conversations", ("conversation_id",), ("id",)),
    ),
    "character_expression_images": (("character_cards", ("character_id",), ("id",)),),
    "collection_keywords": (
        ("keywords", ("keyword_id",), ("id",)),
        ("keyword_collections", ("collection_id",), ("id",)),
    ),
    "console_auxiliary_attempts": (("conversations", ("conversation_id",), ("id",)),),
    "console_conversation_capture_policy": (
        ("conversations", ("conversation_id",), ("id",)),
    ),
    "console_conversation_context_policy": (
        ("conversations", ("conversation_id",), ("id",)),
    ),
    "console_conversation_library_policy": (
        ("conversations", ("conversation_id",), ("id",)),
    ),
    "console_conversation_memories": (
        (
            "messages",
            ("conversation_id", "captured_leaf_message_id"),
            ("conversation_id", "id"),
        ),
        (
            "messages",
            ("conversation_id", "boundary_message_id"),
            ("conversation_id", "id"),
        ),
        ("conversations", ("conversation_id",), ("id",)),
    ),
    "console_conversation_memory_scopes": (
        (
            "messages",
            ("conversation_id", "selection_anchor_message_id"),
            ("conversation_id", "id"),
        ),
        (
            "console_conversation_memories",
            ("memory_id", "conversation_id"),
            ("id", "conversation_id"),
        ),
        ("conversations", ("conversation_id",), ("id",)),
    ),
    "console_conversation_memory_selections": (
        (
            "console_conversation_memories",
            ("selected_memory_id", "conversation_id"),
            ("id", "conversation_id"),
        ),
        (
            "messages",
            ("conversation_id", "activation_message_id"),
            ("conversation_id", "id"),
        ),
        ("conversations", ("conversation_id",), ("id",)),
    ),
    "console_dispatch_checkpoints": (
        ("conversations", ("conversation_id",), ("id",)),
        ("messages", ("user_message_id",), ("id",)),
        ("messages", ("assistant_message_id",), ("id",)),
    ),
    "console_hook_continuation_receipts": (
        ("messages", ("parent_assistant_message_id",), ("id",)),
        ("conversations", ("conversation_id",), ("id",)),
    ),
    "console_machine_followup_receipts": (
        ("messages", ("parent_assistant_message_id",), ("id",)),
        ("conversations", ("conversation_id",), ("id",)),
    ),
    "console_response_rule_assessments": (
        ("messages", ("message_id",), ("id",)),
        ("conversations", ("conversation_id",), ("id",)),
    ),
    "console_response_rule_bindings": (
        (
            "console_response_rule_revisions",
            ("rule_id", "revision"),
            ("rule_id", "revision"),
        ),
        ("conversations", ("conversation_id",), ("id",)),
    ),
    "console_response_rule_drafts": (
        (
            "console_response_rule_revisions",
            ("rule_id", "revision"),
            ("rule_id", "revision"),
        ),
        ("messages", ("message_id",), ("id",)),
        ("conversations", ("conversation_id",), ("id",)),
    ),
    "console_response_rule_fixtures": (
        (
            "console_response_rule_revisions",
            ("rule_id", "revision"),
            ("rule_id", "revision"),
        ),
        ("messages", ("message_id",), ("id",)),
        ("conversations", ("conversation_id",), ("id",)),
    ),
    "console_response_rule_validations": (
        (
            "console_response_rule_revisions",
            ("rule_id", "revision"),
            ("rule_id", "revision"),
        ),
        ("messages", ("message_id",), ("id",)),
        ("conversations", ("conversation_id",), ("id",)),
    ),
    "console_trace_calls": (
        ("console_trace_request_headers", ("request_header_id",), ("header_id",)),
        ("console_trace_surface_nodes", ("surface_node_id",), ("node_id",)),
        ("console_trace_policies", ("policy_id",), ("policy_id",)),
        ("console_trace_segments", ("segment_id",), ("segment_id",)),
        ("console_trace_owners", ("owner_id",), ("owner_id",)),
    ),
    "console_trace_events": (
        ("console_trace_artifacts", ("artifact_id",), ("artifact_id",)),
        (
            "console_trace_semantic_revisions",
            ("semantic_revision_id",),
            ("revision_id",),
        ),
        ("console_trace_request_headers", ("request_header_id",), ("header_id",)),
        (
            "console_trace_surface_replacements",
            ("surface_replacement_id",),
            ("replacement_id",),
        ),
        ("console_trace_surface_nodes", ("surface_node_id",), ("node_id",)),
        ("console_trace_calls", ("call_id",), ("call_id",)),
        ("console_trace_segments", ("segment_id",), ("segment_id",)),
    ),
    "console_trace_gc_marks": (
        ("console_trace_gc_runs", ("request_id",), ("request_id",)),
    ),
    "console_trace_gc_segment_scopes": (
        ("console_trace_segments", ("segment_id",), ("segment_id",)),
        ("console_trace_gc_runs", ("request_id",), ("request_id",)),
    ),
    "console_trace_header_components": (
        ("console_trace_artifacts", ("artifact_id",), ("artifact_id",)),
        ("console_trace_request_headers", ("header_id",), ("header_id",)),
    ),
    "console_trace_owners": (
        ("console_trace_segments", ("root_segment_id",), ("segment_id",)),
        ("conversations", ("conversation_id",), ("id",)),
    ),
    "console_trace_redaction_spans": (
        ("console_trace_artifacts", ("artifact_id",), ("artifact_id",)),
        (
            "console_trace_semantic_revisions",
            ("semantic_revision_id",),
            ("revision_id",),
        ),
        ("console_trace_policies", ("policy_id",), ("policy_id",)),
    ),
    "console_trace_response_links": (
        ("console_trace_artifacts", ("artifact_id",), ("artifact_id",)),
        (
            "console_trace_semantic_revisions",
            ("semantic_revision_id",),
            ("revision_id",),
        ),
        ("console_trace_calls", ("call_id",), ("call_id",)),
    ),
    "console_trace_revision_bindings": (
        ("console_trace_artifacts", ("artifact_id",), ("artifact_id",)),
        ("console_trace_policies", ("policy_id",), ("policy_id",)),
        ("console_trace_semantic_revisions", ("revision_id",), ("revision_id",)),
    ),
    "console_trace_segments": (
        (
            "console_trace_events",
            ("parent_segment_id", "inherited_through_sequence"),
            ("segment_id", "sequence"),
        ),
        ("console_trace_surface_nodes", ("inherited_surface_head_id",), ("node_id",)),
    ),
    "console_trace_semantic_revisions": (
        ("messages", ("live_message_id",), ("id",)),
        (
            "console_trace_semantic_revisions",
            ("predecessor_revision_id",),
            ("revision_id",),
        ),
    ),
    "console_trace_surface_nodes": (
        ("console_trace_artifacts", ("artifact_id",), ("artifact_id",)),
        (
            "console_trace_semantic_revisions",
            ("semantic_revision_id",),
            ("revision_id",),
        ),
        ("console_trace_surface_nodes", ("predecessor_node_id",), ("node_id",)),
        ("console_trace_segments", ("segment_id",), ("segment_id",)),
    ),
    "console_trace_surface_replacements": (
        (
            "console_trace_surface_nodes",
            ("end_node_id", "end_sequence"),
            ("node_id", "sequence"),
        ),
        (
            "console_trace_surface_nodes",
            ("start_node_id", "start_sequence"),
            ("node_id", "sequence"),
        ),
        ("console_trace_surface_nodes", ("replacement_node_id",), ("node_id",)),
        ("console_trace_surface_nodes", ("predecessor_head_id",), ("node_id",)),
        ("console_trace_segments", ("segment_id",), ("segment_id",)),
    ),
    "conversation_dictionaries": (
        ("chat_dictionaries", ("dictionary_id",), ("id",)),
        ("conversations", ("conversation_id",), ("id",)),
    ),
    "conversation_dictionary_attachments": (
        ("conversations", ("conversation_id",), ("id",)),
    ),
    "conversation_dictionary_unresolved": (
        ("conversations", ("conversation_id",), ("id",)),
    ),
    "conversation_keywords": (
        ("keywords", ("keyword_id",), ("id",)),
        ("conversations", ("conversation_id",), ("id",)),
    ),
    "conversation_world_books": (
        ("world_books", ("world_book_id",), ("id",)),
        ("conversations", ("conversation_id",), ("id",)),
    ),
    "conversations": (
        ("character_cards", ("character_id",), ("id",)),
        ("conversations", ("parent_conversation_id",), ("id",)),
        ("messages", ("forked_from_message_id",), ("id",)),
    ),
    "fleet_progress_messages": (("conversations", ("conversation_id",), ("id",)),),
    "goal_checkpoints": (
        ("goal_runs", ("goal_id",), ("id",)),
        ("automatic_wake_attempts", ("attempt_id",), ("id",)),
    ),
    "goal_evidence": (
        ("automatic_wake_attempts", ("attempt_id",), ("id",)),
        ("goal_runs", ("goal_id",), ("id",)),
    ),
    "goal_iterations": (
        ("agent_runs", ("run_id",), ("id",)),
        ("automatic_wake_attempts", ("attempt_id",), ("id",)),
        ("goal_runs", ("goal_id",), ("id",)),
    ),
    "goal_payload_reservations": (
        ("goal_runs", ("goal_id",), ("id",)),
        ("automatic_wake_attempts", ("attempt_id",), ("id",)),
    ),
    "goal_reports": (
        ("goal_iterations", ("iteration_id",), ("id",)),
        ("goal_runs", ("goal_id",), ("id",)),
    ),
    "goal_runs": (("automatic_work_chains", ("chain_id",), ("id",)),),
    "goal_waits": (("goal_runs", ("goal_id",), ("id",)),),
    "keyword_collections": (("keyword_collections", ("parent_id",), ("id",)),),
    "message_attachments": (("messages", ("message_id",), ("id",)),),
    "message_generation_metadata": (("messages", ("message_id",), ("id",)),),
    "message_trajectory_metadata": (
        ("messages", ("message_id",), ("id",)),
        ("conversations", ("conversation_id",), ("id",)),
    ),
    "messages": (
        ("messages", ("variant_of",), ("id",)),
        ("messages", ("parent_message_id",), ("id",)),
        ("conversations", ("conversation_id",), ("id",)),
    ),
    "note_folder_memberships": (
        ("notes", ("note_id",), ("id",)),
        ("note_folders", ("folder_id",), ("id",)),
    ),
    "note_folders": (("note_folders", ("parent_id",), ("id",)),),
    "note_keywords": (
        ("keywords", ("keyword_id",), ("id",)),
        ("notes", ("note_id",), ("id",)),
    ),
    "note_links": (("notes", ("source_note_id",), ("id",)),),
    "persona_visual_assets": (
        (
            "persona_visual_pack_versions",
            ("pack_id", "pack_version_id"),
            ("pack_id", "id"),
        ),
        ("persona_visual_packs", ("pack_id",), ("id",)),
    ),
    "persona_visual_bindings": (
        (
            "persona_visual_pack_versions",
            ("pack_id", "active_version_id"),
            ("pack_id", "id"),
        ),
        ("persona_visual_packs", ("pack_id",), ("id",)),
    ),
    "persona_visual_pack_versions": (("persona_visual_packs", ("pack_id",), ("id",)),),
    "persona_visual_packs": (
        (
            "persona_visual_pack_versions",
            ("id", "active_version_id"),
            ("pack_id", "id"),
        ),
    ),
    "rag_answer_attempt_payloads": (
        ("rag_citation_traces", ("profile_id", "trace_id"), ("profile_id", "trace_id")),
    ),
    "rag_artifact_owner_leases": (
        ("rag_citation_traces", ("profile_id", "trace_id"), ("profile_id", "trace_id")),
    ),
    "rag_artifact_owner_operations": (
        (
            "rag_artifact_owner_leases",
            (
                "profile_id",
                "artifact_store_id",
                "artifact_id",
                "artifact_revision",
                "trace_id",
            ),
            (
                "profile_id",
                "artifact_store_id",
                "artifact_id",
                "artifact_revision",
                "trace_id",
            ),
        ),
    ),
    "rag_evidence_runs": (
        ("rag_citation_traces", ("profile_id", "trace_id"), ("profile_id", "trace_id")),
    ),
    "rag_legacy_migration_journal": (("conversations", ("conversation_id",), ("id",)),),
    "rag_message_trace_owners": (
        ("rag_citation_traces", ("profile_id", "trace_id"), ("profile_id", "trace_id")),
        ("messages", ("message_id",), ("id",)),
    ),
    "rag_source_observations": (
        (
            "rag_evidence_snapshots",
            ("profile_id", "snapshot_payload_id"),
            ("profile_id", "payload_id"),
        ),
        ("rag_citation_traces", ("profile_id", "trace_id"), ("profile_id", "trace_id")),
    ),
    "rag_trace_evidence_refs": (
        (
            "rag_evidence_snapshots",
            ("profile_id", "snapshot_payload_id"),
            ("profile_id", "payload_id"),
        ),
        (
            "rag_evidence_runs",
            ("profile_id", "trace_id", "run_id"),
            ("profile_id", "trace_id", "run_id"),
        ),
        ("rag_citation_traces", ("profile_id", "trace_id"), ("profile_id", "trace_id")),
    ),
    "transcript_annotations": (("conversations", ("conversation_id",), ("id",)),),
    "visual_identity_assets": (
        ("visual_identity_pack_versions", ("pack_version_id",), ("id",)),
        ("visual_identity_packs", ("pack_id",), ("id",)),
    ),
    "visual_identity_bindings": (
        ("visual_identity_pack_versions", ("active_version_id",), ("id",)),
        ("visual_identity_packs", ("pack_id",), ("id",)),
    ),
    "visual_identity_pack_versions": (
        ("visual_identity_packs", ("pack_id",), ("id",)),
    ),
    "visual_identity_packs": (
        ("visual_identity_pack_versions", ("active_version_id",), ("id",)),
    ),
    "workspace_change_review": (
        ("workspace_records", ("workspace_id",), ("workspace_id",)),
    ),
    "workspace_handoff_audit": (
        ("workspace_records", ("workspace_id",), ("workspace_id",)),
    ),
    "workspace_memberships": (
        ("workspace_records", ("workspace_id",), ("workspace_id",)),
    ),
    "workspace_rag_scopes": (
        ("workspace_records", ("workspace_id",), ("workspace_id",)),
    ),
    "workspace_runtime_bindings": (
        ("workspace_records", ("workspace_id",), ("workspace_id",)),
    ),
    "world_book_entries": (("world_books", ("world_book_id",), ("id",)),),
}



_ROW_FKS["console_trace_child_segments"] = (
    ("console_trace_segments", ("segment_id",), ("segment_id",)),
    ("console_trace_owners", ("owner_id",), ("owner_id",)),
)


def _verify_row(connection, row, values):
    if connection.execute(_ROW_MATCHES[row.table], values).fetchone()[0] != 1:
        raise ValueError("mobile_native_row_changed")


def _prepare_rows(plan, budget):
    """Schedule actual fixed projections against their authenticated native FKs."""
    from .mobile_plan_manifest import _TABLES

    budget.container(len(_TABLES) * 2 + len(plan.rows) * 8)
    specs = {s.table: s for s in _TABLES}
    rows, by_table = [], {}
    for row in plan.rows:
        budget.container(len(row.values) * 2 + 4)
        values = dict(row.values)
        spec = specs[row.table]
        if row.table not in _ROW_INSERTS or row.pending_columns:
            raise ValueError("mobile_native_row_writer_missing")
        if set(values) != set(spec.columns):
            raise ValueError("mobile_native_row_projection_changed")
        index = len(rows)
        rows.append((row, values, False))
        by_table.setdefault(row.table, []).append(index)
    budget.container(len(rows) * 3)
    edges = [set() for _ in rows]
    fk_index = {}

    def target_lookup(target, columns):
        cache_key = (target, columns)
        indexed = fk_index.get(cache_key)
        if indexed is None:
            indexed = {}
            for candidate in by_table.get(target, ()):
                row_values = rows[candidate][1]
                key_tuple = tuple(row_values[column] for column in columns)
                indexed.setdefault(key_tuple, []).append(candidate)
            fk_index[cache_key] = indexed
        return indexed

    for table, indices in by_table.items():
        fks = _ROW_FKS.get(table, ())
        if not fks:
            continue
        resolved_fks = [
            (
                target,
                source_columns,
                specs[target].identity_columns
                if any(column is None for column in columns)
                else columns,
            )
            for target, source_columns, columns in fks
        ]
        for index in indices:
            values = rows[index][1]
            for target, source_columns, columns in resolved_fks:
                budget.container(len(columns) * 2)
                expected = tuple(values[column] for column in source_columns)
                if any(value is None for value in expected):
                    continue
                for candidate in target_lookup(target, columns).get(expected, ()):
                    if candidate != index:
                        budget.container(1)
                        edges[index].add(candidate)
    # A live binding's native INSERT derives witness1 before its exact source
    # revision is restored. Tombstones have no live-row dependency.
    bindings = {
        rows[i][1]["binding_id"]: i
        for i in by_table.get("workspace_runtime_bindings", ())
    }
    budget.container(len(bindings) * 3)
    for index in by_table.get("workspace_binding_authority", ()):
        parent = bindings.get(rows[index][1]["binding_id"])
        if parent is not None:
            edges[index].add(parent)
    # Triggers add order constraints beyond declared foreign keys.
    segments = {
        rows[i][1]["segment_id"]: i for i in by_table.get("console_trace_segments", ())
    }
    owners = {
        rows[i][1]["root_segment_id"]: i
        for i in by_table.get("console_trace_owners", ())
    }
    budget.container(
        len(rows) * 4
        + 2 * len(owners)
        + 2 * len(by_table.get("console_trace_child_segments", ()))
    )
    owner_ids = {rows[i][1]["owner_id"]: i for i in owners.values()}
    child_links = {
        rows[i][1]["segment_id"]: i
        for i in by_table.get("console_trace_child_segments", ())
    }
    fenced = {index: set() for index in owners.values()}
    custody = {}
    calls = {
        rows[i][1]["call_id"]: rows[i][1]
        for i in by_table.get("console_trace_calls", ())
    }
    trace_events_by_seq = {}
    for candidate in by_table.get("console_trace_events", ()):
        ev = rows[candidate][1]
        trace_events_by_seq.setdefault((ev["segment_id"], ev["sequence"]), []).append(
            candidate
        )
    for index, (row, values, _detach) in enumerate(rows):
        if row.table in {
            "console_trace_surface_nodes",
            "console_trace_surface_replacements",
            "console_trace_calls",
            "console_trace_events",
            "console_trace_segments",
            "console_trace_owners",
            "console_trace_response_links",
            "console_trace_child_segments",
        }:
            segment = values.get("segment_id")
            if row.table == "console_trace_owners":
                segment = rows[segments[values["root_segment_id"]]][1][
                    "parent_segment_id"
                ]
            elif row.table == "console_trace_response_links":
                segment = calls[values["call_id"]]["segment_id"]
            if row.table == "console_trace_segments":
                segment = values["parent_segment_id"]
            link = child_links.get(segment)
            if link is not None:
                owner_index = owner_ids.get(rows[link][1]["owner_id"])
                if owner_index is None:
                    raise ValueError("native_child_segment_owner_unproved")
                budget.container(2)
                if link != index:
                    edges[index].add(link)
                segment = rows[owner_index][1]["root_segment_id"]
            seen = set()
            while segment is not None:
                if segment in seen:
                    raise ValueError("mobile_native_trace_lineage_cycle")
                budget.container(2)
                seen.add(segment)
                if segment in owners:
                    owner_index = owners[segment]
                    budget.container(3)
                    edges[index].add(owner_index)
                    fenced[owner_index].add(index)
                    custody[index] = owner_index
                    break
                segment = rows[segments[segment]][1]["parent_segment_id"]
        if row.table == "console_trace_events" and values["sequence"]:
            for candidate in trace_events_by_seq.get(
                (values["segment_id"], values["sequence"] - 1), ()
            ):
                budget.container(1)
                edges[index].add(candidate)
    # Proved original owners replay attached; their final detach is a scheduled
    # native transition, so every guarded child precedes it in this same TX.
    budget.container(len(rows) * 8)
    revisions = {
        rows[i][1]["revision_id"]: rows[i][1]
        for i in by_table.get("console_trace_semantic_revisions", ())
    }
    messages = {rows[i][1]["id"]: rows[i][1] for i in by_table.get("messages", ())}
    conversations = {rows[i][1]["id"]: i for i in by_table.get("conversations", ())}
    attached, detaches = {}, {}
    for index in owners.values():
        row, values, _detach = rows[index]
        if values["attached"]:
            attached[index] = values["conversation_id"]
            continue
        if not fenced[index]:
            continue
        budget.container(len(fenced[index]) * 2)
        witnessed = set()
        for child in fenced[index]:
            child_row, child_values, _ = rows[child]
            if (
                child_row.table == "console_trace_surface_nodes"
                and child_values["semantic_revision_id"] is not None
            ):
                witnessed.add(
                    revisions[child_values["semantic_revision_id"]][
                        "source_conversation_id"
                    ]
                )
            elif (
                child_row.table
                in {"console_trace_calls", "console_trace_child_segments"}
                and child_values["turn_id"] in messages
            ):
                witnessed.add(messages[child_values["turn_id"]]["conversation_id"])
        if len(witnessed) != 1 or next(iter(witnessed)) not in conversations:
            raise ValueError("native_detached_trace_original_owner_unproved")
        conversation = next(iter(witnessed))
        budget.container(len(values) * 2 + len(fenced[index]) + 8)
        initial = dict(values)
        initial.update(conversation_id=conversation, attached=1, detached_at=None)
        rows[index] = (row, initial, False)
        attached[index] = conversation
        edges[index].add(conversations[conversation])
        detaches[index] = len(rows)
        rows.append((row, values, True))
        edges.append(fenced[index] | {index})

    # A conversation's UNIQUE attached slot cannot overlap. Cross-owner native
    # dependencies choose the required order; independent histories may go first.
    for index, detach in detaches.items():
        budget.container(sum(map(len, edges)) + len(edges) * 3)
        pending, seen = list(edges[detach]), set()
        while pending:
            dependency = pending.pop()
            if dependency in seen:
                continue
            seen.add(dependency)
            other = dependency if dependency in attached else custody.get(dependency)
            if (
                other != index
                and other in attached
                and attached[other] == attached[index]
            ):
                if other not in detaches:
                    raise ValueError("mobile_native_row_lifecycle_cycle")
                budget.container(1)
                edges[index].add(detaches[other])
            pending.extend(edges[dependency])
    for index, conversation in attached.items():
        if index not in detaches:
            for other, detach in detaches.items():
                if attached[other] == conversation:
                    budget.container(1)
                    edges[index].add(detach)
    import heapq

    total_edges = sum(map(len, edges))
    budget.container(len(rows) * 5 + len(attached) * 2 + total_edges)
    in_degree = [len(deps) for deps in edges]
    dependents = [[] for _ in rows]
    for index, deps in enumerate(edges):
        for dependency in deps:
            dependents[dependency].append(index)
    ready = [index for index, degree in enumerate(in_degree) if degree == 0]
    heapq.heapify(ready)
    ordered, active, deferred = [], {}, {}
    while ready:
        index = heapq.heappop(ready)
        if index in attached:
            conversation = attached[index]
            if conversation in active:
                deferred.setdefault(conversation, []).append(index)
                continue
            active[conversation] = index
        row, values, detach = rows[index]
        if detach:
            owner_index = owners[values["root_segment_id"]]
            conversation = attached[owner_index]
            del active[conversation]
            waiting = deferred.pop(conversation, None)
            if waiting:
                for waiter in waiting:
                    heapq.heappush(ready, waiter)
        ordered.append(rows[index])
        for dependent in dependents[index]:
            in_degree[dependent] -= 1
            if in_degree[dependent] == 0:
                heapq.heappush(ready, dependent)
    if len(ordered) != len(rows):
        raise ValueError("mobile_native_row_lifecycle_cycle")
    budget.container(len(ordered))
    return tuple(ordered)


def _insert_row(connection, row, values, detach=False):
    """Execute the fixed row's legal insertion, without changing its native clock."""
    if detach:
        if row.table != "console_trace_owners":
            raise ValueError("mobile_native_row_lifecycle_changed")
        updated = connection.execute(
            "UPDATE console_trace_owners SET conversation_id=NULL,attached=0,detached_at=:detached_at WHERE owner_id=:owner_id AND attached=1",
            values,
        )
        if updated.rowcount != 1:
            raise ValueError("mobile_native_row_lifecycle_changed")
    elif row.table == "workspace_binding_authority":
        live = connection.execute(
            "SELECT 1 FROM workspace_runtime_bindings WHERE binding_id=:binding_id",
            values,
        ).fetchone()
        if live is None:
            # The fixed INSERT must fail if any incumbent tombstone exists.
            connection.execute(_ROW_INSERTS[row.table], values)
        else:
            result = connection.execute(
                "UPDATE workspace_binding_authority SET revision=:revision WHERE binding_id=:binding_id AND revision=1",
                values,
            )
            if result.rowcount != 1:
                raise ValueError("mobile_native_binding_witness_changed")
    elif row.table == "workspace_runtime_bindings":
        if (
            connection.execute(
                "SELECT 1 FROM workspace_binding_authority WHERE binding_id=:binding_id",
                values,
            ).fetchone()
            is not None
        ):
            raise ValueError("mobile_native_binding_witness_occupied")
        connection.execute(_ROW_INSERTS[row.table], values)
        witness = connection.execute(
            "SELECT revision FROM workspace_binding_authority WHERE binding_id=:binding_id",
            values,
        ).fetchone()
        if witness is None or type(witness[0]) is not int or witness[0] != 1:
            raise ValueError("mobile_native_binding_witness_changed")
    elif row.table == "conversation_dictionary_attachments":
        saved = connection.execute(
            "SELECT conversation_id,dictionary_id FROM conversation_dictionary_attachments WHERE conversation_id=:conversation_id AND dictionary_id=:dictionary_id",
            values,
        ).fetchone()
        if saved is None or tuple(saved) != (
            values["conversation_id"],
            values["dictionary_id"],
        ):
            raise ValueError("mobile_native_dictionary_derivation_changed")
    elif row.table == "conversation_dictionary_unresolved":
        saved = connection.execute(
            "SELECT conversation_id FROM conversation_dictionary_unresolved WHERE conversation_id=:conversation_id",
            values,
        ).fetchone()
        if saved is None or saved[0] != values["conversation_id"]:
            raise ValueError("mobile_native_dictionary_derivation_changed")
    elif row.table == "agent_runs":
        connection.execute(
            "INSERT INTO agent_runs (id,conversation_id,parent_run_id,agent_kind,task,status,steps,result,budget,created_at,updated_at,assistant_message_id,agent_definition,definition_fingerprint,wake_delivered_at,resumed_from_run_id,spawn_event_id,budget_tokens,resolved_provider,resolved_model,resolved_base_url,resolved_params_json,fallback_targets_json,active_fallback_index,work_chain_id) VALUES (:id,:conversation_id,:parent_run_id,:agent_kind,:task,'running',:steps,NULL,:budget,:created_at,:created_at,:assistant_message_id,:agent_definition,:definition_fingerprint,NULL,:resumed_from_run_id,:spawn_event_id,NULL,:resolved_provider,:resolved_model,:resolved_base_url,:resolved_params_json,:fallback_targets_json,:active_fallback_index,:work_chain_id)",
            values,
        )
        connection.execute(
            "UPDATE agent_runs SET status=:status,result=:result,updated_at=:updated_at,wake_delivered_at=:wake_delivered_at,budget_tokens=:budget_tokens WHERE id=:id AND status='running'",
            values,
        )
    elif row.table == "console_trace_calls":
        _insert_call(connection, values)
    else:
        connection.execute(_ROW_INSERTS[row.table], values)


def _insert_call(connection, values):
    """Replay reservation and observed transitions with their exact stored clocks."""
    connection.execute(
        "INSERT INTO console_trace_calls (call_id,owner_id,segment_id,turn_id,run_id,call_sequence,idempotency_key,policy_id,state,created_at,reservation_provenance,import_reason_code) VALUES (:call_id,:owner_id,:segment_id,:turn_id,:run_id,:call_sequence,:idempotency_key,:policy_id,'reserved',:created_at,:reservation_provenance,:import_reason_code)",
        values,
    )
    state = values["state"]
    if state not in {"reserved", "not_dispatched"}:
        connection.execute(
            "UPDATE console_trace_calls SET state='dispatch_started',surface_node_id=:surface_node_id,request_header_id=:request_header_id,provider_name=:provider_name,model_name=:model_name,route_identity=:route_identity,dispatch_started_at=:dispatch_started_at WHERE call_id=:call_id",
            values,
        )
        if values["response_started_at"] is not None:
            connection.execute(
                "UPDATE console_trace_calls SET state='response_started',response_started_at=:response_started_at WHERE call_id=:call_id",
                values,
            )
    connection.execute(
        "UPDATE console_trace_calls SET state=:state,surface_node_id=:surface_node_id,request_header_id=:request_header_id,provider_name=:provider_name,model_name=:model_name,route_identity=:route_identity,dispatch_started_at=:dispatch_started_at,response_started_at=:response_started_at,settled_at=:settled_at,provider_inactive_at=:provider_inactive_at,outcome=:outcome,usage_json=:usage_json,integrity_state=:integrity_state,omission_reason_code=:omission_reason_code WHERE call_id=:call_id",
        values,
    )


def _advance_snapshot_allocator(connection, allocator):
    """Reserve pruned locators without manufacturing snapshot history."""
    if not connection.in_transaction:
        raise ValueError("mobile_snapshot_owner_transaction_required")
    frontier = allocator.required_frontier
    if type(frontier) is not int or not 0 <= frontier < 2**63 - 1:
        raise ValueError("mobile_snapshot_allocator_exhausted")
    current = connection.execute(
        "SELECT seq FROM sqlite_sequence WHERE name='change_snapshots'"
    ).fetchone()
    if current is None:
        connection.execute(
            "INSERT INTO sqlite_sequence(name,seq) VALUES ('change_snapshots',?)",
            (frontier,),
        )
    elif current[0] < frontier:
        connection.execute(
            "UPDATE sqlite_sequence SET seq=? WHERE name='change_snapshots'",
            (frontier,),
        )
