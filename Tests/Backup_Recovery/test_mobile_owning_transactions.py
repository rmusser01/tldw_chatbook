"""Real populated native owner commits, never caller-provided plan authority."""

import json
from contextlib import contextmanager
from threading import Event

import pytest

from Tests.Backup_Recovery.test_mobile_native_operation import captured_operation


def _small_native_seed(
    stores,
    *,
    legacy,
    artifact_root=None,
    source_case=None,
    note_root=None,
    native_seed=None,
    legacy_chat_version=81,
    legacy_workspace_version=8,
    legacy_runs_version=25,
):
    from tldw_chatbook.Chat.console_execution_owner import ConsoleExecutionOwner
    from tldw_chatbook.Chat.console_trace_models import (
        FrozenTracePolicy,
        SemanticRevisionRef,
        TraceCallState,
        TraceContentRef,
        new_opaque_id,
    )
    from tldw_chatbook.Chat.console_trace_repository import ConsoleTraceRepository
    from tldw_chatbook.DB.AgentRuns_DB import AgentRunsDB
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
    from tldw_chatbook.DB.Workspace_DB import WorkspaceDB
    from tldw_chatbook.Workspaces.registry_service import LocalWorkspaceRegistryService

    for path in stores.paths:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    chat = CharactersRAGDB(stores.chat_path, "native-writer-test")
    workspace = WorkspaceDB(stores.workspace_path, "native-writer-test")
    lease = ConsoleExecutionOwner.acquire(stores.run_path)
    runs = AgentRunsDB(stores.run_path, "native-writer-test", execution_owner=lease)
    try:
        registry = LocalWorkspaceRegistryService(workspace)
        registry.ensure_default_workspace()
        named = registry.create_workspace(
            workspace_id="same-workspace",
            name="Imported project" if legacy else "Current project",
            assistant_defaults=None,
        )
        if legacy and source_case != "personas_notes":
            assert chat.update_character_card(
                1,
                {"name": "Imported assistant"},
                expected_version=chat.get_character_card_by_id(1)["version"],
            )
        with chat.transaction() as cursor:
            cursor.execute(
                "INSERT INTO chat_dictionaries(name,content,entries_json) VALUES (?,?,?)",
                (
                    "Imported words" if legacy else "Current words",
                    "Exact dictionary body",
                    "[]",
                ),
            )
            dictionary_id = cursor.lastrowid
        conversation = chat.add_conversation(
            {
                "id": "shared-chat",
                "title": "Retained title",
                "metadata": json.dumps({"active_dictionaries": [dictionary_id]}),
            }
        )
        registry.link_membership(
            named.workspace_id, item_type="conversation", item_id=conversation
        )
        message = chat.add_message(
            {
                "conversation_id": conversation,
                "sender": "User",
                "role": "user",
                "content": "Exact retained body Ω",
            }
        )
        turn = chat.add_message(
            {
                "conversation_id": conversation,
                "sender": "assistant" if source_case == "passive" else "AI",
                "role": "assistant",
                "content": "Exact terminal result",
                **(
                    {"parent_message_id": message}
                    if source_case == "history_consumers"
                    else {}
                ),
            }
        )
        run = runs.create_run(
            conversation_id=conversation,
            agent_kind="primary",
            assistant_message_id=turn,
        )
        runs.set_status(run, "done", result="Exact terminal result")
        trace = ConsoleTraceRepository()
        with chat.transaction(immediate=True) as cursor:
            segment = trace.create_segment(cursor)
            owner = trace.attach_owner(
                cursor, conversation_id=conversation, root_segment_id=segment.segment_id
            )
            artifact = trace.store_sanitized_artifact(
                cursor,
                sanitized_bytes=(
                    b'{"role":"user","content":"Exact retained body"}'
                    if source_case == "history_consumers"
                    else b'"same bytes"'
                ),
                media_type="application/json",
                normalization_version="test-v1",
            )
            surface = trace.append_surface_node(
                cursor,
                segment_id=segment.segment_id,
                sequence=0,
                predecessor_node_id=None,
                component_kind="message"
                if source_case == "history_consumers"
                else "native_message",
                reference=TraceContentRef(
                    artifact.artifact_id,
                    "message"
                    if source_case == "history_consumers"
                    else "native_message",
                ),
            )
            policy = trace.ensure_policy(
                cursor, FrozenTracePolicy(new_opaque_id(), "test-v1", False, None)
            )
            call = trace.reserve_call(
                cursor,
                owner_id=owner.owner_id,
                segment_id=segment.segment_id,
                turn_id=message if source_case == "history_consumers" else turn,
                run_id=run,
                call_sequence=0,
                idempotency_key="legacy-call" if legacy else "canonical-call",
                policy_id=policy.policy_id,
            )
            if source_case == "history_consumers":
                header = trace.create_or_reuse_request_header(
                    cursor,
                    provider_name="openai",
                    model_name="native-fixture",
                    route_identity="fresh",
                    endpoint_identity="https://example.invalid/v1",
                    generation_parameters={},
                    adapter_defaults={},
                    response_format={},
                    reasoning_controls={},
                    components=(),
                )
                trace.bind_call(
                    cursor,
                    call_id=call.call_id,
                    surface_node_id=surface.node_id,
                    request_header_id=header.header_id,
                    provider_name="openai",
                    model_name="native-fixture",
                    route_identity="fresh",
                )
                for state in (
                    TraceCallState.DISPATCH_STARTED,
                    TraceCallState.RESPONSE_STARTED,
                    TraceCallState.COMPLETE,
                ):
                    trace.advance_call_state(
                        cursor,
                        call_id=call.call_id,
                        target=state,
                        occurred_at="2026-10-27T00:00:00Z",
                        integrity_state="complete",
                    )
                revision = cursor.execute(
                    "SELECT revision_id FROM console_trace_semantic_revisions WHERE live_message_id=?",
                    (turn,),
                ).fetchone()[0]
                trace.store_response_link(
                    cursor, call_id=call.call_id, response=SemanticRevisionRef(revision)
                )
                trace.append_event(
                    cursor,
                    segment_id=segment.segment_id,
                    sequence=0,
                    event_type="call_boundary",
                    call_id=call.call_id,
                )
            else:
                trace.advance_call_state(
                    cursor,
                    call_id=call.call_id,
                    target=TraceCallState.NOT_DISPATCHED,
                    occurred_at=cursor.execute(
                        "SELECT created_at FROM console_trace_calls WHERE call_id=?",
                        (call.call_id,),
                    ).fetchone()[0],
                )
        result = {
            "conversation": conversation,
            "message": message,
            "run": run,
            "artifact": artifact.artifact_id,
            "owner": owner.owner_id,
        }
        if legacy and source_case == "workspace_cold_commit":
            from tldw_chatbook.Workspaces.models import WorkspaceRuntimeBinding

            root = stores.run_path.parent.parent / "tool_sandbox"
            registry.save_runtime_binding(
                WorkspaceRuntimeBinding(
                    binding_id="cold-workspace-binding",
                    workspace_id=named.workspace_id,
                    binding_kind="local-filesystem",
                    label="Cold Workspace fixture",
                    locator=str(root),
                    status="ready",
                    metadata={
                        "allow_write": True,
                        "exclusions": [
                            {
                                "path": "private",
                                "kind": "directory",
                                "added_at": "2026-10-25",
                            }
                        ],
                    },
                )
            )
        if source_case == "personas_notes" or (
            legacy and source_case == "linked_note_capture"
        ):
            import hashlib
            from pathlib import Path

            # Historical fixture metadata is created while this real current
            # owner is live, before the source's deliberate downgrade/retirement.
            if source_case == "linked_note_capture" and note_root is None:
                raise ValueError("explicit_external_note_fixture_required")
            folder = (
                Path(note_root)
                if note_root is not None
                else stores.chat_path.parent.parent / "operator-note-files"
            )
            folder.mkdir(mode=0o700)
            path = folder / "retained.md"
            body = "Historical note body Ω"
            path.write_text(body, encoding="utf-8")
            digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
            note_id = chat.add_note("Legacy note" if legacy else "Canonical note", body)
            with chat.transaction() as cursor:
                cursor.execute(
                    "UPDATE notes SET file_path_on_disk=?,relative_file_path_on_disk=?,sync_root_folder=?,last_synced_disk_file_hash=?,last_synced_disk_file_mtime=?,is_externally_synced=1,sync_strategy='manual',file_extension='.md' WHERE id=?",
                    (
                        str(path),
                        path.name,
                        str(folder),
                        digest,
                        path.stat().st_mtime,
                        note_id,
                    ),
                )
            result["operator_note"] = {
                "id": note_id,
                "path": str(path),
                "root": str(folder),
                "sha256": digest,
                "version": chat.get_note_by_id(note_id)["version"],
            }
        if source_case in {"consumers", "consumers_privacy"}:
            from tldw_chatbook.Agents.agent_models import AgentDefinition

            result["definition"] = runs.create_agent_definition(
                AgentDefinition(
                    name="imported-definition" if legacy else "current-definition",
                    instructions="Retained instructions",
                    provider="openai",
                    model="fixture-primary",
                    params=(("temperature", 0.25),),
                    fallback_models=(("anthropic", "fixture-fallback"),),
                )
            )
            if legacy:
                from Tests.Agents.test_goal_models import request
                from tldw_chatbook.Workspaces.models import WorkspaceRuntimeBinding

                root = stores.run_path.parent.parent / "tool_sandbox"
                root.mkdir(mode=0o700, parents=True, exist_ok=True)
                registry.save_runtime_binding(
                    WorkspaceRuntimeBinding(
                        binding_id="binding",
                        workspace_id=named.workspace_id,
                        binding_kind="local-filesystem",
                        label="Goal project",
                        locator=str(root),
                        status="ready",
                        metadata={"allow_write": True},
                    )
                )
                launch = request(root=str(root))
                launch = launch.model_copy(
                    update={
                        "binding": launch.binding.model_copy(
                            update={"workspace_id": named.workspace_id}
                        )
                    }
                )
                goal = runs.goal_runs.create(launch, launch_id="native-imported-goal")
                if source_case == "consumers_privacy":
                    goal = runs.goal_runs.set_provisioning(goal, status="ready")
                    reservation = runs.automatic_work.reserve(
                        goal.chain_id,
                        reservation_id="native-historical-uncertain",
                        owner_id="fixture-owner",
                        kind="tokens",
                        amount=1,
                    )
                    runs.automatic_work.commit(reservation.id, owner_id="fixture-owner")
                    runs.automatic_work.settle(
                        reservation.id, owner_id="fixture-owner", actual_amount=None
                    )
                goal = runs.goal_runs.control(goal.id)
                chat.add_conversation(
                    {
                        "id": goal.conversation_id,
                        "title": "Retained goal",
                        "workspace_id": named.workspace_id,
                    }
                )
                result["goal"] = goal.id
                result["chain"] = goal.chain_id
                result["note"] = runs.add_change_note(
                    run_id=run,
                    root=str(root),
                    path="file.py",
                    hunk_index=0,
                    hunk_header="@@ -1 +1 @@",
                    hunk_excerpt="Retained self-contained excerpt",
                    note="Pending historical annotation",
                    snapshot_id=42,
                )
        if legacy and source_case == "passive":
            from Tests.Chat.test_console_dispatch_recovery import _acceptance, _insert
            from tldw_chatbook.Agents.fleet_messages import (
                MessageIdentity,
                MessageStore,
            )
            from tldw_chatbook.Chat.console_dispatch_repository import (
                ConsoleDispatchRepository,
            )
            from tldw_chatbook.DB.fleet_progress_repository import (
                FleetProgressRepository,
            )

            with chat.transaction() as cursor:
                cursor.execute(
                    "INSERT INTO console_conversation_library_policy (conversation_id,auto_retrieve_on_send,assistant_library_access,policy_revision,updated_at) VALUES (?,0,0,1,CURRENT_TIMESTAMP)",
                    (conversation,),
                )
            from dataclasses import replace

            from tldw_chatbook.Agents.hooks_v2.continuations import ContinuationReceipt
            from tldw_chatbook.Chat.response_rules.corrections import (
                MachineFollowupReceipt,
            )

            acceptance = replace(
                _acceptance(
                    conversation, origin="queued", queue_entry_id="historical-queue"
                ),
                parent_message_id=turn,
                continuation_receipt=ContinuationReceipt(
                    "historical-turn", "historical-stop", turn, "historical-chain", 1
                ),
                machine_followup_receipt=MachineFollowupReceipt(
                    "historical-operation",
                    "historical-turn",
                    "historical-settlement",
                    turn,
                    "historical-chain",
                    1,
                    1,
                    ("native", "hook"),
                    chat.get_message_by_id(turn)["version"],
                ),
            )
            checkpoint = _insert(chat, ConsoleDispatchRepository(chat), acceptance)
            child = runs.create_run(
                conversation_id=conversation, agent_kind="subagent", parent_run_id=run
            )
            runs.set_status(child, "done", result="Historical fleet report")
            messenger = MessageStore()
            repository = FleetProgressRepository(chat)
            inbox = messenger.open_inbox(
                "historical-console",
                repository=repository,
                saved_conversation_id=conversation,
                messages=repository.load(conversation),
            )
            try:
                fleet_id = inbox.sender(
                    MessageIdentity("historical-handle", child, run, None, "reader")
                ).send("Historical fleet report")
            finally:
                messenger.close()
            result.update(
                dispatch=checkpoint.assistant_message_id,
                dispatch_user=checkpoint.user_message_id,
                fleet=fleet_id,
            )
        if legacy and source_case in {"physical_snapshot", "physical_worktree"}:
            from tldw_chatbook.Workspaces.models import WorkspaceRuntimeBinding

            # External native project: arbitrary project/Git files are not the
            # installed sandbox's owned run-log/script-output children.
            root = stores.run_path.parents[3] / "external-native-project"
            root.mkdir(mode=0o700, parents=True, exist_ok=True)
            (root / "retained.txt").write_text("original native project bytes")
            if source_case == "physical_snapshot":
                from tldw_chatbook.Workspaces.change_tracking import ShadowRepoService

                service = ShadowRepoService(
                    data_dir=stores.run_path.parents[3] / "external-shadow"
                )
                native_repo = service.repo_for_root(root)
                baseline = native_repo.snapshot("baseline")
                (root / "retained.txt").write_text("changed native project bytes")
                end = native_repo.snapshot("end")
                assert native_repo.has_snapshot(baseline) and native_repo.has_snapshot(
                    end
                )
                runs.record_change_snapshot(
                    run_id=run,
                    root=str(root),
                    baseline_sha=baseline,
                    end_sha=end,
                    files_changed=1,
                )
                result["physical_root"] = root
            else:
                from Tests.Agents.test_agent_worktree_confirmed_recovery import git
                from tldw_chatbook.Agents import agent_worktree
                from tldw_chatbook.DB.agent_worktrees import AgentWorktreeRepository
                from tldw_chatbook.Workspaces.file_inspector import _binding_fingerprint

                git(root, "init", "-b", "main")
                git(root, "config", "user.name", "Native fixture")
                git(root, "config", "user.email", "native@example.invalid")
                git(root, "add", "retained.txt")
                git(root, "commit", "-m", "native fixture")
                child_run = runs.create_run(
                    conversation_id=conversation,
                    agent_kind="subagent",
                    parent_run_id=run,
                )
                with pytest.MonkeyPatch.context() as isolated:
                    isolated.setattr(
                        agent_worktree,
                        "_worktrees_base",
                        lambda: stores.run_path.parents[3] / "external-native-children",
                    )
                    child = agent_worktree.create_agent_worktree(root, child_run)
                assert isinstance(child, agent_worktree.AgentWorktree)
                binding = WorkspaceRuntimeBinding(
                    binding_id="worktree-binding",
                    workspace_id=named.workspace_id,
                    binding_kind="local-filesystem",
                    label="Native project",
                    locator=str(root),
                    status="ready",
                    metadata={"allow_write": True},
                )
                registry.save_runtime_binding(binding)
                common, common_identity = agent_worktree._git_common_directory_identity(
                    root
                )
                repository = AgentWorktreeRepository(runs)
                repository.record_created(
                    run_id=child_run,
                    workspace_id=named.workspace_id,
                    binding_id=binding.binding_id,
                    locator_fingerprint=_binding_fingerprint(binding),
                    repo_root=str(root),
                    repo_identity=agent_worktree._worktree_root_identity(root),
                    git_common_dir=str(common),
                    git_common_identity=common_identity,
                    child_path=str(child.worktree_path),
                    child_identity=agent_worktree._worktree_root_identity(
                        child.worktree_path
                    ),
                    branch=child.branch,
                    base_sha=child.base_sha,
                    execution_id="native-execution",
                )
                repository.mark_writer_finished(
                    child_run, "native-execution", cleanup_proven=True
                )
                runs.set_status(child_run, "done", result="Native child retained")
                result["physical_root"] = child.worktree_path
        if legacy and source_case == "failed_snapshot":
            root = stores.run_path.parent.parent / "tool_sandbox"
            root.mkdir(mode=0o700, parents=True, exist_ok=True)
            runs.record_change_snapshot(
                run_id=run,
                root=str(root),
                baseline_sha="a" * 40,
                end_sha="b" * 40,
                files_changed=2,
                adds=3,
                dels=1,
                tracking_error="Native tracking failed after initial snapshot",
                untracked_oversize=1,
                nested_repos=("nested",),
                kind="turn",
            )
            with runs.connection() as connection:
                result["snapshot"] = dict(
                    connection.execute(
                        "SELECT * FROM change_snapshots WHERE run_id=?", (run,)
                    ).fetchone()
                )
        if legacy and source_case in {"history", "history_consumers"}:
            from tldw_chatbook.Agents.run_log import RunLogWriter

            root = stores.run_path.parent.parent / "tool_sandbox"
            root.mkdir(mode=0o700, parents=True, exist_ok=True)
            writer = RunLogWriter(
                root=root,
                dir_name=".agent-runs",
                segment_bytes=65536,
                max_record_bytes=32768,
            )
            writer.bind(run)
            try:
                assert (
                    writer.append(
                        run_id=run,
                        kind="primary",
                        type="model",
                        content="Original native frame Ω",
                    )
                    is not None
                )
            finally:
                writer.close()
            result["log_dir"] = writer.log_dir
        if legacy and source_case in {
            "detached",
            "detached_original",
            "detached_current",
            "detached_twice",
            "empty_detached",
        }:
            deleted_conversation = chat.add_conversation(
                {"title": "Native detached trace"}
            )
            with chat.transaction() as cursor:
                detached_segment = trace.create_segment(cursor)
                detached_owner = trace.attach_owner(
                    cursor,
                    conversation_id=deleted_conversation,
                    root_segment_id=detached_segment.segment_id,
                )
                if source_case != "empty_detached":
                    trace.append_surface_node(
                        cursor,
                        segment_id=detached_segment.segment_id,
                        sequence=0,
                        predecessor_node_id=None,
                        component_kind="native_message",
                        reference=TraceContentRef(
                            artifact.artifact_id, "native_message"
                        ),
                    )
                if source_case not in {"detached", "empty_detached"}:
                    revision = trace.ensure_semantic_revision(
                        cursor,
                        source_conversation_id=deleted_conversation,
                        source_message_id="historical-detached-message",
                        revision_sequence=0,
                        normalized_role="user",
                        content_kind="text",
                        creation_reason="message_create",
                        live_locator_retired_at="2026-10-27T00:00:00Z",
                    )
                    trace.append_surface_node(
                        cursor,
                        segment_id=detached_segment.segment_id,
                        sequence=1,
                        predecessor_node_id=cursor.execute(
                            "SELECT node_id FROM console_trace_surface_nodes WHERE segment_id=?",
                            (detached_segment.segment_id,),
                        ).fetchone()[0],
                        component_kind="native_message",
                        reference=SemanticRevisionRef(revision.revision_id),
                    )
                trace.detach_owner(
                    cursor,
                    owner_id=detached_owner.owner_id,
                    detached_at="2026-10-27T01:00:00Z",
                )
                if source_case == "detached":
                    cursor.execute(
                        "DELETE FROM conversations WHERE id=?", (deleted_conversation,)
                    )
                elif source_case in {"detached_current", "detached_twice"}:
                    current_segment = trace.create_segment(cursor)
                    current_owner = trace.attach_owner(
                        cursor,
                        conversation_id=deleted_conversation,
                        root_segment_id=current_segment.segment_id,
                    )
                    trace.append_surface_node(
                        cursor,
                        segment_id=current_segment.segment_id,
                        sequence=0,
                        predecessor_node_id=None,
                        component_kind="native_message",
                        reference=SemanticRevisionRef(revision.revision_id),
                    )
                    if source_case == "detached_twice":
                        trace.detach_owner(
                            cursor,
                            owner_id=current_owner.owner_id,
                            detached_at="2026-10-27T02:00:00Z",
                        )
                        final_segment = trace.create_segment(cursor)
                        trace.attach_owner(
                            cursor,
                            conversation_id=deleted_conversation,
                            root_segment_id=final_segment.segment_id,
                        )
                        trace.append_surface_node(
                            cursor,
                            segment_id=final_segment.segment_id,
                            sequence=0,
                            predecessor_node_id=None,
                            component_kind="native_message",
                            reference=SemanticRevisionRef(revision.revision_id),
                        )
            result["blocked_identity"] = detached_owner.owner_id
        if legacy and source_case == "promoted":
            from dataclasses import replace

            from Tests.Chat.test_console_voice_trace_repository import (
                _completed_pair,
                _post_dispatch_import,
                _seal_post_dispatch_import,
            )

            voice_conversation, voice_user, voice_assistant = _completed_pair(chat)
            voice_run = runs.create_run(
                conversation_id=voice_conversation,
                agent_kind="primary",
                assistant_message_id=voice_assistant,
            )
            runs.set_status(
                voice_run, "done", result="Exact native promoted voice result"
            )
            request = _post_dispatch_import(
                chat,
                conversation_id=voice_conversation,
                user_message_id=voice_user,
                assistant_message_id=voice_assistant,
                call_count=1,
            )
            request = _seal_post_dispatch_import(replace(request, run_id=voice_run))
            trace.import_post_dispatch_trace(chat, request)
            result["blocked_identity"] = request.calls[0].call_id
        if legacy and source_case == "history_consumers":
            from tldw_chatbook.Chat.console_trace_native_reader import (
                ConsoleTraceNativeReader,
            )

            result["trace_original"] = ConsoleTraceNativeReader(chat).read_calls(turn)
            assert (
                len(result["trace_original"]) == 1
                and result["trace_original"][0].verified
            )
            result["turn"] = turn
        if native_seed is not None:
            native_seed(chat, workspace, runs, registry, result, legacy)
        return result
    finally:
        runs.close()
        workspace.close()
        chat.close_connection()
        lease.close()
        if legacy:
            from Tests.Backup_Recovery.mobile_consolidation_fixture import (
                _reconstruct_legacy_stores,
            )

            _reconstruct_legacy_stores(
                stores,
                legacy_chat_version=legacy_chat_version,
                legacy_workspace_version=legacy_workspace_version,
                legacy_runs_version=legacy_runs_version,
            )


@contextmanager
def _native_terminal_interruption(monkeypatch):
    """Keep original private recovery proofs before terminal publication."""
    from tldw_chatbook.Backup_Recovery import mobile_journal_frame

    def interrupted(*args, **kwargs):
        raise OSError("injected before terminal journal entry")

    with monkeypatch.context() as fault:
        fault.setattr(mobile_journal_frame, "_locked_mobile", interrupted)
        with pytest.raises(OSError, match="injected before terminal journal entry"):
            yield


@contextmanager
def _ordinary_imported_owner(stores, owner_id):
    """Open the actual produced stores only after all maintenance has retired."""
    from tldw_chatbook.Chat.console_execution_owner import ConsoleExecutionOwner
    from tldw_chatbook.DB.AgentRuns_DB import AgentRunsDB
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
    from tldw_chatbook.DB.Workspace_DB import WorkspaceDB

    if owner_id == "db.agent_runs":
        with ConsoleExecutionOwner.acquire(stores.run_path) as lease:
            owner = AgentRunsDB(
                stores.run_path, "ordinary-import-consumer", execution_owner=lease
            )
            try:
                yield owner
            finally:
                owner.close()
    elif owner_id == "db.chachanotes.primary":
        owner = CharactersRAGDB(stores.chat_path, "ordinary-import-consumer")
        try:
            yield owner
        finally:
            owner.close_connection()
    elif owner_id == "db.workspaces":
        owner = WorkspaceDB(stores.workspace_path, "ordinary-import-consumer")
        try:
            yield owner
        finally:
            owner.close()
    else:
        raise AssertionError(owner_id)


def test_populated_same_operation_commits_three_real_owner_receipts(
    tmp_path, monkeypatch
):
    from Tests.Backup_Recovery import mobile_consolidation_fixture

    seeded = {}

    def seed(stores, **kwargs):
        result = _small_native_seed(stores, **kwargs)
        seeded["legacy" if kwargs["legacy"] else "canonical"] = result
        return result

    monkeypatch.setattr(mobile_consolidation_fixture, "_seed", seed)
    with captured_operation(tmp_path, monkeypatch) as captured:
        stores = captured.preview.destination
        operation = captured.journal.operation_id
        fingerprint = captured.preview.source_fingerprint
        captured.consolidate(password=b"test-private-mobile-rollback", cancel=Event())
    for owner_id, batch in (
        ("db.chachanotes.primary", "chat"),
        ("db.workspaces", "workspaces"),
        ("db.agent_runs", "runs"),
    ):
        with (
            _ordinary_imported_owner(stores, owner_id) as owner,
            owner.transaction() as connection,
        ):
            receipts = connection.execute(
                "SELECT source_fingerprint,batch_key FROM mobile_consolidation_batches WHERE operation_id=? AND batch_key=?",
                (operation, batch),
            ).fetchall()
            assert [tuple(row) for row in receipts] == [(fingerprint, batch)]
            if batch == "chat":
                assert (
                    connection.execute(
                        "SELECT count(*) FROM conversations WHERE title='Retained title'"
                    ).fetchone()[0]
                    == 2
                )
                artifacts = connection.execute(
                    "SELECT artifact_id FROM console_trace_artifacts WHERE sanitized_bytes=?",
                    (b'"same bytes"',),
                ).fetchall()
                assert len(artifacts) == 2
            if batch == "runs":
                rows = connection.execute(
                    "SELECT id,status,result,wake_delivered_at FROM agent_runs ORDER BY id"
                ).fetchall()
                assert len(rows) == 2
                assert all(
                    tuple(row)[1:] == ("done", "Exact terminal result", None)
                    for row in rows
                )
                holds = connection.execute(
                    "SELECT authority_kind,authority_id FROM mobile_import_authority_holds"
                ).fetchall()
                assert len(holds) == 1 and holds[0][0] == "run"
                assert holds[0][1] != seeded["canonical"]["run"]


def test_fixed_schedule_preserves_native_owner_before_trace_nodes(
    tmp_path, monkeypatch
):
    from Tests.Backup_Recovery import mobile_consolidation_fixture
    from tldw_chatbook.Backup_Recovery.mobile_native_rows import _prepare_rows
    from tldw_chatbook.Backup_Recovery.mobile_runs_preflight import _plan_runs
    from tldw_chatbook.Chat.console_trace_read_budget import _TraceReadBudget

    monkeypatch.setattr(mobile_consolidation_fixture, "_seed", _small_native_seed)
    with captured_operation(tmp_path, monkeypatch) as captured:  # noqa: SIM117 -- Keep the explicit native resource/fault lifetime boundary.
        with captured.sqlite_reads(
            password=b"test-private-mobile-rollback", cancel=Event()
        ) as reads:
            budget = _TraceReadBudget()
            plan = _plan_runs(reads, _read_budget=budget)
            assert not plan.blockers
            ordered = _prepare_rows(plan, budget)
            names = [row.table for row, values, _detach in ordered]
            assert len(ordered) == len(plan.rows)
            assert names.index("conversations") < names.index("messages")
            assert names.index("console_trace_segments") < names.index(
                "console_trace_owners"
            )
            assert names.index("console_trace_owners") < names.index(
                "console_trace_surface_nodes"
            )
            assert names.index("console_trace_artifacts") < names.index(
                "console_trace_surface_nodes"
            )
            assert all(
                tuple(values.items()) == row.values for row, values, _detach in ordered
            )


def test_fixed_rows_preserve_native_reserved_artifact_ids_and_clocks(
    tmp_path, monkeypatch
):
    import pytest

    from Tests.Backup_Recovery import mobile_consolidation_fixture
    from tldw_chatbook.Backup_Recovery.mobile_native_rows import (
        _insert_row,
        _prepare_rows,
    )
    from tldw_chatbook.Backup_Recovery.mobile_plan_manifest import _TABLES
    from tldw_chatbook.Backup_Recovery.mobile_runs_preflight import _plan_runs
    from tldw_chatbook.Chat.console_trace_read_budget import _TraceReadBudget

    class RollbackProbe(Exception):
        pass

    monkeypatch.setattr(mobile_consolidation_fixture, "_seed", _small_native_seed)
    with captured_operation(tmp_path, monkeypatch) as captured:
        with captured.sqlite_reads(
            password=b"test-private-mobile-rollback", cancel=Event()
        ) as reads:
            budget = _TraceReadBudget()
            plan = _plan_runs(reads, _read_budget=budget)
            assert not plan.blockers
            ordered = _prepare_rows(plan, budget)
            from tldw_chatbook.Backup_Recovery.mobile_native_receipts import (
                _encode_receipts,
                _receipt_children,
            )
            from tldw_chatbook.DB.console_command_history import (
                _prepare_command_history,
            )

            commands = tuple(
                row
                for row in plan.operational_history
                if row.table == "console_command_receipts"
            )
            passive = _prepare_command_history(
                captured.journal.operation_id,
                captured.preview.source_fingerprint,
                commands,
                budget,
            )
            encoded = _encode_receipts(
                plan,
                reads.versions,
                _receipt_children(plan, budget, reads=reads),
                len(commands),
                budget,
            )
            assert set(encoded) == {"chat", "workspaces", "runs"}
            assert len(passive) == 1
            assert not any(
                "Exact retained body" in raw
                for entries in encoded.values()
                for _, raw in entries
            )
        specs = {spec.table: spec for spec in _TABLES}
        for family, owner_id in (
            ("chat", "db.chachanotes.primary"),
            ("workspaces", "db.workspaces"),
            ("runs", "db.agent_runs"),
        ):
            with captured.owner(owner_id) as owner:
                with pytest.raises(RollbackProbe), owner.transaction() as connection:
                    for row, values, _detach in ordered:
                        spec = specs[row.table]
                        if spec.family != family:
                            continue
                        _insert_row(connection, row, values)
                        predicate = " AND ".join(
                            f"{column}=?" for column in spec.identity_columns
                        )
                        projection = ",".join(
                            f"CASE WHEN 1 THEN {column} END" for column in spec.columns
                        )
                        saved = connection.execute(
                            f"SELECT {projection} FROM {spec.table} WHERE {predicate}",
                            tuple(values[column] for column in spec.identity_columns),
                        ).fetchone()
                        assert tuple(saved) == tuple(
                            values[column] for column in spec.columns
                        ), row.table
                    if family == "chat":
                        assert (
                            connection.execute(
                                "SELECT count(DISTINCT artifact_id) FROM console_trace_artifacts WHERE sanitized_bytes=?",
                                (b'"same bytes"',),
                            ).fetchone()[0]
                            == 2
                        )
                    raise RollbackProbe
                with owner.transaction() as connection:
                    assert (
                        connection.execute(
                            "SELECT count(*) FROM mobile_consolidation_batches"
                        ).fetchone()[0]
                        == 0
                    )


def test_snapshot_frontier_requires_owner_transaction_and_rolls_back(tmp_path):
    import pytest

    from Tests.agent_runs_owner import owned_agent_runs_db
    from tldw_chatbook.Backup_Recovery.mobile_native_rows import (
        _advance_snapshot_allocator,
    )
    from tldw_chatbook.Backup_Recovery.mobile_runs_snapshots import _SnapshotAllocator

    db = owned_agent_runs_db(tmp_path / "allocator.db")
    try:
        allocator = _SnapshotAllocator(None, None, 41)
        with (
            db.connection() as connection,
            pytest.raises(ValueError, match="owner_transaction"),
        ):
            _advance_snapshot_allocator(connection, allocator)
        with (
            pytest.raises(RuntimeError, match="rollback"),
            db.transaction() as connection,
        ):
            _advance_snapshot_allocator(connection, allocator)
            raise RuntimeError("rollback")
        with db.connection() as connection:
            assert (
                connection.execute(
                    "SELECT seq FROM sqlite_sequence WHERE name='change_snapshots'"
                ).fetchone()
                is None
            )
        with db.transaction() as connection:
            _advance_snapshot_allocator(connection, allocator)
        db.record_change_snapshot(
            run_id="native-run",
            root="/historical/root",
            baseline_sha="",
            end_sha="",
            tracking_error="retained native error",
        )
        assert db.change_snapshots_for_run("native-run")[0]["id"] == 42
    finally:
        db.close()


@pytest.mark.parametrize(
    "source_case,reason",
    [
        ("detached", "native_detached_trace_original_owner_unproved"),
        ("promoted", "native_promoted_trace_current_voice_authority_required"),
    ],
)
def test_native_unrepresentable_trace_refuses_before_first_effect(
    tmp_path, monkeypatch, source_case, reason
):
    from Tests.Backup_Recovery import mobile_consolidation_fixture
    from Tests.Backup_Recovery.test_mobile_captured_sqlite import _fingerprints
    from tldw_chatbook.Backup_Recovery.mobile_native_operation import (
        _NativeOperationBlocked,
    )

    seeded = {}

    def seed(stores, **kwargs):
        result = _small_native_seed(stores, **kwargs, source_case=source_case)
        if kwargs["legacy"]:
            seeded.update(result)
        return result

    monkeypatch.setattr(mobile_consolidation_fixture, "_seed", seed)
    with captured_operation(tmp_path, monkeypatch) as captured:
        before = _fingerprints(tmp_path / "profile")
        with captured.journal._locked(exclusive=False) as fd:
            records = tuple(captured.journal._records(fd))
        with pytest.raises(_NativeOperationBlocked) as error:
            captured.consolidate(
                password=b"test-private-mobile-rollback", cancel=Event()
            )
        assert any(
            block.reason == reason and block.original == (seeded["blocked_identity"],)
            for block in error.value.blockers
        )
        assert _fingerprints(tmp_path / "profile") == before
        with captured.journal._locked(exclusive=False) as fd:
            assert tuple(captured.journal._records(fd)) == records


@pytest.mark.parametrize("interruption", ["workspace-rollback", "chat", "runs"])
def test_public_worker_faults_finish_receipt_first_in_fresh_process(
    tmp_path, monkeypatch, interruption
):
    """Qualify actual public workers; private component limits remain separate."""
    import inspect
    import os
    import subprocess
    import sys
    from pathlib import Path

    from Tests.Backup_Recovery import mobile_consolidation_fixture
    from Tests.Backup_Recovery.test_mobile_consolidation_lifecycle import (
        _capture_fixture,
    )
    from Tests.network_guard import blocked_attempts
    from Tests.real_profile_guard import take_violations
    from tldw_chatbook.Backup_Recovery import (
        mobile_native_operation,
        mobile_native_rows,
        profile_paths,
        storage_admission,
    )
    from tldw_chatbook.Backup_Recovery.journal import observe_artifact
    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService
    from tldw_chatbook.Chat.console_trace_read_budget import _mobile_budget_pair

    marker = os.environ.get("TLDW_PUBLIC_OWNING_RECOVERY_MARKER")
    if marker:
        monkeypatch.setattr(mobile_consolidation_fixture, "_seed", _small_native_seed)
        with _capture_fixture(tmp_path, monkeypatch) as values:
            _, fixture_journal, config, stores, preview, _, authority = values
        monkeypatch.setenv("TLDW_CONFIG_PATH", str(config))
        source_before = mobile_consolidation_fixture.fingerprints(preview.source_dir)
        default_before = observe_artifact(profile_paths.default_config_path().parent)
        original_consolidate = mobile_native_operation._consolidate
        original_insert = mobile_native_rows._insert_row
        original_retire = storage_admission._MobileScope.retire
        evidence, faulted, receipts, pairs = {}, [], [], []

        def observed_consolidate(captured, *, password, cancel):
            admission = storage_admission._mobile_admission(captured.session)
            pair = admission[4], admission[2]
            assert _mobile_budget_pair(*pair)
            assert not pairs
            pairs.append(pair)
            evidence.update(
                interruption=interruption,
                operation_id=captured.journal.operation_id,
                bootstrap=str(authority.control_root.parent),
                control=str(captured.journal.root.parent),
                config=str(config),
                default=str(profile_paths.default_config_path()),
                effective=str(profile_paths.effective_config_path()),
                default_directory=default_before,
                source_dir=str(captured.preview.source_dir),
                target_paths=[str(path) for path in stores.paths],
                source=observe_artifact(captured.source.path),
                canonical=observe_artifact(captured.canonical.path),
                claim=observe_artifact(captured.claim.path),
                source_before=source_before,
                sandbox_environment={
                    key: os.environ[key]
                    for key in (
                        "HOME",
                        "USERPROFILE",
                        "XDG_DATA_HOME",
                        "XDG_CONFIG_HOME",
                        "TLDW_CONFIG_PATH",
                        "TLDW_TEST_CONFIG_ROOT",
                        "TLDW_TEST_CONFIG_ROOT_OWNER",
                    )
                    if key in os.environ
                },
            )
            try:
                return original_consolidate(captured, password=password, cancel=cancel)
            except OSError as error:
                if interruption != "workspace-rollback" or str(error) != (
                    "native workspace transaction interrupted"
                ):
                    raise
                with (
                    captured.owner("db.chachanotes.primary") as chat,
                    chat.transaction() as conn,
                ):
                    before = tuple(
                        tuple(row)
                        for row in conn.execute(
                            "SELECT * FROM mobile_consolidation_batches ORDER BY batch_key"
                        )
                    )
                    assert (
                        before
                        and conn.execute(
                            "SELECT count(*) FROM conversations WHERE title='Retained title'"
                        ).fetchone()[0]
                        == 2
                    )
                with (
                    captured.owner("db.workspaces") as workspace,
                    workspace.transaction() as conn,
                ):
                    assert (
                        conn.execute(
                            "SELECT count(*) FROM mobile_consolidation_batches"
                        ).fetchone()[0]
                        == 0
                    )
                    assert (
                        conn.execute(
                            "SELECT count(*) FROM workspace_records WHERE name='Imported project'"
                        ).fetchone()[0]
                        == 0
                    )
                assert faulted == ["workspace_records"]
                evidence.update(receipts=before, workspace_fault_reached=True)
                raise

        def fail_workspace(connection, row, values, detach=False):
            if row.table == "workspace_records":
                faulted.append(row.table)
                raise OSError("native workspace transaction interrupted")
            return original_insert(connection, row, values, detach=detach)

        def die_after_commit(scope):
            if scope.owner["owner_id"] == "db.chachanotes.primary":
                with scope.repository.transaction() as conn:
                    receipts.extend(
                        tuple(row)
                        for row in conn.execute(
                            "SELECT * FROM mobile_consolidation_batches ORDER BY batch_key"
                        )
                    )
                    assert (
                        receipts
                        and conn.execute(
                            "SELECT count(*) FROM conversations WHERE title='Retained title'"
                        ).fetchone()[0]
                        == 2
                    )
            if (
                scope.owner["owner_id"]
                == {"chat": "db.chachanotes.primary", "runs": "db.agent_runs"}[
                    interruption
                ]
            ):
                with scope.repository.transaction() as conn:
                    assert (
                        conn.execute(
                            "SELECT count(*) FROM mobile_consolidation_batches WHERE batch_key=?",
                            (interruption,),
                        ).fetchone()[0]
                        == 1
                    )
                assert len(pairs) == 1 and _mobile_budget_pair(*pairs[0])
                evidence.update(
                    receipts=receipts,
                    pair={
                        "coupled": True,
                        "aggregate_remaining": pairs[0][0]._remaining,
                        "native_remaining": pairs[0][1]._remaining,
                    },
                )
                assert not take_violations()
                assert not blocked_attempts()
                Path(marker).write_text(json.dumps(evidence))
                os._exit(73)
            return original_retire(scope)

        monkeypatch.setattr(
            mobile_native_operation, "_consolidate", observed_consolidate
        )
        if interruption == "workspace-rollback":
            monkeypatch.setattr(mobile_native_rows, "_insert_row", fail_workspace)
        else:
            monkeypatch.setattr(
                storage_admission._MobileScope, "retire", die_after_commit
            )
        service = RecoveryService(fixture_journal.root.parent)
        try:
            reviewed = service.preview_mobile_consolidation(config, config)
            assert reviewed.source_fingerprint == preview.source_fingerprint
            assert (
                mobile_consolidation_fixture.fingerprints(preview.source_dir)
                == source_before
            )
            operation = service.start_mobile_consolidation(
                reviewed,
                destination_confirmed=True,
                rollback_password=b"test-private-mobile-rollback",
            )
            state = service.wait(operation)
            if interruption != "workspace-rollback":
                pytest.fail(
                    "actual public committed-owner crash was not reached: "
                    + str(dict(state))
                )
            assert state["state"] == "recovery_required", dict(state)
            assert evidence["operation_id"] == operation
            assert evidence["workspace_fault_reached"]
            assert "finish" in service.status(operation)["actions"]
        finally:
            service.close()
        assert len(pairs) == 1 and _mobile_budget_pair(*pairs[0])
        evidence["pair"] = {
            "coupled": True,
            "aggregate_remaining": pairs[0][0]._remaining,
            "native_remaining": pairs[0][1]._remaining,
        }
        assert (
            mobile_consolidation_fixture.fingerprints(preview.source_dir)
            == source_before
        )
        assert not take_violations()
        assert not blocked_attempts()
        Path(marker).write_text(json.dumps(evidence))
        return

    marker = tmp_path / "public-owning-recovery.json"
    child = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            f"{__file__}::test_public_worker_faults_finish_receipt_first_in_fresh_process[{interruption}]",
            "-q",
            "--no-cov",
            "--basetemp",
            str(tmp_path / "child"),
        ],
        env={**os.environ, "TLDW_PUBLIC_OWNING_RECOVERY_MARKER": str(marker)},
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert child.returncode == (0 if interruption == "workspace-rollback" else 73), (
        child.stdout + child.stderr
    )
    evidence = json.loads(marker.read_text())
    assert evidence["interruption"] == interruption and evidence["pair"]["coupled"]
    script = (
        """
import json, sys, traceback
from pathlib import Path
from threading import Event
import pytest
from Tests import real_profile_guard, network_guard
real_profile_guard.install()
network_guard.install()
"""
        + inspect.getsource(_finish_public_owning_import)
        + """
try:
    _finish_public_owning_import(json.loads(Path(sys.argv[1]).read_text()))
except BaseException:
    traceback.print_exc()
    raise
finally:
    violations = real_profile_guard.take_violations()
    blocked = network_guard.blocked_attempts()
    assert not violations, violations
    assert not blocked, blocked
    print('resume_native_guards_empty', flush=True)
"""
    )
    resumed = subprocess.run(
        [sys.executable, "-c", script, str(marker)],
        env={**os.environ, **evidence["sandbox_environment"]},
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr


def _finish_public_owning_import(evidence):
    """Use the actual public finish worker in the original isolated fixture."""
    from pathlib import Path

    from Tests.Backup_Recovery.mobile_consolidation_fixture import fingerprints
    from Tests.Backup_Recovery.test_mobile_owning_transactions import (
        _ordinary_imported_owner,
    )
    from tldw_chatbook.Backup_Recovery import (
        bootstrap,
        config_adapter,
        mobile_native_operation,
        mobile_native_rows,
        profile_paths,
        storage_admission,
    )
    from tldw_chatbook.Backup_Recovery.journal import observe_artifact
    from tldw_chatbook.Backup_Recovery.mobile_consolidation import (
        CanonicalConsoleStores,
        require_mobile_cutover,
    )
    from tldw_chatbook.Backup_Recovery.recovery_copies import _journal
    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService
    from tldw_chatbook.Chat.console_trace_read_budget import _mobile_budget_pair
    from tldw_chatbook.DB.mobile_import_authority import authority_allowed

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setenv("TLDW_CONFIG_PATH", evidence["effective"])
    monkeypatch.setattr(
        bootstrap, "default_bootstrap_root", lambda: Path(evidence["bootstrap"])
    )
    monkeypatch.setattr(
        profile_paths, "default_config_path", lambda: Path(evidence["default"])
    )
    monkeypatch.setattr(
        config_adapter, "default_config_path", profile_paths.default_config_path
    )
    journal = _journal(Path(evidence["control"]), evidence["operation_id"])
    with journal._locked(exclusive=False) as fd:
        expected_event = (
            "mobile_owner_retired"
            if evidence["interruption"] == "workspace-rollback"
            else "mobile_owner_opened"
        )
        assert journal._records(fd)[-1].event == expected_event
    source = Path(evidence["source_dir"])
    assert fingerprints(source) == evidence["source_before"]
    original_insert = mobile_native_rows._insert_row
    original_consolidate = mobile_native_operation._consolidate
    pairs = []

    def reject_replay(connection, row, values, detach=False):
        if row.table == "conversations":
            raise AssertionError("committed Chat insertion replayed")
        return original_insert(connection, row, values, detach=detach)

    def observed_consolidate(captured, *, password, cancel):
        admission = storage_admission._mobile_admission(captured.session)
        pair = admission[4], admission[2]
        assert _mobile_budget_pair(*pair)
        assert not pairs
        pairs.append(pair)
        assert captured.journal.operation_id == evidence["operation_id"]
        assert observe_artifact(captured.source.path) == evidence["source"]
        assert observe_artifact(captured.canonical.path) == evidence["canonical"]
        assert observe_artifact(captured.claim.path) == evidence["claim"]
        return original_consolidate(captured, password=password, cancel=cancel)

    monkeypatch.setattr(mobile_native_rows, "_insert_row", reject_replay)
    monkeypatch.setattr(mobile_native_operation, "_consolidate", observed_consolidate)
    service = RecoveryService(Path(evidence["control"]))
    try:
        assert "finish" in service.status(evidence["operation_id"])["actions"]
        resumed = service.start_recovery(
            evidence["operation_id"],
            action="finish",
            rollback_password=b"test-private-mobile-rollback",
        )
        state = service.wait(resumed)
        assert state["state"] == "succeeded", dict(state)
        assert service.pending_operations() == ()
    finally:
        service.close()
    assert len(pairs) == 1 and _mobile_budget_pair(*pairs[0])
    stores = CanonicalConsoleStores(*(Path(path) for path in evidence["target_paths"]))
    assert require_mobile_cutover(source, stores) is None
    for owner_id, key in (
        ("db.chachanotes.primary", "chat"),
        ("db.workspaces", "workspaces"),
        ("db.agent_runs", "runs"),
    ):
        with (
            _ordinary_imported_owner(stores, owner_id) as owner,
            owner.transaction() as conn,
        ):
            assert (
                conn.execute(
                    "SELECT count(*) FROM mobile_consolidation_batches WHERE operation_id=? AND batch_key=?",
                    (journal.operation_id, key),
                ).fetchone()[0]
                == 1
            )
            if key == "chat":
                assert [
                    list(row)
                    for row in conn.execute(
                        "SELECT * FROM mobile_consolidation_batches ORDER BY batch_key"
                    )
                ] == evidence["receipts"]
                assert (
                    conn.execute(
                        "SELECT count(*) FROM conversations WHERE title='Retained title'"
                    ).fetchone()[0]
                    == 2
                )
            else:
                holds = conn.execute(
                    "SELECT authority_kind,authority_id,reviewed_at FROM mobile_import_authority_holds"
                ).fetchall()
                assert all(row[2] is None for row in holds)
                if key == "runs":
                    assert holds
                assert all(not authority_allowed(conn, row[0], row[1]) for row in holds)
    assert fingerprints(source) == evidence["source_before"]
    assert observe_artifact(Path(evidence["claim"]["path"])) == evidence["claim"]
    assert (
        observe_artifact(Path(evidence["default"]).parent)
        == evidence["default_directory"]
    )
    monkeypatch.undo()


def test_imported_run_cannot_stamp_notes_but_fresh_manual_send_keeps_exact_pending_ids(
    tmp_path,
):
    from Tests.agent_runs_owner import owned_agent_runs_db
    from tldw_chatbook.DB.automatic_work import AutomaticWorkRefused

    db = owned_agent_runs_db(tmp_path / "notes.db")
    try:
        old = db.create_run(conversation_id="chat", agent_kind="primary")
        fresh = db.create_run(conversation_id="chat", agent_kind="primary")
        db.set_status(old, "done", result="historical result")
        with db.transaction() as conn:
            db.hold_imported_authority(conn, "operation", [("run", old)])

        def note(body):
            return db.add_change_note(
                run_id=old,
                root="/historical/root",
                path="file.py",
                hunk_index=0,
                hunk_header="@@ -1 +1 @@",
                hunk_excerpt="self-contained retained excerpt",
                note=body,
                snapshot_id=41,
            )

        first = note("retained annotation")
        included = [row["id"] for row in db.pending_notes_for_conversation("chat")]
        assert included == [first]
        later = note("created after send was prepared")
        before = db.notes_for_run(old)
        with pytest.raises(AutomaticWorkRefused, match="import_review_required"):
            db.mark_notes_delivered(included, delivered_by_run_id=old)
        assert db.notes_for_run(old) == before
        assert db.mark_notes_delivered(included, delivered_by_run_id=fresh) == [first]
        assert [row["id"] for row in db.pending_notes_for_conversation("chat")] == [
            later
        ]
        assert db.notes_for_run(old)[0]["delivered_by_run_id"] == fresh
        assert db.mark_notes_delivered([later]) == [later]
    finally:
        db.close()


@pytest.mark.parametrize(
    "native_module",
    [
        "tldw_chatbook.Chat.console_trace_native_reader",
        "tldw_chatbook.Chat.console_trace_service",
        "tldw_chatbook.Chat.console_prepared_request",
        "tldw_chatbook.Character_Chat.Chat_Dictionary_Lib",
        "tldw_chatbook.Chat.console_generation_settings_metadata",
        "tldw_chatbook.Chat.console_session_settings",
        "tldw_chatbook.Chat.console_context_compaction",
    ],
)
def test_cold_native_reader_import_does_not_activate_current_config(native_module):
    import subprocess
    import sys

    script = """
import sys
from Tests import real_profile_guard, network_guard
real_profile_guard.install()
network_guard.install()
try:
    import importlib, traceback
    config_import_stacks = []
    def observe_config_import(event, args):
        if event == 'import' and args[0] == 'tldw_chatbook.config' and not config_import_stacks:
            config_import_stacks.append(''.join(traceback.format_stack(limit=12)))
    sys.addaudithook(observe_config_import)
    module = importlib.import_module(sys.argv[1])
    if sys.argv[1].endswith('Chat_Dictionary_Lib'):
        entry = module.ChatDictionary.from_dict({'key': 'term', 'content': 'value', 'enabled': False, 'priority': 3})
        assert entry.to_dict()['content'] == 'value'
        assert entry.enabled is False and entry.priority == 3
        try:
            module.ChatDictionary.from_dict({'content': 'missing key'})
        except KeyError:
            pass
        else:
            raise AssertionError('native required key validation was skipped')
    elif sys.argv[1].endswith('console_generation_settings_metadata'):
        from tldw_chatbook.Chat.console_session_settings import ConsoleSessionSettings
        snapshot = module.snapshot_from_session_settings(ConsoleSessionSettings(provider='openai'))
        valid = module.merge_console_generation_settings({}, snapshot)
        assert module.parse_console_generation_settings(valid).snapshot == snapshot
        valid['console_generation_settings']['unknown'] = True
        assert module.parse_console_generation_settings(valid).status is module.ConsoleGenerationSettingsReadStatus.INVALID
        assert module.parse_console_generation_settings({}).status is module.ConsoleGenerationSettingsReadStatus.ABSENT
        assert module.parse_console_generation_settings({'console_generation_settings': {'version': 1}}).status is module.ConsoleGenerationSettingsReadStatus.INVALID
    elif sys.argv[1].endswith('console_session_settings'):
        import dataclasses, json
        settings = module.ConsoleSessionSettings(provider='openai')
        payload = {'console_session_settings': {'version': 1, **dataclasses.asdict(settings)}}
        assert module.parse_persisted_console_session_settings(json.dumps(payload)) == settings
        payload['console_session_settings']['unknown'] = True
        assert module.parse_persisted_console_session_settings(json.dumps(payload)) is None
        del payload['console_session_settings']['unknown']
        payload['console_session_settings']['temperature'] = True
        assert module.parse_persisted_console_session_settings(json.dumps(payload)) is None
    elif sys.argv[1].endswith('console_context_compaction'):
        first = module.DurableMessageSnapshot('user', 1, 'user', 'retained')
        second = module.DurableMessageSnapshot('reply', 1, 'assistant', 'answer')
        units = module.complete_durable_units((first, second))
        assert len(units) == 1 and units[0].boundary_message_id == 'reply'
        assert module.prefix_digest((first, second)) != module.prefix_digest((first,))
        try:
            module.DurableConversationUnit(())
        except ValueError:
            pass
        else:
            raise AssertionError('empty durable unit accepted')
    assert 'tldw_chatbook.config' not in sys.modules, config_import_stacks
finally:
    assert not real_profile_guard.take_violations()
    assert not network_guard.blocked_attempts()
"""
    result = subprocess.run(
        [sys.executable, "-c", script, native_module],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_recovery_anchor_encodes_identical_native_event_once_per_current_check(
    monkeypatch,
):
    from tldw_chatbook.Backup_Recovery import journal
    from tldw_chatbook.Backup_Recovery.mobile_captured_sqlite import _owner_observation
    from tldw_chatbook.Chat.console_trace_read_budget import _TraceReadBudget

    opened = journal._Event(
        operation_id="native-operation",
        sequence=3,
        previous="a" * 64,
        event="mobile_owner_opened",
        evidence={"owner_id": "db.agent_runs", "path": "/private/native/runs.db"},
    )
    encoded = journal._encoded
    calls = []

    def observe(event):
        calls.append(event)
        return encoded(event)

    monkeypatch.setattr(journal, "_encoded", observe)
    budget = _TraceReadBudget()
    before = budget._remaining
    first = _owner_observation([opened], budget)
    charged = before - budget._remaining
    assert len(calls) == 1 and calls[0] is opened
    assert first[0] == first[2] == opened.sequence and first[3] == opened.previous
    assert first[1] is first[4]
    before = budget._remaining
    assert _owner_observation([opened], budget) == first
    assert len(calls) == 2 and before - budget._remaining == charged
    # A distinct native event at the same owner path is separately encoded.
    tail = journal._Event(
        operation_id=opened.operation_id,
        sequence=4,
        previous="b" * 64,
        event="mobile_mode_observed",
        evidence=dict(opened.evidence),
    )
    later = _owner_observation([opened, tail], budget)
    assert calls[-2] is opened and calls[-1] is tail and len(calls) == 4
    assert later[:2] == first[:2] and later[2:4] == (tail.sequence, tail.previous)
    assert later[4] != first[4]


def test_native_discovery_child_requires_exact_issued_copy_and_lists(
    tmp_path, monkeypatch
):
    from copy import copy

    from Tests.Backup_Recovery import mobile_consolidation_fixture
    from tldw_chatbook.Backup_Recovery import (
        mobile_native_operation,
        mobile_runs_preflight,
        storage_admission,
    )

    monkeypatch.setattr(mobile_consolidation_fixture, "_seed", _small_native_seed)
    checked = []

    class CheckedNativeChild(Exception):
        pass

    def inspect_child(reads, *, _read_budget):
        with reads.session._discovery_reads(private_sqlite=True):
            child = storage_admission._local.discovery_scope
            mobile_native_operation._require_readers_retired(
                reads.session, _reader=reads
            )
            copies = child.sqlite_copies
            for target, attribute, replacement in (
                (storage_admission._local, "discovery_scope", copy(child)),
                (child, "sqlite_copies", copy(copies)),
                (child, "resources", list(child.resources)),
                (copies, "resources", list(copies.resources)),
            ):
                with monkeypatch.context() as changed:
                    changed.setattr(target, attribute, replacement)
                    with pytest.raises((ValueError, RuntimeError)):
                        mobile_native_operation._require_readers_retired(
                            reads.session, _reader=reads
                        )
            admission = storage_admission._mobile_admission(reads.session)
            original_map = admission[3]
            admission[3] = dict(original_map)
            try:
                with pytest.raises((ValueError, RuntimeError)):
                    mobile_native_operation._require_readers_retired(
                        reads.session, _reader=reads
                    )
            finally:
                admission[3] = original_map
            binding = original_map.pop(child)
            try:
                with pytest.raises((ValueError, RuntimeError)):
                    mobile_native_operation._require_readers_retired(
                        reads.session, _reader=reads
                    )
            finally:
                original_map[child] = binding
            custody = storage_admission._CaptureFileDescriptors(child)
            custody.close_failed = True
            try:
                with pytest.raises((ValueError, RuntimeError)):
                    mobile_native_operation._require_readers_retired(
                        reads.session, _reader=reads
                    )
            finally:
                custody.close_failed = False
                custody.retire()
            with pytest.raises((ValueError, RuntimeError)):
                mobile_native_operation._require_readers_retired(reads.session)
            checked.append(child)
        assert not child.active and not copies.active and copies.directory is None
        raise CheckedNativeChild

    monkeypatch.setattr(mobile_runs_preflight, "_plan_runs", inspect_child)
    with captured_operation(tmp_path, monkeypatch) as captured:
        with pytest.raises(CheckedNativeChild):
            captured.consolidate(
                password=b"test-private-mobile-rollback", cancel=Event()
            )
        assert checked
        with captured.owner("db.agent_runs") as owner, owner.transaction() as conn:
            assert (
                conn.execute(
                    "SELECT count(*) FROM mobile_consolidation_batches"
                ).fetchone()[0]
                == 0
            )


@contextmanager
def _public_owning_operation(tmp_path, monkeypatch):
    """Observe the genuine public worker without lending it test-issued budgets."""
    from Tests.Backup_Recovery import mobile_consolidation_fixture
    from Tests.Backup_Recovery.test_mobile_consolidation_lifecycle import (
        _capture_fixture,
    )
    from Tests.network_guard import blocked_attempts
    from Tests.real_profile_guard import take_violations
    from tldw_chatbook.Backup_Recovery import mobile_native_operation, storage_admission
    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService
    from tldw_chatbook.Chat.console_trace_read_budget import _mobile_budget_pair

    with _capture_fixture(tmp_path, monkeypatch) as values:
        _, journal, config, _, preview, _, _ = values
    monkeypatch.setenv("TLDW_CONFIG_PATH", str(preview.target_selector))
    before = mobile_consolidation_fixture.fingerprints(preview.source_dir)
    captured_operations, pairs = [], []
    consolidate = mobile_native_operation._consolidate

    def observed(captured, *, password, cancel):
        admission = storage_admission._mobile_admission(captured.session)
        pair = admission[4], admission[2]
        assert _mobile_budget_pair(*pair)
        assert 0 <= pair[0]._remaining < 16 * 1024**3
        assert 0 <= pair[1]._remaining <= 16 * 1024**2
        if captured_operations:
            assert captured_operations[0] is captured
            assert all(left is right for left, right in zip(pairs[0], pair, strict=True))
        else:
            captured_operations.append(captured)
            pairs.append(pair)
        return consolidate(captured, password=password, cancel=cancel)

    with monkeypatch.context() as observation:
        observation.setattr(mobile_native_operation, "_consolidate", observed)
        service = RecoveryService(journal.root.parent)
        try:
            reviewed = service.preview_mobile_consolidation(config, config)
            assert reviewed.source_fingerprint == preview.source_fingerprint
            assert mobile_consolidation_fixture.fingerprints(preview.source_dir) == before
            yield service, reviewed, captured_operations
        finally:
            service.close()
    assert len(captured_operations) == len(pairs) == 1
    assert not captured_operations[0].active
    assert _mobile_budget_pair(*pairs[0])
    assert 0 <= pairs[0][0]._remaining < 16 * 1024**3
    assert 0 <= pairs[0][1]._remaining < 16 * 1024**2
    assert mobile_consolidation_fixture.fingerprints(preview.source_dir) == before
    assert not take_violations()
    assert not blocked_attempts()


def test_actual_writer_publishes_native_history_and_commits_member_witnesses(
    tmp_path, monkeypatch
):
    from pathlib import Path

    from Tests.Backup_Recovery import mobile_consolidation_fixture
    from tldw_chatbook.Backup_Recovery import (
        mobile_journal_frame,
        mobile_native_operation,
    )
    from tldw_chatbook.Backup_Recovery.journal import observe_artifact
    from tldw_chatbook.Chat.console_trace_read_budget import _TraceReadBudget
    from tldw_chatbook.DB.mobile_consolidation_receipts import _read_owner_receipt

    seeded = {}

    def seed(stores, **kwargs):
        result = _small_native_seed(stores, **kwargs, source_case="history")
        seeded["legacy" if kwargs["legacy"] else "canonical"] = result
        return result

    monkeypatch.setattr(mobile_consolidation_fixture, "_seed", seed)
    receipts, terminal = [], []
    append = mobile_journal_frame._Frame.append

    def interrupt_terminal(frame, event, evidence):
        if event == "mobile_committed":
            assert any(row.event == "mobile_history_verified" for row in frame.records)
            assert {row["owner_id"] for row in evidence["owners"]} == {
                "db.chachanotes.primary",
                "db.workspaces",
                "db.agent_runs",
            }
            terminal.append(frame.journal.operation_id)
            raise OSError("injected before terminal journal entry")
        return append(frame, event, evidence)

    with _public_owning_operation(tmp_path, monkeypatch) as (service, preview, captures):
        stores = preview.destination
        consolidate = mobile_native_operation._consolidate

        def inspect_terminal_failure(captured, *, password, cancel):
            try:
                return consolidate(captured, password=password, cancel=cancel)
            except OSError as error:
                assert str(error) == "injected before terminal journal entry"
                with (
                    captured.owner("db.agent_runs") as owner,
                    owner.transaction() as connection,
                ):
                    receipts.append(
                        _read_owner_receipt(
                            connection,
                            captured.journal.operation_id,
                            captured.preview.source_fingerprint,
                            "runs",
                            _TraceReadBudget(),
                        )
                    )
                raise

        with monkeypatch.context() as fault:
            fault.setattr(mobile_journal_frame._Frame, "append", interrupt_terminal)
            fault.setattr(mobile_native_operation, "_consolidate", inspect_terminal_failure)
            operation = service.start_mobile_consolidation(
                preview,
                destination_confirmed=True,
                rollback_password=b"test-private-mobile-rollback",
            )
            state = service.wait(operation)
        assert state["state"] == "recovery_required", dict(state)
        assert terminal == [operation]
        assert "finish" in service.status(operation)["actions"]
        (captured,) = captures
        (receipt,) = receipts
    assert receipt is not None
    children = receipt[1]
    roots = [row["data"] for row in children if row["kind"] == "runlog_root"]
    members = [row["data"] for row in children if row["kind"] == "runlog"]
    assert roots and members
    for row in roots + members:
        assert observe_artifact(Path(row["artifact"]["path"])) == row["artifact"]
    framed = [row for row in members if row["framed_runs"]]
    assert len(framed) == 1
    assert framed[0]["framed_runs"][0][0] == seeded["legacy"]["run"]
    assert (
        Path(framed[0]["artifact"]["path"]).read_bytes()
        == next(seeded["legacy"]["log_dir"].glob("logs.*.txt")).read_bytes()
    )
    assert len([row for row in children if row["kind"] == "history_publication"]) == 1
    from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired
    from tldw_chatbook.Backup_Recovery.storage_admission import acquire_storage

    monkeypatch.setenv("TLDW_CONFIG_PATH", str(captured.preview.target_selector))
    with (
        pytest.raises(RecoveryRequired, match="recovery_pending"),
        acquire_storage(stores.run_path),
    ):
        pytest.fail("interrupted mobile target admitted ordinary runtime storage")


def test_native_publication_failure_resumes_same_objects_before_owner_commits(
    tmp_path, monkeypatch
):
    from pathlib import Path

    from Tests.Backup_Recovery import mobile_consolidation_fixture
    from Tests.network_guard import blocked_attempts
    from Tests.real_profile_guard import take_violations
    from tldw_chatbook.Backup_Recovery import mobile_native_operation, storage_admission
    from tldw_chatbook.Backup_Recovery.journal import observe_artifact
    from tldw_chatbook.Backup_Recovery.mobile_history_files import _HistoryFiles
    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService
    from tldw_chatbook.Chat.console_trace_read_budget import (
        _mobile_budget_pair,
        _TraceReadBudget,
    )
    from tldw_chatbook.DB.mobile_consolidation_receipts import _read_owner_receipt

    def seed(stores, **kwargs):
        return _small_native_seed(stores, **kwargs, source_case="history")

    monkeypatch.setattr(mobile_consolidation_fixture, "_seed", seed)
    published, cipher_observations, rejected = [], [], []
    publish = _HistoryFiles.publish

    def fail_after_native_publication(scope):
        result = publish(scope)
        published.extend(
            (member.logical_id, observe_artifact(scope.location / member.location))
            for member in result
        )
        raise OSError("publication completed before owner interruption")

    with _public_owning_operation(tmp_path, monkeypatch) as (service, preview, captures):
        stores = preview.destination
        source_before = mobile_consolidation_fixture.fingerprints(preview.source_dir)
        consolidate = mobile_native_operation._consolidate

        def inspect_publication_failure(captured, *, password, cancel):
            cipher_observations.append(
                (
                    observe_artifact(captured.source.path),
                    observe_artifact(captured.canonical.path),
                )
            )
            try:
                return consolidate(captured, password=password, cancel=cancel)
            except OSError as error:
                assert str(error) == "publication completed before owner interruption"
                assert published
                with captured.journal._locked(exclusive=False) as fd:
                    events = captured.journal._records(fd)
                    assert events[-1].event == "mobile_history_verified"
                    assert not any(event.event == "mobile_owner_opened" for event in events)
                with pytest.raises(ValueError, match="already_attempted"):
                    consolidate(captured, password=password, cancel=cancel)
                rejected.append(captured)
                raise

        with monkeypatch.context() as fault:
            fault.setattr(_HistoryFiles, "publish", fail_after_native_publication)
            fault.setattr(mobile_native_operation, "_consolidate", inspect_publication_failure)
            operation = service.start_mobile_consolidation(
                preview,
                destination_confirmed=True,
                rollback_password=b"test-private-mobile-rollback",
            )
            state = service.wait(operation)
        assert state["state"] == "recovery_required", dict(state)
        (captured,) = captures
        assert rejected == [captured]
        (original_ciphers,) = cipher_observations
        journal = captured.journal
        assert "finish" in service.status(operation)["actions"]

    resumed_pairs, resumed_captures = [], []
    consolidate = mobile_native_operation._consolidate

    def observe_resume(captured, *, password, cancel):
        admission = storage_admission._mobile_admission(captured.session)
        pair = admission[4], admission[2]
        assert _mobile_budget_pair(*pair)
        assert 0 <= pair[0]._remaining < 16 * 1024**3
        assert 0 <= pair[1]._remaining <= 16 * 1024**2
        assert captured.journal.operation_id == operation
        assert (
            observe_artifact(captured.source.path),
            observe_artifact(captured.canonical.path),
        ) == original_ciphers
        resumed_pairs.append(pair)
        resumed_captures.append(captured)
        return consolidate(captured, password=password, cancel=cancel)

    with monkeypatch.context() as observation:
        observation.setattr(mobile_native_operation, "_consolidate", observe_resume)
        fresh_service = RecoveryService(journal.root.parent)
        try:
            resumed = fresh_service.start_recovery(
                operation,
                action="finish",
                rollback_password=b"test-private-mobile-rollback",
            )
            state = fresh_service.wait(resumed)
            assert state["state"] == "succeeded", dict(state)
            assert state["result"]["mobile_consolidated"] is True
            assert fresh_service.pending_operations() == ()
        finally:
            fresh_service.close()
    assert len(resumed_pairs) == len(resumed_captures) == 1
    assert resumed_captures[0] is not captured and not resumed_captures[0].active
    assert _mobile_budget_pair(*resumed_pairs[0])
    assert 0 <= resumed_pairs[0][0]._remaining < 16 * 1024**3
    assert 0 <= resumed_pairs[0][1]._remaining < 16 * 1024**2
    assert mobile_consolidation_fixture.fingerprints(preview.source_dir) == source_before
    with (
        _ordinary_imported_owner(stores, "db.agent_runs") as owner,
        owner.transaction() as connection,
    ):
        receipt = _read_owner_receipt(
            connection,
            journal.operation_id,
            preview.source_fingerprint,
            "runs",
            _TraceReadBudget(),
        )
    actual = {
        child["data"]["logical_id"]: child["data"]["artifact"]
        for child in receipt[1]
        if child["kind"] == "runlog"
    }
    assert actual == dict(published)
    for artifact in actual.values():
        assert observe_artifact(Path(artifact["path"])) == artifact
    assert not take_violations()
    assert not blocked_attempts()


def test_actual_goal_note_definition_owners_preserve_history_and_current_guards(
    tmp_path, monkeypatch
):
    from Tests.Backup_Recovery import mobile_consolidation_fixture
    from tldw_chatbook.Chat.console_trace_read_budget import _TraceReadBudget
    from tldw_chatbook.DB.automatic_work import AutomaticWorkRefused
    from tldw_chatbook.DB.mobile_consolidation_receipts import _read_owner_receipt
    from tldw_chatbook.DB.mobile_import_authority import chain_allowed

    seeded = {}

    def seed(stores, **kwargs):
        value = _small_native_seed(stores, **kwargs, source_case="consumers")
        seeded["legacy" if kwargs["legacy"] else "canonical"] = value
        return value

    monkeypatch.setattr(mobile_consolidation_fixture, "_seed", seed)
    with captured_operation(tmp_path, monkeypatch) as captured:
        # Component proof ends at an actual interrupted terminal boundary;
        # ordinary public completion is qualified by separate public callers.
        from tldw_chatbook.Backup_Recovery import mobile_journal_frame

        def interrupt_terminal(*args, **kwargs):
            raise OSError("injected before terminal journal entry")

        with monkeypatch.context() as fault:
            fault.setattr(mobile_journal_frame, "_locked_mobile", interrupt_terminal)
            with pytest.raises(OSError, match="injected before terminal journal entry"):
                captured.consolidate(
                    password=b"test-private-mobile-rollback", cancel=Event()
                )
        with captured.owner("db.agent_runs") as owner:
            with owner.transaction() as connection:
                _master, children = _read_owner_receipt(
                    connection,
                    captured.journal.operation_id,
                    captured.preview.source_fingerprint,
                    "runs",
                    _TraceReadBudget(),
                )
                mapped = {
                    (row["data"]["domain"], row["data"]["original"]): row["data"][
                        "mapped"
                    ]
                    for row in children
                    if row["kind"] == "identity"
                    and type(row["data"]["original"]) in (str, int)
                }
                assert not chain_allowed(
                    connection, mapped["work_chain", seeded["legacy"]["chain"]]
                )
                assert (
                    connection.execute(
                        "SELECT seq FROM sqlite_sequence WHERE name='change_snapshots'"
                    ).fetchone()[0]
                    >= 42
                )
                assert (
                    connection.execute(
                        "SELECT count(*) FROM change_snapshots"
                    ).fetchone()[0]
                    == 0
                )
                note = connection.execute(
                    "SELECT note,hunk_excerpt,snapshot_id,delivered_at FROM change_notes WHERE id=?",
                    (mapped["change_note", seeded["legacy"]["note"]],),
                ).fetchone()
                assert tuple(note) == (
                    "Pending historical annotation",
                    "Retained self-contained excerpt",
                    42,
                    None,
                )
            imported_definition = mapped[
                "agent_definition", seeded["legacy"]["definition"]
            ]
            definition = owner.get_agent_definition(imported_definition)
            assert definition["enabled"] == 1
            from tldw_chatbook.Agents.agent_models import (
                definition_from_row,
                validate_agent_definition,
            )

            model = definition_from_row(definition)
            assert validate_agent_definition(model) == []
            assert (
                model.provider,
                model.model,
                model.params,
                model.fallback_models,
            ) == (
                "openai",
                "fixture-primary",
                (("temperature", 0.25),),
                (("anthropic", "fixture-fallback"),),
            )
            enabled = {
                row["id"] for row in owner.list_agent_definitions(enabled_only=True)
            }
            assert imported_definition not in enabled
            assert seeded["canonical"]["definition"] in enabled
            goal = owner.goal_runs.get(mapped["goal", seeded["legacy"]["goal"]])
            assert goal.request.objective == "Repair fixture"
            with pytest.raises(AutomaticWorkRefused, match="import_review_required"):
                owner.goal_runs.set_provisioning(goal, status="ready")
            assert owner.goal_runs.get(goal.id) == goal


def test_actual_passive_chat_rows_commit_with_native_consumer_disposition(
    tmp_path, monkeypatch
):
    from Tests.Backup_Recovery import mobile_consolidation_fixture
    from tldw_chatbook.Chat.console_chat_models import (
        ConsoleDispatchRecoveryActionId,
        ConsoleDispatchRecoveryKind,
    )
    from tldw_chatbook.Chat.console_dispatch_repository import ConsoleDispatchRepository
    from tldw_chatbook.Chat.console_trace_read_budget import _TraceReadBudget
    from tldw_chatbook.DB.fleet_progress_repository import FleetProgressRepository
    from tldw_chatbook.DB.mobile_consolidation_receipts import _read_owner_receipt

    seeded = {}

    def seed(stores, **kwargs):
        value = _small_native_seed(stores, **kwargs, source_case="passive")
        seeded["legacy" if kwargs["legacy"] else "canonical"] = value
        return value

    monkeypatch.setattr(mobile_consolidation_fixture, "_seed", seed)
    with _public_owning_operation(tmp_path, monkeypatch) as (service, preview, captures):
        stores = preview.destination
        operation = service.start_mobile_consolidation(
            preview,
            destination_confirmed=True,
            rollback_password=b"test-private-mobile-rollback",
        )
        state = service.wait(operation)
        assert state["state"] == "succeeded", dict(state)
        assert state["result"]["mobile_consolidated"] is True
        assert service.pending_operations() == ()
        (captured,) = captures
    with _ordinary_imported_owner(stores, "db.chachanotes.primary") as owner:
        with owner.transaction() as cursor:
            _master, children = _read_owner_receipt(
                cursor.connection,
                captured.journal.operation_id,
                captured.preview.source_fingerprint,
                "chat",
                _TraceReadBudget(),
            )
            mapped = {
                (row["data"]["domain"], row["data"]["original"]): row["data"]["mapped"]
                for row in children
                if row["kind"] == "identity"
                and type(row["data"]["original"]) in (str, int)
            }
            fleet = cursor.execute(
                "SELECT body FROM fleet_progress_messages WHERE message_id=?",
                (mapped["fleet_message", seeded["legacy"]["fleet"]],),
            ).fetchone()
            assert fleet[0] == "Historical fleet report"
            for table in (
                "console_hook_continuation_receipts",
                "console_machine_followup_receipts",
            ):
                association = cursor.execute(
                    f"SELECT parent_assistant_message_id,assistant_message_id FROM {table}"
                ).fetchone()
                assert association[1] == mapped["message", seeded["legacy"]["dispatch"]]
                assert association[0] != seeded["legacy"]["dispatch"]
        conversation = mapped["conversation", seeded["legacy"]["conversation"]]
        recovery = ConsoleDispatchRepository(owner).reconcile_for_session(conversation)
        assert recovery.kind is ConsoleDispatchRecoveryKind.QUARANTINED
        assert recovery.error_code == "imported_history"
        assert [(action.action_id, action.enabled) for action in recovery.actions] == [
            (ConsoleDispatchRecoveryActionId.DISCARD, True)
        ]
        assert (
            recovery.assistant_message_id
            == mapped["message", seeded["legacy"]["dispatch"]]
        )
        assert recovery.queue_entry_id is recovery.preparation_id is None
        assert FleetProgressRepository(owner).load(conversation) == ()


def test_actual_failed_snapshot_retains_native_history_without_git(
    tmp_path, monkeypatch
):
    from Tests.Backup_Recovery import mobile_consolidation_fixture
    from tldw_chatbook.Chat.console_trace_read_budget import _TraceReadBudget
    from tldw_chatbook.DB.mobile_consolidation_receipts import _read_owner_receipt
    from tldw_chatbook.UI.Screens.change_review_screen import (
        AgentRunsChangeReviewProvider,
    )
    from tldw_chatbook.Workspaces.change_tracking import ShadowRepoService

    seeded = {}

    def seed(stores, **kwargs):
        result = _small_native_seed(stores, **kwargs, source_case="failed_snapshot")
        if kwargs["legacy"]:
            seeded.update(result)
        return result

    monkeypatch.setattr(mobile_consolidation_fixture, "_seed", seed)
    with _public_owning_operation(tmp_path, monkeypatch) as (service, preview, captures):
        stores = preview.destination
        operation = service.start_mobile_consolidation(
            preview,
            destination_confirmed=True,
            rollback_password=b"test-private-mobile-rollback",
        )
        state = service.wait(operation)
        assert state["state"] == "succeeded", dict(state)
        assert state["result"]["mobile_consolidated"] is True
        assert service.pending_operations() == ()
        (captured,) = captures
    with (
        _ordinary_imported_owner(stores, "db.agent_runs") as owner,
        owner.transaction() as connection,
    ):
        _master, children = _read_owner_receipt(
            connection,
            captured.journal.operation_id,
            captured.preview.source_fingerprint,
            "runs",
            _TraceReadBudget(),
        )
        mapped = {
            (row["data"]["domain"], row["data"]["original"]): row["data"]["mapped"]
            for row in children
            if row["kind"] == "identity" and type(row["data"]["original"]) in (str, int)
        }
        original = seeded["snapshot"]
        saved = dict(
            connection.execute(
                "SELECT * FROM change_snapshots WHERE id=?",
                (mapped["change_snapshot", original["id"]],),
            ).fetchone()
        )
        assert saved == original | {
            "id": mapped["change_snapshot", original["id"]],
            "run_id": mapped["run", seeded["run"]],
        }
        assert (
            connection.execute(
                "SELECT seq FROM sqlite_sequence WHERE name='change_snapshots'"
            ).fetchone()[0]
            >= saved["id"]
        )
        service = ShadowRepoService(data_dir=tmp_path / "unopened-shadow")

        def no_git(*args, **kwargs):
            pytest.fail("failed snapshot history attempted a Git lookup")

        monkeypatch.setattr(service, "repo_for_root", no_git)
        provider = AgentRunsChangeReviewProvider(
            db=owner,
            service=service,
            conversation_id="unused",
            diff_display_max_lines=2000,
        )
        assert provider.changed_files(saved) == []
        assert not (tmp_path / "unopened-shadow").exists()


def test_actual_publisher_iterator_close_failure_quarantines_native_admission(
    tmp_path, monkeypatch
):
    import os
    import subprocess
    import sys
    from pathlib import Path

    marker = os.environ.get("TLDW_NATIVE_PUBLISHER_CLOSE_PROOF")
    if marker is None:
        proof = tmp_path / "publisher-close.json"
        child = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "--tb=short",
                "--show-capture=no",
                "--no-cov",
                "--basetemp",
                str(tmp_path / "child"),
                __file__
                + "::test_actual_publisher_iterator_close_failure_quarantines_native_admission",
            ],
            env={**os.environ, "TLDW_NATIVE_PUBLISHER_CLOSE_PROOF": str(proof)},
            capture_output=True,
            text=True,
            timeout=240,
            check=False,
        )
        assert child.returncode == 0, child.stdout + child.stderr
        evidence = json.loads(proof.read_text())
        assert evidence["contender_returncode"] == 23 and evidence["guards_empty"]
        from tldw_chatbook.Backup_Recovery.control_records import admission_authority

        with admission_authority(Path(evidence["control_root"])).maintenance(
            ("bootstrap.unbound", "mobile.profile"), 2
        ):
            pass
        return
    from Tests import network_guard, real_profile_guard
    from Tests.Backup_Recovery import mobile_consolidation_fixture
    from Tests.Backup_Recovery.test_mobile_native_operation import (
        _assert_retirement_quarantine,
    )
    from tldw_chatbook.Backup_Recovery import journal as journal_module
    from tldw_chatbook.Backup_Recovery import storage_admission
    from tldw_chatbook.Backup_Recovery.admission import AdmissionError
    from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired
    from tldw_chatbook.Backup_Recovery.mobile_history_files import _HistoryFiles

    def seed(stores, **kwargs):
        return _small_native_seed(stores, **kwargs, source_case="history")

    monkeypatch.setattr(mobile_consolidation_fixture, "_seed", seed)
    reached = {}
    native_observe, native_scandir = _HistoryFiles._observe, journal_module.os.scandir

    class CloseFault:
        def __init__(self, native):
            self.native, self.close_calls = native, 0

        def __iter__(self):
            return self

        def __next__(self):
            raise OSError("injected native enumeration interruption before exhaustion")

        def close(self):
            self.close_calls += 1
            raise OSError("injected close refusal before native iterator close")

    def observe(scope, path):
        reached["scope"] = scope

        def interrupted(fd):
            iterator = CloseFault(native_scandir(fd))
            reached["iterator"] = iterator
            return iterator

        with monkeypatch.context() as fault:
            fault.setattr(journal_module.os, "scandir", interrupted)
            return native_observe(scope, path)

    with (
        pytest.raises(AdmissionError, match="resources_not_retired"),
        captured_operation(tmp_path, monkeypatch) as captured,
    ):
        with monkeypatch.context() as fault:
            fault.setattr(_HistoryFiles, "_observe", observe)
            with pytest.raises(RecoveryRequired, match="resources_not_retired"):
                captured.consolidate(
                    password=b"test-private-mobile-rollback", cancel=Event()
                )
        scope, iterator = reached["scope"], reached["iterator"]
        assert not scope.active and scope.resources
        resource = next(item for item in scope.resources if item.directory_iterators)
        assert resource.close_failed and resource.directory_iterators == [iterator]
        assert iterator.close_calls == 1
        assert resource.fds and all(os.fstat(fd) for fd in resource.fds)
        assert next(
            iterator.native
        ).name  # Actual unexhausted native iterator remains live.
        with (
            pytest.raises(ValueError, match="readers_not_retired"),
            captured.owner("db.agent_runs"),
        ):
            pytest.fail("publisher's unretired physical reader admitted an owner")
        with captured.journal._locked(exclusive=False) as fd:
            records = captured.journal._records(fd)
            assert any(row.event == "mobile_history_intended" for row in records)
            assert not any(row.event == "mobile_owner_opened" for row in records)
        assert iterator.close_calls == 1
    assert storage_admission._failed_capture_holds
    control_root = str(captured.session._control.parent)
    code = _assert_retirement_quarantine(control_root)
    assert not real_profile_guard.take_violations()
    assert not network_guard.blocked_attempts()
    Path(marker).write_text(
        json.dumps(
            {
                "control_root": control_root,
                "contender_returncode": code,
                "guards_empty": True,
            }
        )
    )
    os._exit(0)  # Actual process death, never a retry/flag reset, releases custody.


@pytest.mark.parametrize(
    "source_case,table,reason",
    [
        (
            "physical_snapshot",
            "change_snapshots",
            "native_physical_dependency_unproved",
        ),
        (
            "physical_worktree",
            "agent_worktrees",
            "physical_worktree_dependencies_unproved",
        ),
    ],
)
def test_actual_missing_physical_authority_refuses_before_first_effect(
    tmp_path, monkeypatch, source_case, table, reason
):
    from Tests.Backup_Recovery import mobile_consolidation_fixture
    from Tests.Backup_Recovery.test_mobile_captured_sqlite import _fingerprints
    from tldw_chatbook.Backup_Recovery.journal import observe_artifact
    from tldw_chatbook.Backup_Recovery.mobile_native_operation import (
        _NativeOperationBlocked,
    )

    seeded = {}

    def seed(stores, **kwargs):
        value = _small_native_seed(stores, **kwargs, source_case=source_case)
        if kwargs["legacy"]:
            seeded.update(value)
        return value

    monkeypatch.setattr(mobile_consolidation_fixture, "_seed", seed)
    with captured_operation(tmp_path, monkeypatch) as captured:
        before = _fingerprints(tmp_path / "profile")
        physical = observe_artifact(seeded["physical_root"])
        with captured.journal._locked(exclusive=False) as fd:
            events = tuple(captured.journal._records(fd))
        with pytest.raises(_NativeOperationBlocked) as error:
            captured.consolidate(
                password=b"test-private-mobile-rollback", cancel=Event()
            )
        assert any(
            block.table == table and block.reason == reason
            for block in error.value.blockers
        )
        assert _fingerprints(tmp_path / "profile") == before
        assert observe_artifact(seeded["physical_root"]) == physical
        with captured.journal._locked(exclusive=False) as fd:
            assert tuple(captured.journal._records(fd)) == events


def test_actual_first_root_recovery_refuses_replacement_unrelated_declaration_and_extra_file(
    tmp_path, monkeypatch
):
    from pathlib import Path

    from Tests.Backup_Recovery import mobile_consolidation_fixture
    from Tests.Backup_Recovery.test_mobile_consolidation_lifecycle import (
        _capture_fixture,
    )
    from tldw_chatbook.Backup_Recovery.journal import observe_artifact
    from tldw_chatbook.Backup_Recovery.mobile_consolidation_apply import (
        _captured_mobile,
        _resume_captured_mobile,
    )
    from tldw_chatbook.Backup_Recovery.mobile_history_files import _HistoryFiles

    def seed(stores, **kwargs):
        return _small_native_seed(stores, **kwargs, source_case="history")

    monkeypatch.setattr(mobile_consolidation_fixture, "_seed", seed)
    destination = tmp_path / "archives"
    destination.mkdir(mode=0o700)
    publish = _HistoryFiles.publish

    def interrupt(scope):
        publish(scope)
        raise OSError("native publication completed before owners")

    with _capture_fixture(tmp_path, monkeypatch) as (  # noqa: SIM117 -- Native resource lifetime boundary.
        session,
        journal,
        _config,
        _legacy,
        preview,
        inventory,
        authority,
    ):
        with _captured_mobile(
            session,
            journal,
            preview,
            inventory.scope_digest,
            destination=destination,
            password=b"test-private-mobile-rollback",
            cancel=Event(),
        ) as captured:
            originals = (
                observe_artifact(captured.source.path),
                observe_artifact(captured.canonical.path),
            )
            with monkeypatch.context() as fault:
                fault.setattr(_HistoryFiles, "publish", interrupt)
                with pytest.raises(OSError, match="publication completed"):
                    captured.consolidate(
                        password=b"test-private-mobile-rollback", cancel=Event()
                    )
            with journal._locked(exclusive=False) as fd:
                events = tuple(journal._records(fd))
            intent = next(
                row.evidence for row in events if row.event == "mobile_history_intended"
            )
            assert events[-1].event == "mobile_history_verified"
    publication = Path(intent["publication"])
    original_object = observe_artifact(publication)
    for fault_kind in ("replaced_root", "unrelated_declaration", "extra_file"):
        retained = tmp_path / "original-publication"
        unrelated = Path(intent["parent"]["path"]) / "change_review"
        extra = publication / "unexpected-retained.txt"
        if fault_kind == "replaced_root":
            publication.rename(retained)
            publication.mkdir(mode=0o700)
        elif fault_kind == "unrelated_declaration":
            assert not unrelated.exists()
            unrelated.mkdir(mode=0o700)
        else:
            extra.write_bytes(b"Unknown file must remain untouched")
        try:
            expected = observe_artifact(publication)
            with authority.maintenance(  # noqa: SIM117 -- Native resource lifetime boundary.
                ("bootstrap.unbound", "mobile.profile"), 2
            ) as fresh:
                with _resume_captured_mobile(
                    fresh,
                    journal,
                    destination=destination,
                    password=b"test-private-mobile-rollback",
                    cancel=Event(),
                ) as resumed:
                    assert (
                        observe_artifact(resumed.source.path),
                        observe_artifact(resumed.canonical.path),
                    ) == originals
                    with pytest.raises(
                        ValueError,
                        match="scope_changed|mobile_history_object_changed|artifact_limit",
                    ):
                        resumed.consolidate(
                            password=b"test-private-mobile-rollback", cancel=Event()
                        )
                    with journal._locked(exclusive=False) as fd:
                        assert tuple(journal._records(fd)) == events
            assert observe_artifact(publication) == expected
            if fault_kind == "replaced_root":
                assert observe_artifact(retained) == original_object | {
                    "path": str(retained)
                }
            elif fault_kind == "unrelated_declaration":
                assert unrelated.is_dir()
            else:
                assert extra.read_bytes() == b"Unknown file must remain untouched"
        finally:
            # Undo only this test's injected mutation; originals are never deleted.
            if fault_kind == "replaced_root":
                publication.rmdir()
                retained.rename(publication)
            elif fault_kind == "unrelated_declaration":
                unrelated.rmdir()
            else:
                extra.unlink()
    assert observe_artifact(publication) == original_object
