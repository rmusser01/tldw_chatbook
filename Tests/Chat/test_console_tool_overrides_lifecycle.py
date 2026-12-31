"""Lifecycle, persistence, fork, and send-capture fence tests for tool overrides (ADR-375)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
from tldw_chatbook.Chat.console_project_instructions import (
    encode_project_context_json,
)
from tldw_chatbook.Chat.console_chat_models import (
    ConsoleMessageRole,
    ConsoleProviderSelection,
    MessageAttachment,
)
from tldw_chatbook.Chat.console_chat_store import (
    ConsoleChatStore,
    is_untouched_default_session,
)
from tldw_chatbook.Chat.console_configuration_capture import (
    capture_console_turn_configuration,
)
from tldw_chatbook.Chat.console_configuration_preparation import (
    ConsoleTurnCaptureSelection,
)
from tldw_chatbook.Chat.console_conversation_hydration import (
    hydrate_console_session,
    prepare_console_session_data,
)
from tldw_chatbook.Chat.console_dispatch_checkpoint import (
    ConsoleDispatchReconstructability,
    ConsoleDurableTurnAcceptance,
    ConsoleEgressClass,
    ConsoleLibraryItemScopeSnapshot,
    ConsoleProviderIntent,
    ConsoleResolvedDestination,
    ConsoleTurnLibraryAuthority,
)
from tldw_chatbook.Chat.console_library_policy import (
    AUTOMATIC_LIBRARY_SOURCE_TYPES,
    ConsoleAssistantLibraryAccess,
    ConsoleAutoRetrieve,
    ConsoleLibraryPolicySnapshot,
)
from tldw_chatbook.Chat.console_received_intent import ConsoleReceivedTurnIntent
from tldw_chatbook.Chat.console_runtime import ConsoleRuntime
from tldw_chatbook.Chat.console_session_settings import ConsoleSessionSettings
from tldw_chatbook.Chat.console_tool_overrides import (
    ConsoleSessionToolOverrides,
    ToolOverrideConflictError,
    ToolOverrideReadStatus,
    with_tool_toggled,
)
from tldw_chatbook.Chat.console_turn_context import (
    ConsoleTurnConfigurationSnapshot,
    ConsoleTurnExecutionContext,
)
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.DB.console_tool_overrides import read_tool_overrides
from tldw_chatbook.UI.Console_Modules.session import ConsoleSessionController

# Collection-bound config admission (origin/dev TASK-41633): keep the bootstrap profile.
pytestmark = pytest.mark.bootstrap_profile


def _make_runtime_case(tmp_path, *, name: str = "lifecycle.sqlite"):
    db = CharactersRAGDB(str(tmp_path / name), client_id="t3-test")
    persistence = ChatPersistenceService(db)
    store = ConsoleChatStore(persistence=persistence)
    settings = ConsoleSessionSettings(provider="openai", model="gpt-4o-mini")
    session = store.ensure_session(
        settings=settings,
        canonical_settings_baseline=settings,
    )
    app = SimpleNamespace(
        chachanotes_db=db,
        app_config={},
    )
    runtime = ConsoleRuntime(app)
    runtime.set_chat_store(store)
    controller = ConsoleChatController(
        store=store,
        provider_gateway=SimpleNamespace(),
    )
    runtime.set_chat_controller(controller)
    return db, persistence, store, session, controller, runtime


def _close_case(db, store):
    for s in list(store.sessions()):
        store.close_session(s.id)
    store.end_app_runtime()
    if db is not None:
        db.close_connection()


class _SimpleTestGateway:
    def __init__(self) -> None:
        self.user_turns: list[str] = []

    async def resolve_for_send(self, _selection):
        return SimpleNamespace(
            ready=True,
            provider="openai",
            model="gpt-4o-mini",
            base_url="https://api.openai.com/v1",
            visible_copy="",
            resolved_destination=ConsoleResolvedDestination(
                provider="openai",
                model="gpt-4o-mini",
                endpoint_identity="https://api.openai.com/v1",
                egress_class=ConsoleEgressClass.PUBLIC_NETWORK,
            ),
        )

    async def stream_chat(self, _resolution, messages, **_kwargs):
        user_text = next(
            message["content"]
            for message in reversed(messages)
            if message.get("role") == "user"
        )
        self.user_turns.append(user_text)
        yield SimpleNamespace(delta="ok")


def test_store_tool_overrides_update_and_send_snapshot_revision_fence():
    store = ConsoleChatStore()
    session = store.ensure_session()
    assert session.tool_overrides.read_status is ToolOverrideReadStatus.ABSENT
    assert session.tool_overrides.disabled_tools == frozenset()
    assert session.tool_overrides.blocks_send is False
    assert session.tool_overrides_durable_revision == 0

    snap = store.session_input_snapshot(session.id)
    assert snap.tool_overrides == session.tool_overrides
    assert store.session_inputs_are_current(snap)

    claim = store.claim_received_turn(session.id, "req-fence")
    assert claim is not None
    assert store.received_turn_is_current(claim)

    updated = with_tool_toggled(session.tool_overrides, "local:fs_write")
    store.set_tool_overrides(session.id, updated)
    # Toggling after capture invalidates both the pending input snapshot & claim.
    assert not store.session_inputs_are_current(snap)
    assert not store.session_inputs_are_current(snap, include_draft=False)
    assert not store.received_turn_is_current(claim)
    store.release_received_turn(claim)

    snap2 = store.session_input_snapshot(session.id)
    assert snap2.tool_overrides == updated
    assert store.session_inputs_are_current(snap2)

    store.reset_tool_overrides(session.id)
    assert not store.session_inputs_are_current(snap2)
    assert session.tool_overrides.read_status is ToolOverrideReadStatus.ABSENT
    assert session.tool_overrides.disabled_tools == frozenset()


def test_set_tool_overrides_validation_cas_and_durable_marker():
    store = ConsoleChatStore()
    session = store.ensure_session()

    with pytest.raises(ValueError, match="Non-toggleable|Invalid"):
        store.set_tool_overrides(
            session.id,
            ConsoleSessionToolOverrides(
                disabled_tools=frozenset({"runtime:find_tools"}),
                revision=1,
                read_status=ToolOverrideReadStatus.VALID,
            ),
        )

    toggled = with_tool_toggled(session.tool_overrides, "local:fs_write")
    with pytest.raises(TypeError):
        store.set_tool_overrides(session.id, toggled, expected_revision=False)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        store.reset_tool_overrides(session.id, expected_revision=False)  # type: ignore[arg-type]
    store.set_tool_overrides(session.id, toggled, expected_revision=0)
    with pytest.raises(ToolOverrideConflictError):
        store.set_tool_overrides(session.id, toggled, expected_revision=0)
    with pytest.raises(TypeError):
        store.set_tool_overrides(session.id, toggled, expected_revision=True)  # type: ignore[arg-type]

    store.mark_tool_overrides_durable(session.id, 1)
    assert session.tool_overrides_durable_revision == 1
    assert (
        store.mark_tool_overrides_durable(
            session.id, 2, expected_incarnation_id="wrong-incarnation"
        )
        is False
    )
    assert session.tool_overrides_durable_revision == 1

    store.rebind_persisted_conversation(session.id, "conv-other")
    assert session.tool_overrides.read_status is ToolOverrideReadStatus.ABSENT
    assert session.tool_overrides.disabled_tools == frozenset()
    assert session.tool_overrides_durable_revision == 0

    with pytest.raises(ValueError):
        store.set_tool_overrides(
            session.id,
            ConsoleSessionToolOverrides(
                disabled_tools=frozenset({"local:fs_write"}),
                revision=2,
                read_status=ToolOverrideReadStatus.CORRUPT,
            ),
        )


def test_corrupt_or_unhydrated_overrides_flag_blocks_send():
    store = ConsoleChatStore()
    session = store.ensure_session()
    store.set_tool_overrides(
        session.id,
        ConsoleSessionToolOverrides(
            read_status=ToolOverrideReadStatus.CORRUPT,
            error_detail="corrupt",
        ),
    )
    assert session.tool_overrides.blocks_send is True
    with pytest.raises(ValueError, match="unhydrated or corrupt"):
        with_tool_toggled(session.tool_overrides, "local:fs_write")

    store.set_tool_overrides(
        session.id,
        ConsoleSessionToolOverrides(read_status=ToolOverrideReadStatus.UNHYDRATED),
    )
    assert session.tool_overrides.blocks_send is True

    recovered = store.reset_tool_overrides(session.id)
    assert recovered.blocks_send is False
    assert recovered.read_status is ToolOverrideReadStatus.ABSENT


def test_new_session_starts_clean_and_ephemeral_stays_memory_only(tmp_path):
    db, persistence, store, s1, _controller, _runtime = _make_runtime_case(tmp_path)
    try:
        assert is_untouched_default_session(s1, [], "", ()) is True
        store.set_tool_overrides(
            s1.id, with_tool_toggled(s1.tool_overrides, "raw_shell:shell_exec")
        )
        assert is_untouched_default_session(s1, [], "", ()) is False

        s2 = store.create_session(title="Fresh chat")
        assert s2.tool_overrides.disabled_tools == frozenset()
        assert s2.tool_overrides.read_status is ToolOverrideReadStatus.ABSENT
        assert s2.tool_overrides_durable_revision == 0

        eph = store.create_session(
            title="Temp",
            ephemeral=True,
            settings=ConsoleSessionSettings(provider="openai", model="gpt-4o-mini"),
        )
        store.set_tool_overrides(
            eph.id, with_tool_toggled(eph.tool_overrides, "local:fs_write")
        )
        assert store.persist_session_if_needed(eph.id) is None
        with db.transaction() as cur:
            assert (
                cur.execute(
                    "SELECT COUNT(*) FROM console_tool_override_preferences"
                ).fetchone()[0]
                == 0
            )

        # Promoting an ephemeral session flushes its tool overrides atomically
        store.append_message(eph.id, role=ConsoleMessageRole.USER, content="temp prompt")
        store.append_message(eph.id, role=ConsoleMessageRole.ASSISTANT, content="temp reply")
        promoted_cid = store.promote_ephemeral_session(eph.id)
        assert promoted_cid
        assert eph.ephemeral is False
        assert eph.tool_overrides_durable_revision == 1
        saved = persistence.get_conversation_tool_overrides(promoted_cid)
        assert saved.read_status is ToolOverrideReadStatus.VALID
        assert saved.disabled_tools == frozenset({"local:fs_write"})
        assert saved.revision == 1
    finally:
        _close_case(db, store)


@pytest.mark.asyncio
async def test_dispatch_and_submit_refuse_blocks_send_with_distinct_copy(tmp_path):
    db, _persistence, store, session, controller, runtime = _make_runtime_case(tmp_path)
    try:
        store.set_session_draft(session.id, "hello")
        selection = ConsoleTurnCaptureSelection(
            provider_selection=ConsoleProviderSelection(
                provider="openai", explicit_model="gpt-4o-mini"
            ),
            presentation_context=None,
            rag_defaults={},
            tool_configuration={"agent_runtime_enabled": False},
            skill_workspace_id=None,
            project_bindings_eligible=False,
            agent_runtime_enabled=False,
        )
        launch, rev, _notice = runtime.snapshot_console_staged_evidence(session.id)

        store.set_tool_overrides(
            session.id,
            ConsoleSessionToolOverrides(read_status=ToolOverrideReadStatus.UNHYDRATED),
        )
        unhydrated_intent = ConsoleReceivedTurnIntent(
            turn_id="turn-unhydrated",
            session_id=session.id,
            inputs=store.session_input_snapshot(session.id),
            selection=selection,
            staged_evidence_launch=launch,
            staged_evidence_revision=rev,
            view_attachment_generation=0,
        )
        with pytest.raises(RuntimeError) as unhydrated_exc:
            runtime.accept_received_intent(unhydrated_intent)

        submit_unhydrated = await controller.submit_draft("hello", session_id=session.id)
        assert submit_unhydrated.accepted is False

        with pytest.raises(RuntimeError) as capture_unhydrated:
            capture_console_turn_configuration(
                SimpleNamespace(),
                store,
                session.id,
                provider_selection=selection.provider_selection,
                scratch_space=None,
                presentation_context=None,
                rag_defaults={},
                tool_configuration={"agent_runtime_enabled": False},
                project_authority=None,
                skill_workspace_id=None,
                character_repository=None,
                tool_policy_profile_id="default",
                persona_policy_rules=(),
                mcp_definition_maximum={},
            )

        store.set_tool_overrides(
            session.id,
            ConsoleSessionToolOverrides(
                read_status=ToolOverrideReadStatus.CORRUPT,
                error_detail="bad row",
            ),
        )
        corrupt_intent = ConsoleReceivedTurnIntent(
            turn_id="turn-corrupt",
            session_id=session.id,
            inputs=store.session_input_snapshot(session.id),
            selection=selection,
            staged_evidence_launch=launch,
            staged_evidence_revision=rev,
            view_attachment_generation=0,
        )
        with pytest.raises(RuntimeError) as corrupt_exc:
            runtime.accept_received_intent(corrupt_intent)

        submit_corrupt = await controller.submit_draft("hello", session_id=session.id)
        assert submit_corrupt.accepted is False

        assert str(unhydrated_exc.value) != str(corrupt_exc.value)
        assert "Recovery required" in str(corrupt_exc.value)
        assert submit_unhydrated.visible_copy != submit_corrupt.visible_copy
        assert str(capture_unhydrated.value) == str(unhydrated_exc.value)

        # Resend / retry must also fail closed when overrides are CORRUPT
        from tldw_chatbook.Chat.console_turn_resend import resend_turn

        user_msg = store.append_message(
            session.id, role=ConsoleMessageRole.USER, content="broken send"
        )
        failed_reply = store.append_message(
            session.id,
            role=ConsoleMessageRole.ASSISTANT,
            content="",
        )
        store.mark_message_failed(failed_reply.id)
        resend_corrupt = await resend_turn(controller, user_msg.id)
        assert resend_corrupt.accepted is False
        assert "Recovery required" in resend_corrupt.visible_copy
    finally:
        await runtime.dispose()
        _close_case(db, store)


def test_commit_durable_turn_flushes_tool_overrides_atomically_and_rolls_back(
    tmp_path, monkeypatch
):
    db, persistence, store, session, _controller, _runtime = _make_runtime_case(tmp_path)
    try:
        updated = with_tool_toggled(session.tool_overrides, "local:fs_write")
        updated = with_tool_toggled(updated, "mcp:github::push_files")
        store.set_tool_overrides(session.id, updated)

        frozen_authority = ConsoleTurnLibraryAuthority(
            policy=ConsoleLibraryPolicySnapshot(
                auto_retrieve=ConsoleAutoRetrieve.NEVER,
                assistant_access=ConsoleAssistantLibraryAccess.BLOCKED,
                policy_revision=None,
                source="new_session",
            ),
            direct_library_tools=False,
            source_types=AUTOMATIC_LIBRARY_SOURCE_TYPES,
            scope_snapshot=ConsoleLibraryItemScopeSnapshot((), (), True),
            provider_intent=ConsoleProviderIntent("openai", "gpt-4o-mini", None),
            attempt_id="attempt-1",
        )
        resolved_dest = ConsoleResolvedDestination(
            provider="openai",
            model="gpt-4o-mini",
            endpoint_identity="https://api.openai.com/v1",
            egress_class=ConsoleEgressClass.PUBLIC_NETWORK,
        )
        acceptance = ConsoleDurableTurnAcceptance(
            conversation_id="conv-atomic-1",
            user_message_id="u-atomic-1",
            assistant_message_id="a-atomic-1",
            parent_message_id=None,
            user_content="hello",
            attachments=(),
            preparation_id="prep-atomic-1",
            attempt_id="attempt-1",
            origin="manual",
            queue_entry_id=None,
            frozen_authority=frozen_authority,
            resolved_destination=resolved_dest,
            reconstructability=ConsoleDispatchReconstructability(
                False,
                False,
                False,
                None,
            ),
            contributions=(),
        )

        # Force failure inside commit_durable_turn after conversation & override writes
        orig_insert = persistence.console_dispatch_repository.insert_with_messages

        def _fail_insert(*_args, **_kwargs):
            raise RuntimeError("injected insert failure")

        monkeypatch.setattr(
            persistence.console_dispatch_repository,
            "insert_with_messages",
            _fail_insert,
        )
        with pytest.raises(RuntimeError, match="injected insert failure"):
            persistence.commit_durable_turn(
                acceptance=acceptance,
                policy_candidate=store.session_library_policy_candidate(session.id),
                conversation_kwargs={"conversation_title": "Should rollback"},
                tool_overrides=session.tool_overrides,
            )
        with db.transaction() as cur:
            assert (
                cur.execute(
                    "SELECT COUNT(*) FROM conversations WHERE id=?",
                    ("conv-atomic-1",),
                ).fetchone()[0]
                == 0
            )
            assert (
                cur.execute(
                    "SELECT COUNT(*) FROM console_tool_override_preferences WHERE conversation_id=?",
                    ("conv-atomic-1",),
                ).fetchone()[0]
                == 0
            )

        # Now let commit_durable_turn succeed atomically
        monkeypatch.setattr(
            persistence.console_dispatch_repository,
            "insert_with_messages",
            orig_insert,
        )
        persistence.commit_durable_turn(
            acceptance=acceptance,
            policy_candidate=store.session_library_policy_candidate(session.id),
            conversation_kwargs={"conversation_title": "Committed chat"},
            tool_overrides=session.tool_overrides,
        )
        with db.transaction() as cur:
            loaded = read_tool_overrides(cur, "conv-atomic-1")
        assert loaded.read_status is ToolOverrideReadStatus.VALID
        assert loaded.revision == 1
        assert loaded.disabled_tools == frozenset(
            {"local:fs_write", "mcp:github::push_files"}
        )

        # Subsequent persistence helper updates increment CAS revision cleanly
        next_val = with_tool_toggled(loaded, "raw_shell:shell_exec")
        saved = persistence.save_conversation_tool_overrides(
            conversation_id="conv-atomic-1",
            expected_revision=1,
            value=next_val,
        )
        assert saved.revision == 2
        assert "raw_shell:shell_exec" in saved.disabled_tools

        reset_val = persistence.reset_conversation_tool_overrides("conv-atomic-1")
        assert reset_val.read_status is ToolOverrideReadStatus.ABSENT
        assert (
            persistence.get_conversation_tool_overrides("conv-atomic-1").read_status
            is ToolOverrideReadStatus.ABSENT
        )
    finally:
        _close_case(db, store)


@pytest.mark.asyncio
async def test_controller_first_turn_durable_commit_publishes_override_revision(
    tmp_path,
):
    db, persistence, store, session, _controller, _runtime = _make_runtime_case(tmp_path)
    try:
        gateway = _SimpleTestGateway()
        controller = ConsoleChatController(store=store, provider_gateway=gateway)
        store.set_tool_overrides(
            session.id, with_tool_toggled(session.tool_overrides, "local:fs_write")
        )
        res = await controller.submit_draft("first message", session_id=session.id)
        assert res.accepted is True
        cid = session.persisted_conversation_id
        assert cid is not None
        assert session.tool_overrides_durable_revision == 1
        saved = persistence.get_conversation_tool_overrides(cid)
        assert saved.read_status is ToolOverrideReadStatus.VALID
        assert saved.revision == 1
        assert saved.disabled_tools == frozenset({"local:fs_write"})
    finally:
        _close_case(db, store)


@pytest.mark.asyncio
async def test_resume_hydration_and_lifecycle_preserve_overrides(tmp_path):
    db, persistence, store, session, _controller, _runtime = _make_runtime_case(tmp_path)
    try:
        store.set_tool_overrides(
            session.id, with_tool_toggled(session.tool_overrides, "local:fs_write")
        )
        u = store.append_message(
            session.id, role=ConsoleMessageRole.USER, content="hi", persist=True
        )
        a = store.append_message(
            session.id, role=ConsoleMessageRole.ASSISTANT, content="hello", persist=True
        )
        cid = session.persisted_conversation_id
        assert cid is not None
        saved = persistence.get_conversation_tool_overrides(cid)
        assert saved.disabled_tools == frozenset({"local:fs_write"})
        assert saved.revision == 1
        assert session.tool_overrides_durable_revision == 1

        # Rewind preserves overrides
        store.set_active_leaf(session.id, u.id)
        assert session.tool_overrides.disabled_tools == frozenset({"local:fs_write"})
        store.set_active_leaf(session.id, a.id)

        # Settings/model switch preserves overrides
        store.replace_session_settings(
            session.id, ConsoleSessionSettings(provider="anthropic", model="claude-test")
        )
        assert session.tool_overrides.disabled_tools == frozenset({"local:fs_write"})

        # Character roleplay switch preserves overrides
        store.swap_session_character_roleplay(
            session.id,
            character_name="Guide",
            system_template="You are {{char}}.",
            greeting_template="",
            global_default="User",
        )
        assert session.tool_overrides.disabled_tools == frozenset({"local:fs_write"})

        # Archive & unarchive keeps DB overrides intact
        version = db.get_conversation_by_id(cid)["version"]
        assert db.soft_delete_conversation(cid, expected_version=version)
        with db.transaction() as cur:
            cur.execute("UPDATE conversations SET deleted=0 WHERE id=?", (cid,))
        assert (
            persistence.get_conversation_tool_overrides(cid).disabled_tools
            == frozenset({"local:fs_write"})
        )

        # Deferred off-loop hydration starts UNHYDRATED and resolves via hydrate_tool_overrides
        store2 = ConsoleChatStore(persistence=persistence)
        try:
            resumed = store2.restore_persisted_session(
                title="Deferred resume",
                workspace_id=None,
                persisted_conversation_id=cid,
                all_nodes=[],
                defer_tool_overrides_hydration=True,
            )
            assert resumed.tool_overrides.read_status is ToolOverrideReadStatus.UNHYDRATED
            assert resumed.tool_overrides.blocks_send is True
            hydrated = await store2.hydrate_tool_overrides(resumed.id)
            assert hydrated.read_status is ToolOverrideReadStatus.VALID
            assert hydrated.disabled_tools == frozenset({"local:fs_write"})
            assert resumed.tool_overrides_durable_revision == 1

            # The row is damaged while the chat is open.
            with db.transaction() as cur:
                cur.execute(
                    "UPDATE console_tool_override_preferences SET overrides_json=? WHERE conversation_id=?",
                    ('{"v":1,"disabled":["runtime:find_tools"]}', cid),
                )
            tree = {"conversation": db.get_conversation_by_id(cid), "root_threads": []}

            async def resume(target, *, prepare):
                app = SimpleNamespace(chachanotes_db=db)
                prepared = (
                    await prepare_console_session_data(
                        app=app, store=target, conversation_id=cid, tree=tree
                    )
                    if prepare
                    else None
                )
                return await hydrate_console_session(
                    app=app,
                    store=target,
                    conversation_id=cid,
                    tree=tree,
                    settings=None,
                    prepared_data=prepared,
                    activate=False,
                )

            # Resuming an open chat joins its session (ADR-244), whose own
            # restrictions stay in force whatever the row now holds.
            reopened = await resume(store2, prepare=True)
            assert reopened is resumed
            assert reopened.tool_overrides.disabled_tools == frozenset({"local:fs_write"})
        finally:
            _close_case(None, store2)

        # The next cold open reads the damaged row and fails closed: with the
        # bulk reads handed in, and with the read the Console's own resume does.
        for prepare in (True, False):
            cold_store = ConsoleChatStore(persistence=persistence)
            try:
                corrupt_session = await resume(cold_store, prepare=prepare)
                assert (
                    corrupt_session.tool_overrides.read_status
                    is ToolOverrideReadStatus.CORRUPT
                )
                assert corrupt_session.tool_overrides.blocks_send is True
            finally:
                _close_case(None, cold_store)
    finally:
        _close_case(db, store)


def test_fork_copies_tool_overrides_and_refuses_corrupt_and_fences_mutations(tmp_path):
    db, persistence, store, session, _controller, _runtime = _make_runtime_case(tmp_path)
    try:
        store.set_tool_overrides(
            session.id, with_tool_toggled(session.tool_overrides, "local:fs_write")
        )
        store.append_message(
            session.id, role=ConsoleMessageRole.USER, content="Question", persist=True
        )
        assistant = store.append_message(
            session.id, role=ConsoleMessageRole.ASSISTANT, content="Answer", persist=True
        )
        asyncio.run(store.hydrate_session_library_policy(session.id))

        # 1. Temporary fork preserves disabled_tools without writing DB
        fence_temp = store.issue_fork_fence(assistant.id)
        snap_temp = store.stage_fork_snapshot(
            fence_temp,
            title="Temp fork",
            fork_session_id="temp-fork-sess",
            fork_conversation_id=None,
            destination_durable=False,
        )
        temp_sess = store.register_fork_snapshot(snap_temp, activate=False)
        assert temp_sess.ephemeral is True
        assert temp_sess.tool_overrides.disabled_tools == frozenset({"local:fs_write"})
        assert temp_sess.tool_overrides_durable_revision == 0

        def _fork_kwargs(snapshot):
            cfg = snapshot.configuration
            return {
                "conversation_title": snapshot.title,
                "scope_type": "global",
                "workspace_id": None,
                "system_prompt": cfg.settings.system_prompt,
                "runtime_backend": cfg.runtime_backend,
                "assistant_kind": cfg.assistant_kind,
                "assistant_id": cfg.assistant_id,
                "assistant_authority_id": cfg.assistant_authority_id,
                "persona_memory_mode": cfg.persona_memory_mode,
                "character_id": cfg.character_id,
                "character_name": cfg.character_name,
                "speech_preferences": cfg.speech_preferences,
                "thinking_history_policy": cfg.thinking_history_policy,
            }

        # 2. Durable fork persists copied row atomically and sets durable revision
        fence_dur = store.issue_fork_fence(assistant.id)
        snap_dur = store.stage_fork_snapshot(
            fence_dur,
            title="Durable fork",
            fork_session_id="dur-fork-sess",
            fork_conversation_id="dur-fork-conv",
            destination_durable=True,
        )
        commit_res = persistence.fork_console_conversation_bundle(
            snapshot=snap_dur,
            conversation_kwargs=_fork_kwargs(snap_dur),
            policy_candidate=snap_dur.configuration.library_policy,
            project_context_json=encode_project_context_json(
                snap_dur.configuration.project_instruction_state
            ),
        )
        assert commit_res is not None
        dur_sess = store.register_fork_snapshot(snap_dur, activate=False)
        assert dur_sess.tool_overrides.disabled_tools == frozenset({"local:fs_write"})
        assert dur_sess.tool_overrides_durable_revision == 1
        db_fork_overrides = persistence.get_conversation_tool_overrides("dur-fork-conv")
        assert db_fork_overrides.disabled_tools == frozenset({"local:fs_write"})
        assert db_fork_overrides.revision == 1

        # 3. Temporary source -> durable fork persists overrides directly
        temp_a = store.messages_for_session(temp_sess.id)[-1]
        snap_from_temp = store.stage_fork_snapshot(
            store.issue_fork_fence(temp_a.id),
            title="Promoted fork",
            fork_session_id="temp-to-dur-sess",
            fork_conversation_id="temp-to-dur-conv",
            destination_durable=True,
        )
        persistence.fork_console_conversation_bundle(
            snapshot=snap_from_temp,
            conversation_kwargs=_fork_kwargs(snap_from_temp),
            policy_candidate=snap_from_temp.configuration.library_policy,
            project_context_json=encode_project_context_json(
                snap_from_temp.configuration.project_instruction_state
            ),
        )
        assert (
            persistence.get_conversation_tool_overrides("temp-to-dur-conv").disabled_tools
            == frozenset({"local:fs_write"})
        )

        # 4. Mutating overrides after issuing fork fence invalidates fence
        fence_stale = store.issue_fork_fence(assistant.id)
        store.set_tool_overrides(
            session.id,
            with_tool_toggled(session.tool_overrides, "raw_shell:shell_exec"),
        )
        assert store.validate_fork_fence(fence_stale) is False
        with pytest.raises(ValueError, match="source changed"):
            store.stage_fork_snapshot(
                fence_stale,
                title="Stale",
                fork_session_id="stale-sess",
                fork_conversation_id="stale-conv",
            )

        # 5. CORRUPT overrides refuse fork eligibility, fence issuance, and DB fork
        snap_for_corrupt = store.stage_fork_snapshot(
            store.issue_fork_fence(assistant.id),
            title="Corrupt fork",
            fork_session_id="dup-sess",
            fork_conversation_id="dup-conv",
            destination_durable=True,
        )
        store.set_tool_overrides(
            session.id,
            ConsoleSessionToolOverrides(
                read_status=ToolOverrideReadStatus.CORRUPT,
                error_detail="corrupt",
            ),
        )
        assert store.fork_eligibility(assistant.id).eligible is False
        with pytest.raises(ValueError):
            store.issue_fork_fence(assistant.id)

        with db.transaction() as cur:
            cur.execute(
                "UPDATE console_tool_override_preferences SET overrides_json=? WHERE conversation_id=?",
                ("{not-json", session.persisted_conversation_id),
            )
        assert (
            persistence.get_conversation_tool_overrides(
                session.persisted_conversation_id
            ).blocks_send
            is True
        )
        with pytest.raises(ToolOverrideConflictError):
            persistence.fork_console_conversation_bundle(
                snapshot=snap_for_corrupt,
                conversation_kwargs=_fork_kwargs(snap_for_corrupt),
                policy_candidate=snap_for_corrupt.configuration.library_policy,
                project_context_json=encode_project_context_json(
                    snap_for_corrupt.configuration.project_instruction_state
                ),
            )
        with db.transaction() as cur:
            assert (
                cur.execute(
                    "SELECT COUNT(*) FROM conversations WHERE id=?",
                    ("dup-conv",),
                ).fetchone()[0]
                == 0
            )
    finally:
        _close_case(db, store)


def test_send_capture_and_screen_roundtrip_preserve_disabled_tools():
    store = ConsoleChatStore()
    session = store.ensure_session()
    store.set_tool_overrides(
        session.id,
        with_tool_toggled(session.tool_overrides, "local:fs_write"),
    )
    snap = capture_console_turn_configuration(
        SimpleNamespace(),
        store,
        session.id,
        provider_selection=ConsoleProviderSelection(
            provider="openai", explicit_model="gpt-4o-mini"
        ),
        scratch_space=None,
        presentation_context=None,
        rag_defaults={},
        tool_configuration={"agent_runtime_enabled": True},
        project_authority=None,
        skill_workspace_id=None,
        character_repository=None,
        tool_policy_profile_id="default",
        persona_policy_rules=(),
        mcp_definition_maximum={},
    )
    assert snap.disabled_tools == frozenset({"local:fs_write"})

    # Toggling after capture does NOT alter the already-frozen configuration snapshot
    store.reset_tool_overrides(session.id)
    assert snap.disabled_tools == frozenset({"local:fs_write"})

    ctx = ConsoleTurnExecutionContext(
        configuration=snap,
        library_authority=ConsoleTurnLibraryAuthority(
            policy=ConsoleLibraryPolicySnapshot(
                auto_retrieve=ConsoleAutoRetrieve.NEVER,
                assistant_access=ConsoleAssistantLibraryAccess.BLOCKED,
                policy_revision=None,
                source="new_session",
            ),
            direct_library_tools=False,
            source_types=(),
            scope_snapshot=ConsoleLibraryItemScopeSnapshot((), (), True),
            provider_intent=ConsoleProviderIntent("openai", "gpt-4o-mini", None),
            attempt_id="a1",
        ),
        resolved_destination=ConsoleResolvedDestination(
            provider="openai",
            model="gpt-4o-mini",
            endpoint_identity="https://api.openai.com/v1",
            egress_class=ConsoleEgressClass.PUBLIC_NETWORK,
        ),
    )
    assert ctx.disabled_tools == frozenset({"local:fs_write"})

    # Screen state serialization round-trips both valid overrides and CORRUPT fail-closed state
    store.set_tool_overrides(
        session.id,
        ConsoleSessionToolOverrides(
            disabled_tools=frozenset({"mcp:srv::tool"}),
            revision=4,
            read_status=ToolOverrideReadStatus.VALID,
        ),
    )
    store.mark_tool_overrides_durable(session.id, 2, persisted_revision=3)
    store.mark_tool_overrides_durable(session.id, 5)
    assert session.tool_overrides_durable_revision == 5
    assert session.tool_overrides_persisted_revision == 3
    payload = ConsoleSessionController._console_session_to_state(session)
    owner = object.__new__(ConsoleSessionController)
    owner._current_chat_store_accessor = lambda: store
    restored = owner._console_session_from_state(payload)
    assert restored.tool_overrides == session.tool_overrides
    assert restored.tool_overrides_durable_revision == 5
    assert restored.tool_overrides_persisted_revision == 3

    with pytest.raises(TypeError):
        ConsoleTurnConfigurationSnapshot.capture(
            session_id=session.id,
            provider_selection=ConsoleProviderSelection(
                provider="openai", explicit_model="gpt-4o-mini"
            ),
            disabled_tools="local:fs_write",  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError):
        ConsoleTurnConfigurationSnapshot.capture(
            session_id=session.id,
            provider_selection=ConsoleProviderSelection(
                provider="openai", explicit_model="gpt-4o-mini"
            ),
            disabled_tools=b"local:fs_write",  # type: ignore[arg-type]
        )

    bad_payload = dict(payload)
    bad_payload["tool_overrides"] = {
        "disabled_tools": ["runtime:find_tools"],
        "revision": 1,
        "read_status": "valid",
    }
    bad_payload["tool_overrides_durable_revision"] = 3
    bad_payload["tool_overrides_persisted_revision"] = 3
    corrupt_restored = owner._console_session_from_state(bad_payload)
    assert corrupt_restored.tool_overrides.blocks_send is True
    assert corrupt_restored.tool_overrides.read_status is ToolOverrideReadStatus.CORRUPT
    assert corrupt_restored.tool_overrides_durable_revision == 0
    assert corrupt_restored.tool_overrides_persisted_revision == 0


@pytest.mark.asyncio
async def test_received_intent_bound_forwards_disabled_tools_and_queue_refuses_corrupt(
    tmp_path, monkeypatch
):
    from tldw_chatbook.Chat.console_chat_controller import QueueMutationStatus

    db, _persistence, store, session, controller, runtime = _make_runtime_case(tmp_path)
    try:
        store.set_session_draft(session.id, "hello runtime")
        updated = with_tool_toggled(session.tool_overrides, "local:fs_write")
        store.set_tool_overrides(session.id, updated)
        inputs = store.session_input_snapshot(session.id)
        launch, rev, _notice = runtime.snapshot_console_staged_evidence(session.id)
        selection = ConsoleTurnCaptureSelection(
            provider_selection=ConsoleProviderSelection(
                provider="openai", explicit_model="gpt-4o-mini"
            ),
            presentation_context=None,
            rag_defaults={},
            tool_configuration={"agent_runtime_enabled": True},
            skill_workspace_id=None,
            project_bindings_eligible=False,
            agent_runtime_enabled=True,
        )
        intent = ConsoleReceivedTurnIntent(
            turn_id="turn-valid-1",
            session_id=session.id,
            inputs=inputs,
            selection=selection,
            staged_evidence_launch=launch,
            staged_evidence_revision=rev,
            view_attachment_generation=0,
        )
        captured_requests = []

        async def _fake_run_custodied_turn(record, **_kwargs):
            captured_requests.append(record.request)
            return SimpleNamespace(accepted=True)

        monkeypatch.setattr(runtime, "_run_custodied_turn", _fake_run_custodied_turn)
        turn_id = runtime.accept_received_intent(intent)
        record = runtime._turn_custody[turn_id]
        await record.task
        assert len(captured_requests) == 1
        assert captured_requests[0].configuration.disabled_tools == frozenset(
            {"local:fs_write"}
        )

        # Mutating overrides after capture makes dispatch fail the fence
        stale_intent = ConsoleReceivedTurnIntent(
            turn_id="turn-stale-1",
            session_id=session.id,
            inputs=inputs,
            selection=selection,
            staged_evidence_launch=launch,
            staged_evidence_revision=rev,
            view_attachment_generation=0,
        )
        store.set_tool_overrides(
            session.id, with_tool_toggled(updated, "raw_shell:shell_exec")
        )
        with pytest.raises(RuntimeError, match="changed"):
            runtime.accept_received_intent(stale_intent)

        # Queuing while CORRUPT is rejected with INVALID status
        store.set_tool_overrides(
            session.id,
            ConsoleSessionToolOverrides(
                read_status=ToolOverrideReadStatus.CORRUPT,
                error_detail="corrupt",
            ),
        )
        q_res = await controller.queue_prompt(
            session.id,
            text="queued msg",
            expected_revision=controller.prompt_queue_registry.snapshot(session.id).revision,
        )
        assert q_res.status is QueueMutationStatus.INVALID
        assert "Recovery required" in q_res.detail
    finally:
        await runtime.dispose()
        _close_case(db, store)


@pytest.mark.asyncio
async def test_controller_and_resend_routes_return_structured_refusals_on_blocks_send(
    tmp_path, monkeypatch
):
    from tldw_chatbook.Chat.console_chat_controller import (
        ConsoleRunStatus,
        QueueMutationStatus,
    )
    from tldw_chatbook.Chat.console_turn_resend import resend_turn

    db, _persistence, store, session, controller, runtime = _make_runtime_case(tmp_path)
    try:
        # Prepare a real persisted user+assistant exchange while valid
        store.set_tool_overrides(
            session.id, with_tool_toggled(session.tool_overrides, "local:fs_write")
        )
        user_msg = store.append_message(
            session.id,
            role=ConsoleMessageRole.USER,
            content="first turn",
            persist=True,
            attachments=(
                MessageAttachment(
                    data=b"\x89PNG-fake",
                    mime_type="image/png",
                    display_name="a.png",
                    position=0,
                ),
            ),
        )
        assistant_msg = store.append_message(
            session.id,
            role=ConsoleMessageRole.ASSISTANT,
            content="first answer",
            persist=True,
        )
        store.mark_tool_overrides_durable(session.id, 1)

        # Broken attachment turn at active tip for _resend_turn
        broken_user = store.append_message(
            session.id,
            role=ConsoleMessageRole.USER,
            content="attachment turn",
            persist=True,
            attachments=(
                MessageAttachment(
                    data=b"\x89PNG-fake",
                    mime_type="image/png",
                    display_name="b.png",
                    position=0,
                ),
            ),
        )
        failed_msg = store.append_message(
            session.id,
            role=ConsoleMessageRole.ASSISTANT,
            content="",
        )
        store.mark_message_failed(failed_msg.id)

        # Switch overrides to CORRUPT (blocks_send=True)
        store.set_tool_overrides(
            session.id,
            ConsoleSessionToolOverrides(
                read_status=ToolOverrideReadStatus.CORRUPT,
                error_detail="corrupt row",
            ),
        )

        def _never_resolve(_session_id):
            raise AssertionError("resolve_turn_configuration_snapshot must not run")

        monkeypatch.setattr(controller, "resolve_turn_configuration_snapshot", _never_resolve)

        # 1. regenerate_message returns _block cleanly and does NOT stay in VALIDATING
        regen = await controller.regenerate_message(assistant_msg.id)
        assert regen.accepted is False
        assert "Recovery required" in regen.visible_copy
        assert controller._run_states[session.id].status is ConsoleRunStatus.BLOCKED

        # 2. edit_and_resend_message returns _block cleanly
        edit_res = await controller.edit_and_resend_message(user_msg.id, "edited turn")
        assert edit_res.accepted is False
        assert "Recovery required" in edit_res.visible_copy
        assert controller._run_states[session.id].status is ConsoleRunStatus.BLOCKED

        # 3. _resend_turn with attachments refuses before resolve_turn_configuration_snapshot
        resend_att = await resend_turn(controller, broken_user.id)
        assert resend_att.accepted is False
        assert "Recovery required" in resend_att.visible_copy

        # 4. edit_queued_prompt returns QueueMutationStatus.INVALID cleanly before resolve
        edit_q = controller.edit_queued_prompt(
            session.id,
            entry_id="entry-1",
            text="edited queued",
            expected_revision=0,
        )
        assert edit_q.status is QueueMutationStatus.INVALID
        assert "Recovery required" in edit_q.detail

        # 5. _manual_summary_planning returns _summarize_block cleanly
        controller._context_repository = SimpleNamespace()
        controller._compaction_service = SimpleNamespace()
        controller.provider_gateway = SimpleNamespace(
            prepare_chat_request=lambda *_a, **_kw: None
        )
        monkeypatch.setattr(
            controller,
            "_durable_context_snapshots",
            lambda _sid: [SimpleNamespace()],
        )
        monkeypatch.setattr(
            controller,
            "_manual_planning_snapshots",
            lambda _sid, _snaps: [SimpleNamespace()],
        )
        summary_res = await controller._manual_summary_planning(
            user_msg.id, from_here=True
        )
        assert summary_res.accepted is False
        assert "Recovery required" in summary_res.visible_copy
        assert controller._run_states[session.id].status is ConsoleRunStatus.BLOCKED

        # 6. _resume_provider_continuation records provider_continuation_warning and returns False
        controller.provider_gateway = SimpleNamespace(
            expand_provider_continuation=lambda *_a, **_kw: None
        )
        controller._agent_bridge = SimpleNamespace()
        assistant_msg.provider_continuation_message_version = 1
        assistant_msg.provider_continuation_remote = False
        checkpoint = SimpleNamespace(state="active", rounds=())
        resumed = await controller._resume_provider_continuation(
            action="resume",
            message=assistant_msg,
            checkpoint=checkpoint,  # type: ignore[arg-type]
            session_id=session.id,
            expected_message_version=1,
        )
        assert resumed is False
        assert (
            "Recovery required"
            in (store.get_message(assistant_msg.id).provider_continuation_warning or "")
        )
    finally:
        await runtime.dispose()
        _close_case(db, store)
