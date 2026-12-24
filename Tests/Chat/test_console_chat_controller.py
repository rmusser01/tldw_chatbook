import asyncio
import copy
import json
import threading
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest

from Tests.Agents.hook_test_utils import trusted_hook_engine

from Tests.Chat.conftest import shut_down_controllers
from Tests.Chat.console_close_helpers import close_controller_session
from Tests.console_provider_doubles import until_provider_starts
from tldw_chatbook.Agents.agent_models import (
    normalize_tool_review,
    RUN_CANCELLED,
    RUN_DONE,
    RUN_ERROR,
    RunOutcome,
    ToolCall,
    ToolResult,
)
from tldw_chatbook.Agents.mcp_tool_provider import (
    TIMEOUT_REFUSAL,
    UNRESOLVED_REFUSAL,
    MCPPendingCall,
)
from tldw_chatbook.Agents import run_log as run_log_module
from tldw_chatbook.Chat.console_agent_bridge import ConsoleAgentBridge
from tldw_chatbook.Chat import console_chat_controller as controller_module
from tldw_chatbook.Chat import console_configuration_capture
from tldw_chatbook.Chat import console_history_budget
from tldw_chatbook.Chat.attachment_core import PendingAttachment
from tldw_chatbook.Chat.console_chat_controller import (
    ConsoleChatController,
    build_mcp_review_hook,
)
from tldw_chatbook.Chat.console_activity_receipts import (
    ConsoleActivityReceiptService,
)
from tldw_chatbook.Chat.console_prepared_request import build_console_request
from tldw_chatbook.Chat.console_trace_models import FrozenTracePolicy, new_opaque_id
from tldw_chatbook.Chat.console_trace_provenance import (
    ConsoleRequestRoute,
    ConsoleTraceCaptureMode,
    ProviderArtifactTraceProvenance,
    TraceProvenanceSource,
)
from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
from tldw_chatbook.Chat.console_provider_gateway import (
    ConsoleProviderGateway,
    ConsoleProviderResolution,
    ProviderProprietaryThinkingEvidence,
    ProviderThinkingDelta,
)
from tldw_chatbook.Chat.provider_continuation import parse_provider_continuation_json
from tldw_chatbook.Chat.console_chat_models import (
    ConsoleChatMessage,
    ConsoleDispatchRecoveryActionId,
    ConsoleDispatchRecoveryKind,
    ConsoleDispatchRecoveryState,
    ConsoleNextSendHistoryProjection,
    ConsoleMessageRole,
    ConsoleProviderSelection,
    ConsoleRunMarker,
    ConsoleRunState,
    ConsoleRunStatus,
    ConsoleStagedSource,
    ConsoleVariant,
    ConsoleVariantSet,
    ConsoleWorkspaceContext,
    MessageAttachment,
    console_dispatch_recovery_from_checkpoint,
)
from tldw_chatbook.Chat.console_session_settings import ConsoleSessionSettings
from tldw_chatbook.Chat.console_thinking_capture import ThinkingCapture
from tldw_chatbook.Chat.console_project_instructions import (
    ProjectInstructionControlState,
)
from tldw_chatbook.Chat.console_chat_store import (
    ConsoleChatStore as _ConsoleChatStore,
    ConsoleDispatchSettlementError,
)
from tldw_chatbook.Chat.console_dispatch_checkpoint import (
    ConsoleDispatchCheckpoint,
    ConsoleDispatchReconstructability,
    ConsoleDispatchCheckpointState,
    ConsoleDispatchResultStatus,
    ConsoleDispatchWriteResult,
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
    ConsoleLibraryPolicyDefaults,
    ConsoleLibraryPolicySnapshot,
)
from tldw_chatbook.Chat.console_turn_context import (
    ConsoleTurnConfigurationSnapshot,
    ConsoleTurnExecutionContext,
)
from tldw_chatbook.Chat.message_metadata import MessageMetadata
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.DB.VisualIdentity_DB import VisualIdentityRepository
from tldw_chatbook.Chat.message_metadata import MESSAGE_ORIGIN_HOOK
from tldw_chatbook.MCP.permission_store import EffectiveToolState
from tldw_chatbook.Tool_Packs.binding import ToolProfileLifecycleCoordinator
from tldw_chatbook.DB.AgentRuns_DB import AgentRunsDB
from Tests.Chat.console_controller_factory import bind_app

# TASK-38111: a send reaches hook admission (read_hooks_config_snapshot) and
# the controller reads config elsewhere too, which the per-test
# TLDW_CONFIG_PATH redirect refuses (RecoveryRequired
# raw_source_selection_changed; hook admission reports it as "Hooks
# unavailable"). Keep the collection-time sandbox profile for the whole file.
# TASK-42155: every controller a test or its rig builds is shut down at
# teardown (Tests/Chat/conftest.py).
pytestmark = [
    pytest.mark.bootstrap_profile,
    pytest.mark.usefixtures("shut_down_console_controllers"),
]


class ConsoleChatStore(_ConsoleChatStore):
    """Ephemeral test store with a permissive frozen policy ceiling."""

    def __init__(self, **kwargs):
        # Individual tests replace the live coordinator to select ALLOWED,
        # BLOCKED, AUTOMATIC, or NEVER. Runtime custody intersects that live
        # selection with the session's frozen maximum, so keep the maximum
        # permissive here rather than accidentally overriding the fake under
        # test with the production fail-closed defaults.
        kwargs.setdefault(
            "library_policy_defaults",
            ConsoleLibraryPolicyDefaults(
                auto_retrieve=ConsoleAutoRetrieve.NEVER,
                assistant_access=ConsoleAssistantLibraryAccess.ALLOWED,
            ),
        )
        super().__init__(**kwargs)

    def create_session(self, **kwargs):
        kwargs.setdefault("ephemeral", self.persistence is None)
        return super().create_session(**kwargs)


class BlockedGateway:
    async def resolve_for_send(self, selection):
        return type(
            "Resolution",
            (),
            {
                "ready": False,
                "visible_copy": "Provider blocked: select a model",
            },
        )()


class RaisingProbeGateway:
    async def resolve_for_send(self, selection):
        raise RuntimeError("probe boom")


class StreamingGateway:
    async def resolve_for_send(self, selection):
        return type(
            "Resolution",
            (),
            {
                "ready": True,
                "provider": "llama_cpp",
                "model": "test-model",
                "base_url": "http://127.0.0.1:9099",
                "visible_copy": "",
                "resolved_destination": ConsoleResolvedDestination(
                    provider="llama_cpp",
                    model="test-model",
                    endpoint_identity="http://127.0.0.1:9099",
                    egress_class=ConsoleEgressClass.ON_DEVICE,
                ),
            },
        )()

    async def stream_chat(self, resolution, messages, **kwargs):
        for chunk in ("hel", "lo"):
            yield chunk


def _library_authority(attempt_id: str) -> ConsoleTurnLibraryAuthority:
    return ConsoleTurnLibraryAuthority(
        policy=ConsoleLibraryPolicySnapshot(
            auto_retrieve=ConsoleAutoRetrieve.AUTOMATIC,
            assistant_access=ConsoleAssistantLibraryAccess.BLOCKED,
            policy_revision=1,
            source="durable",
        ),
        direct_library_tools=True,
        source_types=AUTOMATIC_LIBRARY_SOURCE_TYPES,
        scope_snapshot=ConsoleLibraryItemScopeSnapshot((), (), True),
        provider_intent=ConsoleProviderIntent("openai", "model-a", None),
        attempt_id=attempt_id,
    )


def _begin_controller_disclosure(
    store: ConsoleChatStore,
    session_id: str,
    *,
    content: str = "",
) -> tuple[object, ConsoleTurnExecutionContext]:
    local = ConsoleResolvedDestination(
        provider="llama_cpp",
        model="model-a",
        endpoint_identity="http://127.0.0.1:9099",
        egress_class=ConsoleEgressClass.ON_DEVICE,
    )
    external = ConsoleResolvedDestination(
        provider="openai",
        model="model-a",
        endpoint_identity="https://api.openai.com",
        egress_class=ConsoleEgressClass.PUBLIC_NETWORK,
    )
    baseline = store.append_message(
        session_id,
        role=ConsoleMessageRole.ASSISTANT,
        content="",
    )
    store.begin_session_library_destination_attempt(
        session_id,
        _library_authority("attempt-baseline"),
        local,
        baseline.id,
    )
    store.append_stream_chunk(baseline.id, "baseline")
    store.mark_message_complete(baseline.id)
    placeholder = store.append_message(
        session_id,
        role=ConsoleMessageRole.ASSISTANT,
        content=content,
    )
    active_authority = _library_authority("attempt-active")
    store.begin_session_library_destination_attempt(
        session_id,
        active_authority,
        external,
        placeholder.id,
    )
    context = ConsoleTurnExecutionContext(
        configuration=ConsoleTurnConfigurationSnapshot.capture(
            session_id=session_id,
            provider_selection=ConsoleProviderSelection(
                provider="openai",
                explicit_model="model-a",
            ),
            tool_configuration={"agent_runtime_enabled": True},
        ),
        library_authority=active_authority,
        resolved_destination=external,
    )
    return placeholder, context


class RecordingStreamingGateway(StreamingGateway):
    def __init__(self):
        self.messages_seen = None

    async def stream_chat(self, resolution, messages, **kwargs):
        self.messages_seen = messages
        yield "ok"


class CharacterEmoteStreamingGateway(StreamingGateway):
    def __init__(self, *chunks: str):
        self.chunks = chunks
        self.messages_seen = None

    async def stream_chat(self, resolution, messages, **kwargs):
        self.messages_seen = messages
        for chunk in self.chunks:
            yield chunk


@pytest.mark.asyncio
@pytest.mark.parametrize("raises", [False, True])
async def test_console_holds_captured_tool_profile_lease_through_run_outcome(
    raises: bool,
) -> None:
    store = ConsoleChatStore()
    session = store.create_session(title="Lease test")
    assistant, context = _begin_controller_disclosure(store, session.id)
    context = ConsoleTurnExecutionContext(
        configuration=replace(
            context.configuration,
            tool_policy_profile_id="research",
        ),
        library_authority=context.library_authority,
        resolved_destination=context.resolved_destination,
    )
    lifecycle = ToolProfileLifecycleCoordinator()
    controller = ConsoleChatController(
        store=store,
        provider_gateway=StreamingGateway(),
    )
    controller.tool_profile_lifecycle = lifecycle
    expected = object()

    async def run_inner(**_kwargs):
        assert lifecycle.active_lease_count("research") == 1
        assert lifecycle.active_lease_count("default") == 0
        if raises:
            raise RuntimeError("run failed")
        return expected

    controller._stream_assistant_response_inner = run_inner
    arguments = {
        "resolution": object(),
        "provider_messages": [],
        "assistant_message_id": assistant.id,
        "route": ConsoleRequestRoute.FRESH,
        "turn_context": context,
    }

    if raises:
        with pytest.raises(RuntimeError, match="run failed"):
            await controller._stream_assistant_response(**arguments)
    else:
        assert await controller._stream_assistant_response(**arguments) is expected

    assert lifecycle.active_lease_count("research") == 0


def test_console_captured_profile_lease_scope_supports_recovery_runs() -> None:
    lifecycle = ToolProfileLifecycleCoordinator()
    controller = ConsoleChatController(
        store=ConsoleChatStore(),
        provider_gateway=StreamingGateway(),
    )
    controller.tool_profile_lifecycle = lifecycle
    turn_context = SimpleNamespace(tool_policy_profile_id="research")

    with controller_module._captured_tool_profile_lease(controller, turn_context):
        assert lifecycle.active_lease_count("research") == 1

    assert lifecycle.active_lease_count("research") == 0


def _activate_character_emote_pack(
    db: CharactersRAGDB,
    character_id: int,
) -> dict:
    assets = []
    for index, (expression_key, label) in enumerate(
        (("happy", "Never expose this label"), ("custom:smug", "Nor this one")),
        start=1,
    ):
        assets.append(
            {
                "expression_key": expression_key,
                "original_expression_key": expression_key,
                "display_label": label,
                "source_filename": f"asset-{index}.webp",
                "storage_relpath": f"fixture/asset-{index}.webp",
                "content_type": "image/webp",
                "bytes": index,
                "sha256": f"{index:064x}",
                "width": 8,
                "height": 8,
                "source_context": {"fixture": True},
                "is_animated": False,
                "frame_count": 1,
            }
        )
    return VisualIdentityRepository(db).activate_pack(
        pack={
            "title": "Controller emote fixture",
            "default_expression_key": "happy",
            "source_kind": "manual",
            "source_context": {"source_id": "controller.emote.fixture"},
        },
        manifest={"schema_id": "fixture/v1"},
        assets=assets,
        actor_kind="character",
        actor_id=character_id,
    )


class CapturingGateway(StreamingGateway):
    def __init__(self):
        self.selection = None

    async def resolve_for_send(self, selection):
        self.selection = selection
        return await super().resolve_for_send(selection)


class ContinuationHistoryGateway(ConsoleProviderGateway):
    """Real preparation with an in-process dispatch sink."""

    def __init__(self):
        super().__init__(environ={})
        self.prepared = None
        self.prepare_kwargs = None

    async def resolve_for_send(self, selection):
        return ConsoleProviderResolution(
            provider="deepseek",
            base_url="https://api.deepseek.com/v1",
            model="deepseek-v4-flash",
            ready=True,
            readiness_key="deepseek",
            execution_key="deepseek",
            max_tokens=10,
            continuation_protocol="responses",
            resolved_destination=ConsoleResolvedDestination(
                provider="deepseek",
                model="deepseek-v4-flash",
                endpoint_identity="https://api.deepseek.com/v1",
                egress_class=ConsoleEgressClass.PUBLIC_NETWORK,
            ),
        )

    def prepare_chat_request(self, resolution, messages, **kwargs):
        self.prepare_kwargs = kwargs
        return super().prepare_chat_request(
            resolution,
            messages,
            context_window_override_tokens=600,
            **kwargs,
        )

    async def stream_chat(self, resolution, messages, **kwargs):
        self.prepared = messages
        yield "ok"


class ThinkingHistoryGateway(ContinuationHistoryGateway):
    async def resolve_for_send(self, selection):
        return ConsoleProviderResolution(
            provider="llama_cpp",
            base_url="http://127.0.0.1:9099",
            model="reasoner",
            ready=True,
            readiness_key="llama_cpp",
            execution_key="llama_cpp",
            max_tokens=10,
            thinking_stream_disposition="displayable",
            thinking_round_trip_version=1,
            resolved_destination=ConsoleResolvedDestination(
                provider="llama_cpp",
                model="reasoner",
                endpoint_identity="http://127.0.0.1:9099",
                egress_class=ConsoleEgressClass.ON_DEVICE,
            ),
        )

    def prepare_chat_request(self, resolution, messages, **kwargs):
        self.prepare_kwargs = kwargs
        return ConsoleProviderGateway.prepare_chat_request(
            self,
            resolution,
            messages,
            context_window_override_tokens=10_000,
            **kwargs,
        )


class WipBlockedGateway:
    visible_copy = "WIP: Console native provider 'openai' is not wired yet."

    async def resolve_for_send(self, selection):
        return type(
            "Resolution",
            (),
            {"ready": False, "visible_copy": self.visible_copy},
        )()


class FailingStreamingGateway(StreamingGateway):
    async def stream_chat(self, resolution, messages, **kwargs):
        yield "partial"
        raise RuntimeError("llama.cpp stream failed")


class FailingBeforeChunkGateway(StreamingGateway):
    async def stream_chat(self, resolution, messages, **kwargs):
        if getattr(resolution, "never_yield", False):
            yield ""
        raise RuntimeError("retry failed before streaming")


class EmptyStreamingGateway(StreamingGateway):
    async def stream_chat(self, resolution, messages, **kwargs):
        if getattr(resolution, "never_yield", False):
            yield ""


class EmptyHeartbeatStreamingGateway(StreamingGateway):
    async def stream_chat(self, resolution, messages, **kwargs):
        yield ""


class ThinkingStreamingGateway(StreamingGateway):
    def __init__(self, *items):
        self.items = items
        self.provider_contacts = 0

    async def resolve_for_send(self, selection):
        resolution = await super().resolve_for_send(selection)
        resolution.may_emit_thinking = True
        return resolution

    async def stream_chat(self, resolution, messages, **kwargs):
        self.provider_contacts += 1
        for item in self.items:
            if isinstance(item, BaseException):
                raise item
            yield item


def _last_failed_assistant(store, session_id=None):
    """Return the newest failed assistant message (skips failure system rows)."""
    messages = store.messages_for_session(session_id or store.active_session_id)
    return next(
        message
        for message in reversed(messages)
        if message.role is ConsoleMessageRole.ASSISTANT and message.status == "failed"
    )


class FakePersistence:
    # Since 7970fbcada (2026-11-01) a persisted chat's turn saves its mix-in
    # attempt before the provider, and refuses the send when the persistence
    # has no save or no ``db`` (TASK-38718, TASK-38947). A memory ``db`` keeps
    # the save and the retry read inline, as the native commit does.
    db = SimpleNamespace(is_memory_db=True)

    def __init__(self):
        self.created_conversations = []
        self.created_messages = []
        self.updated_messages = []
        self.mixin_attempts = {}
        self.console_library_policy_repository = SimpleNamespace(read=self._read_policy)
        self.console_dispatch_repository = self
        self._policy_snapshot = None
        self._checkpoint = None

    def save_conversation_mixin_attempt(
        self, conversation_id, *, batch, native_message_ids, pending_assistant=None
    ):
        del pending_assistant
        self.mixin_attempts[batch.attempt_id] = (
            conversation_id,
            native_message_ids[batch.assistant_message_id],
            batch.snapshot,
        )

    def get_conversation_mixin_attempt(
        self, conversation_id, *, assistant_message_id, attempt_id=None
    ):
        from tldw_chatbook.Chat.console_prompt_mixin_models import MixinReplayRead

        saved = self.mixin_attempts.get(attempt_id)
        if saved is None:
            return MixinReplayRead(
                "legacy" if attempt_id is None else "unavailable", None
            )
        if saved[:2] != (conversation_id, assistant_message_id):
            return MixinReplayRead("unavailable", None)
        return MixinReplayRead("recorded", saved[2])

    def _read_policy(self, conversation_id):
        del conversation_id
        return SimpleNamespace(durable_policy=object(), snapshot=self._policy_snapshot)

    def _cas_state(self, transition):
        checkpoint = self._checkpoint
        if checkpoint is None:
            return ConsoleDispatchWriteResult(
                ConsoleDispatchResultStatus.NOT_FOUND, None, None, None
            )
        checkpoint = replace(
            checkpoint,
            state=transition.new_state,
            checkpoint_revision=checkpoint.checkpoint_revision + 1,
            assistant_message_version=checkpoint.assistant_message_version + 1,
            attempt_id=transition.new_attempt_id,
        )
        self._checkpoint = checkpoint
        return ConsoleDispatchWriteResult(
            ConsoleDispatchResultStatus.COMMITTED,
            checkpoint,
            checkpoint.assistant_message_version,
            "fake-payload-hash",
        )

    cas_state = _cas_state

    def settle_with_assistant(self, settlement):
        checkpoint = self._checkpoint
        if checkpoint is None:
            return ConsoleDispatchWriteResult(
                ConsoleDispatchResultStatus.NOT_FOUND, None, None, None
            )
        self.updated_messages.append(
            {
                "message_id": settlement.assistant_message_id,
                "content": settlement.content,
                "image_data": None,
                "image_mime_type": None,
                "parent_message_id": None,
                "feedback": None,
                "update_parent": False,
                "update_feedback": False,
            }
        )
        self._checkpoint = None
        return ConsoleDispatchWriteResult(
            ConsoleDispatchResultStatus.COMMITTED,
            None,
            checkpoint.assistant_message_version + 1,
            "fake-terminal-hash",
        )

    def create_conversation(self, **kwargs):
        self.created_conversations.append(kwargs)
        return "conv-1"

    def commit_durable_turn(self, *, acceptance, policy_candidate, conversation_kwargs):
        """Model the atomic adapter contract for durable controller tests."""
        self._policy_snapshot = ConsoleLibraryPolicySnapshot(
            auto_retrieve=policy_candidate.auto_retrieve,
            assistant_access=policy_candidate.assistant_access,
            policy_revision=1,
            source="durable",
        )
        self.created_conversations.append(dict(conversation_kwargs))
        self.created_messages.extend(
            (
                {
                    "conversation_id": acceptance.conversation_id,
                    "sender": "user",
                    "content": acceptance.user_content,
                    "message_id": acceptance.user_message_id,
                },
                {
                    "conversation_id": acceptance.conversation_id,
                    "sender": "assistant",
                    "content": "",
                    "message_id": acceptance.assistant_message_id,
                },
            )
        )
        checkpoint = ConsoleDispatchCheckpoint(
            assistant_message_id=acceptance.assistant_message_id,
            user_message_id=acceptance.user_message_id,
            conversation_id=acceptance.conversation_id,
            preparation_id=acceptance.preparation_id,
            attempt_id=acceptance.attempt_id,
            state=ConsoleDispatchCheckpointState.ACCEPTED,
            checkpoint_revision=1,
            user_message_version=1,
            assistant_message_version=1,
            origin=acceptance.origin,
            queue_entry_id=acceptance.queue_entry_id,
            frozen_authority=acceptance.frozen_authority,
            resolved_destination=acceptance.resolved_destination,
            reconstructability=acceptance.reconstructability,
        )
        self._checkpoint = checkpoint
        return checkpoint

    def create_message(
        self,
        *,
        conversation_id,
        sender,
        content,
        image_data,
        image_mime_type,
        message_id=None,
        parent_message_id=None,
        feedback=None,
    ):
        kwargs = {
            "conversation_id": conversation_id,
            "sender": sender,
            "content": content,
            "image_data": image_data,
            "image_mime_type": image_mime_type,
            "message_id": message_id,
            "parent_message_id": parent_message_id,
            "feedback": feedback,
        }
        self.created_messages.append(kwargs)
        return f"msg-{len(self.created_messages)}"

    def update_message_content(
        self,
        *,
        message_id,
        content,
        image_data,
        image_mime_type,
        parent_message_id=None,
        feedback=None,
        update_parent=False,
        update_feedback=False,
    ):
        self.updated_messages.append(
            {
                "message_id": message_id,
                "content": content,
                "image_data": image_data,
                "image_mime_type": image_mime_type,
                "parent_message_id": parent_message_id,
                "feedback": feedback,
                "update_parent": update_parent,
                "update_feedback": update_feedback,
            }
        )
        return True

    def replace_assistant_generation_projection(
        self,
        *,
        message_id,
        content,
        thinking_blocks_json,
        provider_continuation_json,
        assistant_generation_state,
        usage_json,
        expected_version=None,
    ):
        committed_version = (expected_version or 0) + 1
        self.updated_messages.append(
            {
                "message_id": message_id,
                "content": content,
                "image_data": None,
                "image_mime_type": None,
                "thinking_blocks_json": thinking_blocks_json,
                "provider_continuation_json": provider_continuation_json,
                "assistant_generation_state": assistant_generation_state,
                "usage_json": usage_json,
            }
        )
        return committed_version


def _roleplay_controller_fixture() -> tuple[
    ConsoleChatController, ConsoleChatStore, object
]:
    """Build a character chat whose trusted projections still say User."""
    store = ConsoleChatStore()
    settings = ConsoleSessionSettings(
        provider="llama_cpp", system_prompt="Speak with User."
    )
    session = store.create_session(
        settings=settings,
        assistant_kind="character",
        character_name="Alraune",
    )
    session.character_system_template = "Speak with {{user}}."
    store.append_message(
        session.id,
        role=ConsoleMessageRole.ASSISTANT,
        content="Hello User.",
        metadata=MessageMetadata(
            template_kind="character_greeting",
            template_source="Hello {{user}}.",
        ),
    )
    session.user_display_name_override = "Captain Rowan"
    controller = ConsoleChatController(
        store=store,
        provider_gateway=StreamingGateway(),
        system_prompt="Speak with User.",
        global_user_display_name=lambda: "User",
    )
    return controller, store, session


def test_roleplay_provider_messages_use_live_system_and_greeting_projection():
    controller, store, session = _roleplay_controller_fixture()
    store.append_message(
        session.id,
        role=ConsoleMessageRole.USER,
        content="Say {{user}} literally",
    )
    store.append_message(
        session.id,
        role=ConsoleMessageRole.ASSISTANT,
        content="Generated {{user}} literally",
    )

    payload = controller._provider_messages_for_session(session.id)

    assert payload[0]["role"] == "system"
    assert payload[0]["content"].startswith("Speak with Captain Rowan.\n\n")
    assert payload[0]["content"].endswith("Hello Captain Rowan.")
    assert payload[1]["content"] == "Say {{user}} literally"
    assert payload[2]["content"] == "Generated {{user}} literally"
    assert all("Hello User" not in row["content"] for row in payload)


@pytest.mark.asyncio
async def test_roleplay_context_snapshot_matches_live_send_projection():
    controller, store, session = _roleplay_controller_fixture()
    store.append_message(
        session.id,
        role=ConsoleMessageRole.USER,
        content="Continue",
    )

    expected = controller._provider_messages_for_session(session.id)
    snapshot = await controller.build_context_snapshot(draft="")

    assert snapshot.next_send_payload["messages"] == expected
    assert snapshot.next_send_payload["system"] == [expected[0]]
    assert snapshot.current_messages[0].content == "Hello Captain Rowan."


def test_controller_creates_and_switches_sessions():
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())
    first = store.ensure_session(title="Chat 1")
    second = controller.new_session(title="Chat 2")

    assert store.active_session_id == second.id

    controller.switch_session(first.id)

    assert store.active_session_id == first.id


def test_controller_session_changes_clear_terminal_run_copy() -> None:
    """A session's own TERMINAL run copy is cleared only when it is the
    session being LEFT for another one -- never the session being arrived
    at, and never a session nothing has switched away from yet (spec §2:
    "clear the session you are leaving if terminal", implemented explicitly
    in `switch_session` -- see its own comment for why the id must be
    resolved before the store's active-session swap).
    """
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())
    first = store.ensure_session(title="Chat 1")

    controller._set_run_state(
        ConsoleRunState(ConsoleRunStatus.COMPLETED, "Response complete.")
    )
    second = controller.new_session(title="Chat 2")

    # `new_session()`'s clear call targets the just-created session (always
    # a no-op, since it starts idle) -- `first`'s own COMPLETED state is
    # untouched by creating a sibling.
    assert controller.run_state_for(first.id).status is ConsoleRunStatus.COMPLETED
    assert controller.run_state_for(first.id).visible_copy == "Response complete."
    assert controller.run_state_for(second.id).status is ConsoleRunStatus.IDLE

    # Leaving `second` (idle, non-terminal) for `first`: nothing to clear,
    # so the facade now shows `first`'s still-untouched COMPLETED state.
    controller.switch_session(first.id)
    assert controller.run_state.status is ConsoleRunStatus.COMPLETED

    # Put the CURRENTLY ACTIVE session (`first`) into a terminal state, then
    # leave it for `second`: this is the case `switch_session` actually
    # clears -- the session being LEFT, because it was terminal.
    controller._set_run_state(
        ConsoleRunState(ConsoleRunStatus.BLOCKED, "Provider blocked.")
    )
    controller.switch_session(second.id)

    assert controller.run_state_for(first.id).status is ConsoleRunStatus.IDLE
    assert controller.run_state_for(first.id).visible_copy == ""
    # `second` (the session arrived at) was never targeted by this switch.
    assert controller.run_state_for(second.id).status is ConsoleRunStatus.IDLE


def test_controller_session_changes_preserve_active_run_copy() -> None:
    """A non-terminal run state is never reset by session-change cleanup --
    `_clear_terminal_run_state`'s guard only fires for TERMINAL statuses.

    Parallel-agents spec §2: run state is per-session now, so this checks
    `first`'s OWN state survives a sibling session being created (rather
    than asserting the facade -- which after `new_session()` is viewing the
    brand-new sibling, not `first` -- shows the same value).
    """
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())
    first = store.ensure_session(title="Chat 1")

    controller._set_run_state(
        ConsoleRunState(ConsoleRunStatus.STREAMING, "Streaming response.")
    )
    second = controller.new_session(title="Chat 2")

    assert controller.run_state_for(first.id).status is ConsoleRunStatus.STREAMING
    assert controller.run_state_for(first.id).visible_copy == "Streaming response."

    controller._set_run_state(
        ConsoleRunState(ConsoleRunStatus.VALIDATING, "Validating provider."),
        session_id=second.id,
    )
    controller.switch_session(first.id)

    # Leaving `second` (VALIDATING -- non-terminal) for `first`: nothing to
    # clear either way, so `first`'s own untouched STREAMING state is what
    # the facade shows back.
    assert controller.run_state.status is ConsoleRunStatus.STREAMING
    assert controller.run_state.visible_copy == "Streaming response."
    # `second`'s own non-terminal state also survives being left.
    assert controller.run_state_for(second.id).status is ConsoleRunStatus.VALIDATING


def test_controller_new_session_accepts_settings_snapshot() -> None:
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())
    settings = ConsoleSessionSettings(provider="llama_cpp", model="configured-model")

    session = controller.new_session(title="Configured", settings=settings)

    assert store.active_session_id == session.id
    assert store.session_settings(session.id) == settings


def test_update_provider_selection_updates_all_selection_fields() -> None:
    controller = ConsoleChatController(
        store=ConsoleChatStore(),
        provider_gateway=StreamingGateway(),
    )
    selection = ConsoleProviderSelection(
        provider="local_llamacpp",
        base_url="http://127.0.0.1:9099",
        explicit_model="runtime-model",
        configured_model="configured-model",
        temperature=0.2,
        top_p=0.6,
        min_p=0.04,
        top_k=35,
        max_tokens=256,
        seed=99,
        presence_penalty=0.1,
        frequency_penalty=0.2,
        reasoning_effort="high",
        reasoning_summary="auto",
        verbosity="medium",
        thinking_effort="low",
        thinking_budget_tokens=2048,
        streaming=False,
        system_prompt="Session system prompt.",
    )

    controller.update_provider_selection(selection)

    assert controller.provider == "local_llamacpp"
    assert controller.model == "runtime-model"
    assert controller.configured_model == "configured-model"
    assert controller.base_url == "http://127.0.0.1:9099"
    assert controller.temperature == 0.2
    assert controller.top_p == 0.6
    assert controller.min_p == 0.04
    assert controller.top_k == 35
    assert controller.max_tokens == 256
    assert controller.seed == 99
    assert controller.presence_penalty == 0.1
    assert controller.frequency_penalty == 0.2
    assert controller.reasoning_effort == "high"
    assert controller.reasoning_summary == "auto"
    assert controller.verbosity == "medium"
    assert controller.thinking_effort == "low"
    assert controller.thinking_budget_tokens == 2048
    assert controller.streaming is False
    assert controller.system_prompt == "Session system prompt."
    assert controller._provider_selection().seed == 99
    assert controller._provider_selection().reasoning_effort == "high"
    assert controller._provider_selection().thinking_budget_tokens == 2048


@pytest.mark.asyncio
async def test_blocked_send_preserves_draft_and_adds_recovery_message():
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=BlockedGateway())

    result = await controller.submit_draft("hello")

    assert result.accepted is False
    assert result.should_clear_draft is False
    assert controller.run_state.status is ConsoleRunStatus.BLOCKED
    assert "Provider blocked" in controller.run_state.visible_copy
    assert (
        store.messages_for_session(store.active_session_id)[-1].role.value == "system"
    )


@pytest.mark.asyncio
async def test_not_ready_provider_still_echoes_the_user_message():
    """TASK-457(a): a not-ready provider must still echo the user's message
    (appended before the readiness probe) with the honest block-row after it,
    instead of silently dropping what the user sent."""
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=BlockedGateway())

    result = await controller.submit_draft("hello there")

    assert result.accepted is False
    messages = store.messages_for_session(store.active_session_id)
    assert [message.role.value for message in messages] == ["user", "system"]
    assert messages[0].content == "hello there"
    # The echoed row is failed so it never enters the next send's provider
    # context, and the draft is preserved for a re-attempt.
    assert messages[0].status == "failed"
    assert result.should_clear_draft is False


@pytest.mark.asyncio
@pytest.mark.parametrize("switch_session", [False, True])
async def test_probe_exception_after_optimistic_echo_marks_row_blocked(switch_session):
    """TASK-457(a) (Qodo #777 review): if the readiness probe raises (or is
    cancelled) after the optimistic USER echo, the echoed row must still be
    failed so a never-sent message cannot leak into the next send's provider
    context (skip_failed only drops failed rows). The error still propagates."""
    store = ConsoleChatStore()
    controller = ConsoleChatController(
        store=store, provider_gateway=RaisingProbeGateway()
    )
    session = store.ensure_session()
    other = store.create_session(title="Other") if switch_session else None
    if other is not None:
        store.active_session_id = other.id
        controller._set_run_state(
            ConsoleRunState(ConsoleRunStatus.STREAMING, "Streaming response."),
            session_id=other.id,
        )

    with pytest.raises(RuntimeError):
        await controller.submit_draft("hello", session_id=session.id)

    messages = store.messages_for_session(session.id)
    assert [message.role.value for message in messages] == ["user"]
    assert messages[0].content == "hello"
    assert messages[0].status == "failed"
    assert controller.run_state_for(session.id).is_send_allowed
    assert controller.in_flight_run_count() == int(switch_session)
    if other is not None:
        assert controller.run_state.status is ConsoleRunStatus.STREAMING

    payloads = []

    class RetryGateway(StreamingGateway):
        async def stream_chat(self, resolution, messages, **kwargs):
            payloads.extend(messages)
            yield "Recovered"

    controller.provider_gateway = RetryGateway()
    retried = await controller.submit_draft("retry", session_id=session.id)
    assert retried.accepted
    assert [row["content"] for row in payloads if row["role"] == "user"] == ["retry"]
    if other is not None:
        assert controller.run_state.status is ConsoleRunStatus.STREAMING


@pytest.mark.asyncio
@pytest.mark.parametrize("interruption", ["cancel", "close", "shutdown"])
async def test_interrupted_validation_releases_only_its_session(interruption):
    started = asyncio.Event()

    class WaitingProbeGateway:
        async def resolve_for_send(self, selection):
            started.set()
            await asyncio.Event().wait()

    store = ConsoleChatStore()
    controller = ConsoleChatController(
        store=store, provider_gateway=WaitingProbeGateway()
    )
    session = store.ensure_session()
    task = asyncio.create_task(controller.submit_draft("hello", session_id=session.id))
    await asyncio.wait_for(started.wait(), timeout=1)
    other = store.create_session(title="Other")
    store.active_session_id = other.id
    try:
        if interruption == "cancel":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        elif interruption == "close":
            ticket = controller.begin_session_close(
                session.id,
                expected_revision=controller.lifecycle_impact(
                    session_id=session.id
                ).revision,
            )
            # ADR-094 drains cancellation before deleting the session.
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=1)
            assert task.cancelled()
            closed_state = controller.run_state_for(session.id)
            assert closed_state.status is ConsoleRunStatus.STOPPED
            controller.finalize_session_close(ticket)
            assert all(item.id != session.id for item in store.sessions())
            assert controller.run_state_for(session.id) == closed_state
        else:
            await asyncio.wait_for(controller.shutdown(), timeout=1)
            result = await asyncio.wait_for(task, timeout=1)
            assert not result.accepted
        assert controller.in_flight_run_count() == 0
        if interruption != "close":
            assert controller.run_state_for(session.id).is_send_allowed
        assert controller.run_state.status is ConsoleRunStatus.IDLE
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_blocked_send_persists_no_durable_record():
    """TASK-485: a send blocked before it reaches the provider must leave NO
    durable record (no conversation, no message), so it cannot re-enter the next
    send's context after a resume/restart and leaves no orphan row. The in-memory
    echo is still shown (feedback) and failed (in-session context exclusion)."""
    persistence = FakePersistence()
    store = ConsoleChatStore(persistence=persistence)
    controller = ConsoleChatController(store=store, provider_gateway=BlockedGateway())

    result = await controller.submit_draft("hello")

    assert result.accepted is False
    messages = store.messages_for_session(store.active_session_id)
    assert messages[0].role.value == "user"
    assert messages[0].status == "failed"
    assert persistence.created_conversations == []
    assert persistence.created_messages == []


@pytest.mark.asyncio
async def test_accepted_send_persists_the_deferred_user_echo():
    """TASK-485: once a send is accepted the deferred USER echo is flushed to the
    durable conversation, so a reload shows the user's prompt (not just the
    assistant reply) — the successful path must not regress to a missing echo."""
    persistence = FakePersistence()
    store = ConsoleChatStore(persistence=persistence)
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())

    await controller.submit_draft("hello")

    senders = [m["sender"] for m in persistence.created_messages]
    assert "user" in senders
    assert len(persistence.created_conversations) == 1


@pytest.mark.asyncio
async def test_skill_refuse_after_preparation_removes_transient_echo():
    """A preaccept refusal removes only the preparation's transient USER echo."""
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())

    async def _refuse(messages, _turn_context, **_kwargs):
        return messages, "Refused: untrusted skill.", (), (), ""

    controller._apply_skill_substitution = _refuse

    result = await controller.submit_draft("run /evil")

    assert result.accepted is False
    messages = store.messages_for_session(store.active_session_id)
    assert all(message.role.value != "user" for message in messages)
    assert store.preparation_for_session(store.active_session_id) is None


@pytest.mark.asyncio
async def test_dictionary_apply_raise_after_preparation_removes_transient_echo():
    """A composition error removes its volatile preparation and transient echo."""
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())

    async def _boom(messages, session_id, _turn_context):
        raise RuntimeError("dict boom")

    controller._apply_chat_dictionaries = _boom

    with pytest.raises(RuntimeError):
        await controller.submit_draft("hello")

    messages = store.messages_for_session(store.active_session_id)
    assert all(message.role.value != "user" for message in messages)
    assert store.preparation_for_session(store.active_session_id) is None


@pytest.mark.asyncio
async def test_blocked_workspace_source_preserves_draft_and_skips_provider_call():
    class RecordingGateway(BlockedGateway):
        calls = 0

        async def resolve_for_send(self, selection):
            self.calls += 1
            return await super().resolve_for_send(selection)

    context = ConsoleWorkspaceContext(
        active_workspace_id="workspace-a",
        staged_sources=(
            ConsoleStagedSource(
                source_id="note-1",
                label="Workspace B note",
                source_type="note",
                workspace_id="workspace-b",
            ),
        ),
    )
    gateway = RecordingGateway()
    store = ConsoleChatStore(workspace_context=context)
    controller = ConsoleChatController(store=store, provider_gateway=gateway)

    result = await controller.submit_draft("hello")

    assert result.accepted is False
    assert result.should_clear_draft is False
    assert gateway.calls == 0
    assert controller.run_state.status is ConsoleRunStatus.BLOCKED
    assert "Workspace B note" in controller.run_state.visible_copy


@pytest.mark.asyncio
async def test_submit_draft_streams_assistant_message_to_completion():
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())

    result = await controller.submit_draft("hello")

    messages = store.messages_for_session(store.active_session_id)
    assert result.accepted is True
    assert result.should_clear_draft is True
    assert messages[-2].content == "hello"
    assert messages[-1].content == "hello"
    assert messages[-1].status == "complete"
    assert controller.run_state.status is ConsoleRunStatus.COMPLETED


@pytest.mark.asyncio
async def test_submit_draft_sanitizes_user_text_before_storage_and_provider_send():
    store = ConsoleChatStore()
    gateway = RecordingStreamingGateway()
    controller = ConsoleChatController(store=store, provider_gateway=gateway)

    result = await controller.submit_draft("hel\x00lo")

    messages = store.messages_for_session(store.active_session_id)
    assert result.accepted is True
    assert messages[-2].content == "hello"
    assert gateway.messages_seen == [{"role": "user", "content": "hello"}]


@pytest.mark.asyncio
async def test_submit_draft_prepends_system_prompt_message():
    """Native Console submit prepends a session's system prompt when set."""
    store = ConsoleChatStore()
    gateway = RecordingStreamingGateway()
    controller = ConsoleChatController(
        store=store,
        provider_gateway=gateway,
        system_prompt="Answer only in French.",
    )

    result = await controller.submit_draft("hello")

    assert result.accepted is True
    assert gateway.messages_seen == [
        {"role": "system", "content": "Answer only in French."},
        {"role": "user", "content": "hello"},
    ]


@pytest.mark.asyncio
async def test_submit_draft_omits_system_message_when_prompt_is_blank():
    """A whitespace-only system prompt is treated as no system prompt."""
    store = ConsoleChatStore()
    gateway = RecordingStreamingGateway()
    controller = ConsoleChatController(
        store=store,
        provider_gateway=gateway,
        system_prompt="   ",
    )

    await controller.submit_draft("hello")

    assert gateway.messages_seen == [{"role": "user", "content": "hello"}]


@pytest.mark.asyncio
async def test_submit_draft_preserves_system_prompt_formatting_verbatim():
    """`strip()` is used only to decide "is this blank" -- the system
    message content sent to the provider must be the prompt exactly as
    set, leading/trailing whitespace and internal blank lines included."""
    store = ConsoleChatStore()
    gateway = RecordingStreamingGateway()
    formatted_prompt = "  line1\n\n  line2  "
    controller = ConsoleChatController(
        store=store,
        provider_gateway=gateway,
        system_prompt=formatted_prompt,
    )

    result = await controller.submit_draft("hello")

    assert result.accepted is True
    assert gateway.messages_seen == [
        {"role": "system", "content": formatted_prompt},
        {"role": "user", "content": "hello"},
    ]


@pytest.mark.asyncio
async def test_character_dispatch_shares_active_pack_prompt_and_capture_snapshot(
    tmp_path,
):
    db = CharactersRAGDB(tmp_path / "controller-emote.db", "controller-emote")
    try:
        character_id = int(db.add_character_card({"name": "Emote actor"}))
        graph = _activate_character_emote_pack(db, character_id)
        store = ConsoleChatStore(persistence=ChatPersistenceService(db))
        session = store.create_session(
            settings=ConsoleSessionSettings(
                provider="llama_cpp",
                system_prompt="Stay in character.",
            ),
            assistant_kind="character",
            assistant_id=str(character_id),
            character_id=character_id,
        )
        gateway = CharacterEmoteStreamingGateway(
            "Emote: sm",
            "ug\nVisible answer",
        )
        controller = ConsoleChatController(
            store=store,
            provider_gateway=gateway,
            system_prompt="Stay in character.",
        )

        result = await controller.submit_draft("hello", session_id=session.id)

        assert result.accepted is True
        assert gateway.messages_seen[0]["role"] == "system"
        prompt = gateway.messages_seen[0]["content"]
        assert prompt.startswith("Stay in character.\n\n")
        assert "Prefer these available states: smug, happy." in prompt
        assert "Never expose this label" not in prompt
        assert "Nor this one" not in prompt
        assert session.settings.system_prompt == "Stay in character."
        completed = store.messages_for_session(session.id)[-1]
        assert completed.content == "Visible answer"
        assert completed.metadata.character_emote.pack_id == graph["pack"]["id"]
        assert (
            completed.metadata.character_emote.pack_version_id == graph["version"]["id"]
        )
        assert completed.metadata.character_emote.expression_key == "custom:smug"
        smug_asset = next(
            asset
            for asset in graph["assets"]
            if asset["expression_key"] == "custom:smug"
        )
        assert completed.metadata.character_emote.asset_id == smug_asset["id"]
    finally:
        db.close_connection()


def test_emote_snapshot_projection_normalizes_each_asset_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TASK-22227: the per-send snapshot build is O(assets), not O(assets^2).

    The retired implementation re-projected a singleton tuple per state
    against every raw asset (~1,700 regex-bearing normalize calls for a
    40-asset pack); the lookup now normalizes each asset exactly once.
    """

    import tldw_chatbook.Character_Chat.emote_directives as emote_directives_module

    calls = {"count": 0}
    real_normalize_state = emote_directives_module.normalize_character_emote_state
    real_normalize_key = emote_directives_module.normalize_expression_key

    def counting_state(value):
        calls["count"] += 1
        return real_normalize_state(value)

    def counting_key(value):
        calls["count"] += 1
        return real_normalize_key(value)

    monkeypatch.setattr(
        emote_directives_module, "normalize_character_emote_state", counting_state
    )
    monkeypatch.setattr(
        emote_directives_module, "normalize_expression_key", counting_key
    )

    asset_count = 40
    graph = {
        "pack": {"id": 11},
        "version": {"id": 13},
        "assets": [
            {"expression_key": f"custom:state_{index:02d}", "id": index + 1}
            for index in range(asset_count)
        ],
    }
    authority = controller_module._CharacterEmoteAuthority(
        identity_revision=1,
        runtime_backend="direct",
        assistant_id="7",
        assistant_authority_id="7",
        local_character_id=7,
    )

    snapshot = ConsoleChatController._build_character_emote_snapshot(
        authority, graph, fallback_reason="no_active_pack"
    )

    assert snapshot.states == tuple(
        f"state_{index:02d}" for index in range(asset_count)
    )
    assert [asset.asset_id for asset in snapshot.assets] == list(
        range(1, asset_count + 1)
    )
    assert calls["count"] <= 2 * asset_count + 8


@pytest.mark.asyncio
async def test_server_character_without_local_pack_still_sanitizes_controls():
    store = ConsoleChatStore()
    session = store.create_session(
        settings=ConsoleSessionSettings(provider="llama_cpp", system_prompt=""),
        runtime_backend="server",
        assistant_kind="character",
        assistant_id="server-character-id",
        assistant_authority_id="server-profile",
    )
    gateway = CharacterEmoteStreamingGateway("Emote: happy\nHello")
    controller = ConsoleChatController(store=store, provider_gateway=gateway)

    await controller.submit_draft("hello", session_id=session.id)

    assert gateway.messages_seen[0]["role"] == "system"
    assert gateway.messages_seen[0]["content"].startswith(
        "When the character expression should change"
    )
    completed = store.messages_for_session(session.id)[-1]
    assert completed.content == "Hello"
    assert completed.metadata.character_emote.mood_label == "happy"
    assert completed.metadata.character_emote.fallback_reason == "no_active_pack"


@pytest.mark.asyncio
async def test_generic_dispatch_does_not_arm_character_emote_protocol():
    store = ConsoleChatStore()
    gateway = CharacterEmoteStreamingGateway("Emote: happy\nHello")
    controller = ConsoleChatController(store=store, provider_gateway=gateway)

    await controller.submit_draft("hello")

    assert gateway.messages_seen == [{"role": "user", "content": "hello"}]
    completed = store.messages_for_session(store.active_session_id)[-1]
    assert completed.content == "Emote: happy\nHello"
    # 7970fbcada stamps every attempt's prompt mix-in marker on its reply;
    # apart from that marker the generic reply carries no metadata.
    assert completed.metadata.mixin_snapshot_schema_version == 1
    assert (
        replace(
            completed.metadata,
            mixin_attempt_id=None,
            mixin_snapshot_schema_version=None,
        )
        == MessageMetadata()
    )


@pytest.mark.asyncio
async def test_character_pack_read_failure_is_content_free_and_fail_soft():
    class RaisingRepository:
        def get_active_actor_pack(self, actor_kind, actor_id):
            raise RuntimeError("secret repository detail")

    store = ConsoleChatStore()
    session = store.create_session(
        settings=ConsoleSessionSettings(provider="llama_cpp"),
        assistant_kind="character",
        assistant_id="7",
        character_id=7,
    )
    gateway = CharacterEmoteStreamingGateway("Emote: happy\nHello")
    controller = ConsoleChatController(store=store, provider_gateway=gateway)
    controller._visual_identity_repository = RaisingRepository()

    result = await controller.submit_draft("hello", session_id=session.id)

    assert result.accepted is True
    completed = store.messages_for_session(session.id)[-1]
    assert completed.content == "Hello"
    assert completed.metadata.character_emote.actor_id == 7
    assert completed.metadata.character_emote.fallback_reason == "resolver_error"


@pytest.mark.asyncio
async def test_character_retry_without_chunks_preserves_prior_emote_metadata():
    class FailingCharacterEmoteGateway(StreamingGateway):
        async def stream_chat(self, resolution, messages, **kwargs):
            yield "Emote: sad\nPartial"
            raise RuntimeError("provider failed after one chunk")

    store = ConsoleChatStore()
    session = store.create_session(
        settings=ConsoleSessionSettings(provider="llama_cpp"),
        runtime_backend="server",
        assistant_kind="character",
        assistant_id="server-character-id",
        assistant_authority_id="server-profile",
    )
    controller = ConsoleChatController(
        store=store,
        provider_gateway=FailingCharacterEmoteGateway(),
    )
    await controller.submit_draft("hello", session_id=session.id)
    failed = _last_failed_assistant(store, session.id)
    prior_metadata = failed.metadata

    controller.provider_gateway = EmptyStreamingGateway()
    await controller.retry_message(failed.id)

    after = store.get_message(failed.id)
    assert after.content == "Partial"
    # 7970fbcada: the retry is a new attempt and stamps its own mix-in
    # attempt id; every other field, the emote among them, is kept.
    assert after.metadata == replace(
        prior_metadata, mixin_attempt_id=after.metadata.mixin_attempt_id
    )


@pytest.mark.asyncio
async def test_character_snapshot_blocks_when_actor_changes_after_handoff():
    class Repository:
        def get_active_actor_pack(self, actor_kind, actor_id):
            assert actor_kind == "character"
            if actor_id == 7:
                state = "old_state"
                identity = 70
            else:
                state = "new_state"
                identity = 80
            return {
                "pack": {"id": identity},
                "version": {"id": identity + 1},
                "assets": [
                    {
                        "id": identity + 2,
                        "expression_key": f"custom:{state}",
                    }
                ],
            }

    class BlockingResolutionGateway(CharacterEmoteStreamingGateway):
        def __init__(self):
            super().__init__("Emote: new_state\nHello")
            self.started = asyncio.Event()
            self.release = asyncio.Event()

        async def resolve_for_send(self, selection):
            resolution = await super().resolve_for_send(selection)
            self.started.set()
            await self.release.wait()
            return resolution

    store = ConsoleChatStore()
    session = store.create_session(
        settings=ConsoleSessionSettings(provider="llama_cpp"),
        assistant_kind="character",
        assistant_id="7",
        character_id=7,
    )
    gateway = BlockingResolutionGateway()
    controller = ConsoleChatController(store=store, provider_gateway=gateway)
    controller._visual_identity_repository = Repository()

    task = asyncio.create_task(controller.submit_draft("hello", session_id=session.id))
    await gateway.started.wait()
    session.assistant_id = "8"
    session.character_id = 8
    session.identity_revision += 1
    gateway.release.set()

    result = await task

    assert result.accepted is True
    assert result.visible_copy == "Character context changed before dispatch; try again."
    assert gateway.messages_seen is None
    failed = _last_failed_assistant(store, session.id)
    assert failed.content == ""


@pytest.mark.asyncio
async def test_controller_provider_selection_includes_sampling_settings() -> None:
    gateway = CapturingGateway()
    store = ConsoleChatStore()
    controller = ConsoleChatController(
        store=store,
        provider_gateway=gateway,
        provider="llama_cpp",
        model="m",
        temperature=0.4,
        top_p=0.7,
        min_p=0.03,
        top_k=20,
        max_tokens=300,
        streaming=False,
        system_prompt="Session system prompt.",
    )

    await controller.submit_draft("hello")

    assert gateway.selection.temperature == 0.4
    assert gateway.selection.top_p == 0.7
    assert gateway.selection.min_p == 0.03
    assert gateway.selection.top_k == 20
    assert gateway.selection.max_tokens == 300
    assert gateway.selection.streaming is False
    assert gateway.selection.system_prompt == "Session system prompt."


@pytest.mark.asyncio
async def test_submit_draft_blocks_unsafe_markup_before_storage_or_provider_send():
    class CountingGateway(StreamingGateway):
        def __init__(self):
            self.resolve_calls = 0

        async def resolve_for_send(self, selection):
            self.resolve_calls += 1
            return await super().resolve_for_send(selection)

    gateway = CountingGateway()
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=gateway)

    result = await controller.submit_draft("<script>alert('xss')</script>")

    messages = store.messages_for_session(store.active_session_id)
    assert result.accepted is False
    assert result.should_clear_draft is False
    assert gateway.resolve_calls == 0
    assert [message.role for message in messages] == [ConsoleMessageRole.SYSTEM]
    assert "unsafe" in messages[0].content


@pytest.mark.parametrize(
    ("gateway_copy", "row"),
    [
        # TASK-33621.11 AC#5: the gateway's blocked sentence is the row,
        # whatever its words. The controller used to prefix any sentence
        # starting "WIP:" (and lacking "Provider blocked") -- a row chosen by
        # matching display copy, for a prefix no gateway emits any more.
        (
            "WIP: Console native provider 'openai' is not wired yet.",
            "WIP: Console native provider 'openai' is not wired yet.",
        ),
        # Only a resolution that says nothing gets the generic sentence.
        ("", "Provider blocked."),
        ("   ", "Provider blocked."),
    ],
    ids=["sentence-verbatim", "empty", "blank"],
)
@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_a_blocked_resolution_s_sentence_is_the_row_whatever_its_words(
    gateway_copy, row
):
    store = ConsoleChatStore()
    gateway = WipBlockedGateway()
    gateway.visible_copy = gateway_copy
    controller = ConsoleChatController(store=store, provider_gateway=gateway)

    result = await controller.submit_draft("hello")

    assert result.accepted is False
    assert result.visible_copy == row
    # TASK-457(a): the send now echoes the USER row before the block-row instead
    # of silently dropping it.
    messages = store.messages_for_session(store.active_session_id)
    assert [message.content for message in messages] == ["hello", result.visible_copy]
    assert controller.run_state.visible_copy == result.visible_copy
    assert controller.run_state_history[-1] is ConsoleRunStatus.BLOCKED


@pytest.mark.asyncio
async def test_provider_messages_exclude_visible_recovery_system_messages():
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=BlockedGateway())
    await controller.submit_draft("blocked")

    recording_gateway = RecordingStreamingGateway()
    controller.provider_gateway = recording_gateway
    await controller.submit_draft("hello")

    assert recording_gateway.messages_seen == [{"role": "user", "content": "hello"}]


@pytest.mark.asyncio
async def test_stop_active_run_marks_assistant_message_stopped():
    class WaitingGateway(StreamingGateway):
        def __init__(self):
            self.started = asyncio.Event()
            self.release = asyncio.Event()

        async def stream_chat(self, resolution, messages, **kwargs):
            self.started.set()
            yield "partial"
            await self.release.wait()
            yield "ignored"

    gateway = WaitingGateway()
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=gateway)

    task = asyncio.create_task(controller.submit_draft("hello"))
    await asyncio.wait_for(gateway.started.wait(), timeout=1)
    await asyncio.sleep(0)

    assert controller.stop_active_run() is True
    messages = store.messages_for_session(store.active_session_id)
    # TASK-337: the durable stopped-by-user record follows the partial.
    assert messages[-1].content == "Response stopped by user."
    assert messages[-2].content == "partial"
    assert messages[-2].status == "stopped"
    assert controller.run_state.status is ConsoleRunStatus.STOPPED

    gateway.release.set()
    result = await task
    messages = store.messages_for_session(store.active_session_id)
    assert result.accepted is True
    # TASK-337: the durable stopped-by-user record follows the partial.
    assert messages[-1].content == "Response stopped by user."
    assert messages[-2].content == "partial"
    assert messages[-2].status == "stopped"
    assert controller.run_state.status is ConsoleRunStatus.STOPPED


def test_stop_active_run_falls_back_to_visible_streaming_assistant_message():
    store = ConsoleChatStore()
    session = store.ensure_session()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())
    store.append_message(session.id, role=ConsoleMessageRole.USER, content="hello")
    assistant = store.append_message(
        session.id,
        role=ConsoleMessageRole.ASSISTANT,
        content="",
    )
    store.append_stream_chunk(assistant.id, "partial")
    controller._set_run_state(
        ConsoleRunState(
            ConsoleRunStatus.STREAMING,
            "Streaming response.",
        )
    )
    # No entry registered in `_active_assistant_message_ids` for this
    # session -- `stop_active_run` must fall back to the visible streaming
    # assistant message in the store.
    assert session.id not in controller._active_assistant_message_ids

    assert controller.stop_active_run() is True

    messages = store.messages_for_session(session.id)
    # TASK-337: the durable stopped-by-user record follows the partial.
    assert messages[-1].content == "Response stopped by user."
    assert messages[-2].content == "partial"
    assert messages[-2].status == "stopped"
    assert controller.run_state.status is ConsoleRunStatus.STOPPED


@pytest.mark.asyncio
async def test_submit_draft_rejects_concurrent_send_while_streaming():
    class WaitingGateway(StreamingGateway):
        def __init__(self):
            self.started = asyncio.Event()
            self.release = asyncio.Event()

        async def stream_chat(self, resolution, messages, **kwargs):
            self.started.set()
            yield "partial"
            await self.release.wait()
            yield "done"

    gateway = WaitingGateway()
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=gateway)

    task = asyncio.create_task(controller.submit_draft("first"))
    await asyncio.wait_for(gateway.started.wait(), timeout=1)

    blocked = await asyncio.wait_for(controller.submit_draft("second"), timeout=0.5)

    assert blocked.accepted is False
    assert blocked.should_clear_draft is False
    assert "already running" in blocked.visible_copy
    assert [
        message.content
        for message in store.messages_for_session(store.active_session_id)
        if message.role.value == "user"
    ] == ["first"]

    gateway.release.set()
    await task


@pytest.mark.asyncio
async def test_submit_draft_rejects_concurrent_send_during_provider_validation():
    class SlowResolveGateway(StreamingGateway):
        def __init__(self):
            self.resolve_started = asyncio.Event()
            self.release = asyncio.Event()

        async def resolve_for_send(self, selection):
            self.resolve_started.set()
            await self.release.wait()
            return await super().resolve_for_send(selection)

        async def stream_chat(self, resolution, messages, **kwargs):
            yield "done"

    gateway = SlowResolveGateway()
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=gateway)

    task = asyncio.create_task(controller.submit_draft("first"))
    await asyncio.wait_for(gateway.resolve_started.wait(), timeout=1)

    blocked = await asyncio.wait_for(controller.submit_draft("second"), timeout=0.5)

    assert blocked.accepted is False
    assert blocked.should_clear_draft is False
    assert "already running" in blocked.visible_copy
    assert controller.run_state.status is ConsoleRunStatus.VALIDATING

    gateway.release.set()
    await task


@pytest.mark.asyncio
async def test_stop_active_run_returns_without_waiting_for_next_provider_chunk():
    class StalledGateway(StreamingGateway):
        def __init__(self):
            self.started = asyncio.Event()
            self.never_release = asyncio.Event()

        async def stream_chat(self, resolution, messages, **kwargs):
            self.started.set()
            yield "partial"
            await self.never_release.wait()
            yield "ignored"

    gateway = StalledGateway()
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=gateway)

    task = asyncio.create_task(controller.submit_draft("hello"))
    await asyncio.wait_for(gateway.started.wait(), timeout=1)
    await asyncio.sleep(0)

    assert controller.stop_active_run() is True
    result = await asyncio.wait_for(task, timeout=0.5)

    messages = store.messages_for_session(store.active_session_id)
    assert result.accepted is True
    # TASK-337: the durable stopped-by-user record follows the partial.
    assert messages[-1].content == "Response stopped by user."
    assert messages[-2].content == "partial"
    assert messages[-2].status == "stopped"
    assert controller.run_state.status is ConsoleRunStatus.STOPPED


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_shutdown_stops_and_awaits_active_stream_task():
    """Verify controller shutdown stops and drains an active stream task."""

    class StalledGateway(StreamingGateway):
        def __init__(self):
            self.started = asyncio.Event()
            self.never_release = asyncio.Event()

        async def stream_chat(self, resolution, messages, **kwargs):
            self.started.set()
            yield "partial"
            await self.never_release.wait()
            yield "ignored"

    gateway = StalledGateway()
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=gateway)

    task = asyncio.create_task(controller.submit_draft("hello"))
    await asyncio.wait_for(gateway.started.wait(), timeout=1)
    await asyncio.sleep(0)

    await asyncio.wait_for(controller.shutdown(), timeout=0.5)
    result = await asyncio.wait_for(task, timeout=0.1)

    messages = store.messages_for_session(store.active_session_id)
    assert result.accepted is True
    # TASK-337: shutdown is not a user stop — no stopped-by-user row.
    assert messages[-1].content == "partial"
    assert messages[-1].status == "stopped"
    assert controller.run_state.status is ConsoleRunStatus.STOPPED
    assert controller._active_stream_tasks.get(store.active_session_id) is None


@pytest.mark.asyncio
async def test_shutdown_ignores_failed_active_stream_task():
    async def fail_before_shutdown():
        raise RuntimeError("stream task failed before shutdown")

    store = ConsoleChatStore()
    session = store.ensure_session()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())
    task = asyncio.create_task(fail_before_shutdown())
    await asyncio.sleep(0)
    assert task.done()

    controller._active_stream_tasks[session.id] = task
    controller._stop_requested = True

    await controller.shutdown()

    assert controller._active_stream_tasks == {}
    assert controller._stop_requested is False


@pytest.mark.asyncio
async def test_close_streaming_session_stops_run_without_key_error():
    class WaitingGateway(StreamingGateway):
        def __init__(self):
            self.started = asyncio.Event()
            self.release = asyncio.Event()

        async def stream_chat(self, resolution, messages, **kwargs):
            yield "partial"
            self.started.set()
            await self.release.wait()
            yield "ignored"

    gateway = WaitingGateway()
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=gateway)

    task = asyncio.create_task(controller.submit_draft("hello"))
    await asyncio.wait_for(gateway.started.wait(), timeout=1)
    session_id = store.active_session_id

    assert session_id is not None
    assert controller.run_state.status is ConsoleRunStatus.STREAMING

    close_controller_session(controller, session_id)
    gateway.release.set()
    result = await asyncio.wait_for(task, timeout=0.5)

    assert result.accepted is True
    assert result.visible_copy == "Session closed."
    assert store.sessions() == []
    # No session is active anymore (the only session was just closed), so
    # the `run_state` FACADE (keyed by the now-None active_session_id) is no
    # longer meaningful here -- check the closed session's own recorded
    # state instead, proving the stop was actually processed rather than
    # silently swallowed by a KeyError.
    assert store.active_session_id is None
    assert controller.run_state_for(session_id).status is ConsoleRunStatus.STOPPED


@pytest.mark.asyncio
async def test_close_streaming_session_result_does_not_set_dispatch_gap_toast_flag():
    """Task 4 fix-round-2 (I2): mid-run `_session_closed_result` sites
    (~19 of ~20, reached when the user closes a session they are actively
    viewing/streaming -- this scenario mirrors
    ``test_close_streaming_session_stops_run_without_key_error`` above
    exactly) must NOT set ``session_closed`` -- that session's run state
    already went STOPPED and the close was a deliberate, already-
    acknowledged user action, so the screen's dispatch-gap toast firing here
    too would be a redundant, confusing second signal. Only ``submit_draft``'s
    own dispatch-gap call site (the DISPATCHED session closing before the
    worker got a chance to run at all -- no other signal exists there) sets
    it."""

    class WaitingGateway(StreamingGateway):
        def __init__(self):
            self.started = asyncio.Event()
            self.release = asyncio.Event()

        async def stream_chat(self, resolution, messages, **kwargs):
            yield "partial"
            self.started.set()
            await self.release.wait()
            yield "ignored"

    gateway = WaitingGateway()
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=gateway)

    task = asyncio.create_task(controller.submit_draft("hello"))
    await asyncio.wait_for(gateway.started.wait(), timeout=1)
    session_id = store.active_session_id

    close_controller_session(controller, session_id)
    gateway.release.set()
    result = await asyncio.wait_for(task, timeout=0.5)

    assert result.accepted is True
    assert result.visible_copy == "Session closed."
    assert result.session_closed is False


@pytest.mark.asyncio
async def test_submit_draft_dispatch_gap_session_closed_sets_toast_flag_with_informative_copy():
    """Task 4 fix-round-2 (I2/M2): the ONE call site that should toast --
    ``submit_draft``'s own dispatch-gap branch, where the session captured
    at DISPATCH time was closed before this coroutine got a chance to run
    (the exact scenario ``test_submit_draft_closed_session_id_fails_closed_
    without_touching_active`` in test_console_run_state_per_session.py
    already pins for ``accepted``/``visible_copy`` byte-identically) -- must
    set ``session_closed`` AND use the INFORMATIVE copy, not the generic
    "Session closed." every other call site uses."""
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())

    session_a = store.ensure_session(title="A")
    closed_session_id = session_a.id
    controller.new_session(title="B")
    close_controller_session(controller, closed_session_id)

    result = await controller.submit_draft("hello", session_id=closed_session_id)

    assert result.accepted is True
    assert result.session_closed is True
    assert (
        result.visible_copy == "Console session closed before your message could send."
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("cause", ["review_required", "failed_write", "unsynced_write"])
async def test_open_session_unconfirmed_draft_custody_is_refused(cause):
    """TASK-39138: only a CLOSED chat skips the draft-custody refusal.

    An open chat whose agent handoff needs review, or whose handoff write
    failed or has not reached its durable revision, still refuses the send
    (3176bebc22): no provider call and no user row.
    """

    class CountingGateway(StreamingGateway):
        def __init__(self):
            super().__init__()
            self.calls = 0

        async def stream_chat(self, resolution, messages, **kwargs):
            self.calls += 1
            async for chunk in super().stream_chat(resolution, messages, **kwargs):
                yield chunk

    gateway = CountingGateway()
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=gateway)
    session = store.ensure_session(title="A")
    if cause == "review_required":
        session.agent_handoff_state = "review_required"
    else:
        store._agent_handoff_writes[session.id] = {
            "conversation_id": "conversation-1",
            "durable_revision": 1,
            "revision": 1 if cause == "failed_write" else 2,
            "draft": "x",
            "task": None,
            "failed": cause == "failed_write",
        }

    result = await controller.submit_draft("hello", session_id=session.id)

    assert result.accepted is False
    assert result.visible_copy == "Draft custody is unconfirmed."
    assert gateway.calls == 0
    assert all(
        message.role is not ConsoleMessageRole.USER
        for message in store.messages_for_session(session.id)
    )


@pytest.mark.asyncio
async def test_retry_message_active_run_rejection_does_not_append_system_row():
    """Task 4 fix-round-2 (I1): ``_active_run_rejection``'s SYSTEM-row
    append is scoped to ``submit_draft`` alone (``append_row=True``) --
    ``retry_message`` (like ``continue_from_message``/``regenerate_message``/
    ``summarize_up_to``/``edit_and_resend_message``) already toasts this
    exact copy via its own screen-level wrapper (TASK-232's mid-run gate,
    see Tests/UI/test_console_run_gate.py), so the controller must stay
    silent here or the user would see the identical rejection reported
    twice."""
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())
    session = store.ensure_session()
    pending = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content=""
    )
    failed = store.mark_message_failed(pending.id)

    controller._set_run_state(
        ConsoleRunState(ConsoleRunStatus.STREAMING, "already streaming")
    )

    result = await controller.retry_message(failed.id)

    assert result.accepted is False
    assert "already running in this tab" in result.visible_copy
    messages = store.messages_for_session(session.id)
    system_messages = [m for m in messages if m.role is ConsoleMessageRole.SYSTEM]
    assert system_messages == []


@pytest.mark.asyncio
async def test_submit_draft_marks_assistant_failed_when_stream_errors():
    persistence = FakePersistence()
    store = ConsoleChatStore(persistence=persistence)
    controller = ConsoleChatController(
        store=store, provider_gateway=FailingStreamingGateway()
    )

    result = await controller.submit_draft("hello")

    messages = store.messages_for_session(store.active_session_id)
    assert result.accepted is True
    assert result.should_clear_draft is True
    assistant = messages[1]
    assert assistant.role is ConsoleMessageRole.ASSISTANT
    # The provider error must never be written into assistant content (it is
    # persisted and replayed to the model as conversation context).
    assert assistant.content == "partial"
    assert "Provider stream failed" not in assistant.content
    assert assistant.status == "failed"
    # The failure instead renders as a transcript-only system row.
    system_row = messages[-1]
    assert system_row.role is ConsoleMessageRole.SYSTEM
    assert system_row.content.startswith("Provider stream failed:")
    assert "llama.cpp stream failed" in system_row.content
    assert controller.run_state.status is ConsoleRunStatus.FAILED
    assert "stream failed" in controller.run_state.visible_copy
    assert result.visible_copy == system_row.content
    assert (
        persistence.updated_messages[-1]["message_id"] == assistant.persisted_message_id
    )
    assert persistence.updated_messages[-1]["content"] == "partial"
    persisted_contents = [
        str(entry.get("content", ""))
        for entry in [*persistence.created_messages, *persistence.updated_messages]
    ]
    assert not any(
        "Provider stream failed" in content for content in persisted_contents
    )


@pytest.mark.asyncio
async def test_retry_failed_message_streams_replacement_from_original_turn():
    persistence = FakePersistence()
    store = ConsoleChatStore(persistence=persistence)
    failing = FailingStreamingGateway()
    controller = ConsoleChatController(store=store, provider_gateway=failing)
    await controller.submit_draft("hello")
    failed_id = _last_failed_assistant(store).id

    controller.provider_gateway = StreamingGateway()
    result = await controller.retry_message(failed_id)

    assert result.accepted is True
    assert store.get_message(failed_id).status == "complete"
    assert store.get_message(failed_id).content == "hello"
    assert (
        persistence.updated_messages[-1]["message_id"]
        == store.get_message(failed_id).persisted_message_id
    )
    assert persistence.updated_messages[-1]["content"] == "hello"


@pytest.mark.asyncio
async def test_retry_rejects_failed_message_from_inactive_session():
    store = ConsoleChatStore()
    controller = ConsoleChatController(
        store=store, provider_gateway=FailingStreamingGateway()
    )
    await controller.submit_draft("hello")
    first_session_id = store.active_session_id
    failed_id = _last_failed_assistant(store, first_session_id).id
    store.create_session(title="Chat 2")

    controller.provider_gateway = StreamingGateway()
    result = await controller.retry_message(failed_id)

    assert result.accepted is False
    assert result.should_clear_draft is False
    assert "original session" in result.visible_copy
    assert store.get_message(failed_id).status == "failed"
    assert store.active_session_id != first_session_id


@pytest.mark.asyncio
async def test_retry_failed_message_records_retrying_then_streaming_transition():
    store = ConsoleChatStore()
    controller = ConsoleChatController(
        store=store, provider_gateway=FailingStreamingGateway()
    )
    await controller.submit_draft("hello")
    failed_id = _last_failed_assistant(store).id

    observed = []

    class ObservingGateway(StreamingGateway):
        async def stream_chat(self, resolution, messages, **kwargs):
            observed.append(controller.run_state.status)
            yield "recovered"

    controller.provider_gateway = ObservingGateway()
    result = await controller.retry_message(failed_id)

    assert result.accepted is True
    assert ConsoleRunStatus.RETRYING in controller.run_state_history
    assert observed == [ConsoleRunStatus.STREAMING]
    assert controller.run_state.status is ConsoleRunStatus.COMPLETED


@pytest.mark.asyncio
async def test_retry_failed_continuation_message_ends_provider_payload_with_user_instruction():
    store = ConsoleChatStore()
    gateway = RecordingStreamingGateway()
    controller = ConsoleChatController(
        store=store,
        provider_gateway=gateway,
        system_prompt="Answer only in French.",
    )
    session = store.ensure_session()
    store.append_message(
        session.id,
        role=ConsoleMessageRole.USER,
        content="Prompt",
    )
    store.append_message(
        session.id,
        role=ConsoleMessageRole.ASSISTANT,
        content="Seed",
    )
    failed = store.append_message(
        session.id,
        role=ConsoleMessageRole.ASSISTANT,
        content="",
    )
    store.append_stream_chunk(failed.id, "Partial continuation")
    store.mark_message_failed(failed.id)

    result = await controller.retry_message(failed.id)

    assert result.accepted is True
    assert gateway.messages_seen == [
        {"role": "system", "content": "Answer only in French."},
        {"role": "user", "content": "Prompt"},
        {"role": "assistant", "content": "Seed"},
        {"role": "user", "content": "Continue and extend the selected message."},
    ]


@pytest.mark.asyncio
async def test_retry_keeps_failed_content_if_replacement_fails_before_first_chunk():
    store = ConsoleChatStore()
    controller = ConsoleChatController(
        store=store, provider_gateway=FailingStreamingGateway()
    )
    await controller.submit_draft("hello")
    failed = _last_failed_assistant(store)

    controller.provider_gateway = FailingBeforeChunkGateway()
    result = await controller.retry_message(failed.id)

    retried = store.get_message(failed.id)
    assert result.accepted is True
    assert retried.status == "failed"
    assert retried.content == failed.content
    assert controller.run_state.status is ConsoleRunStatus.FAILED


@pytest.mark.asyncio
async def test_initial_empty_stream_marks_assistant_failed():
    store = ConsoleChatStore()
    controller = ConsoleChatController(
        store=store, provider_gateway=EmptyStreamingGateway()
    )

    result = await controller.submit_draft("hello")

    messages = store.messages_for_session(store.active_session_id)
    assert result.accepted is True
    assert result.should_clear_draft is True
    assert messages[-1].status == "failed"
    assert messages[-1].content == ""
    assert controller.run_state.status is ConsoleRunStatus.FAILED
    assert "without content" in controller.run_state.visible_copy


@pytest.mark.asyncio
async def test_retry_keeps_failed_content_if_replacement_stream_is_empty():
    store = ConsoleChatStore()
    controller = ConsoleChatController(
        store=store, provider_gateway=FailingStreamingGateway()
    )
    await controller.submit_draft("hello")
    failed = _last_failed_assistant(store)

    controller.provider_gateway = EmptyStreamingGateway()
    result = await controller.retry_message(failed.id)

    retried = store.get_message(failed.id)
    assert result.accepted is True
    assert retried.status == "failed"
    assert retried.content == failed.content
    assert controller.run_state.status is ConsoleRunStatus.FAILED


@pytest.mark.asyncio
async def test_retry_ignores_empty_heartbeat_before_empty_replacement_stream_ends():
    store = ConsoleChatStore()
    controller = ConsoleChatController(
        store=store, provider_gateway=FailingStreamingGateway()
    )
    await controller.submit_draft("hello")
    failed = _last_failed_assistant(store)

    controller.provider_gateway = EmptyHeartbeatStreamingGateway()
    result = await controller.retry_message(failed.id)

    retried = store.get_message(failed.id)
    assert result.accepted is True
    assert retried.status == "failed"
    assert retried.content == failed.content
    assert controller.run_state.status is ConsoleRunStatus.FAILED


@pytest.mark.asyncio
async def test_continue_from_message_streams_new_assistant_turn_after_selected_message():
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())
    session = store.ensure_session()
    store.append_message(
        session.id,
        role=ConsoleMessageRole.USER,
        content="Hi",
    )
    source = store.append_message(
        session.id,
        role=ConsoleMessageRole.ASSISTANT,
        content="seed",
    )

    result = await controller.continue_from_message(source.id)

    messages = store.messages_for_session(session.id)
    assert result.accepted is True
    assert messages[-1].role is ConsoleMessageRole.ASSISTANT
    assert messages[-1].content == "hello"
    assert messages[-1].id != source.id


@pytest.mark.asyncio
async def test_continue_from_assistant_message_ends_provider_payload_with_user_instruction():
    store = ConsoleChatStore()
    gateway = RecordingStreamingGateway()
    controller = ConsoleChatController(
        store=store,
        provider_gateway=gateway,
        system_prompt="Answer only in French.",
    )
    session = store.ensure_session()
    store.append_message(
        session.id,
        role=ConsoleMessageRole.USER,
        content="Prompt",
    )
    source = store.append_message(
        session.id,
        role=ConsoleMessageRole.ASSISTANT,
        content="Seed",
    )

    result = await controller.continue_from_message(source.id)

    assert result.accepted is True
    assert gateway.messages_seen == [
        {"role": "system", "content": "Answer only in French."},
        {"role": "user", "content": "Prompt"},
        {"role": "assistant", "content": "Seed"},
        {"role": "user", "content": "Continue and extend the selected message."},
    ]


@pytest.mark.asyncio
async def test_continue_from_user_message_preserves_user_final_payload():
    store = ConsoleChatStore()
    gateway = RecordingStreamingGateway()
    controller = ConsoleChatController(store=store, provider_gateway=gateway)
    session = store.ensure_session()
    source = store.append_message(
        session.id,
        role=ConsoleMessageRole.USER,
        content="Tell me more",
    )

    result = await controller.continue_from_message(source.id)

    assert result.accepted is True
    assert gateway.messages_seen == [{"role": "user", "content": "Tell me more"}]


@pytest.mark.asyncio
async def test_regenerate_message_streams_into_new_sibling_node():
    """TASK-6: regenerate forks a persisted sibling node under the anchor's
    own parent and streams into that NEW node -- the anchor is untouched and
    drops off the active path, reachable via ``set_active_leaf`` (see
    ``Tests/Chat/test_console_regenerate_branching.py`` for the full
    controller-level branching contract)."""
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())
    session = store.ensure_session()
    store.append_message(
        session.id,
        role=ConsoleMessageRole.USER,
        content="Hi",
    )
    source = store.append_message(
        session.id,
        role=ConsoleMessageRole.ASSISTANT,
        content="seed",
    )

    result = await controller.regenerate_message(source.id)

    assert result.accepted is True
    unchanged_source = store.get_message(source.id)
    assert unchanged_source.content == "seed"
    assert unchanged_source.variants is None
    assert source.id not in store.active_path_message_ids(session.id)

    new_leaf_id = store.active_leaf(session.id)
    assert new_leaf_id != source.id
    new_sibling = store.get_message(new_leaf_id)
    assert new_sibling.content == "hello"
    assert new_sibling.variants is None


@pytest.mark.asyncio
async def test_regenerate_continuation_message_ends_provider_payload_with_user_instruction():
    store = ConsoleChatStore()
    gateway = RecordingStreamingGateway()
    controller = ConsoleChatController(
        store=store,
        provider_gateway=gateway,
        system_prompt="Answer only in French.",
    )
    session = store.ensure_session()
    store.append_message(
        session.id,
        role=ConsoleMessageRole.USER,
        content="Prompt",
    )
    store.append_message(
        session.id,
        role=ConsoleMessageRole.ASSISTANT,
        content="Seed",
    )
    continuation = store.append_message(
        session.id,
        role=ConsoleMessageRole.ASSISTANT,
        content="Continuation",
    )

    result = await controller.regenerate_message(continuation.id)

    assert result.accepted is True
    assert gateway.messages_seen == [
        {"role": "system", "content": "Answer only in French."},
        {"role": "user", "content": "Prompt"},
        {"role": "assistant", "content": "Seed"},
        {"role": "user", "content": "Continue and extend the selected message."},
    ]


@pytest.mark.asyncio
async def test_leading_greeting_folds_into_system_row_not_message_array():
    """A seeded character greeting (persisted ASSISTANT message before any
    user turn) must reach the provider inside the SYSTEM row, never as an
    assistant-first message -- strict providers (Anthropic, Gemini) reject an
    assistant-first message array (task-427), but dropping the greeting
    entirely made the model contradict the transcript (task-1531)."""
    store = ConsoleChatStore()
    gateway = RecordingStreamingGateway()
    controller = ConsoleChatController(store=store, provider_gateway=gateway)
    session = store.create_session(title="Chat with Elara")
    store.append_message(
        session.id,
        role=ConsoleMessageRole.ASSISTANT,
        content="Greetings, traveler.",
        persist=False,
    )

    result = await controller.submit_draft("Hi")

    assert result.accepted is True
    sent = gateway.messages_seen
    # The greeting arrives via a system row even without a session prompt.
    assert sent[0]["role"] == "system"
    assert "Greetings, traveler." in sent[0]["content"]
    # The message array itself stays user-first with no assistant greeting.
    rest = sent[1:]
    assert rest[0]["role"] == "user"
    assert all("Greetings, traveler." not in (m.get("content") or "") for m in rest)


@pytest.mark.asyncio
async def test_leading_greeting_appends_to_existing_system_prompt():
    """The greeting fold appends to a configured system prompt; the prompt
    itself stays verbatim at the start of the system row."""
    store = ConsoleChatStore()
    gateway = RecordingStreamingGateway()
    controller = ConsoleChatController(
        store=store,
        provider_gateway=gateway,
        system_prompt="Stay in character.",
    )
    session = store.create_session(title="Chat with Elara")
    store.append_message(
        session.id,
        role=ConsoleMessageRole.ASSISTANT,
        content="Greetings, traveler.",
        persist=False,
    )

    result = await controller.submit_draft("Hi")

    assert result.accepted is True
    sent = gateway.messages_seen
    assert sent[0]["role"] == "system"
    assert sent[0]["content"].startswith("Stay in character.")
    assert "Greetings, traveler." in sent[0]["content"]
    assert [m["role"] for m in sent[1:]] == ["user"]


@pytest.mark.asyncio
async def test_regenerate_on_leading_greeting_is_blocked():
    """Regenerating the seeded greeting before any user turn exists must be
    blocked rather than sending a payload with no user message."""
    store = ConsoleChatStore()
    gateway = RecordingStreamingGateway()
    controller = ConsoleChatController(store=store, provider_gateway=gateway)
    session = store.create_session(title="Chat with Elara")
    greeting = store.append_message(
        session.id,
        role=ConsoleMessageRole.ASSISTANT,
        content="Greetings.",
        persist=False,
    )

    result = await controller.regenerate_message(greeting.id)

    assert result.accepted is False
    assert gateway.messages_seen is None


@pytest.mark.asyncio
async def test_continue_from_leading_greeting_is_blocked():
    """Continuing from the seeded greeting before any user turn exists must
    be blocked rather than sending a payload with no user message."""
    store = ConsoleChatStore()
    gateway = RecordingStreamingGateway()
    controller = ConsoleChatController(store=store, provider_gateway=gateway)
    session = store.create_session(title="Chat with Elara")
    greeting = store.append_message(
        session.id,
        role=ConsoleMessageRole.ASSISTANT,
        content="Greetings.",
        persist=False,
    )

    result = await controller.continue_from_message(greeting.id)

    assert result.accepted is False
    assert gateway.messages_seen is None


class _AutoTitleReadyGateway:
    async def resolve_for_send(self, selection):
        return SimpleNamespace(ready=True, visible_copy="")

    async def stream_chat(self, resolution, messages, **kwargs):
        yield "ok"


def _auto_title_controller() -> ConsoleChatController:
    return ConsoleChatController(
        store=ConsoleChatStore(),
        provider_gateway=_AutoTitleReadyGateway(),
    )


@pytest.mark.asyncio
async def test_submit_draft_auto_titles_default_session_from_first_message():
    controller = _auto_title_controller()
    session = controller.new_session(ephemeral=True)
    assert session.title == "Chat 1"

    await controller.submit_draft("fix the login bug in the auth flow")

    assert controller.store.sessions()[0].title == "fix the login bug in the au..."


@pytest.mark.asyncio
async def test_repeated_first_messages_get_distinct_titles():
    """TASK-47868: six chats started with the same prompt all read
    'Build me a Pac-Man game I …' in the rail; a repeat now gets an ordinal."""
    controller = _auto_title_controller()
    titles = []
    for _ in range(3):
        controller.new_session(ephemeral=True)
        await controller.submit_draft("fix the login bug in the auth flow")
        titles.append(controller.store.sessions()[-1].title)

    assert titles == [
        "fix the login bug in the au...",
        "fix the login bug in th... (2)",
        "fix the login bug in th... (3)",
    ]


def test_saved_chats_count_by_exact_title_archived_and_past_a_hundred():
    """TASK-47868 review: saved titles came from an FTS search capped at 100
    rows that skipped archived chats; now an exact-title query on real SQLite
    counts every saved chat, punctuation and all."""
    from tldw_chatbook.Chat.chat_conversation_service import ChatConversationService
    from tldw_chatbook.Chat.console_session_titles import (
        distinct_console_session_title,
    )

    db = CharactersRAGDB(":memory:", "auto-title-test")
    service = ChatPersistenceService(db)
    store = ConsoleChatStore(persistence=service)
    draft = "Build me a Pac-Man game I want to play"
    first = distinct_console_session_title(store, draft)
    assert first == "Build me a Pac-Man game I w..."
    archived_id = service.create_conversation(conversation_title=first)
    version = db.get_conversation_by_id(archived_id)["version"]
    ChatConversationService(db).set_conversations_archived(
        [archived_id], archived=True, expected_versions={archived_id: version}
    )

    titles = [first]
    for _ in range(120):
        titles.append(distinct_console_session_title(store, draft))
        service.create_conversation(conversation_title=titles[-1])
    assert len(set(titles)) == 121
    assert titles[1] == "Build me a Pac-Man game... (2)"
    assert titles[-1] == "Build me a Pac-Man ga... (121)"

    def closed(*_args, **_kwargs):
        raise RuntimeError("db closed")

    db.execute_query = closed
    assert distinct_console_session_title(store, "hello") == "hello"


def test_a_title_reserved_by_a_first_send_in_flight_counts(tmp_path):
    """TASK-47868 review: two first sends in flight computed one title each
    before either was staged; a staged (not yet saved) title now counts."""
    from Tests.Chat.test_console_durable_turn_acceptance import _ready_store
    from tldw_chatbook.Chat.console_session_titles import (
        distinct_console_session_title,
    )

    _db, _service, store, _preparation, _acceptance = _ready_store(
        tmp_path, attachments=False
    )
    assert distinct_console_session_title(store, "Atomic hello") == "Atomic hello (2)"


@pytest.mark.asyncio
async def test_a_durable_first_send_takes_its_title_at_acceptance(tmp_path):
    # A file, not ":memory:": the saved-title read runs on a worker thread,
    # and each thread opens its own connection.
    db = CharactersRAGDB(tmp_path / "titles.db", "auto-title-durable")
    service = ChatPersistenceService(db)
    service.create_conversation(conversation_title="hello")
    store = ConsoleChatStore(persistence=service)
    session = store.create_session()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())

    result = await controller.submit_draft("hello", session_id=session.id)

    assert result.accepted is True
    saved = db.get_conversation_by_id(session.persisted_conversation_id)
    assert (session.title, saved["title"]) == ("hello (2)", "hello (2)")


@pytest.mark.asyncio
async def test_first_send_titles_read_saved_chats_off_the_loop_and_stay_distinct(
    tmp_path,
):
    """Round 3 review: the exact-title query is a full scan (28-167 ms a batch
    at 50k rows) and ran on the UI loop at acceptance. It runs on a worker
    thread; two first sends accepted together still get distinct titles."""
    import threading

    db = CharactersRAGDB(tmp_path / "titles.db", "auto-title-off-loop")
    service = ChatPersistenceService(db)
    service.create_conversation(conversation_title="hello")
    store = ConsoleChatStore(persistence=service)
    first, second = store.create_session(), store.create_session()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())
    query, seen = db.execute_query, []

    def recording(sql, *args, **kwargs):
        if "title IN" in sql:
            seen.append((threading.get_ident(), sql))
        return query(sql, *args, **kwargs)

    db.execute_query = recording
    results = await asyncio.gather(
        controller.submit_draft("hello", session_id=first.id),
        controller.submit_draft("hello", session_id=second.id),
    )

    assert all(result.accepted for result in results)
    assert sorted((first.title, second.title)) == ["hello (2)", "hello (3)"]
    loop_thread = threading.get_ident()
    assert seen and all(ident != loop_thread for ident, _sql in seen)
    assert all("SELECT DISTINCT title" in sql for _ident, sql in seen)


@pytest.mark.asyncio
async def test_a_title_a_closed_tab_committed_after_the_saved_read_still_counts(
    tmp_path,
):
    """Round 4 review: saved titles are read at submit and compared at
    acceptance. Tab A committing "hello" and closing in between left tab B's
    read blind to it; every title picked in this process now counts."""
    from tldw_chatbook.Chat.console_session_titles import look_up_title, pick_title

    db = CharactersRAGDB(tmp_path / "titles.db", "auto-title-closed-tab")
    service = ChatPersistenceService(db)
    store = ConsoleChatStore(persistence=service)
    tab_a = store.create_session()
    store.create_session()  # tab B

    late = await look_up_title(store, "hello")  # B's read, still preparing
    picked = pick_title(store, await look_up_title(store, "hello"))  # A
    service.create_conversation(conversation_title=picked)
    store.close_session(tab_a.id)

    assert (picked, pick_title(store, late)) == ("hello", "hello (2)")


@pytest.mark.asyncio
async def test_a_failed_title_lookup_keeps_the_send_and_its_title(
    tmp_path, monkeypatch
):
    """Round 4 review: an exception from the lookup's await (an executor shut
    down) refused the send. The chat now keeps its own title instead."""
    from tldw_chatbook.Chat import console_session_titles

    def shut_down(*_args):
        raise RuntimeError("cannot schedule new futures after shutdown")

    monkeypatch.setattr(console_session_titles, "_saved_titles", shut_down)
    db = CharactersRAGDB(tmp_path / "titles.db", "auto-title-failed-lookup")
    service = ChatPersistenceService(db)
    store = ConsoleChatStore(persistence=service)
    session = store.create_session()
    title = session.title
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())

    result = await controller.submit_draft("hello", session_id=session.id)

    assert result.accepted is True
    saved = db.get_conversation_by_id(session.persisted_conversation_id)
    assert (session.title, saved["title"]) == (title, title)


@pytest.mark.asyncio
async def test_submit_draft_preserves_user_renamed_session_title():
    controller = _auto_title_controller()
    session = controller.new_session(ephemeral=True)
    controller.store.rename_session(session.id, "My research thread")

    await controller.submit_draft("hello there")

    assert controller.store.sessions()[0].title == "My research thread"


@pytest.mark.asyncio
async def test_submit_draft_does_not_retitle_after_first_send():
    controller = _auto_title_controller()
    controller.new_session(ephemeral=True)

    await controller.submit_draft("first message decides the title")
    first_title = controller.store.sessions()[0].title
    await controller.submit_draft("second message must not retitle")

    assert controller.store.sessions()[0].title == first_title


def test_describe_stream_failure_classifies_common_errors():
    from tldw_chatbook.Chat.console_chat_controller import describe_stream_failure

    assert "timed out" in describe_stream_failure(asyncio.TimeoutError())
    assert "timed out" in describe_stream_failure(TimeoutError())
    assert "connection refused" in describe_stream_failure(ConnectionRefusedError())
    assert "could not connect" in describe_stream_failure(ConnectionError("boom"))

    class FakeHTTPStatusError(Exception):
        def __init__(self):
            super().__init__("")
            self.response = SimpleNamespace(status_code=502)

    assert "HTTP 502" in describe_stream_failure(FakeHTTPStatusError())
    # str(exc) alone was empty in the live failure ("[failed]"); the copy must
    # never be blank. FB-06 (task-2154.16): the generic fallback is a plain
    # category -- the exception class name must NOT reach user copy.
    empty_detail = describe_stream_failure(RuntimeError())
    assert empty_detail == "unexpected provider error"
    with_detail = describe_stream_failure(RuntimeError("llama.cpp stream failed"))
    assert with_detail == "unexpected provider error (llama.cpp stream failed)"


def test_describe_stream_failure_never_leaks_exception_class_names():
    """FB-06 (task-2154.16): generic Exception subclasses map to a plain
    category; useful detail (connection refused, URL) is preserved."""
    from tldw_chatbook.Chat.console_chat_controller import describe_stream_failure

    class LlamaCppSDKError(Exception):
        """Stand-in for a provider SDK's own error type."""

    for exc in (
        RuntimeError(
            "Connection refused: llama.cpp server not reachable at http://127.0.0.1:9099"
        ),
        ValueError("bad chunk encoding"),
        LlamaCppSDKError("weird sdk state"),
    ):
        copy = describe_stream_failure(exc)
        assert type(exc).__name__ not in copy
        assert copy.startswith("unexpected provider error")
        # The actionable detail survives the sanitization.
        assert str(exc) in copy

    # Empty-detail generic exceptions still produce non-empty copy.
    for exc in (RuntimeError(), ValueError(), LlamaCppSDKError()):
        assert describe_stream_failure(exc) == "unexpected provider error"


@pytest.mark.asyncio
async def test_active_session_stream_failure_fires_failure_toast_once():
    """FB-05 (task-2154.16): the VIEWED session's stream failure raises an
    ambient toast carrying the same copy as the transcript system row."""
    store = ConsoleChatStore()
    controller = ConsoleChatController(
        store=store, provider_gateway=FailingStreamingGateway()
    )
    toasts: list[str] = []
    controller.notify_run_failure = toasts.append

    result = await controller.submit_draft("hello")

    assert result.accepted is True
    system_row = store.messages_for_session(store.active_session_id)[-1]
    assert system_row.role is ConsoleMessageRole.SYSTEM
    assert toasts == [system_row.content]
    assert toasts[0].startswith("Provider stream failed:")


@pytest.mark.asyncio
async def test_active_session_failure_toast_not_refired_on_terminal_restamp():
    """FB-05 once-guard: re-stamping an already-terminal FAILED status must
    not re-toast (mirrors notify_run_outcome's transition guard)."""
    store = ConsoleChatStore()
    controller = ConsoleChatController(
        store=store, provider_gateway=FailingStreamingGateway()
    )
    toasts: list[str] = []
    controller.notify_run_failure = toasts.append
    await controller.submit_draft("hello")
    assert len(toasts) == 1

    controller._set_run_state(
        ConsoleRunState(ConsoleRunStatus.FAILED, "Provider stream failed: restamp"),
        session_id=store.active_session_id,
    )
    assert len(toasts) == 1


@pytest.fixture
async def owned_store(shut_down_console_controllers):
    """Close every handle of each store a test builds, at teardown (TASK-45910).

    A dropped store's open handle is never collected: its storage lease's
    participant holds it. The lease then stays live for the rest of the
    worker, and every later backup pause test there fails its drain. The
    test's controllers are shut down first, since a shutdown can reopen a
    store (``shut_down_controllers``).
    """
    stores = []

    def own(store):
        stores.append(store)
        return store

    yield own
    try:
        await shut_down_controllers(shut_down_console_controllers)
    finally:
        busy = []
        for store in stores:
            store.close()
            if not store.close_idle_connections():
                busy.append(store)
    assert not busy, f"stores still have a handle in use: {busy!r}"


def test_inactive_direct_terminal_outcome_publishes_and_corrects_receipt(
    tmp_path, owned_store
):
    store = ConsoleChatStore()
    active = store.ensure_session(title="Active")
    background = store.create_session(title="Background", ephemeral=True)
    store.switch_session(active.id)
    service = ConsoleActivityReceiptService(
        owned_store(AgentRunsDB(tmp_path / "activity-runs.db")), None
    )
    controller = ConsoleChatController(
        store=store,
        provider_gateway=StreamingGateway(),
        activity_receipts=service,
    )
    controller._ordinary_outcome_ids[background.id] = "turn:durable-preparation"
    controller._ordinary_outcome_assistant_ids[background.id] = "assistant-1"

    controller._set_run_state(
        ConsoleRunState(ConsoleRunStatus.FAILED, "failed"),
        session_id=background.id,
    )
    controller._set_run_state(
        ConsoleRunState(ConsoleRunStatus.COMPLETED, "corrected"),
        session_id=background.id,
    )

    receipts = service.unseen_snapshot()
    assert len(receipts) == 1
    assert receipts[0].logical_outcome_id == "turn:durable-preparation"
    assert receipts[0].transition_revision == 2
    assert receipts[0].status == "done"
    assert receipts[0].session_id == background.id
    assert receipts[0].assistant_message_id == "assistant-1"
    assert controller.run_marker_for(background.id) is ConsoleRunMarker.FINISHED_OK


def test_inactive_receipt_failure_preserves_compatibility_marker(
    tmp_path, monkeypatch, owned_store
):
    store = ConsoleChatStore()
    active = store.ensure_session(title="Active")
    background = store.create_session(title="Background", ephemeral=True)
    store.switch_session(active.id)
    database = owned_store(AgentRunsDB(tmp_path / "activity-runs.db"))
    service = ConsoleActivityReceiptService(database, None)
    controller = ConsoleChatController(
        store=store,
        provider_gateway=StreamingGateway(),
        activity_receipts=service,
    )
    controller._ordinary_outcome_ids[background.id] = "turn:write-failure"

    def fail_publish(**_kwargs):
        raise RuntimeError("receipt write failed")

    monkeypatch.setattr(database, "publish_console_activity", fail_publish)
    controller._set_run_state(
        ConsoleRunState(ConsoleRunStatus.FAILED, "failed"),
        session_id=background.id,
    )

    assert service.degraded is True
    assert controller.run_marker_for(background.id) is ConsoleRunMarker.FINISHED_FAILED


@pytest.mark.asyncio
async def test_active_session_success_stays_silent():
    """FB-05 scope: only failures toast on the viewed session (FB-07's
    positive-feedback gap is task-2154.17, not this one)."""
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())
    toasts: list[str] = []
    controller.notify_run_failure = toasts.append

    result = await controller.submit_draft("hello")

    assert result.accepted is True
    assert toasts == []


@pytest.mark.asyncio
async def test_submit_draft_invokes_accepted_hook_after_acceptance_only():
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())
    accepted_calls = []
    controller.on_submission_accepted = lambda: accepted_calls.append(True)

    result = await controller.submit_draft("hello")

    assert result.accepted is True
    assert accepted_calls == [True]


@pytest.mark.asyncio
async def test_submit_draft_does_not_invoke_accepted_hook_when_blocked():
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=BlockedGateway())
    accepted_calls = []
    controller.on_submission_accepted = lambda: accepted_calls.append(True)

    result = await controller.submit_draft("hello")

    assert result.accepted is False
    assert accepted_calls == []


@pytest.mark.asyncio
async def test_submit_draft_accepted_hook_failure_does_not_break_run():
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())

    def broken_hook():
        raise RuntimeError("composer vanished")

    controller.on_submission_accepted = broken_hook

    result = await controller.submit_draft("hello")

    assert result.accepted is True
    assert controller.run_state.status is ConsoleRunStatus.COMPLETED


@pytest.mark.asyncio
async def test_regenerate_failure_adds_system_row_without_touching_variants():
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())
    await controller.submit_draft("hello")
    messages = store.messages_for_session(store.active_session_id)
    assistant = next(m for m in messages if m.role is ConsoleMessageRole.ASSISTANT)

    controller.provider_gateway = FailingStreamingGateway()

    class FailingBeforeAnyChunkGateway(StreamingGateway):
        async def stream_chat(self, resolution, messages, **kwargs):
            if getattr(resolution, "never_yield", False):
                yield ""
            raise RuntimeError("regen exploded")

    controller.provider_gateway = FailingBeforeAnyChunkGateway()
    result = await controller.regenerate_message(assistant.id)

    assert result.accepted is True
    assert "Provider stream failed:" in result.visible_copy
    assert "regen exploded" in result.visible_copy
    refreshed = store.get_message(assistant.id)
    assert refreshed.content == "hello"
    assert "Provider stream failed" not in refreshed.content
    system_row = store.messages_for_session(store.active_session_id)[-1]
    assert system_row.role is ConsoleMessageRole.SYSTEM
    assert "regen exploded" in system_row.content
    assert controller.run_state.status is ConsoleRunStatus.FAILED


def _patch_capability(monkeypatch, name, value):
    """Patch a model-capability reader at both bindings a turn reads.

    3e618d7119 moved the turn's frozen capability capture (the send's vision
    gate and history-image budget) into ``console_configuration_capture``;
    the controller's own binding still serves regenerate and the next-send
    estimate without a turn context.
    """
    monkeypatch.setattr(controller_module, name, value)
    monkeypatch.setattr(console_configuration_capture, name, value)


def _pending_image(name="photo.png", data=b"\x89PNG-bytes"):
    return PendingAttachment(
        file_path=f"/tmp/{name}",
        display_name=name,
        file_type="image",
        insert_mode="attachment",
        data=data,
        mime_type="image/png",
        original_size=len(data),
        processed_size=len(data),
    )


def test_submit_draft_sends_image_parts_when_vision_capable(monkeypatch):
    _patch_capability(monkeypatch, "is_vision_capable", lambda p, m: True)
    store = ConsoleChatStore()
    gateway = RecordingStreamingGateway()
    controller = ConsoleChatController(
        store=store, provider_gateway=gateway, model="vision-model"
    )
    session = store.ensure_session()
    store.set_pending_attachment(session.id, _pending_image())

    result = asyncio.run(controller.submit_draft("what is this?"))

    assert result.accepted
    user_payload = gateway.messages_seen[-1]
    assert user_payload["role"] == "user"
    assert isinstance(user_payload["content"], list)
    assert user_payload["content"][0] == {"type": "text", "text": "what is this?"}
    assert user_payload["content"][1]["image_url"]["url"].startswith(
        "data:image/png;base64,"
    )
    assert store.pending_attachment(session.id) is None  # consumed on send


def test_submit_draft_blocks_pending_image_on_non_vision_model(monkeypatch):
    _patch_capability(monkeypatch, "is_vision_capable", lambda p, m: False)
    store = ConsoleChatStore()
    controller = ConsoleChatController(
        store=store, provider_gateway=RecordingStreamingGateway(), model="text-model"
    )
    session = store.ensure_session()
    store.set_pending_attachment(session.id, _pending_image())

    result = asyncio.run(controller.submit_draft("look at this"))

    assert not result.accepted
    assert "can't accept images" in result.visible_copy
    assert store.pending_attachment(session.id) is not None  # kept for model switch


def test_image_only_draft_is_sendable(monkeypatch):
    _patch_capability(monkeypatch, "is_vision_capable", lambda p, m: True)
    store = ConsoleChatStore()
    gateway = RecordingStreamingGateway()
    controller = ConsoleChatController(
        store=store, provider_gateway=gateway, model="vision-model"
    )
    session = store.ensure_session()
    store.set_pending_attachment(session.id, _pending_image())

    result = asyncio.run(controller.submit_draft(""))

    assert result.accepted
    user_payload = gateway.messages_seen[-1]
    assert [part["type"] for part in user_payload["content"]] == ["image_url"]
    assert store.pending_attachment(session.id) is None


def test_history_images_capped_to_most_recent(monkeypatch):
    _patch_capability(monkeypatch, "is_vision_capable", lambda p, m: True)
    _patch_capability(monkeypatch, "max_history_images", lambda p, m: 1)
    store = ConsoleChatStore()
    gateway = RecordingStreamingGateway()
    controller = ConsoleChatController(
        store=store, provider_gateway=gateway, model="vision-model"
    )
    session = store.ensure_session()
    store.append_message(
        session.id,
        role=ConsoleMessageRole.USER,
        content="first",
        image_data=b"img-1",
        image_mime_type="image/png",
    )
    store.append_message(
        session.id,
        role=ConsoleMessageRole.USER,
        content="second",
        image_data=b"img-2",
        image_mime_type="image/png",
    )

    asyncio.run(controller.submit_draft("and now?"))

    contents = [m["content"] for m in gateway.messages_seen if m["role"] == "user"]
    assert contents[0] == "first"  # over budget → text only
    assert isinstance(contents[1], list)  # most recent image kept
    assert contents[2] == "and now?"


def test_non_vision_history_stays_plain_strings(monkeypatch):
    _patch_capability(monkeypatch, "is_vision_capable", lambda p, m: False)
    store = ConsoleChatStore()
    gateway = RecordingStreamingGateway()
    controller = ConsoleChatController(
        store=store, provider_gateway=gateway, model="text-model"
    )
    session = store.ensure_session()
    store.append_message(
        session.id,
        role=ConsoleMessageRole.USER,
        content="had an image",
        image_data=b"img-1",
        image_mime_type="image/png",
    )

    asyncio.run(controller.submit_draft("plain follow-up"))

    for message in gateway.messages_seen:
        assert isinstance(message["content"], str)


def test_submit_stages_all_pendings_and_clears(monkeypatch):
    _patch_capability(monkeypatch, "is_vision_capable", lambda p, m: True)
    store = ConsoleChatStore()
    gateway = RecordingStreamingGateway()
    controller = ConsoleChatController(
        store=store, provider_gateway=gateway, model="vision-model"
    )
    session = store.ensure_session()
    store.add_pending_attachment(session.id, _pending_image("a.png"))
    store.add_pending_attachment(session.id, _pending_image("b.png"))

    result = asyncio.run(controller.submit_draft("two pics"))

    assert result.accepted
    user_payload = gateway.messages_seen[-1]
    image_parts = [p for p in user_payload["content"] if p["type"] == "image_url"]
    assert len(image_parts) == 2
    assert store.pending_attachments(session.id) == []
    messages = store.messages_for_session(session.id)
    user_message = [m for m in messages if m.role is ConsoleMessageRole.USER][-1]
    assert len(user_message.attachments) == 2
    assert user_message.image_data is not None  # mirror holds


def test_image_budget_excludes_failed_send_blocked_echo(monkeypatch):
    """TASK-457(a) (code-review finding 2): a send-blocked USER echo persists as
    a `failed` row that KEEPS its attachment data but is dropped from the emitted
    payload by skip_failed. The image-budget RESERVATION loop must skip it too —
    otherwise the reserved-but-never-emitted slots starve a real older image
    message (silent wrong payload)."""
    _patch_capability(monkeypatch, "is_vision_capable", lambda p, m: True)
    _patch_capability(monkeypatch, "max_history_images", lambda p, m: 1)
    store = ConsoleChatStore()
    controller = ConsoleChatController(
        store=store, provider_gateway=StreamingGateway(), model="vision-model"
    )
    session = store.ensure_session()
    from tldw_chatbook.Chat.console_chat_models import MessageAttachment

    def _att(tag):
        return (
            MessageAttachment(
                data=tag.encode(),
                mime_type="image/png",
                display_name=f"{tag}.png",
                position=0,
            ),
        )

    store.append_message(
        session.id,
        role=ConsoleMessageRole.USER,
        content="real",
        attachments=_att("real"),
    )
    blocked = store.append_message(
        session.id,
        role=ConsoleMessageRole.USER,
        content="blocked",
        attachments=_att("blocked"),
    )
    # Newer than the real message, failed, but still carrying its image bytes.
    store.mark_message_send_blocked(blocked.id)

    messages = store.messages_for_session(session.id)
    payloads = controller._provider_message_payloads(messages, skip_failed=True)

    user_payloads = [m for m in payloads if m["role"] == "user"]
    assert len(user_payloads) == 1
    images = (
        [p for p in user_payloads[0]["content"] if p["type"] == "image_url"]
        if isinstance(user_payloads[0]["content"], list)
        else []
    )
    assert len(images) == 1
    import base64

    decoded = base64.b64decode(images[0]["image_url"]["url"].split(",", 1)[1])
    assert decoded == b"real"


def test_is_empty_transcript_row_tolerates_a_metadata_object_without_the_attribute():
    """Qodo Q5 (task-2391 review): the docstring promised duck-typed safety
    via `getattr` on `.metadata`, but the INNER `.transcript_status` read
    was a plain attribute access -- a metadata object that duck-types some
    fields but not that one raised `AttributeError` there. This helper runs
    on every row of three model-facing send paths (`_provider_message_
    payloads`, `summarize_up_to`, `impersonate_user_reply`), so that crash
    reached the main send path, not just a narrow test double."""
    from tldw_chatbook.Chat.console_chat_controller import _is_empty_transcript_row

    message = SimpleNamespace(
        role=ConsoleMessageRole.USER,
        content="hello",
        status="complete",
        metadata=SimpleNamespace(engine="realtime"),  # no transcript_status
    )

    assert _is_empty_transcript_row(message) is False


def test_provider_payloads_exclude_an_empty_transcript_placeholder():
    """task-2391 fix-now: a committed voice turn whose transcript came back
    empty persists real placeholder CONTENT ("(no speech detected)") so the
    row can survive a restart -- but that content is UI chrome written so
    the row could exist at all, not something the user said, and must
    never reach a provider as if it were a real turn. Before this fix,
    `_provider_message_payloads` had no `transcript_status` awareness, so
    the placeholder rode straight through `_emit` into `{"role": "user",
    "content": "(no speech detected)"}` on every ordinary send/retry/edit/
    fork built off this session (`_provider_messages_for_session` backs all
    of them) -- a fabricated user turn, permanently, for the life of the
    conversation. An ordinary user row in the same session must still ride
    through untouched."""
    from tldw_chatbook.Chat.message_metadata import MessageMetadata
    from tldw_chatbook.UI.Console_Modules.realtime import (
        CONSOLE_REALTIME_EMPTY_TRANSCRIPT_PLACEHOLDER,
    )

    store = ConsoleChatStore()
    controller = ConsoleChatController(
        store=store, provider_gateway=StreamingGateway(), model="test-model"
    )
    session = store.ensure_session()
    store.append_message(
        session.id,
        role=ConsoleMessageRole.USER,
        content=CONSOLE_REALTIME_EMPTY_TRANSCRIPT_PLACEHOLDER,
        metadata=MessageMetadata(engine="realtime", transcript_status="empty"),
    )
    store.append_message(
        session.id,
        role=ConsoleMessageRole.USER,
        content="a real question",
    )

    messages = store.messages_for_session(session.id)
    payloads = controller._provider_message_payloads(messages, skip_failed=True)

    contents = [payload["content"] for payload in payloads]
    assert CONSOLE_REALTIME_EMPTY_TRANSCRIPT_PLACEHOLDER not in contents, (
        "the empty-transcript placeholder must never be narrated to the "
        "model as if the user said it"
    )
    assert "a real question" in contents


@pytest.mark.asyncio
async def test_impersonate_excludes_an_empty_transcript_placeholder():
    """task-2391 fix-now (audit follow-up): `impersonate_user_reply` hand-
    rolls its own transcript builder rather than reusing
    `_provider_message_payloads` (its own comment says "mirror ... rules
    exactly"), so the payload fix alone did not cover it. This prompt
    explicitly asks the model to draft the user's NEXT message "in their
    voice" from this exact transcript -- a fabricated empty-transcript
    placeholder here is arguably worse than in the ordinary send path."""
    from tldw_chatbook.Chat.message_metadata import MessageMetadata
    from tldw_chatbook.UI.Console_Modules.realtime import (
        CONSOLE_REALTIME_EMPTY_TRANSCRIPT_PLACEHOLDER,
    )

    store = ConsoleChatStore()
    gateway = RecordingStreamingGateway()
    controller = ConsoleChatController(
        store=store, provider_gateway=gateway, model="test-model"
    )
    session = store.ensure_session()
    store.append_message(session.id, role=ConsoleMessageRole.USER, content="hello")
    store.append_message(
        session.id,
        role=ConsoleMessageRole.USER,
        content=CONSOLE_REALTIME_EMPTY_TRANSCRIPT_PLACEHOLDER,
        metadata=MessageMetadata(engine="realtime", transcript_status="empty"),
    )
    store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content="hi there"
    )

    await controller.impersonate_user_reply(session.id)

    assert gateway.messages_seen is not None, "the completion must still run"
    blob = " ".join(str(m["content"]) for m in gateway.messages_seen)
    assert CONSOLE_REALTIME_EMPTY_TRANSCRIPT_PLACEHOLDER not in blob
    assert "hello" in blob
    assert "hi there" in blob


def test_image_budget_counts_images_newest_first(monkeypatch):
    _patch_capability(monkeypatch, "is_vision_capable", lambda p, m: True)
    _patch_capability(monkeypatch, "max_history_images", lambda p, m: 3)
    # This test's subject is the image-count budget in
    # `_provider_message_payloads`, not the token-window trim added in
    # task 3. The default (unmocked) token window for an unrecognized
    # model/provider pair is small enough that 4 images at 1024 tokens
    # each would trip the trim and drop the "older" turn entirely --
    # stub a large window so the trim stays a no-op here.
    monkeypatch.setattr(
        console_history_budget, "get_model_token_limit", lambda model, provider: 100000
    )
    store = ConsoleChatStore()
    gateway = RecordingStreamingGateway()
    controller = ConsoleChatController(
        store=store, provider_gateway=gateway, model="vision-model"
    )
    session = store.ensure_session()
    from tldw_chatbook.Chat.console_chat_models import MessageAttachment

    def _atts(n, tag):
        return tuple(
            MessageAttachment(
                data=f"{tag}-{i}".encode(),
                mime_type="image/png",
                display_name=f"{tag}{i}.png",
                position=i,
            )
            for i in range(n)
        )

    store.append_message(
        session.id,
        role=ConsoleMessageRole.USER,
        content="older",
        attachments=_atts(2, "old"),
    )
    store.append_message(
        session.id,
        role=ConsoleMessageRole.USER,
        content="newer",
        attachments=_atts(2, "new"),
    )

    asyncio.run(controller.submit_draft("go"))

    user_payloads = [m for m in gateway.messages_seen if m["role"] == "user"]
    # newest ("newer") gets both images; "older" gets 1 (budget 3), oldest first-dropped.
    newer = user_payloads[1]
    older = user_payloads[0]
    newer_images = (
        [p for p in newer["content"] if p["type"] == "image_url"]
        if isinstance(newer["content"], list)
        else []
    )
    older_images = (
        [p for p in older["content"] if p["type"] == "image_url"]
        if isinstance(older["content"], list)
        else []
    )
    assert len(newer_images) == 2
    assert len(older_images) == 1
    # Budget-rule resolution: reservation walks messages newest-first, but a
    # partially-budgeted message emits its images in POSITION order up to the
    # reserved count -- "older" keeps its position-0 image ("old-0"), not its
    # newest-added one.
    import base64

    decoded = base64.b64decode(older_images[0]["image_url"]["url"].split(",", 1)[1])
    assert decoded == b"old-0"


@pytest.mark.bootstrap_profile
def test_provider_messages_for_next_send_estimate_uses_lightweight_projection_without_media_serialization(
    monkeypatch,
):
    _patch_capability(monkeypatch, "is_vision_capable", lambda p, m: True)
    _patch_capability(monkeypatch, "max_history_images", lambda p, m: 1)
    monkeypatch.setattr(
        controller_module,
        "image_url_part",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("estimate serialized media")
        ),
    )
    store = ConsoleChatStore()
    session = store.create_session(ephemeral=True)
    controller = ConsoleChatController(
        store=store,
        provider_gateway=StreamingGateway(),
        model="vision-model",
        system_prompt="system",
    )
    store.append_message(
        session.id, role=ConsoleMessageRole.SYSTEM, content="transcript system"
    )
    store.append_message(session.id, role=ConsoleMessageRole.ASSISTANT, content="hello")
    failed = store.append_message(
        session.id, role=ConsoleMessageRole.USER, content="failed"
    )
    store.mark_message_send_blocked(failed.id)
    store.append_message(
        session.id,
        role=ConsoleMessageRole.USER,
        content="(no speech detected)",
        metadata=MessageMetadata(engine="realtime", transcript_status="empty"),
    )
    disallowed = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content="not admitted"
    )
    store._message_or_raise(disallowed.id).assistant_generation_state = "failed"
    store.append_message(
        session.id,
        role=ConsoleMessageRole.USER,
        content="older",
        attachments=(MessageAttachment(b"old", "image/png", "old.png", 0),),
    )
    store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content="answer"
    )
    store.append_message(
        session.id,
        role=ConsoleMessageRole.USER,
        content="newer",
        attachments=(MessageAttachment(b"new", "image/png", "new.png", 0),),
    )
    live = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content=""
    )
    store.append_stream_chunk(live.id, "buffered answer")
    live_content = store._message_or_raise(live.id).content
    revisions = (
        dict(store._stream_materialized_counts),
        dict(store._payload_revisions),
        dict(store._message_speech_revisions),
    )

    result = controller.provider_messages_for_next_send_estimate(session.id)

    assert result == ConsoleNextSendHistoryProjection(
        rows=(
            (
                "system",
                "system\n\nYou already opened this conversation with the following "
                "message, which the user has seen:\nhello",
            ),
            ("user", "older"),
            ("assistant", "answer"),
            ("user", "newer"),
            ("assistant", "buffered answer"),
        ),
        historical_media_count=1,
    )
    assert store._message_or_raise(live.id).content == live_content == ""
    assert revisions == (
        dict(store._stream_materialized_counts),
        dict(store._payload_revisions),
        dict(store._message_speech_revisions),
    )


def test_provider_messages_for_next_send_estimate_uses_owning_session_selection(
    monkeypatch,
):
    _patch_capability(
        monkeypatch,
        "is_vision_capable",
        lambda provider, model: (provider, model) == ("openai", "session-vision-model"),
    )
    _patch_capability(
        monkeypatch,
        "max_history_images",
        lambda provider, model: (
            1 if (provider, model) == ("openai", "session-vision-model") else 0
        ),
    )
    store = ConsoleChatStore()
    session = store.create_session(
        settings=ConsoleSessionSettings(
            provider="openai",
            model="session-vision-model",
            system_prompt="session system",
        ),
        ephemeral=True,
    )
    controller = ConsoleChatController(
        store=store,
        provider_gateway=StreamingGateway(),
        provider="anthropic",
        model="global-text-model",
        system_prompt="global system",
    )
    store.append_message(
        session.id,
        role=ConsoleMessageRole.USER,
        content="image question",
        attachments=(MessageAttachment(b"image", "image/png", "image.png", 0),),
    )

    result = controller.provider_messages_for_next_send_estimate(session.id)

    assert result.rows[0] == ("system", "session system")
    assert result.historical_media_count == 1


def test_provider_message_payloads_serializes_only_after_lightweight_projection(
    monkeypatch,
):
    _patch_capability(monkeypatch, "is_vision_capable", lambda p, m: True)
    _patch_capability(monkeypatch, "max_history_images", lambda p, m: 1)
    calls = []

    def _serialize(data, mime_type):
        calls.append((data, mime_type))
        return {"type": "image_url", "image_url": {"url": "serialized"}}

    monkeypatch.setattr(controller_module, "image_url_part", _serialize)
    store = ConsoleChatStore()
    session = store.create_session(ephemeral=True)
    controller = ConsoleChatController(
        store=store, provider_gateway=StreamingGateway(), model="vision-model"
    )
    store.append_message(
        session.id,
        role=ConsoleMessageRole.USER,
        content="look",
        attachments=(MessageAttachment(b"image", "", "image.png", 0),),
    )

    payloads = controller._provider_message_payloads(
        store.messages_for_session(session.id), skip_failed=True
    )

    assert calls == [(b"image", "image/png")]
    assert payloads == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "look"},
                {"type": "image_url", "image_url": {"url": "serialized"}},
            ],
        }
    ]


def test_history_image_with_empty_mime_type_falls_back_to_default_mime(monkeypatch):
    """A resumed message can carry an attachment with ``mime_type=""`` (e.g.
    ``_console_messages_from_conversation_tree`` falls back to ``""`` when
    the persisted ``image_mime_type`` column is NULL). The provider payload
    builder must never emit a bare ``data:;base64,...`` URL for it -- that
    is an invalid data URI most providers reject outright. It must fall
    back to the same default mime the send-time staging path already uses
    (``pending.mime_type or "image/png"`` in this module, and
    ``image_mime_type or "image/png"`` in ``ConsoleChatStore.append_message``)."""
    _patch_capability(monkeypatch, "is_vision_capable", lambda p, m: True)
    store = ConsoleChatStore()
    gateway = RecordingStreamingGateway()
    controller = ConsoleChatController(
        store=store, provider_gateway=gateway, model="vision-model"
    )
    session = store.ensure_session()
    from tldw_chatbook.Chat.console_chat_models import MessageAttachment

    store.append_message(
        session.id,
        role=ConsoleMessageRole.USER,
        content="resumed image",
        attachments=(
            MessageAttachment(
                data=b"img-bytes", mime_type="", display_name="a.png", position=0
            ),
        ),
    )

    asyncio.run(controller.submit_draft("what is this?"))

    user_payloads = [m for m in gateway.messages_seen if m["role"] == "user"]
    resumed_payload = user_payloads[0]
    image_parts = [p for p in resumed_payload["content"] if p["type"] == "image_url"]
    assert len(image_parts) == 1
    url = image_parts[0]["image_url"]["url"]
    assert not url.startswith("data:;base64,")
    assert url.startswith("data:image/")


# ---------------------------------------------------------------------------
# build_mcp_review_hook (F1: per-turn stamp clearing, same-name sharing)
# ---------------------------------------------------------------------------


#: PR2a Task 5: the review hooks take the id of the run whose batch they
#: are reviewing, and every gate mutation they make is scoped to it. These
#: hook-level tests each drive ONE run, so they name it once here -- their
#: assertions are unchanged (what a run stamps is what that run reads);
#: cross-run isolation is pinned by `Tests/Agents/test_gate_run_scoping.py`.
RUN = "run-1"


class _FakeReviewProvider:
    """Stands in for `MCPToolProvider` in `build_mcp_review_hook` unit tests."""

    def __init__(self, gated_names: set[str]) -> None:
        self._gated_names = gated_names
        self.apply_batch_decisions_calls: list[dict[str, str]] = []
        self._stamped: dict[tuple[str, str], str] = {}

    def pending_gate_for(
        self, name: str, args: dict, call_id: str = "", rationale: str = ""
    ) -> MCPPendingCall | None:
        if name not in self._gated_names:
            return None
        return MCPPendingCall(
            llm_name=name,
            server_key="local:srv",
            tool_name=name,
            server_label="Srv",
            arguments=dict(args or {}),
            # TASK-1861: the double must mirror the real provider, which
            # carries the per-call key so the card can offer one decision per
            # TARGET instead of one per tool name.
            call_id=call_id,
            # ADR-332: mirrors the real provider's rationale pass-through.
            rationale=rationale,
            reason="ask",
        )

    def apply_batch_decisions(self, run_id: str, decisions: dict[str, str]) -> None:
        self.apply_batch_decisions_calls.append(dict(decisions))
        # Mirrors MCPToolProvider.apply_batch_decisions' REPLACE semantics
        # (not merge) -- see that method's own docstring (Finding F1) --
        # and, since PR2a Task 5, that the replace is scoped to ONE run:
        # other runs' slices survive.
        self._stamped = {
            key: value for key, value in self._stamped.items() if key[0] != run_id
        }
        for name, verdict in (decisions or {}).items():
            self._stamped[(run_id, name)] = verdict

    def stamped_decision(self, run_id: str, name: str) -> str | None:
        return self._stamped.get((run_id, name))


def test_build_mcp_review_hook_clears_stamps_even_when_nothing_needs_gating():
    """F1 (Qodo): a turn whose calls are all non-MCP (or already resolved
    without asking) must still clear any stamp an earlier turn set --
    pre-fix, this hook returned `{}` early WITHOUT ever calling
    `apply_batch_decisions`, leaving a stale stamp from a prior turn free
    to be misread by `invoke()`'s next same-name call as though it were
    stamped THIS turn (the "turn with no MCP calls between two MCP turns"
    leak)."""
    provider = _FakeReviewProvider(gated_names=set())
    hook = build_mcp_review_hook(provider, lambda pending: {})

    calls = [ToolCall(name="local_only_tool", args={}, call_id="1")]
    verdicts = hook(calls, RUN)

    assert {
        key: normalize_tool_review(value).verdict for key, value in verdicts.items()
    } == {}
    assert provider.apply_batch_decisions_calls == [{}]


def test_build_mcp_review_hook_stamps_decisions_when_gating_needed():
    provider = _FakeReviewProvider(gated_names={"mcp__srv__run"})
    seen_pending: list[list[MCPPendingCall]] = []

    def _approve(pending: list[MCPPendingCall]) -> dict[str, str]:
        seen_pending.append(pending)
        return {"mcp__srv__run": "approve_once"}

    hook = build_mcp_review_hook(provider, _approve)
    calls = [ToolCall(name="mcp__srv__run", args={"x": 1}, call_id="1")]

    verdicts = hook(calls, RUN)

    assert {
        key: normalize_tool_review(value).verdict for key, value in verdicts.items()
    } == {"1": "proceed"}
    # I3: the hook clears at ENTRY (unconditionally, before the round trip)
    # and then stamps the real decisions -- two calls, not one, matching
    # `provider.apply_batch_decisions`'s own REPLACE semantics either way.
    assert provider.apply_batch_decisions_calls == [
        {},
        {"mcp__srv__run": "approve_once"},
    ]
    assert len(seen_pending) == 1


def test_build_mcp_review_hook_shares_one_verdict_for_same_name_calls_this_turn():
    """Two calls to the same llm_name in one turn are BOTH represented in
    `pending` (one `pending_gate_for` resolution each) but collapse to a
    single `request_mcp_approvals` round trip (T3/F1: same-name calls
    share one verdict) and a single verdict entry in the returned map."""
    provider = _FakeReviewProvider(gated_names={"mcp__srv__run"})
    round_trips: list[list[MCPPendingCall]] = []

    def _approve(pending: list[MCPPendingCall]) -> dict[str, str]:
        round_trips.append(pending)
        return {"mcp__srv__run": "approve_once"}

    hook = build_mcp_review_hook(provider, _approve)
    calls = [
        ToolCall(name="mcp__srv__run", args={"x": 1}, call_id="1"),
        ToolCall(name="mcp__srv__run", args={"x": 2}, call_id="2"),
    ]

    verdicts = hook(calls, RUN)

    assert {
        key: normalize_tool_review(value).verdict for key, value in verdicts.items()
    } == {"1": "proceed", "2": "proceed"}
    assert len(round_trips) == 1  # ONE request_mcp_approvals round trip
    assert len(round_trips[0]) == 2  # ...covering both same-name calls
    # I3: the hook clears at ENTRY (unconditionally, before the round trip)
    # and then stamps the real decisions.
    assert provider.apply_batch_decisions_calls == [
        {},
        {"mcp__srv__run": "approve_once"},
    ]


def test_build_mcp_review_hook_clears_stamp_at_entry_before_a_raising_round_trip():
    """I3 (probe-verified): a raising `request_mcp_approvals` (e.g. the
    unguarded `_marshal_pending_approval` call during shutdown) must not
    leave the PREVIOUS turn's stamp live for `invoke()` to peek.
    `run_agent_loop`'s own hook-exception handling fails the WHOLE batch
    open (treats every call as "proceed"), so the clear must happen at hook
    ENTRY -- before the round trip can raise -- not only after one
    succeeds. Pre-fix, the clear only happened after a successful
    `apply_batch_decisions(decisions)` call, so a raise left turn 1's
    "approve_once" stamp live for the fail-open runtime to hand straight to
    invoke()."""
    provider = _FakeReviewProvider(gated_names={"mcp__srv__run"})

    # Turn 1: a normal round trip that approves.
    hook = build_mcp_review_hook(
        provider, lambda pending: {"mcp__srv__run": "approve_once"}
    )
    hook([ToolCall(name="mcp__srv__run", args={}, call_id="1")], RUN)
    assert provider.stamped_decision(RUN, "mcp__srv__run") == "approve_once"

    # Turn 2: same tool, but request_mcp_approvals now raises mid-round-trip.
    def _raise(pending):
        raise RuntimeError("shutdown mid round-trip")

    hook2 = build_mcp_review_hook(provider, _raise)
    with pytest.raises(RuntimeError):
        hook2([ToolCall(name="mcp__srv__run", args={}, call_id="2")], RUN)

    # No stale stamp from turn 1 must survive the raise for invoke() to peek.
    assert provider.stamped_decision(RUN, "mcp__srv__run") is None


# ---------------------------------------------------------------------------
# build_tool_review_hook (task-545/T6: run-level hook, gates built-ins even
# with no MCP provider composed for the run)
# ---------------------------------------------------------------------------


class _FakeBuiltinGate:
    """Minimal stand-in for `BuiltinToolGate` in `build_tool_review_hook` tests."""

    def __init__(self, state: str = "ask", risk_floored: bool = True) -> None:
        self._state = state
        self._floored = risk_floored
        self.turns = 0
        self.stamped: list[tuple[str, str]] = []

    def begin_turn(self, run_id: str) -> None:
        self.turns += 1

    def resolve(self, tool) -> EffectiveToolState:
        return EffectiveToolState(
            state=self._state,
            origin="builtin_default",
            risk_floored=self._floored,
        )

    def stamp(self, run_id: str, name: str, decision: str) -> None:
        self.stamped.append((name, decision))

    def is_session_approved(self, name: str) -> bool:
        # Every existing test drives a single turn with a fresh gate and
        # never expects a session approval to already be live -- real
        # session tracking is covered separately by
        # `test_approve_for_session_is_not_re_prompted_next_turn`, which
        # uses the REAL `BuiltinToolGate` instead of this fake.
        return False


class _FakeBuiltinProvider:
    """Minimal stand-in for `BuiltinToolProvider` -- only `.tool_for` is used."""

    def __init__(self, tool) -> None:
        self._tool = tool

    def tool_for(self, name: str):
        return self._tool if name == self._tool.name else None


class _FakeMutatingTool:
    """A `Tool`-shaped double; `BuiltinToolGate.resolve` never inspects it
    beyond identity in these tests (the fake gate ignores its argument), so
    only `.name` needs to be real."""

    name = "write_thing"


def _builtin_call(name: str) -> ToolCall:
    # ToolCall is (name, args, call_id) -- there is NO llm_name on it (that
    # belongs to MCPPendingCall, the approval-row type). The verdict map
    # the runtime consumes is keyed by the LLM-facing name, which equals
    # ToolCall.name.
    return ToolCall(name=name, args={})


def test_review_hook_gates_builtins_with_no_mcp_provider():
    """The whole point of T6: a user with no MCP servers must still be gated."""
    from tldw_chatbook.Chat.console_chat_controller import build_tool_review_hook

    gate = _FakeBuiltinGate()
    asked: dict[str, list[MCPPendingCall]] = {}

    def request_approvals(pending: list[MCPPendingCall]) -> dict[str, str]:
        asked["pending"] = pending
        return {p.llm_name: "approve_once" for p in pending}

    hook = build_tool_review_hook(
        gate, _FakeBuiltinProvider(_FakeMutatingTool()), None, request_approvals
    )
    verdicts = hook([_builtin_call("write_thing")], RUN)

    assert gate.turns == 1  # begin_turn ran first
    assert gate.stamped == [("write_thing", "approve_once")]
    # Rows are MCPPendingCall dataclasses (what request_mcp_approvals takes),
    # NOT dicts -- the dict conversion happens inside it.
    row = asked["pending"][0]
    assert row.server_key == "agent:builtin"
    assert row.server_label == "Built-in"
    assert row.reason == "risk_floored"
    # Exclude ONLY always_allow -- deny is a turn-scoped refusal, not a
    # persistent write, so it must stay offered (spec correction 0e6e8a56d).
    assert row.options == ("approve_once", "approve_session", "deny")
    assert {
        key: normalize_tool_review(value).verdict for key, value in verdicts.items()
    } == {"write_thing": "proceed"}


@pytest.mark.parametrize(
    ("sibling_answer", "refusal"),
    [
        ("timeout", TIMEOUT_REFUSAL),
        ("surprise", UNRESOLVED_REFUSAL),
        (None, UNRESOLVED_REFUSAL),
    ],
)
def test_review_hook_refuses_a_sibling_without_its_own_approval(
    sibling_answer, refusal
):
    """TASK-33082: a row that lacks its own approval is refused by the hook.

    The gate's stamp is name-keyed and keeps the sibling's approval, so the
    unanswered row would otherwise pass `BuiltinToolGate.check` and run on
    it. The approved row still proceeds.

    Args:
        sibling_answer: The unapproved sibling's own card answer; ``None``
            leaves it out of the map.
        refusal: The model-facing refusal that answer must produce.
    """
    from tldw_chatbook.Chat.console_chat_controller import build_tool_review_hook

    gate = _FakeBuiltinGate()
    answers = {"1": "approve_once"}
    if sibling_answer is not None:
        answers["2"] = sibling_answer
    hook = build_tool_review_hook(
        gate,
        _FakeBuiltinProvider(_FakeMutatingTool()),
        None,
        lambda _pending: answers,
    )

    verdicts = hook(
        [
            ToolCall(name="write_thing", args={"n": 1}, call_id="1"),
            ToolCall(name="write_thing", args={"n": 2}, call_id="2"),
        ],
        RUN,
    )

    assert normalize_tool_review(verdicts["1"]).verdict == "proceed"
    assert normalize_tool_review(verdicts["2"]).verdict == refusal
    assert gate.stamped == [("write_thing", "approve_once")]


class _AuditingReviewProvider(_FakeReviewProvider):
    """`_FakeReviewProvider` plus the two hook-level audit seams."""

    def __init__(self, gated_names: set[str]) -> None:
        super().__init__(gated_names=gated_names)
        self.hook_refusals: list[tuple[str, bool]] = []

    def record_user_denial(self, llm_name: str) -> None:
        raise AssertionError(f"no row was denied: {llm_name}")

    def record_hook_refusal(self, llm_name: str, *, timed_out: bool) -> None:
        self.hook_refusals.append((llm_name, timed_out))


@pytest.mark.parametrize(
    ("sibling_answer", "refusal"),
    [
        ("timeout", TIMEOUT_REFUSAL),
        ("surprise", UNRESOLVED_REFUSAL),
        (None, UNRESOLVED_REFUSAL),
    ],
)
def test_review_hook_refuses_and_audits_an_mcp_sibling_without_its_own_approval(
    sibling_answer, refusal
):
    """TASK-33082: an MCP row refused at the hook still gets its audit row.

    The runtime never dispatches the refused row, so `invoke()` never
    records its timeout or unresolved outcome; the hook records it once
    through the provider's seam.

    Args:
        sibling_answer: The unapproved sibling's own card answer; ``None``
            leaves it out of the map.
        refusal: The model-facing refusal that answer must produce.
    """
    from tldw_chatbook.Chat.console_chat_controller import build_tool_review_hook

    provider = _AuditingReviewProvider(gated_names={"mcp__srv__run"})
    answers = {"1": "approve_once"}
    if sibling_answer is not None:
        answers["2"] = sibling_answer
    hook = build_tool_review_hook(
        _FakeBuiltinGate(),
        _FakeBuiltinProvider(_FakeMutatingTool()),
        provider,
        lambda _pending: answers,
    )

    verdicts = hook(
        [
            ToolCall(name="mcp__srv__run", args={"x": 1}, call_id="1"),
            ToolCall(name="mcp__srv__run", args={"x": 2}, call_id="2"),
        ],
        RUN,
    )

    assert normalize_tool_review(verdicts["1"]).verdict == "proceed"
    assert normalize_tool_review(verdicts["2"]).verdict == refusal
    assert provider.hook_refusals == [("mcp__srv__run", sibling_answer == "timeout")]


def test_review_hook_gives_a_mutating_builtin_the_mutation_effect():
    """task-32278 AC#3: the card's blast-radius line must be right.

    The read-vs-mutation wording keys off `MCPPendingCall.effects`, and this
    builder passed none -- so `write_file`, whose `risk_tags == ("mutates",)`
    is exactly what floors it to "ask", rendered "this tool reads local
    data". Driven through the REAL hook with the REAL tools: a
    reconstruction of these kwargs would keep passing if the builder stopped
    supplying them, which is the defect itself.

    TASK-40097: a2fcbe61bc (#3036) made the `risk_floored` reason one policy
    sentence for every tool and moved the blast radius to the row's own
    effects line (`format_approval_effects`), so the read-vs-mutation
    difference is pinned there now.
    """
    from tldw_chatbook.Chat.console_chat_controller import build_tool_review_hook
    from tldw_chatbook.Tools.file_operation_tools import ReadFileTool, WriteFileTool
    from tldw_chatbook.Widgets.Chat_Widgets.chat_approval_card import (
        format_approval_effects,
        format_approval_reason,
    )

    policy = "High risk: current policy requires approval for this call."

    def _row_for(tool) -> MCPPendingCall:
        asked: dict[str, list[MCPPendingCall]] = {}

        def request_approvals(pending: list[MCPPendingCall]) -> dict[str, str]:
            asked["pending"] = pending
            return {p.llm_name: "deny" for p in pending}

        hook = build_tool_review_hook(
            _FakeBuiltinGate(), _FakeBuiltinProvider(tool), None, request_approvals
        )
        hook([_builtin_call(tool.name)], RUN)
        return asked["pending"][0]

    mutating = _row_for(WriteFileTool())
    assert mutating.effects == ("mutates_local",)
    assert format_approval_reason(vars(mutating)) == policy
    assert format_approval_effects(vars(mutating)) == (
        "Effects: may modify local data"
    )

    reading = _row_for(ReadFileTool())
    assert reading.effects == ()
    assert format_approval_reason(vars(reading)) == policy
    assert format_approval_effects(vars(reading)) == ""


def _file_tool(name: str):
    """A `Tool`-shaped double carrying a REAL file-tool name (read_file/
    list_directory/write_file), so `path_precheck_failed` (looked up by
    exact tool name) recognizes it. Unlike `_FakeMutatingTool`/`write_thing`
    above, this name must be one of the three file tools for the
    precheck to ever fire.
    """
    return type("_FakeFileTool", (), {"name": name})()


def test_review_hook_flags_read_file_path_outside_roots(monkeypatch, tmp_path):
    """TASK-1231/F3 AC2: a read_file row whose path the roots check will
    reject must carry `path_precheck_failed=True` -- a WARNING only. The
    row must still be offered every normal decision (never auto-denied);
    the user can still approve it.
    """
    from tldw_chatbook.Chat.console_chat_controller import build_tool_review_hook
    from tldw_chatbook.Tools import file_operation_tools as fot
    from tldw_chatbook.Tools import workspace_file_roots as wfr

    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    monkeypatch.setattr(fot, "_tool_sandbox_root", lambda: sandbox.resolve())

    def _raise():
        raise RuntimeError("no workspace registry in this test")

    monkeypatch.setattr(wfr, "_registry_factory", _raise)

    outside = tmp_path / "outside.txt"
    outside.write_text("x")

    gate = _FakeBuiltinGate()
    asked: dict[str, list[MCPPendingCall]] = {}

    def request_approvals(pending: list[MCPPendingCall]) -> dict[str, str]:
        asked["pending"] = pending
        return {p.llm_name: "approve_once" for p in pending}

    hook = build_tool_review_hook(
        gate, _FakeBuiltinProvider(_file_tool("read_file")), None, request_approvals
    )
    verdicts = hook([ToolCall(name="read_file", args={"file_path": str(outside)})], RUN)

    row = asked["pending"][0]
    assert row.path_precheck_failed is True
    # Never auto-denied: still offered every normal decision, and still
    # proceeds if the user approves anyway.
    assert row.options == ("approve_once", "approve_session", "deny")
    assert {
        key: normalize_tool_review(value).verdict for key, value in verdicts.items()
    } == {"read_file": "proceed"}


def test_review_hook_does_not_flag_read_file_path_inside_roots(monkeypatch, tmp_path):
    """Counterpart to the above: a path the roots check WOULD accept must
    not carry the warning."""
    from tldw_chatbook.Chat.console_chat_controller import build_tool_review_hook
    from tldw_chatbook.Tools import file_operation_tools as fot
    from tldw_chatbook.Tools import workspace_file_roots as wfr

    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    monkeypatch.setattr(fot, "_tool_sandbox_root", lambda: sandbox.resolve())

    def _raise():
        raise RuntimeError("no workspace registry in this test")

    monkeypatch.setattr(wfr, "_registry_factory", _raise)

    inside = sandbox / "notes.txt"
    inside.write_text("x")

    gate = _FakeBuiltinGate()
    asked: dict[str, list[MCPPendingCall]] = {}

    def request_approvals(pending: list[MCPPendingCall]) -> dict[str, str]:
        asked["pending"] = pending
        return {p.llm_name: "approve_once" for p in pending}

    hook = build_tool_review_hook(
        gate, _FakeBuiltinProvider(_file_tool("read_file")), None, request_approvals
    )
    hook([ToolCall(name="read_file", args={"file_path": str(inside)})], RUN)

    row = asked["pending"][0]
    assert row.path_precheck_failed is False


def test_review_hook_leaves_non_file_builtins_unflagged():
    """Scope guard (AC2): only read_file/list_directory/write_file are ever
    pre-flighted -- every other builtin tool's row stays False regardless
    of its arguments."""
    from tldw_chatbook.Chat.console_chat_controller import build_tool_review_hook

    gate = _FakeBuiltinGate()
    asked: dict[str, list[MCPPendingCall]] = {}

    def request_approvals(pending: list[MCPPendingCall]) -> dict[str, str]:
        asked["pending"] = pending
        return {p.llm_name: "approve_once" for p in pending}

    hook = build_tool_review_hook(
        gate, _FakeBuiltinProvider(_FakeMutatingTool()), None, request_approvals
    )
    hook([_builtin_call("write_thing")], RUN)

    row = asked["pending"][0]
    assert row.path_precheck_failed is False


def _two_workspace_registry(tmp_path, owned_store):
    """Build a REAL registry with two workspaces, each bound to a DIFFERENT
    folder, and ws-b set ACTIVE. Used by the round-1-review CRITICAL 1
    regression tests below: a fake registry that merely raises (the
    pattern the earlier precheck tests use) cannot exercise `get_active_
    workspace()` resolving the WRONG workspace, since it never reaches
    that far.
    """
    from tldw_chatbook.DB.Workspace_DB import WorkspaceDB
    from tldw_chatbook.Workspaces import LocalWorkspaceRegistryService

    registry = LocalWorkspaceRegistryService(
        owned_store(WorkspaceDB(tmp_path / "ws.sqlite", client_id="review-hook-test"))
    )
    registry.ensure_default_workspace()
    registry.create_workspace(workspace_id="ws-a", name="A")
    registry.create_workspace(workspace_id="ws-b", name="B")
    folder_a = tmp_path / "folder-a"
    folder_b = tmp_path / "folder-b"
    folder_a.mkdir()
    folder_b.mkdir()
    registry.add_folder_binding("ws-a", folder_a)
    registry.add_folder_binding("ws-b", folder_b)
    # The UI happens to be showing ws-b -- a DIFFERENT workspace than the
    # one the reviewed run is actually bound to in every test below.
    registry.set_active_workspace("ws-b")
    return registry, folder_a, folder_b


def test_review_hook_precheck_uses_the_runs_workspace_not_the_active_one(
    monkeypatch, tmp_path, owned_store
):
    """Round 1 review CRITICAL 1: `path_precheck_failed` (threaded through
    `build_tool_review_hook`'s `workspace_id` param) must resolve THIS RUN's
    OWN workspace -- never whatever workspace the UI happens to have
    active, which can differ for a parked/background session's approval
    round. A path inside the RUN's workspace's (ws-a) bound folder must not
    warn, even though a DIFFERENT workspace (ws-b, with no binding covering
    this path) is the one currently active.
    """
    from tldw_chatbook.Chat.console_chat_controller import build_tool_review_hook
    from tldw_chatbook.Tools import file_operation_tools as fot
    from tldw_chatbook.Tools import workspace_file_roots as wfr

    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    monkeypatch.setattr(fot, "_tool_sandbox_root", lambda: sandbox.resolve())
    registry, folder_a, _folder_b = _two_workspace_registry(tmp_path, owned_store)
    monkeypatch.setattr(wfr, "_registry_factory", lambda: registry)

    target_in_a = folder_a / "notes.txt"
    target_in_a.write_text("x")

    gate = _FakeBuiltinGate()
    asked: dict[str, list[MCPPendingCall]] = {}

    def request_approvals(pending: list[MCPPendingCall]) -> dict[str, str]:
        asked["pending"] = pending
        return {p.llm_name: "approve_once" for p in pending}

    # workspace_id="ws-a" simulates a session BOUND to ws-a while ws-b is
    # the workspace actually active in the UI.
    hook = build_tool_review_hook(
        gate,
        _FakeBuiltinProvider(_file_tool("read_file")),
        None,
        request_approvals,
        workspace_id="ws-a",
    )
    hook([ToolCall(name="read_file", args={"file_path": str(target_in_a)})], RUN)

    row = asked["pending"][0]
    assert row.path_precheck_failed is False


def test_review_hook_precheck_does_not_fall_back_to_the_active_workspace(
    monkeypatch, tmp_path, owned_store
):
    """Inverse of the above: a path inside ws-b's (the ACTIVE workspace's)
    folder, while the reviewed run is bound to ws-a (which does NOT cover
    it) -- must WARN. Pre-fix, `path_precheck_failed` never bound a
    workspace at all, so `allowed_file_roots` fell back to `registry.
    get_active_workspace()` (ws-b) and this path would have resolved
    successfully -- a false negative (no warning) for a call that is, in
    fact, doomed against the RUN's real (ws-a) roots.
    """
    from tldw_chatbook.Chat.console_chat_controller import build_tool_review_hook
    from tldw_chatbook.Tools import file_operation_tools as fot
    from tldw_chatbook.Tools import workspace_file_roots as wfr

    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    monkeypatch.setattr(fot, "_tool_sandbox_root", lambda: sandbox.resolve())
    registry, _folder_a, folder_b = _two_workspace_registry(tmp_path, owned_store)
    monkeypatch.setattr(wfr, "_registry_factory", lambda: registry)

    target_in_b = folder_b / "notes.txt"
    target_in_b.write_text("x")

    gate = _FakeBuiltinGate()
    asked: dict[str, list[MCPPendingCall]] = {}

    def request_approvals(pending: list[MCPPendingCall]) -> dict[str, str]:
        asked["pending"] = pending
        return {p.llm_name: "approve_once" for p in pending}

    hook = build_tool_review_hook(
        gate,
        _FakeBuiltinProvider(_file_tool("read_file")),
        None,
        request_approvals,
        workspace_id="ws-a",
    )
    hook([ToolCall(name="read_file", args={"file_path": str(target_in_b)})], RUN)

    row = asked["pending"][0]
    assert row.path_precheck_failed is True


def test_allow_resolved_builtin_never_prompts():
    from tldw_chatbook.Chat.console_chat_controller import build_tool_review_hook

    calls: list[list[MCPPendingCall]] = []
    hook = build_tool_review_hook(
        _FakeBuiltinGate(state="allow", risk_floored=False),
        _FakeBuiltinProvider(_FakeMutatingTool()),
        None,
        lambda pending: calls.append(pending) or {},
    )
    assert {
        key: normalize_tool_review(value).verdict
        for key, value in hook([_builtin_call("write_thing")], RUN).items()
    } == {}
    assert calls == []  # no card shown


def test_deny_resolved_builtin_is_not_offered_to_the_user():
    from tldw_chatbook.Chat.console_chat_controller import build_tool_review_hook

    calls: list[list[MCPPendingCall]] = []
    hook = build_tool_review_hook(
        _FakeBuiltinGate(state="deny", risk_floored=False),
        _FakeBuiltinProvider(_FakeMutatingTool()),
        None,
        lambda pending: calls.append(pending) or {},
    )
    hook([_builtin_call("write_thing")], RUN)
    assert calls == []  # a tool that is Off gets no approval card


def test_begin_turn_runs_even_when_approvals_raise():
    """A raising approval path must not leave stale stamps for next turn."""
    from tldw_chatbook.Chat.console_chat_controller import build_tool_review_hook

    gate = _FakeBuiltinGate()

    def boom(pending):
        raise RuntimeError("ui gone")

    hook = build_tool_review_hook(
        gate, _FakeBuiltinProvider(_FakeMutatingTool()), None, boom
    )
    with pytest.raises(RuntimeError):
        hook([_builtin_call("write_thing")], RUN)
    assert gate.turns == 1


def test_unknown_names_are_returned_unreviewed():
    """Skill tools and native spawn are owned by neither gate."""
    from tldw_chatbook.Chat.console_chat_controller import build_tool_review_hook

    hook = build_tool_review_hook(
        _FakeBuiltinGate(),
        _FakeBuiltinProvider(_FakeMutatingTool()),
        None,
        lambda pending: {},
    )
    assert {
        key: normalize_tool_review(value).verdict
        for key, value in hook([_builtin_call("some_skill")], RUN).items()
    } == {}


def test_mcp_and_builtin_share_one_round_trip():
    """One turn, one MCP call + one built-in call: exactly ONE
    `request_approvals` round trip carrying BOTH rows."""
    from tldw_chatbook.Chat.console_chat_controller import build_tool_review_hook

    mcp_provider = _FakeReviewProvider(gated_names={"mcp__srv__run"})
    gate = _FakeBuiltinGate()
    round_trips: list[list[MCPPendingCall]] = []

    def _approve(pending: list[MCPPendingCall]) -> dict[str, str]:
        round_trips.append(pending)
        return {row.llm_name: "approve_once" for row in pending}

    hook = build_tool_review_hook(
        gate, _FakeBuiltinProvider(_FakeMutatingTool()), mcp_provider, _approve
    )
    calls = [
        ToolCall(name="mcp__srv__run", args={"x": 1}, call_id="1"),
        _builtin_call("write_thing"),
    ]

    verdicts = hook(calls, RUN)

    assert len(round_trips) == 1
    names_asked = {row.llm_name for row in round_trips[0]}
    assert names_asked == {"mcp__srv__run", "write_thing"}
    assert {
        key: normalize_tool_review(value).verdict for key, value in verdicts.items()
    } == {"mcp__srv__run": "proceed", "write_thing": "proceed", "1": "proceed"}
    assert mcp_provider.apply_batch_decisions_calls[-1] == {
        "mcp__srv__run": "approve_once"
    }
    assert gate.stamped == [("write_thing", "approve_once")]


class _FakeSessionApprovalService:
    """A minimal `unified_mcp_service`-shaped double exercising the REAL
    `BuiltinToolGate`'s session-approval read/write seam (`approve_for_
    session`/`is_session_approved`) -- deliberately not a fake `Builtin
    ToolGate` itself, so this test proves the actual persistence path
    `BuiltinToolGate.stamp()`/`is_session_approved()` use, not a test
    double's own bookkeeping."""

    def __init__(self) -> None:
        self._approved: set[tuple[str, str, str]] = set()

    def get_kill_switch(self) -> bool:
        return False

    def approve_for_session(
        self,
        server_key: str,
        tool_name: str,
        *,
        profile_id: str = "default",
    ) -> None:
        self._approved.add((profile_id, server_key, tool_name))

    def is_session_approved(
        self,
        server_key: str,
        tool_name: str,
        *,
        profile_id: str = "default",
    ) -> bool:
        return (profile_id, server_key, tool_name) in self._approved


class _FakeMutatingRiskyTool:
    """A `Tool`-shaped double whose `risk_tags` actually intersect
    `HIGH_RISK_TAGS`, so the REAL `resolve_builtin_state` floors an
    inherited `allow` to `ask` from an empty (`{}`) permission payload --
    `_FakeMutatingTool` (used by the fake-gate tests above) has no
    `risk_tags`/`description`/`parameters` at all, which is fine for a
    fake gate that never calls `tool_ref()`, but the REAL `BuiltinToolGate.
    resolve()` does call it."""

    name = "write_thing"
    description = "writes a thing"
    parameters = {"type": "object", "properties": {}}
    risk_tags = ("mutates",)


def test_approve_for_session_is_not_re_prompted_next_turn():
    """Review finding 1 (T6 review, Important): `BuiltinToolGate.resolve()`
    reads the permission store ONLY -- never session approvals -- so
    without the hook's own `is_session_approved` skip, a user who picks
    "Approve for session" on turn 1 is silently re-prompted on turn 2 even
    though `invoke()`'s own `check()` already honors that same session
    approval. Drives the REAL `BuiltinToolGate` (not the fake used above)
    against a fake service that actually tracks session approvals, so this
    proves the real persistence path, not a test double's bookkeeping."""
    from tldw_chatbook.Agents.builtin_tool_gate import BuiltinToolGate
    from tldw_chatbook.Chat.console_chat_controller import build_tool_review_hook

    service = _FakeSessionApprovalService()
    gate = BuiltinToolGate(service)
    tool = _FakeMutatingRiskyTool()
    provider = _FakeBuiltinProvider(tool)
    round_trips: list[list[MCPPendingCall]] = []

    def approve_session(pending: list[MCPPendingCall]) -> dict[str, str]:
        round_trips.append(pending)
        return {row.llm_name: "approve_session" for row in pending}

    hook = build_tool_review_hook(gate, provider, None, approve_session)

    # Turn 1: no session approval yet -- a card IS shown, and the user
    # approves for session.
    verdict1 = hook([_builtin_call("write_thing")], RUN)
    assert len(round_trips) == 1
    assert round_trips[0][0].llm_name == "write_thing"
    assert {
        key: normalize_tool_review(value).verdict for key, value in verdict1.items()
    } == {"write_thing": "proceed"}

    # Turn 2: `begin_turn()` clears the turn-scoped `_stamps` dict, but the
    # SESSION approval lives on the fake service, not in `_stamps` -- no
    # second round trip.
    verdict2 = hook([_builtin_call("write_thing")], RUN)
    assert len(round_trips) == 1  # still just the one round trip
    # Nothing needed gating this turn, so the call is absent from the
    # returned map entirely -- purely documentary, exactly like an
    # already-session-approved MCP call today (`build_mcp_review_hook`'s
    # own docstring: `run_agent_loop` defaults any unmentioned name to
    # "proceed").
    assert {
        key: normalize_tool_review(value).verdict for key, value in verdict2.items()
    } == {}
    # And the call genuinely still proceeds: this is the EXACT verdict
    # `BuiltinToolProvider.invoke()` consults on dispatch.
    assert gate.check(tool, RUN) is None


# ---------------------------------------------------------------------------
# _agent_failure_visible_copy (TASK-1231/F3 AC4, round 1 review Minor)
# ---------------------------------------------------------------------------


def test_stuck_visible_copy_carries_the_budget_wrapup_summary():
    """TASK-26001 review I-2: the wrap-up call at budget exhaustion is the one
    model call the run paid for at the end -- the consumer used to drop its
    output, so on non-streaming providers the summary was invisible."""
    from types import SimpleNamespace

    from tldw_chatbook.Agents.agent_models import RUN_STUCK, STEP_ERROR

    outcome = SimpleNamespace(
        status=RUN_STUCK,
        final_text="Summary: parsed 3 of 5 files; auth blocked the rest.",
        steps=[
            SimpleNamespace(kind=STEP_ERROR, summary="wall-clock budget exhausted")
        ],
    )

    copy = ConsoleChatController._agent_failure_visible_copy(outcome)

    assert "wall-clock budget exhausted" in copy
    assert "parsed 3 of 5 files" in copy, "the wrap-up summary must be visible"


def test_stuck_visible_copy_without_a_summary_is_unchanged():
    from types import SimpleNamespace

    from tldw_chatbook.Agents.agent_models import RUN_STUCK, STEP_ERROR

    outcome = SimpleNamespace(
        status=RUN_STUCK,
        final_text="",
        steps=[SimpleNamespace(kind=STEP_ERROR, summary="step budget exhausted")],
    )

    copy = ConsoleChatController._agent_failure_visible_copy(outcome)

    assert copy == "Agent run stuck: step budget exhausted."


def test_agent_failure_visible_copy_avoids_double_lead_in_for_loop_guard():
    """Round 1 review (Minor): `agent_runtime`'s loop-guard summary already
    reads as a complete, user-facing sentence ("Agent stopped: ...") -- this
    must not become "Agent run stuck: Agent stopped: ...".
    """
    from tldw_chatbook.Agents.agent_models import RUN_STUCK, STEP_ERROR

    loop_guard_summary = (
        "Agent stopped: it kept calling calculator with the same "
        "arguments (3 times) without making progress."
    )
    outcome = SimpleNamespace(
        status=RUN_STUCK,
        steps=[SimpleNamespace(kind=STEP_ERROR, summary=loop_guard_summary)],
    )
    copy = ConsoleChatController._agent_failure_visible_copy(outcome)
    assert copy == loop_guard_summary
    assert not copy.startswith("Agent run stuck: Agent stopped")


def test_agent_failure_visible_copy_keeps_prefix_for_budget_reasons():
    """Every other RUN_STUCK reason (budget exhaustion) is not a complete
    sentence on its own -- the "Agent run stuck: " lead-in must stay."""
    from tldw_chatbook.Agents.agent_models import RUN_STUCK, STEP_ERROR

    outcome = SimpleNamespace(
        status=RUN_STUCK,
        steps=[SimpleNamespace(kind=STEP_ERROR, summary="step budget exhausted")],
    )
    copy = ConsoleChatController._agent_failure_visible_copy(outcome)
    assert copy == "Agent run stuck: step budget exhausted."


# -----------------------------------------------------------------------------
# _finalize_agent_reply hardening (task-2)
# -----------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_finalize_agent_reply_empty_final_text_uses_fallback():
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())
    session = store.ensure_session()
    store.append_message(session.id, role=ConsoleMessageRole.USER, content="hi")
    placeholder = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content=""
    )

    outcome = RunOutcome(status=RUN_DONE, steps=[], final_text="")
    result = await controller._finalize_agent_reply(
        placeholder.id, session.id, outcome, variant_mode=False
    )

    messages = store.messages_for_session(session.id)
    assistant = messages[-1]
    assert assistant.content == "No response was generated."
    assert assistant.status == "complete"
    assert result.accepted is True
    assert controller.run_state.status is ConsoleRunStatus.COMPLETED


@pytest.mark.asyncio
async def test_finalize_agent_reply_missing_placeholder_appends_message():
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())
    session = store.ensure_session()
    store.append_message(session.id, role=ConsoleMessageRole.USER, content="hi")
    fake_id = "nonexistent-msg-id"

    outcome = RunOutcome(status=RUN_DONE, steps=[], final_text="hello back")
    result = await controller._finalize_agent_reply(
        fake_id, session.id, outcome, variant_mode=False
    )

    messages = store.messages_for_session(session.id)
    assistant = messages[-1]
    assert assistant.role is ConsoleMessageRole.ASSISTANT
    assert assistant.content == "hello back"
    assert assistant.status == "complete"
    assert result.accepted is True
    assert controller.run_state.status is ConsoleRunStatus.COMPLETED


@pytest.mark.asyncio
async def test_stream_wrapper_settles_missing_placeholder_append_fallback(monkeypatch):
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())
    session = store.ensure_session()
    placeholder, turn_context = _begin_controller_disclosure(store, session.id)
    assert session.library_destination_runtime.disclosure is not None

    async def missing_placeholder_inner(**_kwargs):
        return await controller._finalize_agent_reply(
            placeholder.id,
            session.id,
            RunOutcome(status=RUN_DONE, steps=[], final_text="completed fallback"),
            variant_mode=False,
        )

    monkeypatch.setattr(
        controller,
        "_stream_assistant_response_inner",
        missing_placeholder_inner,
    )
    monkeypatch.setattr(controller, "_ensure_assistant_placeholder", lambda *_: None)
    monkeypatch.setattr(controller, "_find_runtime_written_assistant", lambda *_: None)

    result = await controller._stream_assistant_response(
        resolution=SimpleNamespace(),
        provider_messages=[],
        assistant_message_id=placeholder.id,
        turn_context=turn_context,
    )

    assert result.accepted is True
    assert session.library_destination_runtime.disclosure is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "terminal",
    ["success", "failure", "cancelled", "stopped", "variant_success"],
)
async def test_agent_terminal_paths_settle_the_bound_destination_attempt(
    terminal: str,
) -> None:
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())
    session = store.ensure_session()
    placeholder, _turn_context = _begin_controller_disclosure(
        store,
        session.id,
        content="original" if terminal == "variant_success" else "",
    )
    cancel_event = threading.Event()
    variant_mode = terminal == "variant_success"
    if variant_mode:
        store.begin_variant_stream(placeholder.id)
        store.append_stream_chunk(placeholder.id, "replacement")
    elif terminal in {"success", "failure"}:
        store.append_stream_chunk(placeholder.id, "reply")
    if terminal == "stopped":
        store.mark_message_stopped(placeholder.id)
        cancel_event.set()
    outcome = RunOutcome(
        status=(
            RUN_DONE
            if terminal in {"success", "variant_success", "stopped"}
            else RUN_CANCELLED
            if terminal == "cancelled"
            else RUN_ERROR
        ),
        steps=[],
        final_text=(
            "replacement"
            if terminal == "variant_success"
            else "reply"
            if terminal == "success"
            else ""
        ),
    )

    result = await controller._finalize_agent_reply(
        placeholder.id,
        session.id,
        outcome,
        variant_mode=variant_mode,
        cancel_event=cancel_event,
    )

    assert result.accepted is True
    assert session.library_destination_runtime.disclosure is None
    assert session.library_destination_runtime.owner_attempt_id is None
    assert session.library_destination_runtime.owner_message_id is None


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["refused", "cancelled"])
async def test_stream_wrapper_exactly_settles_predispatch_exit(
    monkeypatch,
    outcome: str,
) -> None:
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())
    session = store.ensure_session()
    placeholder, turn_context = _begin_controller_disclosure(store, session.id)

    async def predispatch_exit(**_kwargs):
        if outcome == "cancelled":
            raise asyncio.CancelledError
        return controller._block(session.id, "Provider request was not sent.")

    monkeypatch.setattr(
        controller,
        "_stream_assistant_response_inner",
        predispatch_exit,
    )

    if outcome == "cancelled":
        with pytest.raises(asyncio.CancelledError):
            await controller._stream_assistant_response(
                resolution=SimpleNamespace(),
                provider_messages=[],
                assistant_message_id=placeholder.id,
                turn_context=turn_context,
            )
    else:
        result = await controller._stream_assistant_response(
            resolution=SimpleNamespace(),
            provider_messages=[],
            assistant_message_id=placeholder.id,
            turn_context=turn_context,
        )
        assert result.accepted is False

    assert session.library_destination_runtime.disclosure is None
    assert session.library_destination_runtime.owner_attempt_id is None


@pytest.mark.asyncio
async def test_finalize_agent_reply_error_marks_failed():
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())
    session = store.ensure_session()
    store.append_message(session.id, role=ConsoleMessageRole.USER, content="hi")
    placeholder = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content=""
    )
    store.append_stream_chunk(placeholder.id, "partial")

    outcome = RunOutcome(status=RUN_ERROR, steps=[], final_text="")
    result = await controller._finalize_agent_reply(
        placeholder.id, session.id, outcome, variant_mode=False
    )

    messages = store.messages_for_session(session.id)
    assistant = next(m for m in messages if m.role is ConsoleMessageRole.ASSISTANT)
    assert assistant.status == "failed"
    assert assistant.content == "partial"
    assert "Agent run failed" in controller.run_state.visible_copy
    assert result.accepted is True


@pytest.mark.asyncio
async def test_finalize_agent_reply_cancelled_marks_failed():
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())
    session = store.ensure_session()
    store.append_message(session.id, role=ConsoleMessageRole.USER, content="hi")
    placeholder = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content=""
    )

    outcome = RunOutcome(status=RUN_CANCELLED, steps=[], final_text="")
    result = await controller._finalize_agent_reply(
        placeholder.id, session.id, outcome, variant_mode=False
    )

    messages = store.messages_for_session(session.id)
    assistant = next(m for m in messages if m.role is ConsoleMessageRole.ASSISTANT)
    assert assistant.status == "failed"
    assert controller.run_state.status is ConsoleRunStatus.FAILED
    assert result.accepted is True


@pytest.mark.asyncio
async def test_finalize_agent_reply_unknown_status_marks_failed():
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())
    session = store.ensure_session()
    store.append_message(session.id, role=ConsoleMessageRole.USER, content="hi")
    placeholder = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content=""
    )

    outcome = RunOutcome(status="weird", steps=[], final_text="")
    result = await controller._finalize_agent_reply(
        placeholder.id, session.id, outcome, variant_mode=False
    )

    messages = store.messages_for_session(session.id)
    assistant = next(m for m in messages if m.role is ConsoleMessageRole.ASSISTANT)
    assert assistant.status == "failed"
    assert controller.run_state.status is ConsoleRunStatus.FAILED
    assert result.accepted is True


@pytest.mark.asyncio
async def test_build_context_snapshot_returns_current_and_next_send():
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())
    session = store.ensure_session(title="Chat 1")

    store.append_message(session.id, role=ConsoleMessageRole.USER, content="Hello")
    store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content="Hi there"
    )

    snapshot = await controller.build_context_snapshot(draft="Explain tools")

    assert len(snapshot.current_messages) == 2
    assert snapshot.current_messages[0].role == ConsoleMessageRole.USER
    assert snapshot.next_send_payload["messages"][-1]["content"].startswith(
        "Explain tools"
    )


@pytest.mark.asyncio
async def test_build_context_snapshot_does_not_execute_skills():
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())
    session = store.ensure_session(title="Chat 1")

    store.append_message(session.id, role=ConsoleMessageRole.USER, content="Hello")

    snapshot = await controller.build_context_snapshot(draft="$search tools")
    final_content = snapshot.next_send_payload["messages"][-1]["content"]
    assert "$search tools" in final_content
    assert "Skill command not resolved in preview" in final_content


@pytest.mark.asyncio
async def test_build_context_snapshot_empty_draft_does_not_annotate_historical_skill_command():
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())
    session = store.ensure_session(title="Chat 1")

    store.append_message(
        session.id, role=ConsoleMessageRole.USER, content="/search tools"
    )
    store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content="Here are some tools."
    )

    snapshot = await controller.build_context_snapshot(draft="")
    historical_user_content = snapshot.next_send_payload["messages"][0]["content"]

    assert historical_user_content == "/search tools"
    assert "Skill command not resolved in preview" not in historical_user_content


@pytest.mark.asyncio
async def test_build_context_snapshot_redacts_secrets():
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())
    session = store.ensure_session(title="Chat 1")

    store.append_message(session.id, role=ConsoleMessageRole.USER, content="run")
    controller.system_prompt = "Use api_key=secret123"

    snapshot = await controller.build_context_snapshot(draft="ok")
    payload_text = str(snapshot.next_send_payload)
    assert "secret123" not in payload_text
    assert "[redacted]" in payload_text


@pytest.mark.asyncio
async def test_build_context_snapshot_redacts_quoted_secrets_without_mangling_json():
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())
    session = store.ensure_session(title="Chat 1")

    store.append_message(
        session.id,
        role=ConsoleMessageRole.USER,
        content='run with {"api_key": "secret123"}',
    )

    snapshot = await controller.build_context_snapshot(draft="ok")
    payload_text = str(snapshot.next_send_payload)
    assert "secret123" not in payload_text
    assert '"api_key": "[redacted]"' in payload_text


def test_redact_secrets_matches_hyphenated_and_camelcase_keys():
    payload = {
        "headers": {
            "x-api-key": "secret123",
            "apiKey": "secret456",
            "my_api_key": "secret789",
        }
    }

    redacted = ConsoleChatController._redact_secrets(payload)

    assert redacted["headers"]["x-api-key"] == "[redacted]"
    assert redacted["headers"]["apiKey"] == "[redacted]"
    assert redacted["headers"]["my_api_key"] == "[redacted]"


def test_redact_secrets_recursively_redacts_non_string_secret_values():
    payload = {"api_key": {"value": "secret"}}

    redacted = ConsoleChatController._redact_secrets(payload)

    assert "secret" not in str(redacted)
    assert redacted["api_key"] == {"value": "[redacted]"}


@pytest.mark.asyncio
async def test_build_context_snapshot_messages_are_independent_of_store():
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())
    session = store.ensure_session(title="Chat 1")

    msg = store.append_message(
        session.id, role=ConsoleMessageRole.USER, content="Hello"
    )

    snapshot = await controller.build_context_snapshot(draft="Follow up")
    original_content = snapshot.current_messages[0].content
    snapshot.current_messages[0].content = "mutated"

    reloaded = store.get_message(msg.id)
    assert reloaded.content == original_content


@pytest.mark.asyncio
async def test_build_context_snapshot_attachment_only_preview():
    store = ConsoleChatStore()
    controller = ConsoleChatController(
        store=store,
        provider_gateway=StreamingGateway(),
        provider="openai",
        model="gpt-4o",
    )
    store.ensure_session(title="Chat 1")

    attachment = MessageAttachment(
        data=b"fake-image-data",
        mime_type="image/png",
        display_name="image.png",
        position=0,
    )

    snapshot = await controller.build_context_snapshot(
        draft="", attachments=[attachment]
    )

    messages = snapshot.next_send_payload["messages"]
    assert len(messages) == 1
    assert messages[0]["role"] == "user"
    content = messages[0]["content"]
    assert isinstance(content, list)
    assert any(
        part.get("type") == "image_url"
        and part.get("image_url", {}).get("url") == "[image: data redacted for preview]"
        for part in content
    )


@pytest.mark.asyncio
async def test_build_context_snapshot_redacts_historical_image_data():
    store = ConsoleChatStore()
    controller = ConsoleChatController(
        store=store,
        provider_gateway=StreamingGateway(),
        provider="openai",
        model="gpt-4o",
    )
    session = store.ensure_session(title="Chat 1")

    store.append_message(
        session.id,
        role=ConsoleMessageRole.USER,
        content="Previous image",
        attachments=(
            MessageAttachment(
                data=b"historical-image-data",
                mime_type="image/png",
                display_name="previous.png",
                position=0,
            ),
        ),
    )

    snapshot = await controller.build_context_snapshot(draft="Describe it")

    payload_text = str(snapshot.next_send_payload)
    assert "data:image/png;base64," not in payload_text
    assert "[image: data redacted for preview]" in payload_text


def test_replace_image_data_preserves_detail_and_handles_string_url():
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,abc", "detail": "auto"},
                },
                {"type": "image_url", "image_url": "data:image/png;base64,def"},
                {"type": "image_url", "image_url": "http://example.com/img.png"},
            ],
        }
    ]

    redacted = ConsoleChatController._replace_image_data_with_placeholders(messages)

    dict_url = redacted[0]["content"][0]["image_url"]
    assert dict_url["url"] == "[image: data redacted for preview]"
    assert dict_url["detail"] == "auto"
    data_string_url = redacted[0]["content"][1]["image_url"]
    assert data_string_url == "[image: data redacted for preview]"
    plain_string_url = redacted[0]["content"][2]["image_url"]
    assert plain_string_url == "http://example.com/img.png"


def test_replace_image_data_redacts_anthropic_and_string_image_parts():
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII=",
                    },
                },
                {"type": "image", "image": "data:image/png;base64,def"},
            ],
        }
    ]

    redacted = ConsoleChatController._replace_image_data_with_placeholders(messages)

    anthropic_part = redacted[0]["content"][0]
    assert anthropic_part["type"] == "image"
    assert anthropic_part["source"]["type"] == "base64"
    assert anthropic_part["source"]["media_type"] == "image/png"
    assert anthropic_part["source"]["data"] == "[image: data redacted for preview]"
    string_part = redacted[0]["content"][1]
    assert string_part["type"] == "image"
    assert string_part["image"] == "[image: data redacted for preview]"


def test_replace_image_data_redacts_string_content_with_data_urls():
    messages = [
        {
            "role": "user",
            "content": "Look at this image: data:image/png;base64,abc and this URL: http://example.com/img.png",
        },
        {
            "role": "assistant",
            "content": "data:image/jpeg;base64,xyz",
        },
    ]

    redacted = ConsoleChatController._replace_image_data_with_placeholders(messages)

    assert "data:image/png;base64,abc" not in redacted[0]["content"]
    assert "data:image/jpeg;base64,xyz" not in redacted[1]["content"]
    assert "http://example.com/img.png" in redacted[0]["content"]
    assert redacted[0]["content"].count("[image: data redacted for preview]") == 1
    assert redacted[1]["content"] == "[image: data redacted for preview]"


@pytest.mark.asyncio
async def test_build_context_snapshot_next_send_payload_independent_of_store():
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())
    session = store.ensure_session(title="Chat 1")
    store.append_message(session.id, role=ConsoleMessageRole.USER, content="Hello")

    snapshot = await controller.build_context_snapshot(draft="Follow up")
    original = str(snapshot.next_send_payload)

    # Mutate the returned payload in place; frozen only prevents reassignment
    # of the top-level field, not mutation of the nested dict/list structures.
    snapshot.next_send_payload["messages"].append(
        {"role": "user", "content": "injected"}
    )

    snapshot2 = await controller.build_context_snapshot(draft="Follow up")
    assert str(snapshot2.next_send_payload) == original


@pytest.mark.asyncio
async def test_build_context_snapshot_no_active_session_returns_empty():
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())

    snapshot = await controller.build_context_snapshot(draft="hello")

    assert snapshot.current_messages == []
    assert snapshot.next_send_payload == {}


@pytest.mark.asyncio
async def test_build_context_snapshot_includes_staged_sources():
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())
    store.ensure_session(title="Chat 1")

    sources = [
        ConsoleStagedSource(
            source_id="note-1",
            label="Note one",
            source_type="note",
            workspace_id="workspace-a",
        ),
        ConsoleStagedSource(
            source_id="file-2",
            label="File two",
            source_type="file",
        ),
    ]

    snapshot = await controller.build_context_snapshot(
        draft="Summarize", staged_sources=sources
    )

    staged = snapshot.next_send_payload["staged_sources"]
    assert len(staged) == 2
    assert staged[0] == {"source_id": "note-1", "label": "Note one", "type": "note"}
    assert staged[1] == {"source_id": "file-2", "label": "File two", "type": "file"}


@pytest.mark.asyncio
async def test_build_context_snapshot_isolates_assembly_errors():
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())
    session = store.ensure_session(title="Chat 1")
    store.append_message(session.id, role=ConsoleMessageRole.USER, content="Hello")

    async def _failing_apply(messages, session_id):
        raise RuntimeError("dictionary applier exploded")

    controller._apply_chat_dictionaries = _failing_apply

    snapshot = await controller.build_context_snapshot(draft="Follow up")

    assert len(snapshot.current_messages) == 1
    assert snapshot.current_messages[0].content == "Hello"
    payload = snapshot.next_send_payload
    assert "error" in payload
    assert "Failed to build context snapshot" in payload["error"]
    # The degraded payload must still include the transcript-derived messages
    # that were assembled before the failure, not an empty placeholder.
    assert len(payload["messages"]) == 2
    assert payload["messages"][0]["content"] == "Hello"
    assert payload["messages"][1]["content"].startswith("Follow up")
    assert payload["system"] == []
    # Qodo (PR #860): the failure here fires inside the annotate->strip
    # window, so the degraded payload must strip the private id-threading
    # key too -- it must never surface in the inspector snapshot.
    assert all(
        controller_module.NATIVE_MESSAGE_ID_KEY not in row
        for row in payload["messages"]
    )


def test_annotate_skill_commands_multimodal_text_part():
    """Fix 4 (Qodo PR #801 fix wave): a multimodal (list-content) draft must
    NEVER be annotated, even when its text part starts with a `$name`
    mention. `_apply_skill_substitution` early-returns on non-str content at
    send time (replacing list content would drop attachments), so
    annotating a list-content draft here promised a substitution the actual
    send never performed -- a dishonest preview. List content now passes
    through unchanged."""
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "$search tools"},
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,abc"},
                },
            ],
        }
    ]

    annotated = ConsoleChatController._annotate_skill_commands(messages)

    assert annotated[0]["content"] == messages[0]["content"]
    assert "Skill command not resolved in preview" not in str(annotated[0]["content"])


def test_annotate_skill_commands_ignores_leading_whitespace():
    messages = [{"role": "user", "content": "  $search tools"}]

    annotated = ConsoleChatController._annotate_skill_commands(messages)

    assert annotated[0]["content"].startswith("  $search tools")
    assert "Skill command not resolved in preview" in annotated[0]["content"]


def test_annotate_skill_commands_synthetic_turn_added_false_returns_unchanged():
    messages = [{"role": "user", "content": "$search tools"}]

    annotated = ConsoleChatController._annotate_skill_commands(
        messages, synthetic_turn_added=False
    )

    assert annotated == messages
    assert "Skill command not resolved in preview" not in annotated[0]["content"]


def test_annotate_skill_commands_slash_command_is_not_annotated():
    """A `/`-prefixed draft is a registered slash command post-migration, not a
    skill invocation (Task 5 of the `$`-mention migration) -- it must not be
    flagged as an unresolved skill command in the preview."""
    messages = [{"role": "user", "content": "/skills search"}]

    annotated = ConsoleChatController._annotate_skill_commands(messages)

    assert annotated[0]["content"] == "/skills search"
    assert "Skill command not resolved in preview" not in annotated[0]["content"]


def test_build_tools_info_for_snapshot_no_bridge():
    controller = ConsoleChatController(
        store=ConsoleChatStore(), provider_gateway=StreamingGateway()
    )

    info = controller._build_tools_info_for_snapshot()

    assert info["native_schemas"] == []
    assert info["mcp_note"] is None
    assert info["preview_note"] == "No native tools are configured for preview."


def test_build_tools_info_for_snapshot_with_native_schemas():
    controller = ConsoleChatController(
        store=ConsoleChatStore(), provider_gateway=StreamingGateway()
    )
    controller._agent_bridge = SimpleNamespace(
        native_tool_schemas=lambda: [
            {
                "name": "calculator",
                "description": "Compute arithmetic.",
                "parameters": {},
            },
        ]
    )

    info = controller._build_tools_info_for_snapshot()

    assert info["native_schemas"] == [
        {"name": "calculator", "description": "Compute arithmetic.", "parameters": {}},
    ]
    assert info["mcp_note"] is None
    assert info["preview_note"] is not None
    assert "live run" in info["preview_note"]


def test_build_tools_info_for_snapshot_mcp_provider_present():
    controller = ConsoleChatController(
        store=ConsoleChatStore(), provider_gateway=StreamingGateway()
    )
    controller._agent_bridge = SimpleNamespace(native_tool_schemas=lambda: [])
    controller._mcp_provider = object()

    info = controller._build_tools_info_for_snapshot()

    assert info["native_schemas"] == []
    assert info["mcp_note"] is not None
    assert "MCP tools are configured" in info["mcp_note"]
    assert info["preview_note"] == "No native tools are configured for preview."


def test_build_tools_info_for_snapshot_mcp_provider_absent():
    controller = ConsoleChatController(
        store=ConsoleChatStore(), provider_gateway=StreamingGateway()
    )
    controller._agent_bridge = SimpleNamespace(native_tool_schemas=lambda: [])
    controller._mcp_provider = None

    info = controller._build_tools_info_for_snapshot()

    assert info["native_schemas"] == []
    assert info["mcp_note"] is None
    assert info["preview_note"] == "No native tools are configured for preview."


# -----------------------------------------------------------------------------
# Response prefill (SDD Task 5) — resolve, bypass, payload, seed, consume
# -----------------------------------------------------------------------------


def _arm_session(store):
    """Create+activate a session with settings; return it."""
    session = store.ensure_session(
        workspace_id=store.workspace_context.active_workspace_id
    )
    session.project_instruction_state = ProjectInstructionControlState.legacy_disabled()
    # b7dd8e53f2 seeds a runtime store's sessions with config-derived
    # settings; with no provider configured here that provider is blank,
    # and the first durable commit refuses a blank provider.
    if session.settings is None or not session.settings.provider:
        session.settings = ConsoleSessionSettings(provider="llama_cpp")
    return session


def _controller_history_checkpoint(canary: str):
    return parse_provider_continuation_json(
        {
            "schema_version": 1,
            "checkpoint_revision": 1,
            "provider": "deepseek",
            "protocol": "responses",
            "model": "deepseek-v4-flash",
            "api_base_url": "https://api.deepseek.com/v1",
            "state": "complete",
            "rounds": [
                {
                    "assistant_content": "",
                    "reasoning_blocks": [canary * 80],
                    "calls": [
                        {
                            "call_id": "joined-call",
                            "name": "lookup",
                            "arguments": "{}",
                            "state": "completed",
                            "result": "done",
                        }
                    ],
                }
            ],
        }
    )


def _controller_active_history_checkpoint(call_state: str):
    return parse_provider_continuation_json(
        {
            "schema_version": 1,
            "checkpoint_revision": 2,
            "provider": "deepseek",
            "protocol": "responses",
            "model": "deepseek-v4-flash",
            "api_base_url": "https://api.deepseek.com/v1",
            "state": "active",
            "rounds": [
                {
                    "assistant_content": "",
                    "reasoning_blocks": ["ACTIVE-SWITCH-PRIVATE-CANARY"],
                    "calls": [
                        {
                            "call_id": "active-switch-call",
                            "name": "lookup",
                            "arguments": "{}",
                            "state": call_state,
                        }
                    ],
                }
            ],
        }
    )


@pytest.mark.asyncio
# TASK-18313: submit_draft's hook admission gate reads the saved hooks
# config through the guarded config loader, which under the per-test
# sandbox redirect fails closed with RecoveryRequired("raw_source_
# selection_changed"); the gate's broad except turns that into a
# "Hooks unavailable" refusal before any payload assertion runs. Keep
# the collection-time profile (ADR-126 admission; per-node marker per
# the TASK-32873 pattern) so the read succeeds and the test exercises
# the real continuation contracts.
@pytest.mark.bootstrap_profile
async def test_controller_real_gateway_budgets_active_continuation_owner_atomically():
    store = ConsoleChatStore()
    session = _arm_session(store)
    old_user = store.append_message(
        session.id, role=ConsoleMessageRole.USER, content="old"
    )
    owner = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content="old answer"
    )
    checkpoint = _controller_history_checkpoint("CONTROLLER-PRIVATE-CANARY ")
    store._message_or_raise(owner.id).provider_continuation = checkpoint
    gateway = ContinuationHistoryGateway()
    controller = ConsoleChatController(
        store=store,
        provider_gateway=gateway,
        agent_runtime_enabled=False,
    )

    source_snapshot = store.messages_for_session(session.id)
    result = await controller.submit_draft("current")

    assert result.accepted
    assert gateway.prepared is not None
    assert [row["content"] for row in gateway.prepared.messages_payload] == ["current"]
    assert (
        gateway.prepare_kwargs["continuation_sidecar"][0].owner_message_id == owner.id
    )
    assert "CONTROLLER-PRIVATE-CANARY" not in repr(gateway.prepared)
    assert store.get_message(old_user.id).content == "old"
    assert store.get_message(owner.id).content == "old answer"
    assert source_snapshot[1].provider_continuation == checkpoint


@pytest.mark.asyncio
async def test_controller_direct_replays_live_session_thinking_policy() -> None:
    store = ConsoleChatStore()
    session = _arm_session(store)
    session.thinking_history_policy = "include"
    store.append_message(session.id, role=ConsoleMessageRole.USER, content="old")
    owner = store.append_message(
        session.id,
        role=ConsoleMessageRole.ASSISTANT,
        content="old answer",
    )
    store._message_or_raise(owner.id).thinking = _terminal_thinking(
        owner.id,
        "complete",
    )
    gateway = ThinkingHistoryGateway()
    controller = ConsoleChatController(
        store=store,
        provider_gateway=gateway,
        agent_runtime_enabled=False,
    )

    result = await controller.submit_draft("current")

    assert result.accepted
    assert gateway.prepare_kwargs["thinking_policy"] == "include"
    assert gateway.prepare_kwargs["thinking_sidecar"][0].owner_message_id == owner.id
    wire = repr(gateway.prepared.messages_payload)
    assert wire.count("late serialized evidence") == 1
    assert store._generation_runtime_counts() == (0, 0, 0)


@pytest.mark.asyncio
async def test_controller_agent_replays_same_live_session_thinking_policy(
    tmp_path, owned_store
) -> None:
    store = ConsoleChatStore()
    session = _arm_session(store)
    session.thinking_history_policy = "include"
    store.append_message(session.id, role=ConsoleMessageRole.USER, content="old")
    owner = store.append_message(
        session.id,
        role=ConsoleMessageRole.ASSISTANT,
        content="old answer",
    )
    store._message_or_raise(owner.id).thinking = _terminal_thinking(
        owner.id,
        "complete",
    )
    gateway = ThinkingHistoryGateway()
    bridge = ConsoleAgentBridge(
        agent_runs_db=owned_store(
            AgentRunsDB(tmp_path / "thinking-runs.db", client_id="task4")
        ),
        store=store,
        provider_gateway=gateway,
    )
    controller = ConsoleChatController(
        store=store,
        provider_gateway=gateway,
        agent_runtime_enabled=True,
        agent_bridge=bridge,
    )

    result = await controller.submit_draft("current")

    assert result.accepted
    assert gateway.prepare_kwargs["thinking_policy"] == "include"
    assert gateway.prepare_kwargs["thinking_sidecar"][0].owner_message_id == owner.id
    wire = repr(gateway.prepared.messages_payload)
    assert wire.count("late serialized evidence") == 1
    assert store._generation_runtime_counts() == (0, 0, 0)


@pytest.mark.asyncio
async def test_auxiliary_summary_discards_typed_thinking_without_sidecars() -> None:
    class AuxiliaryGateway(StreamingGateway):
        def __init__(self):
            self.kwargs = None

        async def stream_chat(self, resolution, messages, **kwargs):
            self.kwargs = kwargs
            yield ProviderThinkingDelta(
                text="AUXILIARY-THINKING-CANARY",
                provider="llama_cpp",
                model="reasoner",
                protocol="chat_completions",
                source_format="start_anchored_think",
            )
            yield "safe summary"

    store = ConsoleChatStore()
    session = _arm_session(store)
    message = store.append_message(
        session.id,
        role=ConsoleMessageRole.USER,
        content="source",
    )
    gateway = AuxiliaryGateway()
    controller = ConsoleChatController(store=store, provider_gateway=gateway)

    summary = await controller._collect_summary_completion(
        object(),
        [{"role": "user", "content": "summarize"}],
        route=ConsoleRequestRoute.MANUAL_SUMMARY,
    )

    assert summary == "safe summary"
    assert "AUXILIARY-THINKING-CANARY" not in summary
    assert gateway.kwargs == {"route": ConsoleRequestRoute.MANUAL_SUMMARY}
    assert store.get_message(message.id).thinking is None


def test_controller_thinking_sidecars_exclude_opaque_application_copy() -> None:
    store = ConsoleChatStore()
    session = _arm_session(store)
    owner = store.append_message(
        session.id,
        role=ConsoleMessageRole.ASSISTANT,
        content="visible answer",
    )
    store._message_or_raise(
        owner.id
    ).opaque_thinking_json = '{"private":"OPAQUE-THINKING-CANARY"}'
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())

    sidecars = controller._provider_thinking_sidecar_for_session(session.id)

    assert sidecars == ()
    assert "OPAQUE-THINKING-CANARY" not in repr(sidecars)


@pytest.mark.asyncio
# TASK-18313: same config-admission class as the budget test above --
# the bridge send path also crosses submit_draft's hook admission gate
# before dispatch, so the per-test sandbox redirect would refuse the
# send ("Hooks unavailable") before the prepared-payload assertions.
@pytest.mark.bootstrap_profile
async def test_controller_bridge_agent_service_bound_private_history_on_real_send(
    tmp_path, monkeypatch, owned_store
):
    monkeypatch.setenv("TLDW_AGENTS_RUN_LOG_EVICT_ENABLED", "true")
    monkeypatch.setenv("TLDW_AGENTS_RUN_LOG_EVICT_MIN_RECENT_ROUNDS", "1")
    monkeypatch.setattr(run_log_module, "resolve_log_root", lambda: tmp_path)
    monkeypatch.setattr(
        console_history_budget, "get_model_token_limit", lambda *a, **k: 650
    )
    store = ConsoleChatStore()
    session = _arm_session(store)
    store.append_message(session.id, role=ConsoleMessageRole.USER, content="old")
    owner = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content="old answer"
    )
    store._message_or_raise(
        owner.id
    ).provider_continuation = _controller_history_checkpoint("JOINED-PRIVATE-CANARY ")
    gateway = ContinuationHistoryGateway()
    bridge = ConsoleAgentBridge(
        agent_runs_db=owned_store(AgentRunsDB(tmp_path / "runs.db", client_id="task6")),
        store=store,
        provider_gateway=gateway,
    )
    controller = ConsoleChatController(
        store=store,
        provider_gateway=gateway,
        agent_runtime_enabled=True,
        agent_bridge=bridge,
    )

    result = await controller.submit_draft("current")

    assert result.accepted
    assert gateway.prepared is not None
    prepared = gateway.prepared.messages_payload
    assert not any(row.get("content") == "old answer" for row in prepared)
    assert any(row.get("content") == "current" for row in prepared)
    assert all("_native_message_id" not in row for row in prepared)
    assert "JOINED-PRIVATE-CANARY" not in repr(gateway.prepared)


@pytest.mark.asyncio
async def test_provider_switch_ignores_unrelated_completed_continuation_history():
    class OpenAIGateway(ContinuationHistoryGateway):
        async def resolve_for_send(self, selection):
            return ConsoleProviderResolution(
                provider="openai",
                base_url="https://api.openai.com/v1",
                model="gpt-4.1",
                ready=True,
                readiness_key="openai",
                execution_key="openai",
                max_tokens=10,
                resolved_destination=ConsoleResolvedDestination(
                    provider="openai",
                    model="gpt-4.1",
                    endpoint_identity="https://api.openai.com/v1",
                    egress_class=ConsoleEgressClass.PUBLIC_NETWORK,
                ),
            )

    store = ConsoleChatStore()
    session = _arm_session(store)
    store.append_message(session.id, role=ConsoleMessageRole.USER, content="old")
    owner = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content="old answer"
    )
    store._message_or_raise(
        owner.id
    ).provider_continuation = _controller_history_checkpoint(
        "PROVIDER-SWITCH-PRIVATE-CANARY "
    )
    gateway = OpenAIGateway()
    controller = ConsoleChatController(
        store=store,
        provider_gateway=gateway,
        agent_runtime_enabled=False,
    )

    result = await controller.submit_draft("current")

    assert result.accepted
    assert gateway.prepared is not None
    assert any(
        row.get("content") == "old answer" for row in gateway.prepared.messages_payload
    )
    assert gateway.prepare_kwargs["continuation_sidecar"] == ()
    assert "PROVIDER-SWITCH-PRIVATE-CANARY" not in repr(gateway.prepared)


@pytest.mark.asyncio
@pytest.mark.parametrize("call_state", ["pending", "executing"])
async def test_provider_switch_race_blocks_active_continuation_before_dispatch(
    call_state: str,
):
    store = ConsoleChatStore()
    session = _arm_session(store)
    store.append_message(session.id, role=ConsoleMessageRole.USER, content="old")
    owner = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content="old answer"
    )
    store._message_or_raise(
        owner.id
    ).provider_continuation = _controller_history_checkpoint(
        "COMPLETE-BEFORE-RESOLUTION "
    )

    class SwitchingGateway(ContinuationHistoryGateway):
        provider_calls = 0

        async def resolve_for_send(self, selection):
            store._message_or_raise(
                owner.id
            ).provider_continuation = _controller_active_history_checkpoint(call_state)
            return ConsoleProviderResolution(
                provider="openai",
                base_url="https://api.openai.com/v1",
                model="gpt-4.1",
                ready=True,
                readiness_key="openai",
                execution_key="openai",
                max_tokens=10,
                resolved_destination=ConsoleResolvedDestination(
                    provider="openai",
                    model="gpt-4.1",
                    endpoint_identity="https://api.openai.com/v1",
                    egress_class=ConsoleEgressClass.PUBLIC_NETWORK,
                ),
            )

        async def stream_chat(self, resolution, messages, **kwargs):
            self.provider_calls += 1
            yield "must not dispatch"

    gateway = SwitchingGateway()
    controller = ConsoleChatController(
        store=store,
        provider_gateway=gateway,
        agent_runtime_enabled=False,
    )

    result = await controller.submit_draft("current")

    assert result.visible_copy == (
        "Recover the interrupted tool run before sending a new message: "
        "Resume or Discard it first."
    )
    assert controller.run_state_for(session.id).status is ConsoleRunStatus.BLOCKED
    assert gateway.provider_calls == 0
    assert store.dispatch_recovery_for_session(session.id) is None
    assert "ACTIVE-SWITCH-PRIVATE-CANARY" not in repr(result)


@pytest.mark.asyncio
async def test_submit_with_one_shot_prefill_appends_trailing_assistant_and_seeds():
    store = ConsoleChatStore()
    gateway = RecordingStreamingGateway()
    controller = ConsoleChatController(store=store, provider_gateway=gateway)
    session = _arm_session(store)
    store.set_session_one_shot_prefill(session.id, "Sure thing:")

    result = await controller.submit_draft("hello")
    assert result.accepted
    assert gateway.messages_seen[-1] == {
        "role": "assistant",
        "content": "Sure thing:",
    }
    assert gateway.messages_seen[-2]["role"] == "user"
    messages = store.messages_for_session(session.id)
    assert (
        messages[-1].content == "Sure thing:ok"
    )  # seed + RecordingStreamingGateway's "ok"
    assert messages[-1].status == "complete"
    # one-shot consumed on complete
    assert store.session_one_shot_prefill(session.id) is None


@pytest.mark.asyncio
async def test_submit_with_pinned_prefill_applies_and_survives():
    store = ConsoleChatStore()
    gateway = RecordingStreamingGateway()
    controller = ConsoleChatController(store=store, provider_gateway=gateway)
    session = _arm_session(store)
    store.set_session_pinned_prefill(session.id, "Voice:")

    await controller.submit_draft("hello")
    assert gateway.messages_seen[-1] == {"role": "assistant", "content": "Voice:"}
    # pinned survives the send
    assert store.session_settings(session.id).pinned_prefill == "Voice:"


@pytest.mark.asyncio
async def test_one_shot_wins_over_pinned_then_pinned_resumes():
    store = ConsoleChatStore()
    gateway = RecordingStreamingGateway()
    controller = ConsoleChatController(store=store, provider_gateway=gateway)
    session = _arm_session(store)
    store.set_session_pinned_prefill(session.id, "PINNED")
    store.set_session_one_shot_prefill(session.id, "ONESHOT")

    await controller.submit_draft("first")
    assert gateway.messages_seen[-1]["content"] == "ONESHOT"
    await controller.submit_draft("second")
    assert gateway.messages_seen[-1]["content"] == "PINNED"


@pytest.mark.asyncio
async def test_blocked_send_retains_one_shot():
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=BlockedGateway())
    session = _arm_session(store)
    store.set_session_one_shot_prefill(session.id, "KEEP")
    await controller.submit_draft("hello")
    assert store.session_one_shot_prefill(session.id) == "KEEP"


@pytest.mark.asyncio
async def test_failed_send_retains_one_shot_and_shows_prefill():
    store = ConsoleChatStore()
    controller = ConsoleChatController(
        store=store, provider_gateway=FailingBeforeChunkGateway()
    )
    session = _arm_session(store)
    store.set_session_one_shot_prefill(session.id, "KEEP")
    await controller.submit_draft("hello")
    assert store.session_one_shot_prefill(session.id) == "KEEP"
    # FailingBeforeChunkGateway raises, so a failure system row is appended
    # after the assistant message; _last_failed_assistant skips it (the
    # file's own convention for this exact shape, see line ~118).
    failed = _last_failed_assistant(store, session.id)
    assert failed.status == "failed"
    assert failed.content == "KEEP"  # seed materialized, no provider tokens


@pytest.mark.asyncio
async def test_zero_token_stream_fails_with_prefill_only_content():
    store = ConsoleChatStore()
    controller = ConsoleChatController(
        store=store, provider_gateway=EmptyStreamingGateway()
    )
    session = _arm_session(store)
    store.set_session_one_shot_prefill(session.id, "PRE")
    await controller.submit_draft("hello")
    messages = store.messages_for_session(session.id)
    assert messages[-1].status == "failed"
    assert messages[-1].content == "PRE"
    assert store.session_one_shot_prefill(session.id) == "PRE"


@pytest.mark.asyncio
async def test_stop_mid_stream_consumes_one_shot():
    store = ConsoleChatStore()

    class StopAfterFirstChunkGateway(StreamingGateway):
        def __init__(self):
            self.controller = None

        async def stream_chat(self, resolution, messages, **kwargs):
            yield "partial"
            # Fix round 1 (Critical 1): the direct/legacy stream loop now
            # reads only its OWN run's per-session cancel_event, never the
            # shared `_stop_requested` flag -- simulate Stop via the real
            # internal signalling path instead of the flag directly.
            self.controller._signal_stop(
                session_id=self.controller.store.active_session_id
            )
            yield "never-shown"

    gateway = StopAfterFirstChunkGateway()
    controller = ConsoleChatController(store=store, provider_gateway=gateway)
    gateway.controller = controller
    session = _arm_session(store)
    store.set_session_one_shot_prefill(session.id, "PRE")
    await controller.submit_draft("hello")
    messages = store.messages_for_session(session.id)
    assert messages[-1].status == "stopped"
    assert messages[-1].content.startswith("PRE")
    assert store.session_one_shot_prefill(session.id) is None


@pytest.mark.asyncio
async def test_re_armed_one_shot_survives_in_flight_send_completion():
    """A ``/prefill`` issued mid-stream (re-arming the one-shot to a new
    value) must survive the in-flight send's completion: the send should
    only compare-and-clear the one-shot text it actually used, not
    whatever happens to be armed by the time it finishes."""
    store = ConsoleChatStore()

    class ReArmMidStreamGateway(StreamingGateway):
        def __init__(self):
            self.store = None
            self.session_id = None

        async def stream_chat(self, resolution, messages, **kwargs):
            yield "chunk-one"
            # Simulate a `/prefill SECOND` issued while this send is
            # still streaming.
            self.store.set_session_one_shot_prefill(self.session_id, "SECOND")
            yield "chunk-two"

    gateway = ReArmMidStreamGateway()
    controller = ConsoleChatController(store=store, provider_gateway=gateway)
    session = _arm_session(store)
    gateway.store = store
    gateway.session_id = session.id
    store.set_session_one_shot_prefill(session.id, "FIRST")

    result = await controller.submit_draft("hello")
    assert result.accepted
    messages = store.messages_for_session(session.id)
    assert messages[-1].status == "complete"
    assert messages[-1].content.startswith("FIRST")
    # SECOND survived — the send only consumed the FIRST it actually used.
    assert store.session_one_shot_prefill(session.id) == "SECOND"


@pytest.mark.asyncio
async def test_retry_zero_tokens_leaves_failed_content_untouched():
    """A pinned-prefill retry that yields no tokens must not seed: the lazy
    prepare_message_retry never runs, so the original failed content (the
    seed from the first attempt) stays exactly as it was."""
    store = ConsoleChatStore()
    controller = ConsoleChatController(
        store=store, provider_gateway=FailingBeforeChunkGateway()
    )
    session = _arm_session(store)
    store.set_session_pinned_prefill(session.id, "PINNED")
    await controller.submit_draft("hello")
    # FailingBeforeChunkGateway raises, so a failure system row follows the
    # assistant message; _last_failed_assistant skips it.
    failed = _last_failed_assistant(store, session.id)
    assert failed.status == "failed"
    assert failed.content == "PINNED"  # seed from the failed first attempt

    controller.provider_gateway = EmptyStreamingGateway()
    await controller.retry_message(failed.id)
    after = store.get_message(failed.id)
    assert after.status == "failed"
    assert after.content == "PINNED"  # untouched — no double-seed, no wipe


@pytest.mark.asyncio
async def test_retry_applies_pinned_but_not_one_shot():
    store = ConsoleChatStore()
    controller = ConsoleChatController(
        store=store, provider_gateway=FailingBeforeChunkGateway()
    )
    session = _arm_session(store)
    store.set_session_pinned_prefill(session.id, "PINNED")
    await controller.submit_draft("hello")
    # FailingBeforeChunkGateway raises, so a failure system row follows the
    # assistant message; _last_failed_assistant skips it.
    failed = _last_failed_assistant(store, session.id)
    assert failed.status == "failed"

    gateway = RecordingStreamingGateway()
    controller.provider_gateway = gateway
    result = await controller.retry_message(failed.id)
    assert result.accepted
    assert gateway.messages_seen[-1] == {"role": "assistant", "content": "PINNED"}
    retried = store.get_message(failed.id)
    assert retried.status == "complete"
    assert retried.content == "PINNEDok"


@pytest.mark.asyncio
async def test_regenerate_applies_pinned_into_new_sibling():
    store = ConsoleChatStore()
    gateway = RecordingStreamingGateway()
    controller = ConsoleChatController(store=store, provider_gateway=gateway)
    session = _arm_session(store)
    await controller.submit_draft("hello")
    original = store.messages_for_session(session.id)[-1]
    store.set_session_pinned_prefill(session.id, "PINNED")

    await controller.regenerate_message(original.id)
    assert gateway.messages_seen[-1] == {"role": "assistant", "content": "PINNED"}
    # The anchor is untouched; the pinned prefill lands in the NEW sibling.
    unchanged_original = store.get_message(original.id)
    assert unchanged_original.content == "ok"
    new_leaf_id = store.active_leaf(session.id)
    assert new_leaf_id != original.id
    regenerated = store.get_message(new_leaf_id)
    assert regenerated.content == "PINNEDok"


@pytest.mark.asyncio
async def test_continue_never_gets_prefill():
    store = ConsoleChatStore()
    gateway = RecordingStreamingGateway()
    controller = ConsoleChatController(store=store, provider_gateway=gateway)
    session = _arm_session(store)
    await controller.submit_draft("hello")
    assistant = store.messages_for_session(session.id)[-1]
    store.set_session_pinned_prefill(session.id, "PINNED")
    store.set_session_one_shot_prefill(session.id, "ONESHOT")

    await controller.continue_from_message(assistant.id)
    # continue keeps its synthetic USER instruction; nothing assistant-trailing
    assert gateway.messages_seen[-1]["role"] == "user"
    # one-shot untouched (continue is not a normal send)
    assert store.session_one_shot_prefill(session.id) == "ONESHOT"


@pytest.mark.asyncio
async def test_prefilled_send_bypasses_agent_loop():
    from types import SimpleNamespace

    from tldw_chatbook.Agents.agent_models import RUN_DONE, RunOutcome

    store = ConsoleChatStore()
    gateway = RecordingStreamingGateway()
    controller = ConsoleChatController(
        store=store, provider_gateway=gateway, agent_runtime_enabled=True
    )
    bridge_calls = []

    def run_reply(**kwargs):
        bridge_calls.append(kwargs)
        return "run-test", RunOutcome(
            status=RUN_DONE, steps=[], final_text="agent says"
        )

    controller._agent_bridge = SimpleNamespace(run_reply=run_reply)
    session = _arm_session(store)

    # Control: without prefill the agent path handles the send.
    await controller.submit_draft("no prefill")
    assert len(bridge_calls) == 1
    assert gateway.messages_seen is None

    # With prefill armed the direct provider path handles it.
    store.set_session_one_shot_prefill(session.id, "PRE")
    await controller.submit_draft("with prefill")
    assert len(bridge_calls) == 1  # unchanged
    assert gateway.messages_seen[-1] == {"role": "assistant", "content": "PRE"}


@pytest.mark.asyncio
async def test_real_agent_composition_advertises_and_invokes_shared_canvas_owner(
    tmp_path,
):
    from types import SimpleNamespace

    from tldw_chatbook.Agents.agent_models import RUN_DONE, RunOutcome
    from tldw_chatbook.Agents.run_context import use_run_id, use_tool_call_id
    from tldw_chatbook.Chat.console_runtime import ConsoleRuntime
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

    db = CharactersRAGDB(tmp_path / "production-canvas.sqlite", "production-canvas")
    runtime = ConsoleRuntime(SimpleNamespace(chachanotes_db=db))
    store = runtime.ensure_chat_store()
    canvas = runtime.canvas_controller
    assert canvas is not None
    controller = ConsoleChatController(
        store=store,
        provider_gateway=RecordingStreamingGateway(),
        agent_runtime_enabled=True,
    )
    seen = {}

    def run_reply(**kwargs):
        provider = kwargs["canvas_provider"]
        authority = kwargs["canvas_authority"]
        coordinator, run_id = provider.lifecycle_binding(authority)
        assert coordinator.controller is canvas
        # 2aed6c384d added the scoped canvas_guide tool to the catalog.
        assert {entry.name for entry in provider.list_catalog()} == {
            "canvas_guide",
            "canvas_list",
            "canvas_read",
            "canvas_create",
            "canvas_update",
        }
        with use_run_id(run_id), use_tool_call_id("production-call"):
            seen["result"] = provider.invoke(
                "canvas:canvas_create",
                {"title": "Runtime", "html": "<p>runtime source</p>"},
            )
        coordinator.finish_assistant_run(
            kwargs["assistant_message_id"],
            actual_run_id=run_id,
            terminal_status=RUN_DONE,
        )
        return run_id, RunOutcome(status=RUN_DONE, steps=[], final_text="")

    try:
        controller._agent_bridge = SimpleNamespace(run_reply=run_reply)
        session = _arm_session(store)

        result = await controller.submit_draft("make a canvas")

        assert result.accepted
        assert seen["result"].ok is True
        assistant = store.messages_for_session(session.id)[-1]
        assert canvas.settlement_for_assistant(assistant.id).state.value == "committed"
    finally:
        await runtime.dispose()
        db.close_connection()


@pytest.mark.asyncio
async def test_deferred_canvas_provider_uses_the_runtime_restart_latch(tmp_path):
    from types import SimpleNamespace

    from tldw_chatbook.Agents.agent_models import RUN_DONE, RunOutcome
    from tldw_chatbook.Chat.console_runtime import ConsoleRuntime
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

    enabled = [True]
    db = CharactersRAGDB(tmp_path / "deferred-canvas.sqlite", "deferred-canvas")
    runtime = ConsoleRuntime(
        SimpleNamespace(chachanotes_db=db),
        canvas_enabled_reader=lambda: enabled[0],
    )
    store = runtime.ensure_chat_store()
    controller = ConsoleChatController(
        store=store,
        provider_gateway=RecordingStreamingGateway(),
        agent_runtime_enabled=True,
        canvas_enabled_reader=runtime.canvas_enabled,
    )
    seen = {}

    def run_reply(**kwargs):
        provider = kwargs["canvas_provider"]
        enabled[0] = False
        assert runtime.canvas_enabled() is False
        enabled[0] = True
        seen["catalog"] = provider.list_catalog()
        coordinator, run_id = provider.lifecycle_binding(kwargs["canvas_authority"])
        coordinator.finish_assistant_run(
            kwargs["assistant_message_id"],
            actual_run_id=run_id,
            terminal_status=RUN_DONE,
        )
        return run_id, RunOutcome(status=RUN_DONE, steps=[], final_text="")

    try:
        controller._agent_bridge = SimpleNamespace(run_reply=run_reply)
        _arm_session(store)
        result = await controller.submit_draft("defer the canvas tool")

        assert result.accepted is True
        assert seen["catalog"] == []
    finally:
        await runtime.dispose()
        db.close_connection()


@pytest.mark.asyncio
@pytest.mark.parametrize("materialize_native_authority", [False, True])
@pytest.mark.parametrize(
    ("ephemeral", "seed_role", "persist_seed", "expected_ok"),
    [
        (False, ConsoleMessageRole.SYSTEM, False, True),
        (False, ConsoleMessageRole.SYSTEM, True, True),
        (False, ConsoleMessageRole.USER, False, False),
        (False, ConsoleMessageRole.ASSISTANT, False, False),
        (True, ConsoleMessageRole.SYSTEM, False, True),
    ],
)
async def test_canvas_scope_projects_only_native_system_rows_by_durability(
    tmp_path,
    ephemeral,
    seed_role,
    persist_seed,
    expected_ok,
    materialize_native_authority,
):
    from tldw_chatbook.Agents.run_context import use_run_id, use_tool_call_id
    from tldw_chatbook.Chat.console_runtime import ConsoleRuntime
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

    db = CharactersRAGDB(
        tmp_path / f"canvas-path-{ephemeral}-{seed_role.value}-{persist_seed}.sqlite",
        "canvas-path",
    )
    runtime = ConsoleRuntime(SimpleNamespace(chachanotes_db=db))
    store = runtime.ensure_chat_store()
    controller = ConsoleChatController(
        store=store,
        provider_gateway=RecordingStreamingGateway(),
        agent_runtime_enabled=True,
    )
    seen = {}

    def run_reply(**kwargs):
        provider = kwargs["canvas_provider"]
        coordinator, run_id = provider.lifecycle_binding(kwargs["canvas_authority"])
        seen["scope_path"] = provider._scope.active_message_ids
        seen["native_path"] = tuple(store.active_path_message_ids(kwargs["session_id"]))
        with use_run_id(run_id), use_tool_call_id("path-projection-call"):
            seen["result"] = provider.invoke(
                "canvas:canvas_create",
                {"title": "Path projection", "html": "<p>synthetic</p>"},
            )
        coordinator.finish_assistant_run(
            kwargs["assistant_message_id"],
            actual_run_id=run_id,
            terminal_status=RUN_ERROR,
        )
        return run_id, RunOutcome(
            status=RUN_ERROR,
            steps=[],
            final_text="",
        )

    try:
        controller._agent_bridge = SimpleNamespace(run_reply=run_reply)
        session = store.create_session(
            workspace_id=store.workspace_context.active_workspace_id,
            settings=ConsoleSessionSettings(provider="llama_cpp"),
            ephemeral=ephemeral,
        )
        session.project_instruction_state = (
            ProjectInstructionControlState.legacy_disabled()
        )
        if not ephemeral:
            assert store.persist_session_if_needed(session.id) is not None
        seed = store.append_message(
            session.id,
            role=seed_role,
            content="synthetic seed",
            persist=persist_seed,
        )
        if materialize_native_authority:
            from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

            screen_owner = SimpleNamespace(
                _ensure_console_chat_store=lambda: store,
                _session=SimpleNamespace(
                    _active_native_console_session=lambda: session,
                ),
            )
            runtime.ensure_canvas_native_authority(
                scope_resolver=lambda session_id: ChatScreen._console_canvas_scope(
                    screen_owner, session_id
                ),
            )

        submitted = await controller.submit_draft("project this path")

        assert submitted.accepted is True
        assert "result" in seen, "Canvas scope capture prevented provider dispatch"
        assert seen["result"].ok is expected_ok
        if ephemeral:
            assert seen["scope_path"] == seen["native_path"]
        elif persist_seed:
            assert seed.persisted_message_id in seen["scope_path"]
        elif seed_role is ConsoleMessageRole.SYSTEM:
            assert seed.id not in seen["scope_path"]
        else:
            assert seed.id in seen["scope_path"]
            assert json.loads(seen["result"].error)["code"] == "invalid_scope"
    finally:
        await runtime.dispose()
        db.close_connection()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    (
        "failed_run_uses_canvas",
        "successful_retry_uses_canvas",
        "preserve_unrelated_metadata",
        "inject_generation_db_failure",
    ),
    [
        (False, False, False, False),
        (False, True, False, False),
        (True, False, False, False),
        (True, False, True, False),
        (True, True, False, False),
        (True, False, False, True),
    ],
)
async def test_real_canvas_controller_allows_exact_failed_assistant_retry(
    tmp_path,
    monkeypatch,
    failed_run_uses_canvas,
    successful_retry_uses_canvas,
    preserve_unrelated_metadata,
    inject_generation_db_failure,
):
    from tldw_chatbook.Agents.run_context import use_run_id, use_tool_call_id
    from tldw_chatbook.Chat.console_runtime import ConsoleRuntime
    from tldw_chatbook.Chat.conversation_local_marks_service import ConversationLocalMarksService
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

    db = CharactersRAGDB(
        tmp_path
        / f"canvas-retry-{failed_run_uses_canvas}-{successful_retry_uses_canvas}.sqlite",
        "canvas-retry",
    )
    runtime = ConsoleRuntime(SimpleNamespace(chachanotes_db=db))
    store = runtime.ensure_chat_store()
    canvas = runtime.canvas_controller
    assert canvas is not None
    controller = ConsoleChatController(
        store=store,
        provider_gateway=RecordingStreamingGateway(),
        agent_runtime_enabled=True,
    )
    bound_runs = []
    invoke_results = []

    def run_reply(**kwargs):
        provider = kwargs["canvas_provider"]
        coordinator, run_id = provider.lifecycle_binding(kwargs["canvas_authority"])
        bound_runs.append((coordinator, run_id))
        attempt = len(bound_runs)
        uses_canvas = (
            failed_run_uses_canvas if attempt == 1 else successful_retry_uses_canvas
        )
        if uses_canvas:
            with use_run_id(run_id), use_tool_call_id("retry-canvas-call"):
                invoked = provider.invoke(
                    "canvas:canvas_create",
                    {"title": f"Attempt {attempt}", "html": f"<p>{attempt}</p>"},
                )
            invoke_results.append(invoked)
            assert invoked.ok is True
        status = RUN_ERROR if attempt == 1 else RUN_DONE
        coordinator.finish_assistant_run(
            kwargs["assistant_message_id"],
            actual_run_id=run_id,
            terminal_status=status,
        )
        return run_id, RunOutcome(
            status=status,
            steps=[],
            final_text="retry recovered",
        )

    try:
        controller._agent_bridge = SimpleNamespace(run_reply=run_reply)
        session = _arm_session(store)
        first = await controller.submit_draft("retry this Canvas turn")
        assistant = next(
            message
            for message in reversed(store.messages_for_session(session.id))
            if message.role is ConsoleMessageRole.ASSISTANT
        )

        assert first.accepted is True
        assert assistant.status == "failed"
        marks = ConversationLocalMarksService(db)
        first_marks = marks.list_console_unseen_marks()
        assert first_marks == ((session.persisted_conversation_id, assistant.metadata.terminal_receipt_id),)
        first_metadata_json = db.get_message_by_id(assistant.persisted_message_id)[
            "metadata_json"
        ]
        first_cards = (
            json.loads(first_metadata_json).get("canvas_cards", [])
            if first_metadata_json is not None
            else []
        )
        assert [card["status"] for card in first_cards] == (
            ["discarded"] if failed_run_uses_canvas else []
        )
        if preserve_unrelated_metadata:
            assert assistant.metadata is not None
            assistant = store.set_message_metadata(
                assistant.id, replace(assistant.metadata, engine="pipeline")
            )
        if (
            failed_run_uses_canvas
            and not successful_retry_uses_canvas
            and not inject_generation_db_failure
        ):
            monkeypatch.setattr(
                store.persistence,
                "update_message_metadata",
                lambda **_kwargs: (_ for _ in ()).throw(
                    RuntimeError("postcommit metadata sidecar unavailable")
                ),
            )
        if inject_generation_db_failure:
            generation_writer = db.replace_assistant_generation_projection
            monkeypatch.setattr(
                db,
                "replace_assistant_generation_projection",
                lambda **_kwargs: (_ for _ in ()).throw(
                    RuntimeError("injected generation transaction failure")
                ),
            )
            with pytest.raises(
                RuntimeError, match="injected generation transaction failure"
            ):
                await controller.retry_message(assistant.id)
            assert canvas.settlement_for_assistant(assistant.id).state.value == "ready"
            assert marks.list_console_unseen_marks() == first_marks
            uncommitted_row = db.get_message_by_id(assistant.persisted_message_id)
            assert [
                card["status"]
                for card in json.loads(uncommitted_row["metadata_json"])["canvas_cards"]
            ] == ["discarded"]
            assert (
                db.execute_query(
                    "SELECT COUNT(*) AS count FROM canvas_revisions"
                ).fetchone()["count"]
                == 0
            )
            monkeypatch.setattr(
                db, "replace_assistant_generation_projection", generation_writer
            )
            completed_after_retry = store.mark_message_complete(assistant.id)
            assert completed_after_retry.status == "complete"
        else:
            retried = await controller.retry_message(assistant.id)
            assert retried.accepted is True
            assert store.get_message(assistant.id).status == "complete"

        assert len(bound_runs) == 2
        assert bound_runs[0][1] != bound_runs[1][1]
        settlement = canvas.settlement_for_assistant(assistant.id)
        assert settlement is not None
        assert settlement.state.value == "committed"
        durable_assistant = store.get_message(assistant.id)
        assert set(marks.list_console_unseen_marks()) == {
            *first_marks,
            (session.persisted_conversation_id, durable_assistant.metadata.terminal_receipt_id),
        }
        assert durable_assistant.metadata.terminal_receipt_id != first_marks[0][1]
        if successful_retry_uses_canvas:
            assert invoke_results[-1].ok is True
        rows = db.execute_query(
            "SELECT html, origin_message_id FROM canvas_revisions ORDER BY sequence"
        ).fetchall()
        if successful_retry_uses_canvas:
            assert [row["html"] for row in rows] == ["<p>2</p>"]
            assert rows[0]["origin_message_id"] == (
                durable_assistant.persisted_message_id
            )
            metadata_json = db.get_message_by_id(
                durable_assistant.persisted_message_id
            )["metadata_json"]
            assert "<p>1</p>" not in metadata_json
            assert "<p>2</p>" not in metadata_json
        else:
            assert rows == []
            assert not durable_assistant.metadata or not (
                durable_assistant.metadata.canvas_cards
            )
        if preserve_unrelated_metadata:
            assert durable_assistant.metadata.engine == "pipeline"
        from tldw_chatbook.Chat.chat_conversation_service import (
            ChatConversationService,
        )
        from tldw_chatbook.Chat.console_conversation_hydration import (
            console_messages_from_conversation_tree,
        )
        from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
        from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService

        conversation_id = session.persisted_conversation_id
        assert conversation_id is not None
        tree = ChatConversationService(db).get_conversation_tree(
            conversation_id, root_limit=100, depth_cap=100
        )
        nodes = console_messages_from_conversation_tree(tree, db=db)
        restarted_store = ConsoleChatStore(persistence=ChatPersistenceService(db))
        restarted = restarted_store.restore_persisted_session(
            title="Restarted retry",
            workspace_id=None,
            persisted_conversation_id=conversation_id,
            all_nodes=nodes,
            active_leaf_persisted_id=durable_assistant.persisted_message_id,
        )
        restarted_assistant = next(
            message
            for message in restarted_store.messages_for_session(restarted.id)
            if message.role is ConsoleMessageRole.ASSISTANT
        )
        restarted_cards = (
            restarted_assistant.metadata.canvas_cards
            if restarted_assistant.metadata is not None
            else ()
        )
        assert bool(restarted_cards) is successful_retry_uses_canvas
        if preserve_unrelated_metadata:
            assert restarted_assistant.metadata.engine == "pipeline"
        assert (
            bound_runs[0][0].finish_assistant_run(
                assistant.id,
                actual_run_id=bound_runs[0][1],
                terminal_status=RUN_ERROR,
            )
            is None
        )
    finally:
        await runtime.dispose()
        db.close_connection()


class _SpyAgentBridge:
    """Records calls and refuses to be used -- for asserting the agent
    bridge is never invoked on a character session's send (task-427)."""

    def __init__(self):
        self.calls = 0

    def run_reply(self, **kwargs):
        self.calls += 1
        raise AssertionError(
            "agent bridge should not be called for a character session"
        )


@pytest.mark.asyncio
async def test_server_character_session_without_local_projection_forces_plain_provider():
    """Trusted character kind, not a local numeric projection, owns routing."""
    store = ConsoleChatStore()
    gateway = RecordingStreamingGateway()
    controller = ConsoleChatController(
        store=store, provider_gateway=gateway, agent_runtime_enabled=True
    )
    bridge = _SpyAgentBridge()
    controller._agent_bridge = bridge
    session = _arm_session(store)
    session.runtime_backend = "server"
    session.assistant_kind = "character"
    session.assistant_id = "opaque-character"
    session.assistant_authority_id = None
    assert session.character_id is None

    result = await controller.submit_draft("Hi")

    assert bridge.calls == 0
    assert result.accepted
    assert gateway.messages_seen is not None  # plain provider path ran


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("assistant_kind", "assistant_id", "character_id"),
    [
        ("generic", "console", None),
        ("persona", "persona-1", None),
        ("generic", "console", 7),
    ],
    ids=["generic", "persona", "stray-numeric-character-id"],
)
async def test_non_character_session_still_uses_agent_when_enabled(
    assistant_kind, assistant_id, character_id
):
    """Generic/Persona sessions do not become direct chat from a stray id."""
    store = ConsoleChatStore()
    gateway = RecordingStreamingGateway()
    controller = ConsoleChatController(
        store=store, provider_gateway=gateway, agent_runtime_enabled=True
    )
    bridge_calls = []

    def run_reply(**kwargs):
        bridge_calls.append(kwargs)
        return "run-test", RunOutcome(
            status=RUN_DONE, steps=[], final_text="agent says"
        )

    controller._agent_bridge = SimpleNamespace(run_reply=run_reply)
    session = _arm_session(store)
    session.assistant_kind = assistant_kind
    session.assistant_id = assistant_id
    session.character_id = character_id

    await controller.submit_draft("Hi")

    assert len(bridge_calls) == 1
    assert gateway.messages_seen is None  # agent path handled it, not the gateway


@pytest.mark.asyncio
async def test_agent_path_applies_dictionary_before_bridge_sees_messages():
    """TASK-761: pins the ORDERING contract, not just that the dictionary
    is applied somewhere. `_apply_chat_dictionaries` and the agent
    bridge's `run_reply` both append to a single shared event log; the
    assertion requires the dictionary event to precede the bridge event
    AND the bridge's own captured payload to already carry the substituted
    text -- so a regression that calls the bridge first (even one that
    still gets the content right some other way) fails this test, unlike
    an assertion that only checks the final content in isolation."""
    store = ConsoleChatStore()
    gateway = RecordingStreamingGateway()
    events: list[str] = []

    def applier(conversation_id, content, _frozen_inputs):
        events.append("dictionary_applied")
        return content.replace("Warden", "grim jailer")

    controller = ConsoleChatController(
        store=store,
        provider_gateway=gateway,
        agent_runtime_enabled=True,
        chat_dictionary_applier=applier,
    )
    session = _arm_session(store)
    session.persisted_conversation_id = "conv-1"

    captured: dict[str, list[dict[str, str]]] = {}

    def run_reply(*, agent_messages, **kwargs):
        events.append("bridge_called")
        captured["agent_messages"] = list(agent_messages)
        return "run-test", RunOutcome(status=RUN_DONE, steps=[], final_text="ok")

    controller._agent_bridge = SimpleNamespace(run_reply=run_reply)

    await controller.submit_draft("The Warden nods.")

    # Ordering: the dictionary MUST run before the bridge is dispatched.
    assert events == ["dictionary_applied", "bridge_called"]
    # And the bridge must have RECEIVED the substituted content, not the
    # raw draft -- proving the substitution landed on the payload the
    # bridge actually sees, not merely that the applier was called.
    final_user = [m for m in captured["agent_messages"] if m.get("role") == "user"][-1]
    assert final_user["content"] == "The grim jailer nods."


@pytest.mark.asyncio
async def test_stream_assistant_response_owner_lookup_survives_closed_session():
    """task-427 review fix: the force_plain owner-lookup added at the top of
    ``_stream_assistant_response`` calls ``store.session_id_for_message``,
    which raises ``KeyError`` for an unknown message id. ``retry_message`` /
    ``continue_from_message`` / ``regenerate_message`` resolve the message id
    and then ``await`` several times (resolve_for_send / skill substitution /
    chat dictionaries / world info) before reaching this method -- a
    ``close_session`` racing one of those awaits purges
    ``_message_session_index`` for that message, so the id is unknown by the
    time the gate runs. This must be treated exactly like every other
    "session vanished mid-flight" race in this method: swallowed and turned
    into the session-closed result, not an uncaught KeyError."""
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())
    session = _arm_session(store)
    assistant = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content=""
    )

    # Simulate the session closing while a caller (e.g. retry_message) was
    # still awaiting earlier stages of the pipeline: this purges
    # `_message_session_index` for `assistant.id` before the gate runs.
    close_controller_session(controller, session.id)

    resolution = type(
        "Resolution",
        (),
        {
            "ready": True,
            "provider": "llama_cpp",
            "model": "test-model",
            "base_url": "http://127.0.0.1:9099",
            "visible_copy": "",
        },
    )()

    result = await controller._stream_assistant_response(
        route=ConsoleRequestRoute.FRESH,
        resolution=resolution,
        provider_messages=[],
        assistant_message_id=assistant.id,
    )

    assert result.accepted is True
    assert result.visible_copy == "Session closed."


@pytest.mark.asyncio
async def test_agent_finalization_remains_inside_outer_active_stream_ownership():
    class OwnershipController(ConsoleChatController):
        active_during_finalization = None

        async def _finalize_agent_reply(
            self,
            assistant_message_id,
            session_id,
            outcome,
            **kwargs,
        ):
            self.active_during_finalization = (
                self._active_assistant_message_ids.get(session_id),
                self._active_stream_tasks.get(session_id),
                self._stop_requested,
            )
            return await super()._finalize_agent_reply(
                assistant_message_id,
                session_id,
                outcome,
                **kwargs,
            )

    class Bridge:
        def run_reply(self, **_kwargs):
            return "run-active-owner", RunOutcome(
                status=RUN_DONE,
                steps=[],
                final_text="agent reply",
            )

        def record_run_assistant_message(self, _run_id, _message_id):
            return None

    store = ConsoleChatStore()
    controller = OwnershipController(
        store=store,
        provider_gateway=StreamingGateway(),
        agent_bridge=Bridge(),
        agent_runtime_enabled=True,
    )
    _arm_session(store)
    current_task = asyncio.current_task()

    result = await controller.submit_draft("hello")

    assistant = next(
        message
        for message in store.messages_for_session(store.active_session_id)
        if message.role is ConsoleMessageRole.ASSISTANT
    )
    assert result.accepted is True
    assert controller.active_during_finalization == (
        assistant.id,
        current_task,
        False,
    )
    assert controller._active_assistant_message_ids.get(store.active_session_id) is None
    assert controller._active_stream_tasks.get(store.active_session_id) is None
    assert controller._stop_requested is False


@pytest.mark.asyncio
async def test_build_context_snapshot_includes_armed_one_shot_prefill():
    """task-401: an armed prefill must appear in the preview exactly as the
    send would apply it -- trailing assistant turn + explicit indicator --
    and the snapshot read must not consume the one-shot."""
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())
    session = _arm_session(store)
    store.set_session_one_shot_prefill(session.id, "Sure thing:")

    snapshot = await controller.build_context_snapshot(draft="Explain tools")

    assert snapshot.next_send_payload["messages"][-1] == {
        "role": "assistant",
        "content": "Sure thing:",
    }
    assert snapshot.next_send_payload["response_prefill"] == {
        "source": "one-shot",
        "text": "Sure thing:",
        "agent_loop_bypassed": True,
    }
    # Read-only: the snapshot must not consume the armed one-shot.
    assert store.session_one_shot_prefill(session.id) == "Sure thing:"


@pytest.mark.asyncio
async def test_build_context_snapshot_includes_pinned_prefill():
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())
    session = _arm_session(store)
    store.set_session_pinned_prefill(session.id, "Voice:")

    snapshot = await controller.build_context_snapshot(draft="Explain tools")

    assert snapshot.next_send_payload["messages"][-1] == {
        "role": "assistant",
        "content": "Voice:",
    }
    assert snapshot.next_send_payload["response_prefill"]["source"] == "pinned"


@pytest.mark.asyncio
async def test_build_context_snapshot_unchanged_when_no_prefill_armed():
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())
    _arm_session(store)

    snapshot = await controller.build_context_snapshot(draft="Explain tools")

    assert "response_prefill" not in snapshot.next_send_payload
    assert snapshot.next_send_payload["messages"][-1]["role"] == "user"


@pytest.mark.asyncio
async def test_send_trims_history_and_appends_note(monkeypatch):
    # Force a tiny window so a short history trims.
    monkeypatch.setattr(
        console_history_budget, "get_model_token_limit", lambda model, provider: 520
    )
    store = ConsoleChatStore()
    gateway = RecordingStreamingGateway()
    controller = ConsoleChatController(store=store, provider_gateway=gateway)
    controller.update_provider_selection(
        ConsoleProviderSelection(
            provider="llama_cpp",
            explicit_model="test-model",
            configured_model="test-model",
            max_tokens=0,
        )
    )
    session = controller.new_session(
        title="Chat 1", ephemeral=True
    )  # creates + activates
    # Seed an over-budget history before the current turn.
    for i in range(6):
        store.append_message(
            session.id,
            role=ConsoleMessageRole.USER,
            content=f"old user {i} aa bb cc dd",
        )
        store.append_message(
            session.id,
            role=ConsoleMessageRole.ASSISTANT,
            content=f"old asst {i} aa bb cc dd",
        )

    await controller.submit_draft("current question here")

    # The gateway saw a trimmed list (fewer than the full seeded history + turn).
    assert gateway.messages_seen is not None
    assert len(gateway.messages_seen) < 13
    # The latest user turn survived.
    assert any(
        m.get("role") == "user" and "current question here" in str(m.get("content", ""))
        for m in gateway.messages_seen
    )
    # A display-only SYSTEM trim note was appended to the transcript.
    rows = store.messages_for_session(session.id)
    assert any(
        r.role == ConsoleMessageRole.SYSTEM and "trimmed" in r.content.lower()
        for r in rows
    )


@pytest.mark.asyncio
async def test_send_that_fits_does_not_trim_or_note(monkeypatch):
    monkeypatch.setattr(
        console_history_budget, "get_model_token_limit", lambda model, provider: 100000
    )
    store = ConsoleChatStore()
    gateway = RecordingStreamingGateway()
    controller = ConsoleChatController(store=store, provider_gateway=gateway)
    controller.update_provider_selection(
        ConsoleProviderSelection(
            provider="llama_cpp",
            explicit_model="test-model",
            configured_model="test-model",
        )
    )
    session = controller.new_session(title="Chat 1", ephemeral=True)
    store.append_message(
        session.id, role=ConsoleMessageRole.USER, content="one small turn"
    )
    store.append_message(session.id, role=ConsoleMessageRole.ASSISTANT, content="ok")

    await controller.submit_draft("next question")

    assert gateway.messages_seen is not None
    rows = store.messages_for_session(session.id)
    assert not any(
        r.role == ConsoleMessageRole.SYSTEM and "trimmed" in r.content.lower()
        for r in rows
    )


@pytest.mark.asyncio
async def test_trim_budgets_against_resolution_model_not_controller_state(monkeypatch):
    # Selection Race (Qodo review): the trim must budget against the model
    # captured in `resolution` -- the one the dispatch below actually sends --
    # not the controller's mutable self.model, which a provider/model switch
    # racing the pre-dispatch awaits could have changed. Give `resolution` a
    # tiny-window model and the controller a huge-window model; the trim must
    # fire on the small window, proving it reads resolution.*, not self.*.
    def _limit(model, provider):
        return 520 if model == "small-window" else 1_000_000

    monkeypatch.setattr(console_history_budget, "get_model_token_limit", _limit)
    store = ConsoleChatStore()
    gateway = RecordingStreamingGateway()
    controller = ConsoleChatController(store=store, provider_gateway=gateway)
    # Controller's mutable state points at a huge-window model...
    controller.update_provider_selection(
        ConsoleProviderSelection(
            provider="openai",
            explicit_model="huge-window",
            configured_model="huge-window",
            max_tokens=0,
        )
    )
    session = _arm_session(store)
    assistant = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content=""
    )
    provider_messages = []
    for i in range(6):
        provider_messages.append(
            {"role": "user", "content": f"old user {i} aa bb cc dd"}
        )
        provider_messages.append(
            {"role": "assistant", "content": f"old asst {i} aa bb cc dd"}
        )
    provider_messages.append({"role": "user", "content": "current question here"})

    # ...but the captured resolution (what actually dispatches) is the tiny model.
    resolution = SimpleNamespace(
        ready=True,
        provider="llama_cpp",
        base_url="http://127.0.0.1:9099",
        model="small-window",
        max_tokens=0,
        visible_copy="",
        resolved_destination=ConsoleResolvedDestination(
            provider="llama_cpp",
            model="small-window",
            endpoint_identity="http://127.0.0.1:9099",
            egress_class=ConsoleEgressClass.ON_DEVICE,
        ),
    )
    configuration = controller.resolve_turn_configuration_snapshot(session.id)
    authority = await controller._capture_turn_library_authority(
        session.id, configuration
    )
    turn_context = controller._finalize_turn_execution_context(
        configuration, authority, resolution
    )

    await controller._stream_assistant_response(
        resolution=resolution,
        provider_messages=provider_messages,
        assistant_message_id=assistant.id,
        turn_context=turn_context,
    )

    # Budgeted against the 520-token resolution window (not the 1M self.model),
    # so the 13-message history collapsed to just the current turn.
    assert gateway.messages_seen is not None
    assert len(gateway.messages_seen) < 13
    assert gateway.messages_seen[-1]["content"] == "current question here"


# -- TASK-631: the kill switch must cover EVERY tool call the hook sees ----


@pytest.mark.unit
def test_kill_switch_refuses_unclaimed_tool_calls_at_the_review_hook():
    """The kill switch must refuse every call, including unclaimed names.

    Its label promises "block tool calls in chat" -- all of them. MCP
    composition is skipped and `BuiltinToolGate.check` refuses when the
    switch is on, but a name NEITHER provider claims (a skill,
    `spawn_subagent`, `find_tools`, `load_tools`) passed through the review
    hook unreviewed and dispatched normally: flipping the switch to stop all
    tool calls left four tool families running. A false sense of security in
    a security-relevant control.

    The hook is the one place every parsed call passes, and the runtime
    turns any non-"proceed" verdict into the call's result without
    dispatching it -- so enforcing here covers the unclaimed families with
    no new plumbing.
    """
    from types import SimpleNamespace

    from tldw_chatbook.Agents.agent_models import ToolCall
    from tldw_chatbook.Chat.console_chat_controller import (
        KILL_SWITCH_REFUSAL,
        build_tool_review_hook,
    )

    class _Gate:
        def begin_turn(self, run_id):
            pass

        def resolve(self, tool):
            return SimpleNamespace(state="ask", risk_floored=False)

        def stamp(self, run_id, name, decision):
            pass

        def is_session_approved(self, name):
            return False

        def options_for(self, tool):
            return ("approve_once", "approve_session", "deny")

    class _Provider:
        def tool_for(self, name):
            return None  # claims nothing

    prompted = []

    def request_approvals(pending):
        prompted.append(pending)
        return {}

    hook = build_tool_review_hook(
        _Gate(),
        _Provider(),
        None,
        request_approvals,
        workspace_id=None,
        kill_switch=lambda: True,
    )
    verdicts = hook(
        [
            ToolCall(name="spawn_subagent", args={"task": "x"}, call_id="c1"),
            ToolCall(name="skill__notes__summarize", args={}, call_id="c2"),
            ToolCall(name="find_tools", args={"query": "q"}),
        ],
        RUN,
    )

    assert not prompted, "the kill switch must refuse, not prompt"
    assert verdicts.get("c1") == KILL_SWITCH_REFUSAL
    assert verdicts.get("c2") == KILL_SWITCH_REFUSAL
    assert verdicts.get("find_tools") == KILL_SWITCH_REFUSAL, (
        "an id-less call must be refused by name, or the fence path "
        f"escapes the switch: {verdicts}"
    )


@pytest.mark.unit
def test_kill_switch_off_changes_nothing():
    """With the switch off (or absent) the hook behaves exactly as before."""
    from types import SimpleNamespace

    from tldw_chatbook.Agents.agent_models import ToolCall
    from tldw_chatbook.Chat.console_chat_controller import build_tool_review_hook

    class _Gate:
        def begin_turn(self, run_id):
            pass

        def resolve(self, tool):
            return SimpleNamespace(state="ask", risk_floored=False)

        def stamp(self, run_id, name, decision):
            pass

        def is_session_approved(self, name):
            return False

        def options_for(self, tool):
            return ("approve_once", "approve_session", "deny")

    class _Provider:
        def tool_for(self, name):
            return SimpleNamespace(name=name)

    def request_approvals(pending):
        return {row.call_id: "approve_once" for row in pending}

    for switch in (None, lambda: False):
        hook = build_tool_review_hook(
            _Gate(),
            _Provider(),
            None,
            request_approvals,
            workspace_id=None,
            kill_switch=switch,
        )
        verdicts = hook(
            [ToolCall(name="read_file", args={"path": "a"}, call_id="c1")], RUN
        )
        assert (
            normalize_tool_review(verdicts.get("c1", "proceed")).verdict == "proceed"
        ), (switch, verdicts)


@pytest.mark.unit
def test_unclaimed_names_pass_through_the_hook_unreviewed_switch_off():
    """Pin the documented pass-through contract (TASK-294, P5 minor).

    `build_tool_review_hook`'s docstring states a name neither provider
    claims (a skill, `spawn_subagent`, `find_tools`, `load_tools`) passes
    through unreviewed. TASK-631's test proves those names are REFUSED with
    the kill switch on; nothing pinned the switch-OFF half -- no prompt, no
    verdict entry, so the runtime dispatches them normally. If routing ever
    started claiming these names by accident, gated prompts would appear
    for internal plumbing calls; if it started refusing them, agent spawn
    and tool discovery would silently break.
    """
    from types import SimpleNamespace

    from tldw_chatbook.Agents.agent_models import ToolCall
    from tldw_chatbook.Chat.console_chat_controller import build_tool_review_hook

    class _Gate:
        def begin_turn(self, run_id):
            pass

        def resolve(self, tool):
            return SimpleNamespace(state="ask", risk_floored=False)

        def stamp(self, run_id, name, decision):
            pass

        def is_session_approved(self, name):
            return False

        def options_for(self, tool):
            return ("approve_once", "approve_session", "deny")

    class _Provider:
        def tool_for(self, name):
            return None  # claims nothing

    prompted: list = []

    def request_approvals(pending):
        prompted.append(pending)
        return {}

    hook = build_tool_review_hook(_Gate(), _Provider(), None, request_approvals)
    verdicts = hook(
        [
            ToolCall(name="spawn_subagent", args={"task": "x"}, call_id="c1"),
            ToolCall(name="find_tools", args={"query": "q"}, call_id="c2"),
            ToolCall(name="load_tools", args={"names": []}, call_id="c3"),
            ToolCall(name="skill__notes__summarize", args={}, call_id="c4"),
        ],
        RUN,
    )

    assert not prompted, "unclaimed names must not be offered a card"
    assert {
        key: normalize_tool_review(value).verdict for key, value in verdicts.items()
    } == {}, f"unclaimed names must pass through unreviewed, got: {verdicts}"


class UsageEmittingGateway(StreamingGateway):
    """Mirrors the real gateway's usage seam.

    One ``stream_chat`` invocation is one provider CALL: payloads recorded
    during the stream key-merge into the in-flight slot, and the call is
    closed out in a ``finally`` -- exactly what
    ``ConsoleProviderGateway.stream_chat`` does. Successive calls consume
    successive entries of ``payloads_per_call`` so an agent turn's N calls
    can be exercised.
    """

    payloads_per_call = ({"prompt_tokens": 100, "completion_tokens": 20},)

    def __init__(self):
        self.calls = 0

    async def stream_chat(self, resolution, messages, **kwargs):
        signals = kwargs.get("signals")
        index = self.calls
        self.calls += 1
        try:
            for chunk in ("hel", "lo"):
                yield chunk
            if signals is not None and index < len(self.payloads_per_call):
                payload = self.payloads_per_call[index]
                # A payload may itself arrive split across chunks (Anthropic).
                for fragment in payload if isinstance(payload, tuple) else (payload,):
                    signals.record_usage_payload(fragment)
        finally:
            if signals is not None:
                signals.close_usage_call()


@pytest.mark.asyncio
async def test_completed_message_carries_normalized_usage():
    store = ConsoleChatStore()
    controller = ConsoleChatController(
        store=store, provider_gateway=UsageEmittingGateway()
    )
    session = store.ensure_session(title="Chat 1")

    result = await controller.submit_draft("hi")
    assert result.accepted

    messages = store.messages_for_session(session.id)
    assistant = messages[-1]
    assert assistant.status == "complete"
    assert assistant.usage is not None
    assert assistant.usage.uncached_input == 100
    assert assistant.usage.output == 20
    assert assistant.usage.partial is False
    assert assistant.usage.provider  # attributed from resolution


#
# Final-review F1/F2/F3/F7: usage capture on every terminal path
#
class _UsageRecordingPersistence:
    """Minimal persistence that records the usage_json it is handed."""

    def __init__(self):
        self.created = []
        self.updated = []
        self._counter = 0
        self.console_library_policy_repository = SimpleNamespace(read=self._read_policy)
        self.console_dispatch_repository = self
        self._policy_snapshot = None
        self._checkpoint = None
        # 7970fbcada: a saved chat's prompt mix-in attempt is recorded through
        # its persistence owner (which must expose a db) before provider entry.
        self.db = SimpleNamespace(is_memory_db=True)
        self.mixin_attempts = []

    def save_conversation_mixin_attempt(self, conversation_id, *, batch, **_kwargs):
        self.mixin_attempts.append((conversation_id, batch))

    def _read_policy(self, conversation_id):
        del conversation_id
        return SimpleNamespace(durable_policy=object(), snapshot=self._policy_snapshot)

    def _cas_state(self, transition):
        checkpoint = self._checkpoint
        if checkpoint is None:
            return ConsoleDispatchWriteResult(
                ConsoleDispatchResultStatus.NOT_FOUND, None, None, None
            )
        checkpoint = replace(
            checkpoint,
            state=transition.new_state,
            checkpoint_revision=checkpoint.checkpoint_revision + 1,
            assistant_message_version=checkpoint.assistant_message_version + 1,
            attempt_id=transition.new_attempt_id,
        )
        self._checkpoint = checkpoint
        return ConsoleDispatchWriteResult(
            ConsoleDispatchResultStatus.COMMITTED,
            checkpoint,
            checkpoint.assistant_message_version,
            "fake-payload-hash",
        )

    cas_state = _cas_state

    def settle_with_assistant(self, settlement):
        checkpoint = self._checkpoint
        if checkpoint is None:
            return ConsoleDispatchWriteResult(
                ConsoleDispatchResultStatus.NOT_FOUND, None, None, None
            )
        self.updated.append(
            {
                "message_id": settlement.assistant_message_id,
                "content": settlement.content,
                "usage_json": settlement.usage_json,
            }
        )
        self._checkpoint = None
        return ConsoleDispatchWriteResult(
            ConsoleDispatchResultStatus.COMMITTED,
            None,
            checkpoint.assistant_message_version + 1,
            "fake-terminal-hash",
        )

    def create_conversation(self, **kwargs):
        return "conv-usage"

    def commit_durable_turn(self, *, acceptance, policy_candidate, conversation_kwargs):
        """Model atomic acceptance while retaining usage-write observations."""
        del conversation_kwargs
        self._policy_snapshot = ConsoleLibraryPolicySnapshot(
            auto_retrieve=policy_candidate.auto_retrieve,
            assistant_access=policy_candidate.assistant_access,
            policy_revision=1,
            source="durable",
        )
        self.created.extend(
            (
                {
                    "conversation_id": acceptance.conversation_id,
                    "sender": "user",
                    "content": acceptance.user_content,
                    "message_id": acceptance.user_message_id,
                },
                {
                    "conversation_id": acceptance.conversation_id,
                    "sender": "assistant",
                    "content": "",
                    "message_id": acceptance.assistant_message_id,
                },
            )
        )
        checkpoint = ConsoleDispatchCheckpoint(
            assistant_message_id=acceptance.assistant_message_id,
            user_message_id=acceptance.user_message_id,
            conversation_id=acceptance.conversation_id,
            preparation_id=acceptance.preparation_id,
            attempt_id=acceptance.attempt_id,
            state=ConsoleDispatchCheckpointState.ACCEPTED,
            checkpoint_revision=1,
            user_message_version=1,
            assistant_message_version=1,
            origin=acceptance.origin,
            queue_entry_id=acceptance.queue_entry_id,
            frozen_authority=acceptance.frozen_authority,
            resolved_destination=acceptance.resolved_destination,
            reconstructability=acceptance.reconstructability,
        )
        self._checkpoint = checkpoint
        return checkpoint

    def create_message(self, **kwargs):
        self.created.append(kwargs)
        self._counter += 1
        return f"msg-{self._counter}"

    def update_message_content(self, **kwargs):
        self.updated.append(kwargs)
        return True

    def usage_values(self):
        return [
            kwargs.get("usage_json")
            for kwargs in (*self.created, *self.updated)
            if kwargs.get("usage_json") is not None
        ]


class _GatewayDrivingBridge:
    """Stub agent bridge that dispatches through the gateway exactly as the
    real ``ConsoleAgentBridge`` does.

    The load-bearing detail is `console_agent_bridge.py`'s own seam: it adds
    ``signals=`` to the gateway call ONLY when ``provider_stream_signals`` is
    non-None. The controller used to forward ``None`` on this (default!)
    path, so nothing was ever captured for the agent runtime -- finding F1.
    """

    def __init__(self, gateway, store, *, calls_per_turn=1):
        self._gateway = gateway
        self._store = store
        self._calls_per_turn = calls_per_turn
        self.signals_seen = "never-called"

    def run_reply(self, **kwargs):
        self.signals_seen = kwargs.get("provider_stream_signals")
        stream_kwargs = {}
        if self.signals_seen is not None:
            stream_kwargs["signals"] = self.signals_seen
        assistant_message_id = kwargs["assistant_message_id"]

        async def _drain():
            text = ""
            for _ in range(self._calls_per_turn):
                async for chunk in self._gateway.stream_chat(
                    kwargs["resolution"], kwargs["agent_messages"], **stream_kwargs
                ):
                    self._store.append_stream_chunk(assistant_message_id, chunk)
                    text += chunk
            return text

        final_text = asyncio.run(_drain())
        return "run-usage", RunOutcome(status=RUN_DONE, steps=[], final_text=final_text)


@pytest.mark.asyncio
async def test_agent_path_attaches_and_persists_usage():
    """F1 regression: the DEFAULT send path (agent runtime on, bridge wired)
    captured NOTHING because the controller only built stream signals for
    citation repair. Every real send took this path.
    """
    persistence = _UsageRecordingPersistence()
    store = ConsoleChatStore(persistence=persistence)
    gateway = UsageEmittingGateway()
    controller = ConsoleChatController(
        store=store, provider_gateway=gateway, agent_runtime_enabled=True
    )
    bridge = _GatewayDrivingBridge(gateway, store)
    controller._agent_bridge = bridge
    session = _arm_session(store)

    result = await controller.submit_draft("hi")
    assert result.accepted

    assert bridge.signals_seen not in (None, "never-called"), (
        "the agent bridge must receive a real signals object, not None"
    )
    assistant = store.messages_for_session(session.id)[-1]
    assert assistant.status == "complete"
    assert assistant.usage is not None
    assert assistant.usage.uncached_input == 100
    assert assistant.usage.output == 20
    assert assistant.usage.partial is False
    assert any('"uncached_input": 100' in value for value in persistence.usage_values())


@pytest.mark.asyncio
async def test_agent_turn_sums_usage_across_provider_calls():
    """F2 regression at the turn level: an agent turn makes N provider calls.
    Raw-payload key-merging made call 2's 900 prompt_tokens sit next to call
    1's stale cached_tokens=4096 -> uncached_input 0 and a phantom cache read.
    Correct: normalize per call, then SUM the disjoint buckets.
    """

    class TwoCallGateway(UsageEmittingGateway):
        payloads_per_call = (
            {
                "prompt_tokens": 5000,
                "completion_tokens": 10,
                "prompt_tokens_details": {"cached_tokens": 4096},
            },
            {"prompt_tokens": 900, "completion_tokens": 30},
        )

    store = ConsoleChatStore()
    gateway = TwoCallGateway()
    controller = ConsoleChatController(
        store=store, provider_gateway=gateway, agent_runtime_enabled=True
    )
    controller._agent_bridge = _GatewayDrivingBridge(gateway, store, calls_per_turn=2)
    session = _arm_session(store)

    assert (await controller.submit_draft("hi")).accepted

    usage = store.messages_for_session(session.id)[-1].usage
    assert usage is not None
    assert usage.uncached_input == 1804  # (5000-4096) + 900
    assert usage.cache_read == 4096  # call 1 only -- never re-billed for call 2
    assert usage.output == 40


@pytest.mark.asyncio
async def test_stopped_stream_persists_partial_input_usage():
    """F3 regression: ``stop_active_run`` finalizes the message BEFORE the
    cancelled task attaches usage, and the second ``_mark_stream_stopped``
    takes the read-back branch -- so nothing ever persisted the tokens the
    provider had already billed. Anthropic-shaped: the input side arrives at
    ``message_start``, long before any output tokens exist.
    """

    class StalledAnthropicGateway(StreamingGateway):
        def __init__(self):
            self.started = asyncio.Event()
            self.never_release = asyncio.Event()

        async def stream_chat(self, resolution, messages, **kwargs):
            signals = kwargs.get("signals")
            try:
                if signals is not None:
                    signals.record_usage_payload(
                        {"input_tokens": 3571, "cache_read_input_tokens": 6656}
                    )
                self.started.set()
                yield "partial"
                await self.never_release.wait()
                yield "ignored"
            finally:
                if signals is not None:
                    signals.close_usage_call()

    persistence = _UsageRecordingPersistence()
    store = ConsoleChatStore(persistence=persistence)
    gateway = StalledAnthropicGateway()
    controller = ConsoleChatController(store=store, provider_gateway=gateway)

    task = asyncio.create_task(controller.submit_draft("hello"))
    await until_provider_starts(gateway.started, task)
    await asyncio.sleep(0)

    assert controller.stop_active_run() is True
    result = await task
    assert result.accepted

    stopped = [
        message
        for message in store.messages_for_session(store.active_session_id)
        if message.role is ConsoleMessageRole.ASSISTANT
    ][-1]
    assert stopped.status == "stopped"
    assert stopped.usage is not None
    assert stopped.usage.uncached_input == 3571
    assert stopped.usage.cache_read == 6656
    assert stopped.usage.partial is True

    persisted = persistence.usage_values()
    assert persisted, "the stopped turn's usage never reached persistence"
    assert '"uncached_input": 3571' in persisted[-1]
    assert '"partial": true' in persisted[-1]


class _RaisingOnUsageWritePersistence(_UsageRecordingPersistence):
    """Like ``_UsageRecordingPersistence``, but its content update raises
    once the write actually carries a ``usage_json`` payload -- simulating
    a SQLite/persistence exception during the stop-path's usage-only
    terminal flush."""

    def update_message_content(self, **kwargs):
        if kwargs.get("usage_json") is not None:
            raise RuntimeError("simulated persistence failure during usage flush")
        return super().update_message_content(**kwargs)


@pytest.mark.asyncio
async def test_stop_path_usage_attach_survives_a_persistence_exception():
    """Qodo round (Finding 1): ``_attach_stream_usage`` is documented "must
    never fail a send", but it used to only catch ``KeyError`` around
    ``store.set_message_usage``. Since that call now persists immediately
    for an already-terminal message (the stop-path flush, F3), ANY
    exception the persistence layer raises during that flush -- not just a
    missing message -- must not escape into stop/cancel control flow. A
    persistence adapter whose ``update_message_content`` raises
    ``RuntimeError`` specifically on the usage-carrying write proves the
    broadened ``except Exception`` swallows it and the stop outcome (status,
    content) is unaffected.
    """

    class StalledAnthropicGateway(StreamingGateway):
        def __init__(self):
            self.started = asyncio.Event()
            self.never_release = asyncio.Event()

        async def stream_chat(self, resolution, messages, **kwargs):
            signals = kwargs.get("signals")
            try:
                if signals is not None:
                    signals.record_usage_payload(
                        {"input_tokens": 3571, "cache_read_input_tokens": 6656}
                    )
                self.started.set()
                yield "partial"
                await self.never_release.wait()
                yield "ignored"
            finally:
                if signals is not None:
                    signals.close_usage_call()

    persistence = _RaisingOnUsageWritePersistence()
    store = ConsoleChatStore(persistence=persistence)
    gateway = StalledAnthropicGateway()
    controller = ConsoleChatController(store=store, provider_gateway=gateway)

    task = asyncio.create_task(controller.submit_draft("hello"))
    await until_provider_starts(gateway.started, task)
    await asyncio.sleep(0)

    assert controller.stop_active_run() is True
    # Must not raise: the RuntimeError from the persistence layer's usage
    # write must be swallowed inside `_attach_stream_usage`, not propagate
    # out through the stream task.
    result = await task
    assert result.accepted

    stopped = [
        message
        for message in store.messages_for_session(store.active_session_id)
        if message.role is ConsoleMessageRole.ASSISTANT
    ][-1]
    assert stopped.status == "stopped"
    assert stopped.content == "partial"
    # The in-memory attach still happened (the send itself never failed) --
    # only the DURABLE write behind it raised and was swallowed.
    assert stopped.usage is not None
    assert stopped.usage.uncached_input == 3571


@pytest.mark.asyncio
async def test_billed_turn_without_visible_content_still_records_usage():
    """F7 (decided): a turn that reported usage but emitted no content -- a
    refusal, or a stream that ended after the usage chunk -- cost real money.
    The spec's "total = money actually spent" beats "failed sends produce no
    usage row", which is about transport failures where nothing was billed.
    """

    class ContentlessBilledGateway(StreamingGateway):
        async def stream_chat(self, resolution, messages, **kwargs):
            signals = kwargs.get("signals")
            try:
                if signals is not None:
                    signals.record_usage_payload(
                        {"prompt_tokens": 812, "completion_tokens": 0}
                    )
                return
                yield  # pragma: no cover -- makes this an async generator
            finally:
                if signals is not None:
                    signals.close_usage_call()

    persistence = _UsageRecordingPersistence()
    store = ConsoleChatStore(persistence=persistence)
    controller = ConsoleChatController(
        store=store, provider_gateway=ContentlessBilledGateway()
    )
    session = store.ensure_session(title="Chat 1")

    assert (await controller.submit_draft("hi")).accepted

    assistant = store.messages_for_session(session.id)[-1]
    assert assistant.status == "failed"
    assert assistant.usage is not None
    assert assistant.usage.uncached_input == 812
    assert assistant.usage.partial is True

    # Durable acceptance creates the intentionally empty assistant owner row;
    # terminal usage is then written onto that exact row even without content.
    assert any('"uncached_input": 812' in value for value in persistence.usage_values())
    assert [entry["sender"] for entry in persistence.created] == [
        "user",
        "assistant",
    ]


# --- Cost-ticker PR3: payload-fingerprint baseline + cache TTL --------------


@pytest.mark.asyncio
async def test_dispatch_records_fingerprint_baseline_and_cache_snapshot():
    class CacheUsageGateway(StreamingGateway):
        async def resolve_for_send(self, selection):
            resolution = await super().resolve_for_send(selection)
            resolution.provider = "anthropic"
            resolution.prompt_caching = True
            return resolution

        async def stream_chat(self, resolution, messages, **kwargs):
            signals = kwargs.get("signals")
            yield "hi"
            if signals is not None:
                signals.record_usage_payload(
                    {
                        "input_tokens": 10,
                        "output_tokens": 2,
                        "cache_creation_input_tokens": 900,
                    }
                )

    store = ConsoleChatStore()
    # Fix round 1, Finding 1: the baseline now comes from the DISPATCHED
    # resolution ("anthropic"/"test-model"), not from `self.provider`/
    # `self.model` -- so those must be pre-set to match here (mirroring
    # ordinary, non-racing usage, where the selection handed to
    # `resolve_for_send` is built from these same fields and so already
    # agrees with what comes back). `compute_current_fingerprint` reads
    # `self.provider`/`self.model` directly; the dedicated race test below
    # (`test_baseline_uses_dispatched_resolution_not_racing_controller_
    # fields`) covers the case where they deliberately diverge.
    controller = ConsoleChatController(
        store=store,
        provider_gateway=CacheUsageGateway(),
        provider="anthropic",
        model="test-model",
    )
    session = store.ensure_session(title="Chat 1")
    assert controller.payload_fingerprint_baseline(session.id) is None

    result = await controller.submit_draft("hello")
    assert result.accepted

    baseline = controller.payload_fingerprint_baseline(session.id)
    assert baseline is not None
    warm_until, had_activity = controller.cache_ttl_snapshot(session.id)
    assert had_activity is True
    assert warm_until is not None  # monotonic deadline stamped

    current = controller.compute_current_fingerprint(session.id)
    from tldw_chatbook.Chat.console_cost_tracker import fingerprint_break_reason

    assert fingerprint_break_reason(baseline, current) is None


@pytest.mark.asyncio
async def test_baseline_uses_dispatched_resolution_not_racing_controller_fields():
    """Fix round 1, Finding 1 (Critical): the baseline's provider/model must
    come from the RESOLUTION actually being dispatched, not
    `self.provider`/`self.model` -- those are controller-wide mutable
    fields shared across every fleet session, so a provider/model switch
    racing the awaits between `resolve_for_send` and the dispatch choke
    point (e.g. a DIFFERENT session's send flipping them in between) must
    not leak into THIS call's recorded baseline.
    """
    from tldw_chatbook.Chat.console_cost_tracker import fingerprint_payload

    class RacingProviderGateway(StreamingGateway):
        async def resolve_for_send(self, selection):
            resolution = await super().resolve_for_send(selection)
            # The pair this call is ACTUALLY dispatching.
            resolution.provider = "anthropic"
            resolution.model = "claude-real-dispatched-model"
            return resolution

    store = ConsoleChatStore()
    controller = ConsoleChatController(
        store=store, provider_gateway=RacingProviderGateway()
    )
    session = store.ensure_session(title="Chat 1")

    original_resolve = controller.provider_gateway.resolve_for_send

    async def _racing_resolve(selection):
        resolution = await original_resolve(selection)
        # Simulate the race: something (another fleet session's own send)
        # flips the controller-wide mutable fields between resolve_for_send
        # returning and the dispatch choke point recording the baseline.
        controller.provider = "llama_cpp"
        controller.model = "wrong-racing-model"
        return resolution

    controller.provider_gateway.resolve_for_send = _racing_resolve

    result = await controller.submit_draft("hello")
    assert result.accepted

    baseline = controller.payload_fingerprint_baseline(session.id)
    assert baseline is not None

    dispatched_provider_model = fingerprint_payload(
        "anthropic", "claude-real-dispatched-model", []
    ).provider_model
    racing_provider_model = fingerprint_payload(
        "llama_cpp", "wrong-racing-model", []
    ).provider_model
    assert baseline.provider_model == dispatched_provider_model
    assert baseline.provider_model != racing_provider_model


@pytest.mark.asyncio
async def test_baseline_ignores_dispatch_time_substitution_and_stays_comparable():
    """Fix round 1, Finding 2 (Important, corrected design): the record site
    must fingerprint the SAME raw store view `compute_current_fingerprint`
    reads (a fresh `_provider_messages_for_session` call), not the
    `provider_messages` parameter in scope at the dispatch choke point.
    Every caller has already run its own per-send transforms (skill
    substitution here; chat-dictionary/world-info/RAG folding are the same
    shape) on that parameter before passing it in, so fingerprinting the
    parameter directly would compare a transformed payload against
    `compute_current_fingerprint`'s untransformed one and falsely report
    "earlier history changed" immediately after a completely ordinary send.
    """
    from tldw_chatbook.Chat.console_cost_tracker import fingerprint_break_reason

    store = ConsoleChatStore()
    # provider="llama_cpp" matches StreamingGateway's default resolution
    # already; model must be pre-set to match its "test-model" too (Finding
    # 1: the baseline reads the resolution's model, `compute_current_
    # fingerprint` reads `self.model` -- see the sibling test above for the
    # dedicated race case).
    controller = ConsoleChatController(
        store=store, provider_gateway=StreamingGateway(), model="test-model"
    )
    session = store.ensure_session(title="Chat 1")

    async def _substitute_final_turn(provider_messages, _turn_context, **_kwargs):
        # Stand-in for skill/chat-dictionary/world-info substitution: the
        # ephemeral payload for this turn differs from what the store
        # actually holds (the raw text the user typed is what's persisted).
        transformed = [dict(row) for row in provider_messages]
        for row in reversed(transformed):
            if row.get("role") == "user":
                row["content"] = "SUBSTITUTED CONTENT -- not what the user typed"
                break
        return transformed, None, (), (), ""

    controller._apply_skill_substitution = _substitute_final_turn

    result = await controller.submit_draft("hello")
    assert result.accepted

    baseline = controller.payload_fingerprint_baseline(session.id)
    assert baseline is not None
    current = controller.compute_current_fingerprint(session.id)
    # No break immediately after an ordinary send -- the substitution never
    # touched the store, so both sides read the same raw view.
    assert fingerprint_break_reason(baseline, current) is None


# ---------------------------------------------------------------------------
# Prompt-history recording (TASK-1364)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_accepted_send_records_cleaned_draft_to_prompt_history(tmp_path):
    """AC4: an accepted send lands in the shared JSONL history exactly once."""
    from tldw_chatbook.Chat.prompt_history import PromptHistory

    history_path = tmp_path / "prompt_history.jsonl"
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())
    controller.prompt_history = PromptHistory(history_path)

    result = await controller.submit_draft("record this prompt")
    assert result.accepted
    assert controller.prompt_history.size == 1
    entry = await controller.prompt_history.get_entry(-1)
    assert entry["input"] == "record this prompt"

    # Persisted as JSONL (one object per line, real timestamp).
    lines = history_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    persisted = json.loads(lines[0])
    assert persisted["input"] == "record this prompt"
    assert persisted["timestamp"] > 0


@pytest.mark.asyncio
async def test_blocked_send_records_nothing_to_prompt_history(tmp_path):
    """Refused/blocked sends never reach the history (validation failures)."""
    from tldw_chatbook.Chat.prompt_history import PromptHistory

    history_path = tmp_path / "prompt_history.jsonl"
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=BlockedGateway())
    controller.prompt_history = PromptHistory(history_path)

    result = await controller.submit_draft("blocked prompt")
    assert not result.accepted
    assert controller.prompt_history.size == 0
    assert not history_path.exists()


@pytest.mark.asyncio
async def test_empty_and_whitespace_drafts_record_nothing(tmp_path):
    """Attachment-only (empty cleaned draft) sends skip recording."""
    from tldw_chatbook.Chat.prompt_history import PromptHistory

    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())
    controller.prompt_history = PromptHistory(tmp_path / "prompt_history.jsonl")

    await controller._record_prompt_history("")
    await controller._record_prompt_history("   \n  ")
    assert controller.prompt_history.size == 0


@pytest.mark.asyncio
async def test_submit_without_prompt_history_configured_is_a_noop():
    """Controllers with no history wired (tests, embedders) send as before."""
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())
    assert controller.prompt_history is None
    result = await controller.submit_draft("hello")
    assert result.accepted


# -- task-1337: per-run Library/RAG provider factory seam --


class _AllowedLibraryCoordinator:
    def register_holder(self, *_args, **_kwargs):
        return None

    def unregister_holder(self, *_args, **_kwargs):
        return None

    async def capture_for_execution(self, _session_id):
        return ConsoleLibraryPolicySnapshot(
            auto_retrieve=ConsoleAutoRetrieve.NEVER,
            assistant_access=ConsoleAssistantLibraryAccess.ALLOWED,
            policy_revision=1,
            source="durable",
        )


class _ControllerLibraryService:
    def invoke(self, _name, _arguments):
        return {"items": [], "total": 0}


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_run_agent_reply_threads_library_provider_from_factory():
    """The controller resolves the injected `library_provider_factory` exactly
    once per run, on the main loop, and hands the resulting provider to the
    bridge's run_reply alongside the other per-run providers."""
    store = ConsoleChatStore()
    store.library_policy_coordinator = _AllowedLibraryCoordinator()
    gateway = RecordingStreamingGateway()
    from tldw_chatbook.Agents.library_tool_provider import LibraryToolProvider

    provider = LibraryToolProvider(_ControllerLibraryService())
    factory_calls = []

    def factory(context):
        factory_calls.append(context)
        return provider

    controller = ConsoleChatController(
        store=store,
        provider_gateway=gateway,
        agent_runtime_enabled=True,
        library_provider_factory=factory,
    )
    bridge_calls = []

    def run_reply(**kwargs):
        bridge_calls.append(kwargs)
        return "run-test", RunOutcome(status=RUN_DONE, steps=[], final_text="ok")

    controller._agent_bridge = SimpleNamespace(run_reply=run_reply)
    _arm_session(store)

    await controller.submit_draft("hello")

    assert len(factory_calls) == 1
    assert len(bridge_calls) == 1
    assert bridge_calls[0]["library_provider"] is provider
    assert provider.authenticates_builtin_authority(
        bridge_calls[0]["library_authority"]
    )


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_run_agent_reply_threads_exact_admitted_trace_request_to_bridge():
    store = ConsoleChatStore()
    gateway = StreamingGateway()
    bridge_calls = []

    def run_reply(**kwargs):
        bridge_calls.append(kwargs)
        return "run-test", RunOutcome(status=RUN_DONE, steps=[], final_text="ok")

    controller = ConsoleChatController(
        store=store,
        provider_gateway=gateway,
        agent_runtime_enabled=True,
        agent_bridge=SimpleNamespace(run_reply=run_reply),
    )
    session = _arm_session(store)
    store.append_message(session.id, role=ConsoleMessageRole.USER, content="hello")
    assistant = store.append_message(
        session.id,
        role=ConsoleMessageRole.ASSISTANT,
        content="",
    )
    configuration = controller.resolve_turn_configuration_snapshot(session.id)
    (
        resolution,
        turn_context,
    ) = await controller._capture_and_resolve_turn_execution_context(
        session.id,
        configuration,
    )
    assert turn_context is not None
    policy = FrozenTracePolicy(
        policy_id=new_opaque_id(),
        credential_filter_version="credentials-v1",
        pii_redaction_enabled=False,
        pii_ruleset_revision_id=None,
    )
    trace_request = build_console_request(
        [{"role": "user", "content": "hello"}],
        message_provenance=(
            ProviderArtifactTraceProvenance(
                TraceProvenanceSource.ACTIVE_REQUEST,
                policy,
            ),
        ),
        memory_provenance=(),
        mandatory_provenance=(),
        tool_provenance=(),
        capture_policy=policy,
        capture_mode=ConsoleTraceCaptureMode.CAPTURE_ON,
    )

    await controller._run_agent_reply(
        resolution=resolution,
        provider_messages=[{"role": "user", "content": "hello"}],
        assistant_message_id=assistant.id,
        prepare_retry=False,
        variant_mode=False,
        turn_context=turn_context,
        capture_mode_override=ConsoleTraceCaptureMode.CAPTURE_ON,
        trace_request=trace_request,
    )

    assert len(bridge_calls) == 1
    assert bridge_calls[0]["capture_mode"] is ConsoleTraceCaptureMode.CAPTURE_ON
    assert bridge_calls[0]["trace_request"] is trace_request


async def _remote_session_run_fixture(monkeypatch, run_reply):
    """Controller, assistant row and turn context for run-key/close tests."""
    store = ConsoleChatStore()
    controller = ConsoleChatController(
        store=store,
        provider_gateway=StreamingGateway(),
        agent_runtime_enabled=True,
        agent_bridge=SimpleNamespace(run_reply=run_reply),
    )
    session = _arm_session(store)
    store.append_message(session.id, role=ConsoleMessageRole.USER, content="hello")
    assistant = store.append_message(
        session.id,
        role=ConsoleMessageRole.ASSISTANT,
        content="",
    )
    configuration = controller.resolve_turn_configuration_snapshot(session.id)
    (
        resolution,
        turn_context,
    ) = await controller._capture_and_resolve_turn_execution_context(
        session.id,
        configuration,
    )
    assert turn_context is not None
    closed: list[str] = []
    monkeypatch.setattr(
        "tldw_chatbook.Tools.remote_session_registry.close_remote_sessions",
        closed.append,
    )
    composed_keys: list[str | None] = []
    real_capture = controller_module.capture_run_admitted_workspace_roots

    def spy_capture(**kwargs):
        composed_keys.append(kwargs.get("remote_session_key"))
        return real_capture(**kwargs)

    monkeypatch.setattr(
        controller_module, "capture_run_admitted_workspace_roots", spy_capture
    )
    return SimpleNamespace(
        controller=controller,
        assistant=assistant,
        resolution=resolution,
        turn_context=turn_context,
        closed=closed,
        composed_keys=composed_keys,
    )


async def _run_remote_session_reply(fixture, **overrides):
    kwargs = dict(
        resolution=fixture.resolution,
        provider_messages=[{"role": "user", "content": "hello"}],
        assistant_message_id=fixture.assistant.id,
        prepare_retry=False,
        variant_mode=False,
        turn_context=fixture.turn_context,
    )
    kwargs.update(overrides)
    return await fixture.controller._run_agent_reply(**kwargs)


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["completes", "provider_raises", "cancelled"])
@pytest.mark.bootstrap_profile
async def test_run_agent_reply_closes_the_runs_remote_sessions_at_run_end(
    monkeypatch, ending
):
    """The run key's SSH sessions close however the run ends (finally path)."""

    def run_reply(**kwargs):
        if ending == "provider_raises":
            raise RuntimeError("provider exploded")
        return "run-test", RunOutcome(status=RUN_DONE, steps=[], final_text="ok")

    fixture = await _remote_session_run_fixture(monkeypatch, run_reply)
    if ending == "cancelled":
        # The Stop path: the run task is cancelled before the worker runs.
        async def cancelled(**_kwargs):
            raise asyncio.CancelledError()

        monkeypatch.setattr(
            fixture.controller, "_compose_agent_request_providers", cancelled
        )
        with pytest.raises(asyncio.CancelledError):
            await _run_remote_session_reply(fixture)
    else:
        await _run_remote_session_reply(fixture)

    assert len(fixture.closed) == 1
    assert fixture.closed[0].startswith(f"{fixture.assistant.id}:")
    if ending != "cancelled":
        # The key the run composed its executors with is the key closed.
        assert fixture.composed_keys == fixture.closed


@pytest.mark.asyncio
async def test_rerunning_the_same_assistant_row_gets_a_fresh_session_key(
    monkeypatch,
):
    """R12: regenerate/variant/recovery re-runs never share a session key."""

    def run_reply(**kwargs):
        # A failed run leaves the row re-runnable (a completed one is final).
        raise RuntimeError("provider exploded")

    fixture = await _remote_session_run_fixture(monkeypatch, run_reply)
    await _run_remote_session_reply(fixture)
    await _run_remote_session_reply(fixture, prepare_retry=True)  # the retry

    assert len(fixture.closed) == 2
    assert fixture.closed[0] != fixture.closed[1]
    assert all(key.startswith(f"{fixture.assistant.id}:") for key in fixture.closed)
    assert fixture.composed_keys == fixture.closed


@pytest.mark.asyncio
async def test_run_agent_reply_passes_the_run_key_to_the_remote_instruction_reader(
    monkeypatch,
):
    """The startup AGENTS.md read shares the run's SSH session key."""
    from pathlib import PurePosixPath

    from tldw_chatbook.Tools.remote_root_types import RemoteRoot

    def run_reply(**kwargs):
        return "run-test", RunOutcome(status=RUN_DONE, steps=[], final_text="ok")

    fixture = await _remote_session_run_fixture(monkeypatch, run_reply)
    selection = SimpleNamespace(
        binding=SimpleNamespace(binding_id="b1"),
        root=RemoteRoot(
            alias="b1",
            canonical_locator="ssh://devbox/srv/www",
            root=PurePosixPath("/srv/www"),
            binding_id="b1",
        ),
        locator_fingerprint="f" * 64,
    )
    project_authority = SimpleNamespace(
        workspace_id=(
            fixture.turn_context.provider_selection.workspace_context.active_workspace_id
        ),
        options=(),
        enabled=True,
        working_folder_binding_id="b1",
        working_folder_locator_fingerprint="f" * 64,
        project_instruction_notice_key=None,
        selected=object(),
    )
    monkeypatch.setattr(
        type(fixture.turn_context),
        "project_authority",
        property(lambda _self: project_authority),
    )
    monkeypatch.setattr(
        controller_module,
        "_project_selection_from_snapshot",
        lambda _selected: selection,
    )
    reader_keys: list[str | None] = []

    class _StopAfterRead(Exception):
        pass

    async def spy_reader(project_selection, **kwargs):
        assert project_selection is selection
        reader_keys.append(kwargs.get("session_key"))
        raise _StopAfterRead()

    monkeypatch.setattr(
        fixture.controller,
        "_resolve_remote_project_instruction_startup",
        spy_reader,
    )
    with pytest.raises(_StopAfterRead):
        await _run_remote_session_reply(fixture)

    assert len(reader_keys) == 1
    assert reader_keys[0] is not None
    assert reader_keys == fixture.closed


@pytest.mark.asyncio
@pytest.mark.parametrize("production_boundary", [False, True])
async def test_durable_capture_on_composes_exact_trace_request_through_real_agent_path(
    tmp_path,
    monkeypatch,
    production_boundary,
):
    """The durable production path owns provenance before the agent bridge."""
    from tldw_chatbook.Agents.agent_runtime import FENCE_OPEN
    from tldw_chatbook.Chat.console_trace_final_values import SurfaceDeltaAdmission
    from tldw_chatbook.Chat.console_trace_provenance import (
        SavedRevisionTraceProvenance,
    )
    from tldw_chatbook.Chat.console_trace_repository import (
        ConsoleTraceRepository,
        TraceCallState,
    )
    from tldw_chatbook.Chat.console_trace_service import (
        ConsoleTraceCallBoundary,
        ConsoleTraceService,
        TraceCallIdentity,
    )

    chat_db = CharactersRAGDB(tmp_path / "durable-agent-trace.sqlite", "task12")
    runs_db = AgentRunsDB(tmp_path / "durable-agent-runs.sqlite", client_id="task12")
    repository = ConsoleTraceRepository()
    service = ConsoleTraceService(repository)
    from tldw_chatbook.Chat.console_trace_runtime import ConsoleTraceBoundaryFactory

    production_factory = ConsoleTraceBoundaryFactory(chat_db, repository=repository)
    with chat_db.transaction() as cursor:
        segment = repository.create_segment(cursor)
    owner_holder = []

    routes = []
    provenances = []
    policies = []
    adapter_entries = 0

    def boundary_factory(request, _resolution, route):
        assert route is not None
        provenance = request.provenance
        assert provenance is not None
        assert request.semantic.provenance is not None
        policy = request.semantic.provenance.capture_policy
        if production_boundary:
            boundary = production_factory(request, _resolution, route)
            if not owner_holder:
                owner_holder.append(
                    SimpleNamespace(owner_id=boundary.identity.owner_id)
                )
            routes.append(route)
            provenances.append(provenance)
            policies.append(policy)
            return boundary
        preparation_identity = new_opaque_id()
        with chat_db.transaction() as cursor:
            if not owner_holder:
                saved_revision = next(
                    descriptor
                    for descriptor in provenance.messages_payload
                    if isinstance(descriptor, SavedRevisionTraceProvenance)
                )
                owner_row = cursor.execute(
                    """SELECT m.conversation_id
                         FROM console_trace_semantic_revisions AS r
                         JOIN messages AS m ON m.id = r.source_message_id
                         WHERE r.revision_id = ?""",
                    (saved_revision.revision_id,),
                ).fetchone()
                assert owner_row is not None
                owner_holder.append(
                    repository.attach_owner(
                        cursor,
                        conversation_id=str(owner_row[0]),
                        root_segment_id=segment.segment_id,
                    )
                )
            owner = owner_holder[0]
            repository.ensure_policy(cursor, policy)
            tail = repository.get_surface_tail(cursor, segment.segment_id)
            prefix_length = 0 if tail is None else tail.sequence + 1
            admission = SurfaceDeltaAdmission(
                owner_id=owner.owner_id,
                segment_id=segment.segment_id,
                predecessor_surface_head_id=(None if tail is None else tail.node_id),
                route_identity=route.value,
                preparation_identity=preparation_identity,
                descriptors=tuple(provenance.messages_payload[prefix_length:]),
            )
            surface_boundary = service.prepare_surface_provenance(
                cursor,
                None,
                provenance=provenance,
                admission=admission,
                values=tuple(request.messages_payload),
            )
        routes.append(route)
        provenances.append(provenance)
        policies.append(policy)
        return ConsoleTraceCallBoundary(
            service=service,
            database=chat_db,
            identity=TraceCallIdentity(
                owner_id=owner.owner_id,
                segment_id=segment.segment_id,
                turn_id="turn-1",
                run_id="run-1",
                call_sequence=len(routes) - 1,
                idempotency_key=new_opaque_id(),
                policy_id=policy.policy_id,
            ),
            admission=admission,
            occurred_at_factory=lambda: "2026-08-29T20:00:00Z",
            surface_boundary=surface_boundary,
        )

    def adapter(**_kwargs):
        nonlocal adapter_entries
        calls = repository.read_calls(
            chat_db.get_connection().cursor(), owner_holder[0].owner_id
        )
        assert calls[-1].state is TraceCallState.DISPATCH_STARTED
        adapter_entries += 1
        content = (
            f"{FENCE_OPEN}\n"
            + json.dumps({"name": "calculator", "arguments": {"expression": "6*7"}})
            + "\n```"
            if adapter_entries == 1
            else "42"
        )
        return {"choices": [{"message": {"content": content}}]}

    gateway = ConsoleProviderGateway(
        chat_api_call_fn=adapter,
        trace_call_boundary_factory=boundary_factory,
    )

    async def resolve_for_send(_selection):
        return ConsoleProviderResolution(
            ready=True,
            provider="openai",
            model="test-model",
            base_url="https://api.openai.com/v1",
            execution_key="openai",
            streaming=False,
            resolved_destination=ConsoleResolvedDestination(
                provider="openai",
                model="test-model",
                endpoint_identity="https://api.openai.com/v1",
                egress_class=ConsoleEgressClass.PUBLIC_NETWORK,
            ),
        )

    monkeypatch.setattr(gateway, "resolve_for_send", resolve_for_send)
    original_preparation = controller_module.ConsoleTurnPreparation

    def admitted_capture_on_preparation(**kwargs):
        kwargs["capture_mode"] = ConsoleTraceCaptureMode.CAPTURE_ON
        return original_preparation(**kwargs)

    monkeypatch.setattr(
        controller_module,
        "ConsoleTurnPreparation",
        admitted_capture_on_preparation,
    )
    store = ConsoleChatStore(persistence=ChatPersistenceService(chat_db))
    session = _arm_session(store)
    session.settings = ConsoleSessionSettings(provider="openai", model="test-model")
    bridge = ConsoleAgentBridge(
        agent_runs_db=runs_db,
        store=store,
        provider_gateway=gateway,
    )
    controller = ConsoleChatController(
        store=store,
        provider_gateway=gateway,
        provider="openai",
        model="test-model",
        agent_runtime_enabled=True,
        agent_bridge=bridge,
    )
    try:
        result = await controller.submit_draft("hi", session_id=session.id)
        calls = repository.read_calls(
            chat_db.get_connection().cursor(), owner_holder[0].owner_id
        )

        assert result.accepted is True
        assert adapter_entries == 2
        assert routes == [
            ConsoleRequestRoute.AGENT_FIRST,
            ConsoleRequestRoute.TOOL_LOOP,
        ]
        assert [call.call_sequence for call in calls] == [0, 1]
        assert all(call.state is TraceCallState.COMPLETE for call in calls)
        cursor = chat_db.get_connection().cursor()
        links = [repository.get_response_link(cursor, call.call_id) for call in calls]
        assert [link.link_kind for link in links if link is not None] == [
            "artifact",
            "revision",
        ]
        assert (
            store.pending_provider_trace_settlement_count(
                store.messages_for_session(session.id)[-1].id
            )
            == 0
        )
        assert policies == [policies[0], policies[0]]
        assert isinstance(
            provenances[0].messages_payload[-1],
            SavedRevisionTraceProvenance,
        )
        assert provenances[1].messages_payload[0] == provenances[0].messages_payload[0]
    finally:
        # TASK-45910: the shutdown and the closes run even if a step before
        # them raises, and the shutdown comes first: it can reopen chat_db.
        try:
            await gateway.aclose()
        finally:
            try:
                await shut_down_controllers([controller])
            finally:
                runs_db.close()
                chat_db.close_connection()
                # The agent loop and executor threads opened their own handles.
                closed = chat_db.close_idle_connections()
    assert closed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("change_history", "ordinary_tool_loop", "next_fresh", "recreate_factory"),
    [
        (False, False, False, False),
        (True, False, False, False),
        (False, True, False, False),
        (False, True, True, False),
        (False, True, False, True),
        (False, True, True, True),
    ],
    ids=[
        "unchanged-history",
        "changed-history",
        "ordinary-tool-loop",
        "tool-loop-next-fresh",
        "tool-loop-cold-agent",
        "tool-loop-cold-fresh",
    ],
)
async def test_two_saved_turns_keep_history_references_through_production_trace(
    tmp_path,
    monkeypatch,
    change_history,
    ordinary_tool_loop,
    next_fresh,
    recreate_factory,
    recovery_scenario=None,
):
    """Ordinary history must extend the real trace surface on the next send."""
    from tldw_chatbook.Agents.agent_runtime import FENCE_OPEN
    from tldw_chatbook.Chat.console_trace_models import TraceCallState
    from tldw_chatbook.Chat.console_trace_native_reader import ConsoleTraceNativeReader
    from tldw_chatbook.Chat.console_trace_provenance import SavedRevisionTraceProvenance
    from tldw_chatbook.Chat.console_trace_runtime import ConsoleTraceBoundaryFactory

    chat_db = CharactersRAGDB(tmp_path / "two-turn-trace.sqlite", "task31714")
    trace_observer = CharactersRAGDB(tmp_path / "two-turn-trace.sqlite", "trace-observer")
    observer_connection = trace_observer.get_connection()
    runs_db = AgentRunsDB(tmp_path / "two-turn-runs.sqlite", client_id="task31714")
    factory = ConsoleTraceBoundaryFactory(chat_db)
    requests = []
    recovery_boundaries = []
    adapter_entries = 0
    boundary_failures = []
    calculator_results = []
    tool_requested = False
    unknown_database = None

    def boundary(request, resolution, route):
        try:
            result = factory(request, resolution, route)
        except ValueError as exc:
            boundary_failures.append((route.value, str(exc)))
            raise
        requests.append(request)
        if unknown_database is not None:
            result.database = unknown_database
        recovery_boundaries.append(result)
        return result

    def adapter(**_kwargs):
        nonlocal adapter_entries, tool_requested
        adapter_entries += 1
        if ordinary_tool_loop and tool_requested:
            calculator_results.extend(
                str(row.get("content", ""))
                for row in _kwargs["messages_payload"]
                if str(row.get("content", "")).startswith("Tool result for calculator:")
            )
        if (
            ordinary_tool_loop
            and controller._agent_runtime_enabled
            and not tool_requested
        ):
            tool_requested = True
            content = (
                f"{FENCE_OPEN}\n"
                + json.dumps({"name": "calculator", "arguments": {"expression": "6*7"}})
                + "\n```"
            )
            return {"choices": [{"message": {"content": content}}]}
        return {"choices": [{"message": {"content": "Observations recorded."}}]}

    gateway = ConsoleProviderGateway(
        chat_api_call_fn=adapter,
        trace_call_boundary_factory=boundary,
    )

    async def resolve_for_send(_selection):
        return ConsoleProviderResolution(
            ready=True,
            provider="openai",
            model="test-model",
            base_url="https://api.openai.com/v1",
            execution_key="openai",
            streaming=False,
            resolved_destination=ConsoleResolvedDestination(
                provider="openai",
                model="test-model",
                endpoint_identity="https://api.openai.com/v1",
                egress_class=ConsoleEgressClass.PUBLIC_NETWORK,
            ),
        )

    monkeypatch.setattr(gateway, "resolve_for_send", resolve_for_send)
    original_preparation = controller_module.ConsoleTurnPreparation

    def capture_on(**kwargs):
        kwargs["capture_mode"] = ConsoleTraceCaptureMode.CAPTURE_ON
        return original_preparation(**kwargs)

    monkeypatch.setattr(controller_module, "ConsoleTurnPreparation", capture_on)
    store = ConsoleChatStore(persistence=ChatPersistenceService(chat_db))
    session = _arm_session(store)
    session.settings = ConsoleSessionSettings(provider="openai", model="test-model")
    bridge = ConsoleAgentBridge(
        agent_runs_db=runs_db, store=store, provider_gateway=gateway
    )
    controller = ConsoleChatController(
        store=store,
        provider_gateway=gateway,
        provider="openai",
        model="test-model",
        agent_runtime_enabled=True,
        agent_bridge=bridge,
    )
    body_failed = False
    try:
        first = await controller.submit_draft("Observe the sky.", session_id=session.id)
        assert first.accepted
        first_call_count = 2 if ordinary_tool_loop else 1
        assert len(requests) == first_call_count
        assert adapter_entries == first_call_count
        assert first.terminal_status is ConsoleRunStatus.COMPLETED
        assert first.visible_copy == "Observations recorded."
        first_assistant = next(
            message
            for message in reversed(store.messages_for_session(session.id))
            if message.role is ConsoleMessageRole.ASSISTANT
        )
        assert first_assistant.status == "complete"
        assert store.preparation_for_session(session.id) is None
        assert store.pending_provider_trace_settlement_count(first_assistant.id) == 0
        if ordinary_tool_loop:
            assert len(calculator_results) == 1, calculator_results
            assert "42" in calculator_results[0], calculator_results
            assert "ERROR" not in calculator_results[0], calculator_results
        with chat_db.transaction() as connection:
            first_call = tuple(
                connection.execute("SELECT * FROM console_trace_calls").fetchone()
            )
        first_user_id = store.messages_for_session(session.id)[0].persisted_message_id
        reader = ConsoleTraceNativeReader(chat_db)
        first_trace = reader.read_calls(first_user_id)
        assert len(first_trace) == first_call_count
        assert first_trace[0].capture.request.get("omitted") is None
        if change_history:
            substitute = controller._apply_skill_substitution

            async def changed_history(rows, turn_context=None, **kwargs):
                result = await substitute(rows, turn_context, **kwargs)
                result[0][0] = {**result[0][0], "content": "Different history."}
                return result

            monkeypatch.setattr(
                controller, "_apply_skill_substitution", changed_history
            )
        if recreate_factory:
            factory = ConsoleTraceBoundaryFactory(chat_db)
        if next_fresh:
            controller.update_agent_runtime(enabled=False, bridge=bridge)
        tool_requested = False
        if recovery_scenario is not None:
            from tldw_chatbook.Chat.console_trace_service import (
                ConsoleTraceCallBoundary,
            )

            remaining_failures = 2 if recovery_scenario == "retry-twice" else 1
            original_bind = factory.repository.bind_call
            original_mark = ConsoleTraceCallBoundary.mark_dispatch_started
            bind_inputs = {}

            def record_mark(boundary, bundle, provenance):
                bind_inputs[id(boundary)] = (bundle, provenance)
                return original_mark(boundary, bundle, provenance)

            monkeypatch.setattr(ConsoleTraceCallBoundary, "mark_dispatch_started", record_mark)

            def fail_bind_once(*args, **kwargs):
                nonlocal remaining_failures
                result = original_bind(*args, **kwargs)
                if remaining_failures:
                    remaining_failures -= 1
                    raise RuntimeError("synthetic owned bind failure")
                return result

            if recovery_scenario in {
                "unknown-postcommit",
                "unknown-postcommit-retry-anyway",
            }:
                from contextlib import contextmanager

                checkpoint_attempts = []
                dispatch_repository = store.persistence.console_dispatch_repository
                original_cas = type(dispatch_repository).cas_state

                def record_cas(instance, transition, *args, **kwargs):
                    if instance is dispatch_repository:
                        checkpoint_attempts.append(transition)
                    return original_cas(instance, transition, *args, **kwargs)

                monkeypatch.setattr(type(dispatch_repository), "cas_state", record_cas)

                class UnreadableBindDatabase:
                    committed = False

                    def __getattr__(self, name):
                        return getattr(chat_db, name)

                    @contextmanager
                    def transaction(self, *, immediate=False):
                        if self.committed:
                            raise RuntimeError("synthetic controller reconciliation unavailable")
                        with chat_db.transaction(immediate=immediate) as cursor:
                            yield cursor
                        self.committed = True
                        raise RuntimeError("synthetic controller bind postcommit failure")

                unknown_database = UnreadableBindDatabase()
            else:
                monkeypatch.setattr(factory.repository, "bind_call", fail_bind_once)
        # Equal text is deliberate: different saved owners must remain distinct.
        second = await controller.submit_draft(
            "Observe the sky.", session_id=session.id
        )
        assert second.accepted
        if recovery_scenario in {
            "unknown-postcommit",
            "unknown-postcommit-retry-anyway",
        }:
            assert second.terminal_status is ConsoleRunStatus.BLOCKED
            assert second.visible_copy == "Accepted turn is retained for recovery."
            preparation_id = second.preparation_id
            failed = recovery_boundaries[-1]
            assert failed.dispatch_outcome == "unknown"
            assert controller.trace_call_recovery_preparation() is None
            recovery = store.dispatch_recovery_for_presentation(session.id)
            assert recovery is not None
            assert recovery.kind.value == "dispatch_started"
            assert "retry_anyway" in {action.action_id.value for action in recovery.actions}
            restored = dispatch_repository.reconcile_for_session(recovery.conversation_id)
            assert restored.kind.value == "dispatch_started"
            assert restored.checkpoint == recovery.checkpoint
            assert len(checkpoint_attempts) == 1
            assert checkpoint_attempts[0].new_state.value == "dispatch_started"
            with chat_db.transaction() as cursor:
                committed = factory.repository.get_call(cursor, failed.reserve().call_id)
                assert committed.state is TraceCallState.DISPATCH_STARTED
                counts = tuple(cursor.execute(
                    "SELECT (SELECT COUNT(*) FROM console_trace_calls), "
                    "(SELECT COUNT(*) FROM console_trace_events), "
                    "(SELECT COUNT(*) FROM console_trace_surface_nodes), "
                    "(SELECT COUNT(*) FROM console_trace_request_headers)"
                ).fetchone())
            retried = await controller.retry_library_preparation(preparation_id)
            assert not retried.accepted
            cancelled = controller.cancel_library_preparation(preparation_id)
            assert not cancelled.accepted
            assert adapter_entries == 2
            assert preparation_id in controller._durable_postcommit_continuations
            with chat_db.transaction() as cursor:
                assert factory.repository.get_call(cursor, committed.call_id) == committed
                assert tuple(cursor.execute(
                    "SELECT (SELECT COUNT(*) FROM console_trace_calls), "
                    "(SELECT COUNT(*) FROM console_trace_events), "
                    "(SELECT COUNT(*) FROM console_trace_surface_nodes), "
                    "(SELECT COUNT(*) FROM console_trace_request_headers)"
                ).fetchone()) == counts
            assert reader.read_calls(first_user_id) == first_trace
            if recovery_scenario == "unknown-postcommit-retry-anyway":
                # Exercise the real claimed recovery action and enabled agent
                # bridge. It must not be confused with implicit cold re-entry.
                assert controller._agent_runtime_enabled
                unknown_database = None
                retry_dispatches = []
                original_stream = gateway.stream_chat

                async def record_retry_stream(*args, **kwargs):
                    retry_dispatches.append((kwargs["route"], kwargs["capture_mode"]))
                    async for item in original_stream(*args, **kwargs):
                        yield item

                monkeypatch.setattr(gateway, "stream_chat", record_retry_stream)
                retried = await controller.retry_dispatch_recovery(session.id)
                assert retried.accepted
                assert (
                    controller.run_state_for(session.id).status
                    is ConsoleRunStatus.COMPLETED
                )
                assert (
                    store.get_message(recovery.assistant_message_id).status
                    == "complete"
                )
                assert retried.visible_copy == "Observations recorded."
                assert adapter_entries == 4
                assert len(calculator_results) == 2
                assert "42" in calculator_results[-1]
                assert "ERROR" not in calculator_results[-1]
                assert retry_dispatches == [
                    (
                        ConsoleRequestRoute.AGENT_FIRST,
                        ConsoleTraceCaptureMode.CAPTURE_ON,
                    ),
                    (
                        ConsoleRequestRoute.TOOL_LOOP,
                        ConsoleTraceCaptureMode.CAPTURE_ON,
                    ),
                ]
                assert store.dispatch_recovery_for_session(session.id) is None
                # TASK-33621.171: the Retry is traced, and the call it
                # replaces is closed as delivery unknown.
                with chat_db.transaction() as cursor:
                    closed = factory.repository.get_call(cursor, committed.call_id)
                    assert closed.state is TraceCallState.DISPATCH_UNKNOWN
                    assert closed.dispatch_started_at == committed.dispatch_started_at
                    assert closed.response_started_at is None
                    assert [
                        row[0]
                        for row in cursor.execute(
                            "SELECT state FROM console_trace_calls "
                            "WHERE turn_id = ? ORDER BY rowid",
                            (committed.turn_id,),
                        ).fetchall()
                    ][-2:] == ["complete", "complete"]
                assert reader.read_calls(first_user_id) == first_trace
            return
        if recovery_scenario is not None:
            from tldw_chatbook.Chat.console_trace_service import (
                TraceCallPersistenceError,
            )

            assert second.terminal_status is ConsoleRunStatus.BLOCKED
            preparation_id = second.preparation_id
            failed_boundary = controller._trace_call_boundaries_by_preparation[preparation_id]
            reserved = failed_boundary.reserve()
            reserved_call_id = reserved.call_id
            reserved_idempotency_key = reserved.idempotency_key
            reserved_run_id = reserved.run_id
            assert reserved.state is TraceCallState.RESERVED
            assert adapter_entries == 2
            with chat_db.transaction() as cursor:
                assert factory.repository.get_surface_tail(
                    cursor, reserved.segment_id,
                ).node_id == failed_boundary.admission.predecessor_surface_head_id
            if recovery_scenario in {"send-without-capture", "cancel"}:
                with chat_db.transaction() as cursor:
                    trace_counts = tuple(cursor.execute(
                        "SELECT (SELECT COUNT(*) FROM console_trace_calls), "
                        "(SELECT COUNT(*) FROM console_trace_events), "
                        "(SELECT COUNT(*) FROM console_trace_surface_nodes), "
                        "(SELECT COUNT(*) FROM console_trace_request_headers)"
                    ).fetchone())
                if recovery_scenario == "cancel":
                    action = controller.cancel_library_preparation(preparation_id)
                    assert action.visible_copy == "Trace-captured send canceled."
                    assert adapter_entries == 2
                    expected_state = TraceCallState.NOT_DISPATCHED
                else:
                    action = await controller.send_without_capture(preparation_id)
                    assert action.terminal_status is ConsoleRunStatus.COMPLETED
                    assert adapter_entries == (3 if next_fresh else 4)
                    expected_state = TraceCallState.RESERVED
                assert store.preparation_for_session(session.id) is None
                assert preparation_id not in controller._durable_postcommit_continuations
                repeated = await controller.retry_library_preparation(preparation_id)
                assert not repeated.accepted
                with chat_db.transaction() as cursor:
                    retained = factory.repository.get_call(cursor, reserved_call_id)
                    assert retained.call_id == reserved_call_id
                    assert retained.idempotency_key == reserved_idempotency_key
                    assert retained.run_id == reserved_run_id
                    assert retained.state is expected_state
                    assert retained.surface_node_id is None
                    assert retained.request_header_id is None
                    assert tuple(cursor.execute(
                        "SELECT (SELECT COUNT(*) FROM console_trace_calls), "
                        "(SELECT COUNT(*) FROM console_trace_events), "
                        "(SELECT COUNT(*) FROM console_trace_surface_nodes), "
                        "(SELECT COUNT(*) FROM console_trace_request_headers)"
                    ).fetchone()) == trace_counts
                assert reader.read_calls(first_user_id) == first_trace
                store.end_app_runtime()
                assert chat_db.registered_connection_count() == 2
                assert observer_connection.execute("SELECT 1").fetchone()[0] == 1
                return
            if recovery_scenario == "foreign":
                controller._trace_call_boundaries_by_preparation[preparation_id] = recovery_boundaries[0]
            elif recovery_scenario == "foreign-reserved":
                other_owner = object()
                failed_boundary._accepted_preparation = other_owner
                assert not failed_boundary.dispatch_started
                assert not failed_boundary._retired
                with chat_db.transaction() as cursor:
                    assert factory.repository.get_call(cursor, reserved_call_id).state is TraceCallState.RESERVED
            elif recovery_scenario == "cold":
                controller._trace_call_boundaries_by_preparation.pop(preparation_id)
            elif recovery_scenario in {"request", "route", "destination"}:
                continuation = controller._durable_postcommit_continuations[preparation_id]
                if recovery_scenario == "request":
                    changed_request = replace(
                        continuation.trace_request,
                        active_request=({"role": "user", "content": "changed request"},),
                    )
                    continuation = replace(continuation, trace_request=changed_request)
                elif recovery_scenario == "route":
                    continuation = replace(continuation, prefill="changed route")
                else:
                    continuation = replace(
                        continuation,
                        resolution=replace(continuation.resolution, base_url="https://other.invalid/v1"),
                    )
                controller._durable_postcommit_continuations[preparation_id] = continuation
            elif recovery_scenario == "terminal":
                failed_boundary.mark_not_dispatched()
            elif recovery_scenario == "unrelated":
                with chat_db.transaction() as cursor:
                    unrelated = factory.repository.reserve_call(
                        cursor, owner_id=reserved.owner_id, segment_id=reserved.segment_id,
                        turn_id=reserved.turn_id, run_id=new_opaque_id(), call_sequence=0,
                        idempotency_key=new_opaque_id(), policy_id=reserved.policy_id,
                    )
                    tail = factory.repository.get_event_tail(cursor, reserved.segment_id)
                    factory.repository.append_event(
                        cursor, segment_id=reserved.segment_id, sequence=tail.sequence + 1,
                        event_type="call_boundary", call_id=unrelated.call_id,
                    )
            with chat_db.transaction() as cursor:
                call_count_before_retry = cursor.execute("SELECT COUNT(*) FROM console_trace_calls").fetchone()[0]
                event_count_before_retry = cursor.execute("SELECT COUNT(*) FROM console_trace_events").fetchone()[0]
            if recovery_scenario == "retry-prepare":
                prepare_remaining = 1
                original_prepare = type(factory.service).prepare_current_surface_delta

                def fail_reprepare(instance, *args, **kwargs):
                    nonlocal prepare_remaining
                    result = original_prepare(instance, *args, **kwargs)
                    if instance is factory.service and kwargs.get("reserved_call") is not None and prepare_remaining:
                        prepare_remaining -= 1
                        raise RuntimeError("synthetic owned re-preparation failure")
                    return result

                monkeypatch.setattr(type(factory.service), "prepare_current_surface_delta", fail_reprepare)
            retried = await controller.retry_library_preparation(preparation_id)
            if recovery_scenario in {"retry-twice", "retry-prepare"}:
                assert retried.terminal_status is ConsoleRunStatus.BLOCKED
                assert adapter_entries == 2
                retained_boundary = controller._trace_call_boundaries_by_preparation[preparation_id]
                assert isinstance(retained_boundary, ConsoleTraceCallBoundary)
                retained = retained_boundary.reserve()
                assert retained.call_id == reserved_call_id
                assert retained.idempotency_key == reserved_idempotency_key
                retried = await controller.retry_library_preparation(preparation_id)
            if recovery_scenario not in {"retry-once", "retry-twice", "retry-prepare"}:
                assert retried.terminal_status is not ConsoleRunStatus.COMPLETED
                assert adapter_entries == 2
                assert reader.read_calls(first_user_id) == first_trace
                with chat_db.transaction() as cursor:
                    still_reserved = factory.repository.get_call(cursor, reserved_call_id)
                    assert still_reserved.call_id == reserved_call_id
                    assert still_reserved.idempotency_key == reserved_idempotency_key
                    assert still_reserved.run_id == reserved_run_id
                    assert still_reserved.surface_node_id is None
                    assert still_reserved.request_header_id is None
                    assert cursor.execute("SELECT COUNT(*) FROM console_trace_calls").fetchone()[0] == call_count_before_retry
                    assert cursor.execute("SELECT COUNT(*) FROM console_trace_events").fetchone()[0] == event_count_before_retry
                    assert cursor.execute(
                        "SELECT COUNT(*) FROM console_trace_events WHERE event_type = 'call_boundary' AND call_id = ?",
                        (reserved_call_id,),
                    ).fetchone()[0] == 1
                return
            assert retried.terminal_status is ConsoleRunStatus.COMPLETED
            with chat_db.transaction() as cursor:
                final_call = factory.repository.get_call(cursor, reserved_call_id)
                assert final_call.call_id == reserved_call_id
                assert final_call.idempotency_key == reserved_idempotency_key
                assert final_call.run_id == reserved_run_id
                assert final_call.state is TraceCallState.COMPLETE
                assert cursor.execute(
                    "SELECT COUNT(*) FROM console_trace_events WHERE event_type = 'call_boundary' AND call_id = ?",
                    (reserved_call_id,),
                ).fetchone()[0] == 1
                assert cursor.execute(
                    "SELECT COUNT(*) FROM console_trace_calls WHERE turn_id = ? AND call_sequence = 0",
                    (reserved.turn_id,),
                ).fetchone()[0] == 1
                counts_before_stale = tuple(cursor.execute(
                    "SELECT (SELECT COUNT(*) FROM console_trace_surface_nodes), "
                    "(SELECT COUNT(*) FROM console_trace_events), "
                    "(SELECT COUNT(*) FROM console_trace_request_headers), "
                    "(SELECT COUNT(*) FROM console_trace_calls)"
                ).fetchone())
            # Try the actual obsolete verifier/bind, not only cancellation.
            with pytest.raises(TraceCallPersistenceError):
                failed_boundary.mark_dispatch_started(*bind_inputs[id(failed_boundary)])
            with pytest.raises(TraceCallPersistenceError):
                failed_boundary.mark_not_dispatched()
            with chat_db.transaction() as cursor:
                assert tuple(cursor.execute(
                    "SELECT (SELECT COUNT(*) FROM console_trace_surface_nodes), "
                    "(SELECT COUNT(*) FROM console_trace_events), "
                    "(SELECT COUNT(*) FROM console_trace_request_headers), "
                    "(SELECT COUNT(*) FROM console_trace_calls)"
                ).fetchone()) == counts_before_stale
            assert adapter_entries == (3 if next_fresh else 4)
        with chat_db.transaction() as connection:
            assert first_call in [
                tuple(row)
                for row in connection.execute("SELECT * FROM console_trace_calls")
            ]
        assert reader.read_calls(first_user_id) == first_trace
        if change_history:
            assert len(requests) == first_call_count
            assert (
                controller.run_state_for(session.id).status is ConsoleRunStatus.BLOCKED
            )
            return
        second_call_count = 2 if ordinary_tool_loop and not next_fresh else 1
        assert len(requests) == first_call_count + second_call_count, boundary_failures
        assert adapter_entries == first_call_count + second_call_count
        assert controller.run_state_for(session.id).status is ConsoleRunStatus.COMPLETED
        first_user = requests[0].provenance.messages_payload[-1]
        assert isinstance(first_user, SavedRevisionTraceProvenance)
        assert first_user in requests[-1].provenance.messages_payload
        second_user = requests[first_call_count].provenance.messages_payload[-1]
        assert isinstance(second_user, SavedRevisionTraceProvenance)
        assert first_user != second_user
        second_request = requests[first_call_count]
        assert [row["role"] for row in second_request.messages_payload] == [
            "user",
            "assistant",
            "user",
        ]
        second_saved_user = next(
            message
            for message in reversed(store.messages_for_session(session.id))
            if message.role is ConsoleMessageRole.USER
        )
        second_trace = reader.read_calls(second_saved_user.persisted_message_id)
        assert second_trace[0].capture.request["messages_payload"] == [
            {"role": "user", "content": "Observe the sky."},
            {"role": "assistant", "content": "Observations recorded."},
            {"role": "user", "content": "Observe the sky."},
        ]
        if ordinary_tool_loop:
            controller.update_agent_runtime(enabled=True, bridge=bridge)
            tool_requested = False
            if recreate_factory:
                factory = ConsoleTraceBoundaryFactory(chat_db)
            third = await controller.submit_draft(
                "One more calculation.", session_id=session.id
            )
            assert third.terminal_status is ConsoleRunStatus.COMPLETED, (
                boundary_failures
            )
            assert third.visible_copy == "Observations recorded."
            assert adapter_entries == first_call_count + second_call_count + 2
            third_saved_user = next(
                message
                for message in reversed(store.messages_for_session(session.id))
                if message.role is ConsoleMessageRole.USER
            )
            third_trace = reader.read_calls(third_saved_user.persisted_message_id)
            assert [
                row["role"]
                for row in third_trace[0].capture.request["messages_payload"]
            ] == ["user", "assistant", "user", "assistant", "user"]
            assert len(calculator_results) == (2 if next_fresh else 3)
            assert all(
                "42" in result and "ERROR" not in result
                for result in calculator_results
            )
            assert reader.read_calls(first_user_id) == first_trace
            assert (
                reader.read_calls(second_saved_user.persisted_message_id)
                == second_trace
            )
        assert all(
            not any(key.startswith(("_native", "_tldw")) for key in row)
            for request in requests
            for row in request.messages_payload
        )
        store.end_app_runtime()
        assert chat_db.registered_connection_count() == 2
        assert observer_connection.execute("SELECT 1").fetchone()[0] == 1
    except BaseException:
        body_failed = True
        raise
    finally:
        # TASK-45910: the shutdown and the closes run even if a step before
        # them raises, and the shutdown comes first. Left to the conftest's
        # teardown, the shutdown reopened chat_db after the closes, and that
        # handle outlived the test.
        try:
            try:
                store.end_app_runtime()
            finally:
                await gateway.aclose()
        finally:
            try:
                await shut_down_controllers([controller])
            finally:
                runs_db.close()
                chat_db.close_connection()
                trace_observer.close_connection()
                # Every handle on the file, whichever thread or store opened it.
                closed = chat_db.close_idle_connections()
        # Some scenarios return early from the body, so assert here.
        if not body_failed:
            assert closed


@pytest.mark.asyncio
@pytest.mark.parametrize("next_fresh", [True, False], ids=["fresh", "agent"])
@pytest.mark.parametrize("scenario", [
    "retry-once", "retry-twice", "foreign", "cold", "request", "route",
    "destination", "terminal", "unrelated",
])
async def test_controller_retry_reuses_exact_owned_compound_reservation(
    tmp_path, monkeypatch, next_fresh, scenario,
):
    await test_two_saved_turns_keep_history_references_through_production_trace(
        tmp_path, monkeypatch, False, True, next_fresh, False,
        recovery_scenario=scenario,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("next_fresh", [True, False], ids=["fresh", "agent"])
async def test_controller_unknown_postcommit_outcome_refuses_trace_retry_and_cancel(
    tmp_path, monkeypatch, next_fresh,
):
    await test_two_saved_turns_keep_history_references_through_production_trace(
        tmp_path, monkeypatch, False, True, next_fresh, False,
        recovery_scenario="unknown-postcommit",
    )


@pytest.mark.asyncio
async def test_agent_controller_retry_anyway_preserves_explicit_recovery(
    tmp_path,
    monkeypatch,
):
    """An explicit uncertain-delivery retry still completes through the real agent."""
    await test_two_saved_turns_keep_history_references_through_production_trace(
        tmp_path,
        monkeypatch,
        False,
        True,
        False,
        False,
        recovery_scenario="unknown-postcommit-retry-anyway",
    )


# The real gateway reads compaction config during construction. Keep the private
# collection-time config participant instead of reselecting it per test.
@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
@pytest.mark.parametrize("next_fresh", [True, False], ids=["fresh", "agent"])
async def test_controller_retry_retains_reservation_after_repreparation_failure(
    tmp_path,
    monkeypatch,
    next_fresh,
):
    await test_two_saved_turns_keep_history_references_through_production_trace(
        tmp_path, monkeypatch, False, True, next_fresh, False,
        recovery_scenario="retry-prepare",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("next_fresh", [True, False], ids=["fresh", "agent"])
@pytest.mark.parametrize("action", ["send-without-capture", "cancel"])
async def test_controller_compound_failure_preserves_explicit_recovery_actions(
    tmp_path, monkeypatch, next_fresh, action,
):
    await test_two_saved_turns_keep_history_references_through_production_trace(
        tmp_path, monkeypatch, False, True, next_fresh, False,
        recovery_scenario=action,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("next_fresh", [True, False], ids=["fresh", "agent"])
async def test_controller_refuses_reserved_boundary_with_other_accepted_owner(
    tmp_path, monkeypatch, next_fresh,
):
    await test_two_saved_turns_keep_history_references_through_production_trace(
        tmp_path, monkeypatch, False, True, next_fresh, False,
        recovery_scenario="foreign-reserved",
    )


@pytest.mark.asyncio
async def test_production_trace_factory_keeps_canvas_tool_loops_on_their_saved_turns(
    tmp_path,
    monkeypatch,
):
    """Each saved turn must own its trace chain and promoted Canvas revision."""
    from tldw_chatbook.Agents.agent_models import FENCE_TOOL_RESULT_PREFIX
    from tldw_chatbook.Agents.agent_runtime import FENCE_OPEN
    from tldw_chatbook.Chat.console_runtime import ConsoleRuntime
    from tldw_chatbook.Chat.console_trace_models import TraceCallState
    from tldw_chatbook.Chat.console_trace_runtime import ConsoleTraceBoundaryFactory

    chat_db = CharactersRAGDB(tmp_path / "canvas-trace-chat.sqlite", "canvas-trace")
    trace_observer = CharactersRAGDB(tmp_path / "canvas-trace-chat.sqlite", "trace-observer")
    observer_connection = trace_observer.get_connection()
    runs_db = AgentRunsDB(
        tmp_path / "canvas-trace-runs.sqlite", client_id="canvas-trace"
    )
    runtime = ConsoleRuntime(SimpleNamespace(chachanotes_db=chat_db))
    store = runtime.ensure_chat_store()
    canvas = runtime.canvas_controller
    assert canvas is not None
    repository = store.persistence.console_trace_repository
    production_factory = ConsoleTraceBoundaryFactory(chat_db, repository=repository)
    routes = []
    boundary_failures = []

    def boundary(request, resolution, route):
        routes.append(route)
        try:
            return production_factory(request, resolution, route)
        except Exception as exc:
            boundary_failures.append((route, type(exc).__name__, str(exc)))
            raise

    canvas_identity = {}
    adapter_calls = 0

    def tool_result(messages, name):
        prefix = f"{FENCE_TOOL_RESULT_PREFIX}{name}: "
        content = next(
            str(message.get("content", ""))
            for message in reversed(messages)
            if str(message.get("content", "")).startswith(prefix)
        )
        payload = json.loads(content.removeprefix(prefix))
        assert payload["status"] == "staged"
        return payload["canvas"]

    def adapter(**kwargs):
        nonlocal adapter_calls
        adapter_calls += 1
        if adapter_calls in {1, 5}:
            # 0077b872f1 raised an unknown openai model's window from 4,096 to
            # 32,000 tokens. Every schema now fits the direct-disclosure
            # budget, so the first request offers the Canvas tools directly
            # instead of naming them in the find_tools hint.
            offered = {tool["function"]["name"] for tool in kwargs["tools"]}
            assert {"canvas_create", "canvas_update"} <= offered
            content = (
                f"{FENCE_OPEN}\n"
                + json.dumps({"name": "find_tools", "arguments": {"query": "canvas"}})
                + "\n```"
            )
        elif adapter_calls in {2, 6}:
            content = (
                f"{FENCE_OPEN}\n"
                + json.dumps(
                    {
                        "name": "load_tools",
                        "arguments": {
                            "ids": [
                                "canvas:canvas_create",
                                "canvas:canvas_update",
                            ]
                        },
                    }
                )
                + "\n```"
            )
        elif adapter_calls == 3:
            content = (
                f"{FENCE_OPEN}\n"
                + json.dumps(
                    {
                        "name": "canvas_create",
                        "arguments": {
                            "title": "Two-turn trace",
                            "html": "<p>first synthetic revision</p>",
                        },
                    }
                )
                + "\n```"
            )
        elif adapter_calls == 4:
            created = tool_result(kwargs["messages_payload"], "canvas_create")
            canvas_identity.update(
                canvas_id=created["canvas_id"],
                revision_id=created["revision_id"],
            )
            content = "Created the first revision."
        elif adapter_calls == 7:
            content = (
                f"{FENCE_OPEN}\n"
                + json.dumps(
                    {
                        "name": "canvas_update",
                        "arguments": {
                            "canvas_id": canvas_identity["canvas_id"],
                            "expected_parent_revision_id": canvas_identity[
                                "revision_id"
                            ],
                            "html": "<p>second synthetic revision</p>",
                        },
                    }
                )
                + "\n```"
            )
        else:
            assert adapter_calls == 8
            updated = tool_result(kwargs["messages_payload"], "canvas_update")
            canvas_identity["updated_revision_id"] = updated["revision_id"]
            content = "Updated the second revision."
        return {"choices": [{"message": {"content": content}}]}

    gateway = ConsoleProviderGateway(
        chat_api_call_fn=adapter,
        trace_call_boundary_factory=boundary,
    )

    async def resolve_for_send(_selection):
        return ConsoleProviderResolution(
            ready=True,
            provider="openai",
            model="test-model",
            base_url="https://api.openai.com/v1",
            execution_key="openai",
            streaming=False,
            resolved_destination=ConsoleResolvedDestination(
                provider="openai",
                model="test-model",
                endpoint_identity="https://api.openai.com/v1",
                egress_class=ConsoleEgressClass.PUBLIC_NETWORK,
            ),
        )

    monkeypatch.setattr(gateway, "resolve_for_send", resolve_for_send)
    original_preparation = controller_module.ConsoleTurnPreparation

    def capture_on(**kwargs):
        kwargs["capture_mode"] = ConsoleTraceCaptureMode.CAPTURE_ON
        return original_preparation(**kwargs)

    monkeypatch.setattr(controller_module, "ConsoleTurnPreparation", capture_on)
    session = _arm_session(store)
    session.settings = ConsoleSessionSettings(provider="openai", model="test-model")
    bridge = ConsoleAgentBridge(
        agent_runs_db=runs_db,
        store=store,
        provider_gateway=gateway,
    )
    controller = ConsoleChatController(
        store=store,
        provider_gateway=gateway,
        provider="openai",
        model="test-model",
        agent_runtime_enabled=True,
        agent_bridge=bridge,
    )
    try:
        first = await controller.submit_draft(
            "Create the synthetic Canvas.", session_id=session.id
        )

        # The production runtime submits trace settlement to its owned worker.
        # A drained per-message handoff queue alone does not mean SQLite sealed
        # the calls; include queued, running, and failed scheduler work.
        async def wait_for_trace_settlement():
            for _ in range(200):
                if store.pending_provider_trace_settlement_work_count() == 0:
                    break
                await asyncio.sleep(0.01)
            assert store.pending_provider_trace_settlement_work_count() == 0

        await wait_for_trace_settlement()
        first_messages = store.messages_for_session(session.id)
        first_user = next(
            message
            for message in first_messages
            if message.role is ConsoleMessageRole.USER
        )
        first_assistant = next(
            message
            for message in first_messages
            if message.role is ConsoleMessageRole.ASSISTANT
        )
        assert first.accepted is True
        assert first.visible_copy == "Created the first revision."
        assert first.terminal_status is ConsoleRunStatus.COMPLETED
        assert adapter_calls == 4
        assert first_assistant.status == "complete"
        assert controller.run_state_for(session.id) == ConsoleRunState(
            ConsoleRunStatus.COMPLETED, "Response complete."
        )
        assert store.preparation_for_session(session.id) is None
        assert boundary_failures == []
        assert store.pending_provider_trace_settlement_count(first_assistant.id) == 0
        second = await controller.submit_draft(
            "Update the synthetic Canvas.", session_id=session.id
        )
        await wait_for_trace_settlement()
        second_messages = store.messages_for_session(session.id)
        second_user = next(
            message
            for message in reversed(second_messages)
            if message.role is ConsoleMessageRole.USER
        )
        second_assistant = next(
            message
            for message in reversed(second_messages)
            if message.role is ConsoleMessageRole.ASSISTANT
        )

        assert second.accepted is True
        second_facts = {
            "visible_copy": second.visible_copy,
            "terminal_status": second.terminal_status,
            "run_state": controller.run_state_for(session.id),
            "adapter_calls": adapter_calls,
            "routes": routes,
            "boundary_failures": boundary_failures,
        }
        assert second.visible_copy == "Updated the second revision.", repr(second_facts)
        assert second.terminal_status is ConsoleRunStatus.COMPLETED, second_facts
        assert controller.run_state_for(session.id) == ConsoleRunState(
            ConsoleRunStatus.COMPLETED, "Response complete."
        ), second_facts
        assert adapter_calls == 8, second_facts
        assert routes == [
            ConsoleRequestRoute.AGENT_FIRST,
            ConsoleRequestRoute.TOOL_LOOP,
            ConsoleRequestRoute.TOOL_LOOP,
            ConsoleRequestRoute.TOOL_LOOP,
            ConsoleRequestRoute.AGENT_FIRST,
            ConsoleRequestRoute.TOOL_LOOP,
            ConsoleRequestRoute.TOOL_LOOP,
            ConsoleRequestRoute.TOOL_LOOP,
        ]
        assert first_user.persisted_message_id is not None
        assert second_user.persisted_message_id is not None
        assert first_assistant.persisted_message_id is not None
        assert second_assistant.persisted_message_id is not None
        assert second_assistant.status == "complete"
        assert canvas.settlement_for_assistant(first_assistant.id).state.value == (
            "committed"
        )
        assert canvas.settlement_for_assistant(second_assistant.id).state.value == (
            "committed"
        )

        revisions = chat_db.execute_query(
            "SELECT id, canvas_id, parent_revision_id, html, origin_message_id, "
            "origin_turn_id FROM canvas_revisions ORDER BY sequence"
        ).fetchall()
        assert [row["id"] for row in revisions] == [
            canvas_identity["revision_id"],
            canvas_identity["updated_revision_id"],
        ]
        assert [row["canvas_id"] for row in revisions] == [
            canvas_identity["canvas_id"],
            canvas_identity["canvas_id"],
        ]
        assert revisions[0]["parent_revision_id"] is None
        assert revisions[1]["parent_revision_id"] == revisions[0]["id"]
        assert [row["html"] for row in revisions] == [
            "<p>first synthetic revision</p>",
            "<p>second synthetic revision</p>",
        ]
        assert [row["origin_message_id"] for row in revisions] == [
            first_assistant.persisted_message_id,
            second_assistant.persisted_message_id,
        ]

        assert session.persisted_conversation_id is not None
        with chat_db.transaction() as cursor:
            owner = repository.get_attached_owner_by_conversation(
                cursor, session.persisted_conversation_id
            )
            assert owner is not None
            calls = repository.read_calls(cursor, owner.owner_id)
        assert len(calls) == 8
        assert all(call.state is TraceCallState.COMPLETE for call in calls), [
            (call.call_sequence, call.route_identity, call.state) for call in calls
        ]
        by_run = {}
        for call in calls:
            by_run.setdefault(call.run_id, []).append(call)
        assert len(by_run) == 2
        ordered_runs = sorted(by_run.values(), key=lambda run: run[0].turn_id)
        assert {run[0].turn_id for run in ordered_runs} == {
            first_user.persisted_message_id,
            second_user.persisted_message_id,
        }
        for run in ordered_runs:
            assert len({call.turn_id for call in run}) == 1
            assert [call.call_sequence for call in run] == [0, 1, 2, 3]
            assert [call.route_identity for call in run] == [
                ConsoleRequestRoute.AGENT_FIRST.value,
                ConsoleRequestRoute.TOOL_LOOP.value,
                ConsoleRequestRoute.TOOL_LOOP.value,
                ConsoleRequestRoute.TOOL_LOOP.value,
            ]
        assert [row["origin_turn_id"] for row in revisions] == [
            canvas.settlement_for_assistant(first_assistant.id).run_id,
            canvas.settlement_for_assistant(second_assistant.id).run_id,
        ]
        assert revisions[0]["origin_turn_id"] != revisions[1]["origin_turn_id"]
        # Canvas owns its registration ID; trace runs own opaque actor/chain
        # IDs. Their durable relationship is the saved user/assistant pair.
        with chat_db.transaction() as cursor:
            for saved_user, saved_assistant in (
                (first_user, first_assistant),
                (second_user, second_assistant),
            ):
                terminal = next(
                    call
                    for call in calls
                    if call.turn_id == saved_user.persisted_message_id
                    and call.call_sequence == 3
                )
                link = repository.get_response_link(cursor, terminal.call_id)
                assert link.verification_outcome == "verified_equal"
                revision = repository.get_semantic_revision(
                    cursor, link.semantic_revision_id
                )
                assert (
                    revision.source_message_id == saved_assistant.persisted_message_id
                )
        assert store.pending_provider_trace_settlement_count(second_assistant.id) == 0
        await runtime.dispose()
        assert chat_db.registered_connection_count() == 2
        assert observer_connection.execute("SELECT 1").fetchone()[0] == 1
    finally:
        runs_db.close()
        await gateway.aclose()
        await runtime.dispose()
        chat_db.close_connection()
        trace_observer.close_connection()


@pytest.mark.asyncio
async def test_next_canvas_turn_reads_and_branches_from_native_historical_selection(
    tmp_path,
    monkeypatch,
):
    """Three real submits share the live pinned revision with the tool provider."""
    from tldw_chatbook.Agents.agent_models import FENCE_TOOL_RESULT_PREFIX
    from tldw_chatbook.Agents.agent_runtime import FENCE_OPEN
    from tldw_chatbook.Canvas.models import CanvasScope
    from tldw_chatbook.Chat.console_runtime import ConsoleRuntime

    db = CharactersRAGDB(tmp_path / "historical-selection.sqlite", "selection-test")
    runs_db = AgentRunsDB(
        tmp_path / "historical-runs.sqlite", client_id="selection-test"
    )
    runtime = ConsoleRuntime(SimpleNamespace(chachanotes_db=db))
    store = runtime.ensure_chat_store()
    session = _arm_session(store)
    session.settings = ConsoleSessionSettings(provider="openai", model="test-model")
    identity = {}
    observed = {}
    calls = 0

    def result(messages, name):
        prefix = f"{FENCE_TOOL_RESULT_PREFIX}{name}: "
        content = next(
            str(message.get("content", ""))
            for message in reversed(messages)
            if str(message.get("content", "")).startswith(prefix)
        )
        return json.loads(content.removeprefix(prefix))

    def adapter(**kwargs):
        nonlocal calls
        calls += 1
        if calls in {1, 5, 9}:
            name, arguments = "find_tools", {"query": "canvas"}
        elif calls in {2, 6, 10}:
            name, arguments = (
                "load_tools",
                {
                    "ids": [
                        "canvas:canvas_create",
                        "canvas:canvas_read",
                        "canvas:canvas_update",
                    ]
                },
            )
        elif calls == 3:
            name, arguments = (
                "canvas_create",
                {"title": "Pinned", "html": "<p>first</p>"},
            )
        elif calls == 7:
            name, arguments = (
                "canvas_update",
                {
                    "canvas_id": identity["canvas_id"],
                    "expected_parent_revision_id": identity["revision_id"],
                    "html": "<p>second</p>",
                },
            )
        elif calls == 11:
            name, arguments = "canvas_read", {"canvas_id": identity["canvas_id"]}
        elif calls == 12:
            observed["read"] = result(kwargs["messages_payload"], "canvas_read")
            name, arguments = (
                "canvas_update",
                {
                    "canvas_id": identity["canvas_id"],
                    "expected_parent_revision_id": identity["revision_id"],
                    "html": "<p>branch from first</p>",
                },
            )
        else:
            if calls == 4:
                identity.update(
                    result(kwargs["messages_payload"], "canvas_create")["canvas"]
                )
            elif calls == 8:
                observed["second"] = result(kwargs["messages_payload"], "canvas_update")
            else:
                assert calls == 13
                observed["branch"] = result(kwargs["messages_payload"], "canvas_update")
            return {"choices": [{"message": {"content": "Done."}}]}
        content = (
            f"{FENCE_OPEN}\n"
            + json.dumps({"name": name, "arguments": arguments})
            + "\n```"
        )
        return {"choices": [{"message": {"content": content}}]}

    gateway = ConsoleProviderGateway(chat_api_call_fn=adapter)

    async def resolve_for_send(_selection):
        return ConsoleProviderResolution(
            ready=True,
            provider="openai",
            model="test-model",
            base_url="https://api.openai.com/v1",
            execution_key="openai",
            streaming=False,
            resolved_destination=ConsoleResolvedDestination(
                provider="openai",
                model="test-model",
                endpoint_identity="https://api.openai.com/v1",
                egress_class=ConsoleEgressClass.PUBLIC_NETWORK,
            ),
        )

    monkeypatch.setattr(gateway, "resolve_for_send", resolve_for_send)

    def live_scope(session_id):
        assert session_id == session.id
        return CanvasScope(
            session_id=session_id,
            conversation_id=session.persisted_conversation_id or session_id,
            active_message_ids=tuple(
                store.get_message(mid).persisted_message_id or mid
                for mid in store.active_path_message_ids(session_id)
            ),
            selected_canvas_id=None,
            selected_revision_id=None,
            run_id="native-selection",
        )

    authority = runtime.ensure_canvas_native_authority(scope_resolver=live_scope)
    bridge = ConsoleAgentBridge(
        agent_runs_db=runs_db, store=store, provider_gateway=gateway
    )
    controller = ConsoleChatController(
        store=store,
        provider_gateway=gateway,
        provider="openai",
        model="test-model",
        agent_runtime_enabled=True,
        agent_bridge=bridge,
    )
    try:
        for prompt in ("Create first.", "Update second."):
            submitted = await controller.submit_draft(prompt, session_id=session.id)
            assert submitted.terminal_status is ConsoleRunStatus.COMPLETED
        authority.gateway_scope(
            session_id=session.id,
            browser_session_id="historical-browser",
            canvas_id=identity["canvas_id"],
            revision_id=identity["revision_id"],
            follow_latest=False,
        )
        submitted = await controller.submit_draft(
            "Read and branch from the pin.", session_id=session.id
        )
        assert submitted.terminal_status is ConsoleRunStatus.COMPLETED
        assert calls == 13
        assert observed["read"]["html"] == "<p>first</p>"
        assert observed["branch"]["status"] == "staged"
        rows = (
            db.get_connection()
            .execute(
                "SELECT parent_revision_id, html FROM canvas_revisions ORDER BY sequence"
            )
            .fetchall()
        )
        assert len(rows) == 3
        assert rows[2]["parent_revision_id"] == identity["revision_id"]
        assert rows[2]["html"] == "<p>branch from first</p>"
    finally:
        runs_db.close()
        await gateway.aclose()
        await runtime.dispose()
        db.close_connection()


@pytest.mark.parametrize("seam", ["durable", "canvas", "policy"])
@pytest.mark.parametrize("outcome", ["complete", "error", "cancel"])
@pytest.mark.parametrize("borrowed", [False, True], ids=["owned", "borrowed"])
def test_console_worker_operations_preserve_connection_ownership(
    tmp_path, seam, outcome, borrowed,
):
    """Worker completion/error/cancel releases only its own registered handle."""
    from concurrent.futures import ThreadPoolExecutor

    from tldw_chatbook.Canvas.models import CanvasScope
    from tldw_chatbook.Canvas.service import CanvasService
    from tldw_chatbook.Chat.console_canvas_controller import ConsoleCanvasController
    from tldw_chatbook.Chat.console_library_policy_coordinator import (
        ConsoleLibraryPolicyCoordinator,
    )
    from tldw_chatbook.Chat.console_library_policy_repository import (
        ConsoleLibraryPolicyRepository,
    )

    database = CharactersRAGDB(tmp_path / "worker-ownership.sqlite", "worker-owner")
    observer = CharactersRAGDB(tmp_path / "worker-ownership.sqlite", "worker-observer")
    conversation_id = database.add_conversation({"title": "worker ownership"})
    caller_connection = database.get_connection()
    observer_connection = observer.get_connection()
    store = ConsoleChatStore(persistence=ChatPersistenceService(database))
    controller = ConsoleChatController(store=store, provider_gateway=RecordingStreamingGateway())
    scope = CanvasScope("session", conversation_id, (), None, None, "run")

    def finish():
        if outcome == "cancel":
            raise asyncio.CancelledError()
        if outcome == "error":
            raise RuntimeError("synthetic worker fault")
        return "complete"

    class FaultingCanvasService(CanvasService):
        def quota_usage(self, scope):
            super().quota_usage(scope)
            return finish()

    canvas = ConsoleCanvasController(durable_service=FaultingCanvasService(database))
    policy_repository = ConsoleLibraryPolicyRepository(database)
    policy_coordinator = ConsoleLibraryPolicyCoordinator(policy_repository)

    def policy_operation():
        result = policy_repository.read(conversation_id)
        assert result.durable_policy is None
        assert result.snapshot.source == "missing"
        return finish()

    def durable_operation():
        with database.transaction() as cursor:
            assert cursor.execute("SELECT 1").fetchone()[0] == 1
            return finish()

    async def exercise():
        # A dedicated single worker makes borrowed ownership deterministic.
        asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=1))
        borrowed_connection = None
        if borrowed:
            def begin():
                connection = database.get_connection()
                connection.execute("BEGIN")
                return connection
            borrowed_connection = await asyncio.to_thread(begin)
        try:
            try:
                if seam == "durable":
                    result = await controller._run_durable_db_call(durable_operation)
                elif seam == "canvas":
                    result = await asyncio.to_thread(canvas._service_call, "quota_usage", scope)
                else:
                    result = await policy_coordinator._run_repository_call(policy_operation)
            except (RuntimeError, asyncio.CancelledError):
                assert outcome != "complete"
            else:
                assert outcome == "complete"
                assert result == "complete"
            if borrowed:
                def check_borrowed():
                    assert database.get_connection() is borrowed_connection
                    assert borrowed_connection.in_transaction
                    assert borrowed_connection.execute("SELECT 1").fetchone()[0] == 1
                await asyncio.to_thread(check_borrowed)
            else:
                assert database.registered_connection_count() == 2
        finally:
            if borrowed:
                def release_borrowed():
                    borrowed_connection.rollback()
                    database.close_connection()
                await asyncio.to_thread(release_borrowed)

    try:
        asyncio.run(exercise())
        assert database.registered_connection_count() == 2
        assert database.get_connection() is caller_connection
        assert observer_connection.execute("SELECT 1").fetchone()[0] == 1
    finally:
        store.end_app_runtime()
        database.close_connection()
        observer.close_connection()


@pytest.mark.asyncio
async def test_run_agent_reply_without_factory_passes_no_library_provider():
    """Default construction (no factory) keeps the pre-task-1337 handoff:
    run_reply receives `library_provider=None`."""
    store = ConsoleChatStore()
    gateway = RecordingStreamingGateway()
    controller = ConsoleChatController(
        store=store, provider_gateway=gateway, agent_runtime_enabled=True
    )
    bridge_calls = []

    def run_reply(**kwargs):
        bridge_calls.append(kwargs)
        return "run-test", RunOutcome(status=RUN_DONE, steps=[], final_text="ok")

    controller._agent_bridge = SimpleNamespace(run_reply=run_reply)
    _arm_session(store)

    await controller.submit_draft("hello")

    assert len(bridge_calls) == 1
    assert bridge_calls[0]["library_provider"] is None


@pytest.mark.asyncio
async def test_library_provider_factory_refreshes_per_run_without_rebuilding_bridge():
    """Per-run freshness issues a new provider/authority on the cached bridge."""
    store = ConsoleChatStore()
    store.library_policy_coordinator = _AllowedLibraryCoordinator()
    gateway = RecordingStreamingGateway()
    from tldw_chatbook.Agents.library_tool_provider import LibraryToolProvider

    first_provider = LibraryToolProvider(_ControllerLibraryService())
    second_provider = LibraryToolProvider(_ControllerLibraryService())
    offerings = [first_provider, second_provider]

    controller = ConsoleChatController(
        store=store,
        provider_gateway=gateway,
        agent_runtime_enabled=True,
        library_provider_factory=lambda _context: offerings.pop(0),
    )
    bridge_calls = []

    def run_reply(**kwargs):
        bridge_calls.append(kwargs)
        return "run-test", RunOutcome(status=RUN_DONE, steps=[], final_text="ok")

    cached_bridge = SimpleNamespace(run_reply=run_reply)
    controller._agent_bridge = cached_bridge
    _arm_session(store)

    await controller.submit_draft("first")
    await controller.submit_draft("second")

    assert len(bridge_calls) == 2
    assert bridge_calls[0]["library_provider"] is first_provider
    assert bridge_calls[1]["library_provider"] is second_provider
    assert first_provider.authenticates_builtin_authority(
        bridge_calls[0]["library_authority"]
    )
    assert second_provider.authenticates_builtin_authority(
        bridge_calls[1]["library_authority"]
    )
    assert controller._agent_bridge is cached_bridge


@pytest.mark.asyncio
async def test_library_provider_factory_failure_degrades_to_no_provider():
    """A raising factory must never break a send: the run proceeds with
    `library_provider=None` (no Library tools that run)."""
    store = ConsoleChatStore()
    gateway = RecordingStreamingGateway()

    def factory(_context):
        raise RuntimeError("config exploded")

    controller = ConsoleChatController(
        store=store,
        provider_gateway=gateway,
        agent_runtime_enabled=True,
        library_provider_factory=factory,
    )
    bridge_calls = []

    def run_reply(**kwargs):
        bridge_calls.append(kwargs)
        return "run-test", RunOutcome(status=RUN_DONE, steps=[], final_text="ok")

    controller._agent_bridge = SimpleNamespace(run_reply=run_reply)
    _arm_session(store)

    result = await controller.submit_draft("hello")

    assert result.accepted
    assert bridge_calls[0]["library_provider"] is None


# ---------------------------------------------------------------------------
# task-1337, plan Task 8: Console MCP bypass prevention
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_compose_mcp_provider_excludes_console_shadowed_builtin_names():
    """The Console-composed MCP provider drops the current descriptor tools
    plus five legacy readers from the
    `builtin:tldw_chatbook` source -- the Console serves Library retrieval
    through its own direct/RAG provider (either mode), so the MCP copies
    would be an ungoverned duplicate. Same-named external/local profile
    tools stay; the unrelated built-in stays; the exclusion set is
    mode-independent (`_compose_mcp_provider` takes no mode argument)."""
    from Tests.Agents.test_mcp_tool_provider import (
        FakeMCPService,
        _catalog_record,
        _tool_dict,
    )
    from tldw_chatbook.Chat.console_chat_controller import (
        CONSOLE_MCP_BUILTIN_RAW_NAME_EXCLUSIONS,
    )
    from tldw_chatbook.Library.library_tool_contract import LIBRARY_TOOL_DESCRIPTORS

    # The exclusion set is exactly descriptor names + the five legacy names;
    # the legacy names must NEVER join the shared descriptor table.
    assert CONSOLE_MCP_BUILTIN_RAW_NAME_EXCLUSIONS == frozenset(
        set(LIBRARY_TOOL_DESCRIPTORS)
        | {
            "search_rag",
            "search_notes",
            "search_conversations",
            "get_conversation_history",
            "export_conversation",
        }
    )
    assert "search_rag" not in LIBRARY_TOOL_DESCRIPTORS

    inventory = {
        "tools": [
            *(
                _tool_dict(name)
                for name in sorted(CONSOLE_MCP_BUILTIN_RAW_NAME_EXCLUSIONS)
            ),
            # TASK-34100.5: ``chat_with_llm`` is never offered (the direct
            # runtime refuses it), so the surviving sample is another built-in.
            _tool_dict("chat_with_character"),
        ]
    }
    service = FakeMCPService(
        inventory=inventory,
        catalog_records=[_catalog_record("docs", [_tool_dict("library_list_media")])],
    )
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())
    bind_app(controller, SimpleNamespace(unified_mcp_service=service))

    provider = await controller._compose_mcp_provider()

    assert provider is not None
    names = {entry.name for entry in provider.list_catalog()}
    assert names == {
        "mcp__tldw_chatbook__chat_with_character",
        "mcp__docs__library_list_media",
    }


def test_mcp_provider_session_and_persistent_paths_use_named_profile():
    from tldw_chatbook.MCP.hub_tool_catalog import HubTool

    class RecordingService:
        def __init__(self):
            self.calls = []

        def is_session_approved(
            self, server_key, tool_name, *, profile_id="default"
        ):
            self.calls.append(("read", server_key, tool_name, profile_id))
            return False

        def approve_for_session(
            self, server_key, tool_name, *, profile_id="default"
        ):
            self.calls.append(("session", server_key, tool_name, profile_id))

        def set_tool_state(
            self,
            server_key,
            tool_name,
            state,
            *,
            tool,
            profile_id="default",
        ):
            self.calls.append(
                ("persistent", server_key, tool_name, state, profile_id)
            )

    loop = asyncio.new_event_loop()
    try:
        service = RecordingService()
        provider = controller_module.MCPToolProvider(
            service=service,
            main_loop=loop,
            profile_id_provider=lambda: "research",
        )
        tool = HubTool(
            server_key="local:docs",
            server_label="Docs",
            source="local",
            name="search",
            description="Search docs",
            input_schema={"type": "object"},
            tags=(),
            stale=False,
            executable=True,
        )
        provider._execute = lambda *_args, **_kwargs: ToolResult(ok=True)

        provider._is_session_approved_safe(tool)
        provider._apply_verdict("approve_session", tool, {})
        provider._apply_verdict("always_allow", tool, {})

        assert service.calls == [
            ("read", "local:docs", "search", "research"),
            ("read", "local:docs", "search", "research"),
            ("session", "local:docs", "search", "research"),
            ("persistent", "local:docs", "search", "allow", "research"),
        ]
    finally:
        loop.close()


@pytest.mark.asyncio
async def test_agent_provider_composition_captures_one_named_profile_for_mcp_and_builtin(
    monkeypatch,
):
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())
    bind_app(controller, SimpleNamespace(unified_mcp_service=object()))
    captured = {}

    async def compose_mcp(*_args, **kwargs):
        captured["mcp"] = kwargs["profile_id_provider"]()
        return None

    def compose_local(*_args, **_kwargs):
        return None, None

    def build_gate(_service, *, profile_id="default"):
        captured["builtin"] = profile_id
        return SimpleNamespace()

    monkeypatch.setattr(controller, "_compose_mcp_provider", compose_mcp)
    monkeypatch.setattr(controller, "_compose_local_provider", compose_local)
    monkeypatch.setattr(controller_module, "build_builtin_gate", build_gate)
    context = SimpleNamespace(
        tool_policy_profile_id="research",
        persona_policy_rules=None,
        mcp_tool_maximum=None,
        mcp_definition_maximum={},
        mcp_definition_capture="captured",
        skill_context_maximum={},
    )

    await controller._compose_agent_request_providers(
        session_id="session-1",
        project_selection=None,
        project_authority_guard=None,
        turn_context=context,
        admitted_roots=(),
    )

    assert captured == {"mcp": "research", "builtin": "research"}


# -----------------------------------------------------------------------------
# PR3a-1 Task 6b (audit F3): a surviving child's spend must not vanish silently
# -----------------------------------------------------------------------------
#
# The agent path attaches usage exactly ONCE, the instant `run_reply` returns.
# A fleet child that outlives its turn keeps streaming into the SAME
# `ConsoleProviderStreamSignals`, so every payload it closes out afterwards is
# appended to an object nobody reads again: the user is billed, and the chip
# and the message row never show it. Re-attaching needs a "last child done"
# signal the bridge does not emit (PR 3a-2 builds it for auto-wake), so 3a-1's
# job is to make the loss OBSERVABLE, not to fix it.


@pytest.mark.asyncio
async def test_a_survivors_post_turn_spend_is_readable_not_silently_dropped():
    from tldw_chatbook.Chat.console_provider_gateway import (
        ConsoleProviderStreamSignals,
    )

    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())
    session = store.ensure_session()
    store.append_message(session.id, role=ConsoleMessageRole.USER, content="hi")
    placeholder = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content=""
    )

    signals = ConsoleProviderStreamSignals()
    signals.record_usage_payload({"prompt_tokens": 100, "completion_tokens": 20})
    signals.close_usage_call()
    resolution = SimpleNamespace(provider="openai", model="gpt-4o")

    outcome = RunOutcome(status=RUN_DONE, steps=[], final_text="done")
    await controller._finalize_agent_reply(
        placeholder.id,
        session.id,
        outcome,
        variant_mode=False,
        stream_signals=signals,
        resolution=resolution,
    )

    assert store.get_message(placeholder.id).usage.total_tokens == 120
    assert controller.unattributed_fleet_tokens(session.id) == 0

    # The turn is over. The survivor makes one more provider call.
    signals.record_usage_payload({"prompt_tokens": 40, "completion_tokens": 5})
    signals.close_usage_call()

    # Pinned as the KNOWN 3a-1 limitation, not as desirable: the message
    # row is deliberately not re-attached here (that is 3a-2's signal).
    assert store.get_message(placeholder.id).usage.total_tokens == 120

    assert controller.unattributed_fleet_tokens(session.id) == 45, (
        "the survivor's spend was billed and is visible nowhere"
    )


@pytest.mark.asyncio
async def test_re_attaching_the_same_signals_is_idempotent():
    """Recorded for PR 3a-2, which will do exactly this on last-child-done.

    `_attach_stream_usage` recomputes the TOTAL from every payload and
    `set_message_usage` REPLACES -- so a second attach is a replace, not an
    add. 3a-2 inherits a safe path; this pins it so a later refactor to
    accumulate-in-place cannot quietly double-bill.
    """
    from tldw_chatbook.Chat.console_provider_gateway import (
        ConsoleProviderStreamSignals,
    )

    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())
    session = store.ensure_session()
    store.append_message(session.id, role=ConsoleMessageRole.USER, content="hi")
    placeholder = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content=""
    )

    signals = ConsoleProviderStreamSignals()
    signals.record_usage_payload({"prompt_tokens": 100, "completion_tokens": 20})
    signals.close_usage_call()
    resolution = SimpleNamespace(provider="openai", model="gpt-4o")

    outcome = RunOutcome(status=RUN_DONE, steps=[], final_text="done")
    await controller._finalize_agent_reply(
        placeholder.id,
        session.id,
        outcome,
        variant_mode=False,
        stream_signals=signals,
        resolution=resolution,
    )
    assert store.get_message(placeholder.id).usage.total_tokens == 120

    signals.record_usage_payload({"prompt_tokens": 40, "completion_tokens": 5})
    signals.close_usage_call()
    controller._attach_stream_usage(placeholder.id, signals, resolution, partial=False)

    assert store.get_message(placeholder.id).usage.total_tokens == 165, (
        "a second attach must REPLACE with the recomputed total, not add"
    )


@pytest.mark.asyncio
async def test_unattributed_fleet_tokens_is_zero_for_an_unwatched_session():
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())
    session = store.ensure_session()
    assert controller.unattributed_fleet_tokens(session.id) == 0
    assert controller.unattributed_fleet_tokens("no-such-session") == 0


@pytest.mark.asyncio
async def test_accepted_send_survives_prompt_history_maintenance_refusal():
    from tldw_chatbook.Chat import prompt_history
    from tldw_chatbook.Backup_Recovery import raw_participants as raw

    # The raw guard checks the history path against the bound config's data
    # directory (b5251e9a6e), which a stubbed default path cannot satisfy, so
    # use the path production selects (the sandbox profile's).
    selected = prompt_history.default_prompt_history_path()
    before = selected.read_bytes() if selected.exists() else None
    history = prompt_history.PromptHistory(selected)
    participant = raw._raw_participant(history)
    participant.close_admission()
    controller = ConsoleChatController(store=ConsoleChatStore(), provider_gateway=StreamingGateway())
    controller.prompt_history = history
    try:
        result = await controller.submit_draft("accepted despite history refusal")
        assert result.accepted
        assert history.size == 0
        assert history.persistence_error == "RecoveryRequired"
        assert (selected.read_bytes() if selected.exists() else None) == before
    finally:
        participant.resume()
# Thinking capture is exercised at the real direct-provider consumer seam so
# a regression that sends typed items into ``append_stream_chunk`` fails here.
@pytest.mark.asyncio
async def test_direct_stream_pairs_typed_thinking_with_visible_answer() -> None:
    gateway = ThinkingStreamingGateway(
        ProviderThinkingDelta(
            text="private plan",
            provider="llama_cpp",
            model="test-model",
            protocol="chat_completions",
            source_format="start_anchored_think",
        ),
        "visible answer",
    )
    store = ConsoleChatStore()
    thinking_tokens: list[int | None] = []
    original_replace = store.replace_message_thinking

    def record_thinking_token(message_id, envelope, *, generation_token=None, **kwargs):
        thinking_tokens.append(generation_token)
        return original_replace(
            message_id,
            envelope,
            generation_token=generation_token,
            **kwargs,
        )

    store.replace_message_thinking = record_thinking_token
    controller = ConsoleChatController(store=store, provider_gateway=gateway)

    result = await controller.submit_draft("hello")

    assistant = next(
        message
        for message in store.messages_for_session(store.active_session_id)
        if message.role is ConsoleMessageRole.ASSISTANT
    )
    assert result.accepted is True
    assert assistant.content == "visible answer"
    assert assistant.status == "complete"
    assert assistant.thinking is not None
    assert len(assistant.thinking.blocks) == 1
    assert assistant.thinking.blocks[0].text == "private plan"
    assert assistant.thinking.blocks[0].status == "complete"
    assert thinking_tokens
    assert len(set(thinking_tokens)) == 1
    assert type(thinking_tokens[0]) is int


@pytest.mark.asyncio
async def test_direct_stream_failure_settles_captured_thinking_as_failed() -> None:
    gateway = ThinkingStreamingGateway(
        ProviderProprietaryThinkingEvidence(
            provider="moonshot",
            model="kimi",
            protocol="chat_completions",
            source_format="reasoning_content",
        ),
        RuntimeError("provider exploded"),
    )
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=gateway)

    await controller.submit_draft("hello")

    assistant = next(
        message
        for message in store.messages_for_session(store.active_session_id)
        if message.role is ConsoleMessageRole.ASSISTANT
    )
    assert assistant.content == ""
    assert assistant.status == "failed"
    assert assistant.thinking is not None
    assert assistant.thinking.blocks[0].visibility == "proprietary"
    assert assistant.thinking.blocks[0].status == "failed"


@pytest.mark.asyncio
async def test_retry_with_only_thinking_evidence_reaches_failed_terminal() -> None:
    store = ConsoleChatStore()
    controller = ConsoleChatController(
        store=store, provider_gateway=FailingStreamingGateway()
    )
    await controller.submit_draft("hello")
    failed = _last_failed_assistant(store)
    controller.provider_gateway = ThinkingStreamingGateway(
        ProviderThinkingDelta(
            text="retry plan",
            provider="llama_cpp",
            model="test-model",
            protocol="chat_completions",
            source_format="start_anchored_think",
        )
    )

    result = await controller.retry_message(failed.id)

    retried = store.get_message(failed.id)
    assert result.accepted is True
    assert retried.status == "failed"
    assert retried.content == ""
    assert retried.thinking is not None
    assert retried.thinking.blocks[0].status == "failed"


@pytest.mark.asyncio
async def test_answer_only_retry_does_not_reuse_prior_failed_thinking() -> None:
    store = ConsoleChatStore()
    controller = ConsoleChatController(
        store=store,
        provider_gateway=ThinkingStreamingGateway(
            ProviderThinkingDelta(
                text="failed attempt",
                provider="llama_cpp",
                model="test-model",
                protocol="chat_completions",
                source_format="start_anchored_think",
            ),
            RuntimeError("provider exploded"),
        ),
    )
    await controller.submit_draft("hello")
    failed = _last_failed_assistant(store)
    assert failed.thinking is not None
    controller.provider_gateway = StreamingGateway()

    result = await controller.retry_message(failed.id)

    retried = store.get_message(failed.id)
    assert result.accepted is True
    assert retried.status == "complete"
    assert retried.content == "hello"
    assert retried.thinking is None


@pytest.mark.asyncio
async def test_thinking_backend_preflight_runs_before_direct_provider_contact() -> None:
    gateway = ThinkingStreamingGateway("must not be contacted")
    store = ConsoleChatStore(persistence=FakePersistence())
    controller = ConsoleChatController(store=store, provider_gateway=gateway)

    await controller.submit_draft("hello")

    assert gateway.provider_contacts == 0


class _UnsupportedThinkingPersistence:
    """Delegate every persistence operation except thinking V1 support."""

    def __init__(self, delegate: ChatPersistenceService) -> None:
        self._delegate = delegate
        self.db = delegate.db

    @staticmethod
    def thinking_round_trip_version() -> int:
        return 0

    def __getattr__(self, name: str):
        return getattr(self._delegate, name)


def _seed_durable_generation_with_private_state(
    store: ConsoleChatStore,
    session_id: str,
    *,
    status: str,
) -> ConsoleChatMessage:
    store.append_message(
        session_id,
        role=ConsoleMessageRole.USER,
        content="question",
        persist=True,
    )
    assistant = store.append_message(
        session_id,
        role=ConsoleMessageRole.ASSISTANT,
        content="prior answer",
        persist=True,
    )
    capture = ThinkingCapture(assistant_owner_id=assistant.id)
    capture.observe(
        ProviderThinkingDelta(
            text="private prior reasoning",
            provider="llama_cpp",
            model="reasoner",
            protocol="chat_completions",
            source_format="start_anchored_think",
        )
    )
    owned = store._message_or_raise(assistant.id)
    owned.thinking = capture.settle(
        "failed" if status == "failed" else "complete"
    ).envelope
    owned.provider_continuation = _controller_history_checkpoint(
        "PREFLIGHT-PRIVATE-CANARY"
    )
    owned.status = status
    owned.assistant_generation_state = status
    assert store.persist_selected_generation(assistant.id) is True
    selected = store._generation_variant(owned)
    owned.variants = ConsoleVariantSet.from_generations(
        turn_id=owned.id,
        generations=[replace(selected, content="older answer"), selected],
        selected_index=1,
    )
    return store.get_message(assistant.id)


@pytest.mark.asyncio
async def test_agent_retry_preflight_preserves_selected_generation_exactly(
    tmp_path,
) -> None:
    chat_db = CharactersRAGDB(tmp_path / "retry-chat.sqlite", "retry-preflight")
    runs_db = AgentRunsDB(tmp_path / "retry-runs.sqlite", client_id="retry-preflight")
    try:
        persistence = ChatPersistenceService(chat_db)
        store = ConsoleChatStore(persistence=persistence)
        session = _arm_session(store)
        failed = _seed_durable_generation_with_private_state(
            store, session.id, status="failed"
        )
        gateway = ThinkingStreamingGateway("must not be contacted")
        bridge = ConsoleAgentBridge(
            agent_runs_db=runs_db,
            store=store,
            provider_gateway=gateway,
        )
        controller = ConsoleChatController(
            store=store,
            provider_gateway=gateway,
            agent_bridge=bridge,
            agent_runtime_enabled=True,
        )
        before_live = copy.deepcopy(store._message_or_raise(failed.id))
        before_row = copy.deepcopy(
            chat_db.get_message_by_id(failed.persisted_message_id)
        )
        store.persistence = _UnsupportedThinkingPersistence(persistence)

        result = await controller.retry_message(failed.id)

        after_live = store._message_or_raise(failed.id)
        after_row = chat_db.get_message_by_id(failed.persisted_message_id)
        assert result.accepted is False
        assert gateway.provider_contacts == 0
        assert after_live == before_live
        assert after_row == before_row
        assert after_row["thinking_blocks_json"] == before_row["thinking_blocks_json"]
        assert (
            after_row["provider_continuation_json"]
            == (before_row["provider_continuation_json"])
        )
        assert after_row["version"] == before_row["version"]
    finally:
        runs_db.close()
        chat_db.close_connection()


@pytest.mark.asyncio
async def test_agent_regenerate_preflight_does_not_create_a_sibling(
    tmp_path,
) -> None:
    chat_db = CharactersRAGDB(
        tmp_path / "regenerate-chat.sqlite", "regenerate-preflight"
    )
    runs_db = AgentRunsDB(
        tmp_path / "regenerate-runs.sqlite", client_id="regenerate-preflight"
    )
    try:
        persistence = ChatPersistenceService(chat_db)
        store = ConsoleChatStore(persistence=persistence)
        session = _arm_session(store)
        original = _seed_durable_generation_with_private_state(
            store, session.id, status="complete"
        )
        gateway = ThinkingStreamingGateway("must not be contacted")
        bridge = ConsoleAgentBridge(
            agent_runs_db=runs_db,
            store=store,
            provider_gateway=gateway,
        )
        controller = ConsoleChatController(
            store=store,
            provider_gateway=gateway,
            agent_bridge=bridge,
            agent_runtime_enabled=True,
        )
        before_live = copy.deepcopy(store._message_or_raise(original.id))
        before_path = store.active_path_message_ids(session.id)
        before_rows = copy.deepcopy(
            chat_db.get_messages_for_conversation(
                session.persisted_conversation_id, limit=100
            )
        )
        store.persistence = _UnsupportedThinkingPersistence(persistence)

        result = await controller.regenerate_message(original.id)

        assert result.accepted is False
        assert gateway.provider_contacts == 0
        assert store._message_or_raise(original.id) == before_live
        assert store.active_path_message_ids(session.id) == before_path
        assert (
            chat_db.get_messages_for_conversation(
                session.persisted_conversation_id, limit=100
            )
            == before_rows
        )
    finally:
        runs_db.close()
        chat_db.close_connection()


def _reload_console_message(
    db: CharactersRAGDB,
    *,
    conversation_id: str,
    active_leaf_persisted_id: str,
) -> ConsoleChatMessage:
    rows = db.get_messages_for_conversation(conversation_id, limit=100)
    nodes = [
        ConsoleChatMessage(
            id=str(row["id"]),
            role=ConsoleMessageRole(str(row["role"])),
            content=str(row.get("content") or ""),
            persisted_message_id=str(row["id"]),
            parent_message_id=row.get("parent_message_id"),
        )
        for row in rows
    ]
    restored = ConsoleChatStore(persistence=ChatPersistenceService(db))
    restored.restore_persisted_session(
        title="thinking-race-reload",
        workspace_id=None,
        persisted_conversation_id=conversation_id,
        all_nodes=nodes,
        active_leaf_persisted_id=active_leaf_persisted_id,
    )
    return restored.get_message(active_leaf_persisted_id)


@pytest.mark.asyncio
async def test_direct_stop_after_typed_yield_persists_stopped_thinking(
    tmp_path,
) -> None:
    """A delivered typed item must be captured before the Stop poll wins."""

    class YieldThenStopGateway(ThinkingStreamingGateway):
        def __init__(self) -> None:
            super().__init__()
            self.controller = None
            self.session_id = None

        def stream_chat(self, resolution, messages, **kwargs):
            event = ProviderThinkingDelta(
                text="delivered before stop",
                provider="llama_cpp",
                model="test-model",
                protocol="chat_completions",
                source_format="start_anchored_think",
            )
            controller = self.controller
            session_id = self.session_id

            class DeliveredItem:
                delivered = False

                def __aiter__(self):
                    return self

                async def __anext__(self):
                    if self.delivered:
                        raise StopAsyncIteration
                    self.delivered = True
                    delivered = asyncio.get_running_loop().create_future()

                    def deliver_then_stop() -> None:
                        # Completing ``__anext__`` makes the typed event the
                        # consumer's next item. Stop is set in the same loop
                        # callback before the consumer can poll it.
                        delivered.set_result(event)
                        controller._signal_stop(session_id=session_id)

                    asyncio.get_running_loop().call_soon(deliver_then_stop)
                    return await delivered

            return DeliveredItem()

    db = CharactersRAGDB(tmp_path / "direct-thinking-stop.sqlite", "thinking-stop")
    try:
        gateway = YieldThenStopGateway()
        store = ConsoleChatStore(persistence=ChatPersistenceService(db))
        controller = ConsoleChatController(store=store, provider_gateway=gateway)
        session = _arm_session(store)
        gateway.controller = controller
        gateway.session_id = session.id

        result = await controller.submit_draft("hello", session_id=session.id)

        assistant = next(
            message
            for message in store.messages_for_session(session.id)
            if message.role is ConsoleMessageRole.ASSISTANT
        )
        assert result.accepted is True
        assert assistant.status == "stopped"
        assert assistant.content == ""
        assert assistant.thinking is not None
        assert assistant.thinking.blocks[0].status == "stopped"
        assert assistant.persisted_message_id is not None
        assert session.persisted_conversation_id is not None

        reloaded = _reload_console_message(
            db,
            conversation_id=session.persisted_conversation_id,
            active_leaf_persisted_id=assistant.persisted_message_id,
        )
        assert reloaded.content == ""
        assert reloaded.thinking is not None
        assert reloaded.thinking.blocks[0].text == "delivered before stop"
        assert reloaded.thinking.blocks[0].status == "stopped"
    finally:
        db.close_connection()


class _CountingGenerationPersistence:
    """Count generation projections and optionally pause the next writer."""

    def __init__(self, delegate: ChatPersistenceService) -> None:
        self._delegate = delegate
        self.db = delegate.db
        self._count_lock = threading.Lock()
        self.projection_attempts = 0
        self.projection_commits = 0
        self._block_next = False
        self.writer_entered = threading.Event()
        self.writer_release = threading.Event()

    def arm_next_writer(self) -> None:
        self._block_next = True
        self.writer_entered.clear()
        self.writer_release.clear()

    def replace_assistant_generation_projection(self, **kwargs):
        return self._write_generation(
            self._delegate.replace_assistant_generation_projection, kwargs
        )

    def replace_assistant_generation_projection_with_contributions(self, **kwargs):
        return self._write_generation(
            self._delegate.replace_assistant_generation_projection_with_contributions,
            kwargs,
        )

    def _write_generation(self, writer, kwargs):
        with self._count_lock:
            self.projection_attempts += 1
            should_block = self._block_next
            self._block_next = False
        if should_block:
            self.writer_entered.set()
            assert self.writer_release.wait(timeout=3)
        version = writer(**kwargs)
        with self._count_lock:
            self.projection_commits += 1
        return version

    def __getattr__(self, name: str):
        return getattr(self._delegate, name)


def _durable_streaming_generation(
    tmp_path,
    *,
    name: str,
) -> tuple[
    CharactersRAGDB,
    ConsoleChatStore,
    object,
    ConsoleChatMessage,
    object,
    int,
]:
    db = CharactersRAGDB(tmp_path / f"{name}.sqlite", name)
    persistence = ChatPersistenceService(db)
    store = ConsoleChatStore(persistence=persistence)
    session = _arm_session(store)
    store.append_message(
        session.id,
        role=ConsoleMessageRole.USER,
        content="question",
        persist=True,
    )
    assistant = store.append_message(
        session.id,
        role=ConsoleMessageRole.ASSISTANT,
        content="paired answer",
        persist=True,
    )
    checkpoint = _controller_history_checkpoint("LOCKED-PRIVATE-CANARY")
    owned = store._message_or_raise(assistant.id)
    owned.provider_continuation = checkpoint
    assert store.persist_selected_generation(assistant.id) is True
    initial_row = db.get_message_by_id(assistant.persisted_message_id)
    assert initial_row is not None
    owned.status = "streaming"
    owned.assistant_generation_state = "streaming"
    return db, store, session, assistant, checkpoint, int(initial_row["version"])


def _terminal_thinking(assistant_id: str, status: str):
    capture = ThinkingCapture(assistant_owner_id=assistant_id)
    capture.observe(
        ProviderThinkingDelta(
            text="late serialized evidence",
            provider="llama_cpp",
            model="reasoner",
            protocol="chat_completions",
            source_format="start_anchored_think",
        )
    )
    return capture.settle(status).envelope


def _install_retryable_dispatch_recovery(
    store: ConsoleChatStore,
    session,
    assistant: ConsoleChatMessage,
) -> None:
    user = next(
        message
        for message in store.messages_for_session(session.id)
        if message.role is ConsoleMessageRole.USER
    )
    destination = ConsoleResolvedDestination(
        provider="llama_cpp",
        model="test-model",
        endpoint_identity="http://127.0.0.1:9099",
        egress_class=ConsoleEgressClass.ON_DEVICE,
    )
    checkpoint = ConsoleDispatchCheckpoint(
        assistant_message_id=assistant.id,
        user_message_id=user.id,
        conversation_id=session.persisted_conversation_id or session.id,
        preparation_id="recovery-preparation",
        attempt_id="prior-attempt",
        state=ConsoleDispatchCheckpointState.ACCEPTED,
        checkpoint_revision=1,
        user_message_version=1,
        assistant_message_version=1,
        origin="manual",
        queue_entry_id=None,
        frozen_authority=_library_authority("prior-attempt"),
        resolved_destination=destination,
        reconstructability=ConsoleDispatchReconstructability(True, True, True, None),
    )
    store._dispatch_recoveries_by_session[session.id] = (
        console_dispatch_recovery_from_checkpoint(checkpoint)
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal_status", ["stopped", "failed"])
async def test_dispatch_recovery_preflight_preserves_prior_generation_token(
    tmp_path,
    monkeypatch,
    terminal_status: str,
) -> None:
    db, store, session, assistant, checkpoint, _ = _durable_streaming_generation(
        tmp_path,
        name=f"recovery-preflight-{terminal_status}",
    )
    try:
        owned = store._message_or_raise(assistant.id)
        owned.status = terminal_status
        owned.assistant_generation_state = terminal_status
        assert store.persist_selected_generation(assistant.id) is True
        before_row = copy.deepcopy(db.get_message_by_id(assistant.persisted_message_id))
        before_live = store.get_message(assistant.id)
        prior_token = store.begin_generation_attempt(assistant.id)
        _install_retryable_dispatch_recovery(store, session, assistant)

        gateway = ThinkingStreamingGateway()
        resolution = await gateway.resolve_for_send(None)
        context = controller_module._DispatchRetryContext(
            resolution=resolution,
            authority=_library_authority("replacement-attempt"),
            destination=resolution.resolved_destination,
            provider_messages=[],
            turn_context=None,
        )
        controller = ConsoleChatController(store=store, provider_gateway=gateway)

        async def resolve_context(*_args, **_kwargs):
            return context

        monkeypatch.setattr(
            controller, "_resolve_dispatch_retry_context", resolve_context
        )
        store.persistence = _UnsupportedThinkingPersistence(store.persistence)

        result = await controller.retry_dispatch_recovery(session.id)

        assert result.accepted is False
        assert gateway.provider_contacts == 0
        assert store.get_message(assistant.id) == before_live
        assert db.get_message_by_id(assistant.persisted_message_id) == before_row
        assert store._generation_attempt_is_current(assistant.id, prior_token)

        store.settle_message_thinking(
            assistant.id,
            _terminal_thinking(assistant.id, terminal_status),
            generation_token=prior_token,
        )

        after_row = db.get_message_by_id(assistant.persisted_message_id)
        assert after_row is not None and before_row is not None
        assert int(after_row["version"]) == int(before_row["version"]) + 1
        reloaded = _reload_console_message(
            db,
            conversation_id=session.persisted_conversation_id,
            active_leaf_persisted_id=assistant.persisted_message_id,
        )
        assert reloaded.content == "paired answer"
        assert reloaded.assistant_generation_state == terminal_status
        assert reloaded.thinking is not None
        assert reloaded.thinking.blocks[0].text == "late serialized evidence"
        assert reloaded.thinking.blocks[0].status == terminal_status
        assert reloaded.provider_continuation == checkpoint
    finally:
        db.close_connection()


@pytest.mark.parametrize("issue_newer_token", [False, True])
def test_dispatch_recovery_release_invalidates_only_exact_replacement_token(
    issue_newer_token: bool,
) -> None:
    store = ConsoleChatStore()
    session = _arm_session(store)
    store.append_message(
        session.id,
        role=ConsoleMessageRole.USER,
        content="question",
    )
    assistant = store.append_message(
        session.id,
        role=ConsoleMessageRole.ASSISTANT,
        content="prior answer",
    )
    _install_retryable_dispatch_recovery(store, session, assistant)
    claimed = store.claim_dispatch_recovery_action(
        session.id,
        ConsoleDispatchRecoveryActionId.RETRY_RESPONSE,
    )
    assert claimed is not None
    replacement_token = store.begin_generation_attempt(assistant.id)
    newer_token = (
        store.begin_generation_attempt(assistant.id) if issue_newer_token else None
    )

    assert store.release_dispatch_recovery_action(
        session.id,
        assistant.id,
        generation_token=replacement_token,
    )

    if newer_token is None:
        assert not store._generation_attempt_is_current(assistant.id, replacement_token)
    else:
        assert store._generation_attempt_is_current(assistant.id, newer_token)


@pytest.mark.asyncio
@pytest.mark.parametrize("issue_newer_token", [False, True])
async def test_accepted_turn_settlement_rollback_uses_issued_generation_token(
    monkeypatch: pytest.MonkeyPatch,
    issue_newer_token: bool,
) -> None:
    """The normal accepted-turn rollback must fence its detached stream."""

    store = ConsoleChatStore()
    session = _arm_session(store)
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())
    issued: dict[str, int | str | None] = {}

    async def fail_after_token(*_args, **kwargs):
        assistant_id = str(kwargs["assistant_message_id"])
        issued["assistant_id"] = assistant_id
        issued["replacement"] = store.begin_generation_attempt(assistant_id)
        issued["newer"] = (
            store.begin_generation_attempt(assistant_id) if issue_newer_token else None
        )
        raise ConsoleDispatchSettlementError("injected settlement failure")

    monkeypatch.setattr(controller, "_stream_assistant_response", fail_after_token)

    with pytest.raises(ConsoleDispatchSettlementError):
        await controller.submit_draft("accepted rollback", session_id=session.id)

    assistant_id = str(issued["assistant_id"])
    replacement = int(issued["replacement"])
    newer = issued["newer"]
    if newer is None:
        assert not store._generation_attempt_is_current(assistant_id, replacement)
    else:
        assert store._generation_attempt_is_current(assistant_id, int(newer))


@pytest.mark.parametrize("issue_newer_token", [False, True])
def test_stop_settlement_rollback_uses_issued_generation_token(
    monkeypatch: pytest.MonkeyPatch,
    issue_newer_token: bool,
) -> None:
    """Stop's generic settlement rollback must fence only its exact stream."""

    store = ConsoleChatStore()
    session = _arm_session(store)
    store.append_message(session.id, role=ConsoleMessageRole.USER, content="question")
    assistant = store.append_message(
        session.id,
        role=ConsoleMessageRole.ASSISTANT,
        content="prior answer",
    )
    _install_retryable_dispatch_recovery(store, session, assistant)
    claimed = store.claim_dispatch_recovery_action(
        session.id,
        ConsoleDispatchRecoveryActionId.RETRY_RESPONSE,
    )
    assert claimed is not None
    replacement = store.begin_generation_attempt(assistant.id)
    newer = store.begin_generation_attempt(assistant.id) if issue_newer_token else None
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())
    controller._active_assistant_message_ids[session.id] = assistant.id
    controller._set_run_state(
        ConsoleRunState(ConsoleRunStatus.STREAMING, "Streaming response."),
        session_id=session.id,
    )

    def fail_stop(*_args, **_kwargs):
        raise ConsoleDispatchSettlementError("injected stop settlement failure")

    monkeypatch.setattr(controller, "_mark_stream_stopped", fail_stop)

    assert controller.stop_active_run(record_user_stop=False) is True
    if newer is None:
        assert not store._generation_attempt_is_current(assistant.id, replacement)
    else:
        assert store._generation_attempt_is_current(assistant.id, newer)


def _wait_for_generation_owner_users(
    store: ConsoleChatStore,
    message_id: str,
    minimum_users: int,
) -> None:
    """Wait until the scoped owner registry contains holder plus waiters."""
    deadline = time.monotonic() + 3
    while store._generation_runtime_counts(message_id)[1] < minimum_users:
        assert time.monotonic() < deadline
        time.sleep(0.001)


@pytest.mark.parametrize("terminal_status", ["stopped", "failed"])
def test_late_settlement_decision_serializes_with_terminal_commit(
    tmp_path,
    terminal_status,
) -> None:
    """A nonterminal decision cannot race past a stopped/failed projection."""
    db, store, session, assistant, checkpoint, initial_version = (
        _durable_streaming_generation(
            tmp_path,
            name=f"decision-{terminal_status}",
        )
    )
    persistence = _CountingGenerationPersistence(store.persistence)
    store.persistence = persistence
    envelope = _terminal_thinking(assistant.id, terminal_status)
    decision_passed = threading.Event()
    settlement_release = threading.Event()
    controller_attempted = threading.Event()
    original_replace = store._replace_message_thinking

    def pause_after_nonterminal_decision(message_id, thinking):
        decision_passed.set()
        assert settlement_release.wait(timeout=3)
        return original_replace(message_id, thinking)

    store._replace_message_thinking = pause_after_nonterminal_decision
    errors: list[BaseException] = []

    def settle_from_bridge() -> None:
        try:
            store.settle_message_thinking(assistant.id, envelope)
        except BaseException as exc:  # pragma: no cover - asserted below
            errors.append(exc)

    def settle_from_controller() -> None:
        try:
            controller_attempted.set()
            if terminal_status == "stopped":
                store.mark_message_stopped(assistant.id)
            else:
                store.mark_message_failed(assistant.id)
        except BaseException as exc:  # pragma: no cover - asserted below
            errors.append(exc)

    bridge_thread = threading.Thread(target=settle_from_bridge, daemon=True)
    controller_thread = threading.Thread(target=settle_from_controller, daemon=True)
    try:
        bridge_thread.start()
        assert decision_passed.wait(timeout=3)
        assert persistence.projection_attempts == 0
        owner_users = store._generation_runtime_counts(assistant.id)[1]
        controller_thread.start()
        assert controller_attempted.wait(timeout=3)
        _wait_for_generation_owner_users(store, assistant.id, owner_users + 1)
        controller_thread.join(timeout=0.25)
        terminal_committed_early = not controller_thread.is_alive()
        settlement_release.set()
        bridge_thread.join(timeout=3)
        controller_thread.join(timeout=3)

        assert terminal_committed_early is False
        assert not bridge_thread.is_alive()
        assert not controller_thread.is_alive()
        assert errors == []
        assert persistence.projection_attempts == 1
        assert persistence.projection_commits == 1

        settled = store.get_message(assistant.id)
        store.settle_message_thinking(assistant.id, settled.thinking)
        assert persistence.projection_attempts == 1
        row = db.get_message_by_id(assistant.persisted_message_id)
        assert row is not None
        assert row["version"] == initial_version + 1
        assert row["assistant_generation_state"] == terminal_status

        reloaded = _reload_console_message(
            db,
            conversation_id=session.persisted_conversation_id,
            active_leaf_persisted_id=assistant.persisted_message_id,
        )
        rows = db.get_messages_for_conversation(
            session.persisted_conversation_id, limit=100
        )
        assert sum(row["role"] == "assistant" for row in rows) == 1
        assert reloaded.content == "paired answer"
        assert reloaded.provider_continuation == checkpoint
        assert reloaded.thinking is not None
        assert reloaded.thinking.blocks[0].text == "late serialized evidence"
        assert reloaded.thinking.blocks[0].status == terminal_status
    finally:
        settlement_release.set()
        bridge_thread.join(timeout=1)
        if controller_thread.ident is not None:
            controller_thread.join(timeout=1)
        db.close_connection()
        # Both settle threads opened their own handles (TASK-45910).
        closed = db.close_idle_connections()
    assert closed


def test_late_settlement_waits_for_terminal_writer_without_conflict(tmp_path) -> None:
    """A bridge writer cannot compete with an in-flight terminal projection."""
    db, store, session, assistant, checkpoint, initial_version = (
        _durable_streaming_generation(tmp_path, name="writer-race")
    )
    persistence = _CountingGenerationPersistence(store.persistence)
    store.persistence = persistence
    envelope = _terminal_thinking(assistant.id, "stopped")
    errors: list[BaseException] = []
    bridge_attempted = threading.Event()
    persistence.arm_next_writer()

    def stop_from_controller() -> None:
        try:
            store.mark_message_stopped(assistant.id)
        except BaseException as exc:  # pragma: no cover - asserted below
            errors.append(exc)

    def settle_from_bridge() -> None:
        try:
            bridge_attempted.set()
            store.settle_message_thinking(assistant.id, envelope)
        except BaseException as exc:  # pragma: no cover - asserted below
            errors.append(exc)

    controller_thread = threading.Thread(target=stop_from_controller, daemon=True)
    bridge_thread = threading.Thread(target=settle_from_bridge, daemon=True)
    try:
        controller_thread.start()
        assert persistence.writer_entered.wait(timeout=3)
        owner_users = store._generation_runtime_counts(assistant.id)[1]
        bridge_thread.start()
        assert bridge_attempted.wait(timeout=3)
        _wait_for_generation_owner_users(store, assistant.id, owner_users + 1)
        bridge_thread.join(timeout=0.25)
        bridge_completed_early = not bridge_thread.is_alive()
        persistence.writer_release.set()
        controller_thread.join(timeout=3)
        bridge_thread.join(timeout=3)

        assert bridge_completed_early is False
        assert not controller_thread.is_alive()
        assert not bridge_thread.is_alive()
        assert errors == []
        assert persistence.projection_attempts == 2
        assert persistence.projection_commits == 2

        settled = store.get_message(assistant.id)
        store.settle_message_thinking(assistant.id, settled.thinking)
        assert persistence.projection_attempts == 2
        row = db.get_message_by_id(assistant.persisted_message_id)
        assert row is not None
        assert row["version"] == initial_version + 2
        assert row["assistant_generation_state"] == "stopped"

        reloaded = _reload_console_message(
            db,
            conversation_id=session.persisted_conversation_id,
            active_leaf_persisted_id=assistant.persisted_message_id,
        )
        rows = db.get_messages_for_conversation(
            session.persisted_conversation_id, limit=100
        )
        assert sum(row["role"] == "assistant" for row in rows) == 1
        assert reloaded.content == "paired answer"
        assert reloaded.provider_continuation == checkpoint
        assert reloaded.thinking is not None
        assert reloaded.thinking.blocks[0].text == "late serialized evidence"
        assert reloaded.thinking.blocks[0].status == "stopped"
    finally:
        persistence.writer_release.set()
        controller_thread.join(timeout=1)
        bridge_thread.join(timeout=1)
        db.close_connection()
        # Both writer threads opened their own handles (TASK-45910).
        closed = db.close_idle_connections()
    assert closed


def test_abandoned_variant_rejects_late_thinking_from_restored_attempt(
    tmp_path,
) -> None:
    """A worker from a stopped regenerate cannot decorate the restored base."""
    db, store, session, assistant, checkpoint, _ = _durable_streaming_generation(
        tmp_path,
        name="stale-restored-variant",
    )
    owned = store._message_or_raise(assistant.id)
    owned.status = "complete"
    owned.assistant_generation_state = "complete"
    owned.thinking = _terminal_thinking(assistant.id, "complete")
    assert store.persist_selected_generation(assistant.id) is True

    generation_token = store.begin_generation_attempt(assistant.id)
    worker_entered = threading.Event()
    worker_release = threading.Event()
    errors: list[BaseException] = []

    def settle_abandoned_worker() -> None:
        worker_entered.set()
        assert worker_release.wait(timeout=3)
        try:
            store.settle_message_thinking(
                assistant.id,
                _terminal_thinking(assistant.id, "stopped"),
                generation_token=generation_token,
            )
        except BaseException as exc:  # pragma: no cover - asserted below
            errors.append(exc)

    worker = threading.Thread(target=settle_abandoned_worker, daemon=True)
    try:
        store.begin_variant_stream(
            assistant.id,
            generation_token=generation_token,
        )
        store.append_stream_chunk(assistant.id, "discarded replacement")
        worker.start()
        assert worker_entered.wait(timeout=3)
        store.mark_message_stopped(assistant.id)

        expected_live = copy.deepcopy(store.get_message(assistant.id))
        expected_row = dict(db.get_message_by_id(assistant.persisted_message_id))
        worker_release.set()
        worker.join(timeout=3)

        assert not worker.is_alive()
        assert errors == []
        assert store.get_message(assistant.id) == expected_live
        assert (
            dict(db.get_message_by_id(assistant.persisted_message_id)) == expected_row
        )

        # Repeated settlement by the same detached owner remains a no-op.
        store.settle_message_thinking(
            assistant.id,
            _terminal_thinking(assistant.id, "stopped"),
            generation_token=generation_token,
        )
        assert (
            dict(db.get_message_by_id(assistant.persisted_message_id)) == expected_row
        )

        reloaded = _reload_console_message(
            db,
            conversation_id=session.persisted_conversation_id,
            active_leaf_persisted_id=assistant.persisted_message_id,
        )
        assert reloaded.content == "paired answer"
        assert reloaded.thinking == expected_live.thinking
        assert reloaded.variants == expected_live.variants
        assert reloaded.provider_continuation == checkpoint
        assert reloaded.assistant_generation_state == "complete"
    finally:
        worker_release.set()
        worker.join(timeout=1)
        db.close_connection()


def test_new_no_evidence_generation_rejects_prior_worker_settlement(tmp_path) -> None:
    """Starting a newer retry fences a detached worker from the failed try."""
    db, store, session, assistant, checkpoint, _ = _durable_streaming_generation(
        tmp_path,
        name="stale-new-generation",
    )
    owned = store._message_or_raise(assistant.id)
    owned.status = "failed"
    owned.assistant_generation_state = "failed"
    owned.thinking = _terminal_thinking(assistant.id, "failed")
    assert store.persist_selected_generation(assistant.id) is True

    old_token = store.begin_generation_attempt(assistant.id)
    worker_entered = threading.Event()
    worker_release = threading.Event()
    errors: list[BaseException] = []

    def settle_old_worker() -> None:
        worker_entered.set()
        assert worker_release.wait(timeout=3)
        try:
            store.settle_message_thinking(
                assistant.id,
                _terminal_thinking(assistant.id, "failed"),
                generation_token=old_token,
            )
        except BaseException as exc:  # pragma: no cover - asserted below
            errors.append(exc)

    worker = threading.Thread(target=settle_old_worker, daemon=True)
    try:
        worker.start()
        assert worker_entered.wait(timeout=3)
        new_token = store.begin_generation_attempt(assistant.id)
        assert new_token != old_token
        store.prepare_message_retry(
            assistant.id,
            generation_token=new_token,
        )
        store.append_stream_chunk(assistant.id, "new answer without thinking")
        store.mark_message_complete(assistant.id)

        expected_live = copy.deepcopy(store.get_message(assistant.id))
        expected_row = dict(db.get_message_by_id(assistant.persisted_message_id))
        worker_release.set()
        worker.join(timeout=3)

        assert not worker.is_alive()
        assert errors == []
        assert store.get_message(assistant.id) == expected_live
        assert (
            dict(db.get_message_by_id(assistant.persisted_message_id)) == expected_row
        )
        assert expected_live.content == "new answer without thinking"
        assert expected_live.thinking is None
        assert expected_live.provider_continuation == checkpoint

        reloaded = _reload_console_message(
            db,
            conversation_id=session.persisted_conversation_id,
            active_leaf_persisted_id=assistant.persisted_message_id,
        )
        assert reloaded.content == expected_live.content
        assert reloaded.thinking is None
        assert reloaded.variants == expected_live.variants
        assert reloaded.provider_continuation == checkpoint
        assert reloaded.assistant_generation_state == "complete"
    finally:
        worker_release.set()
        worker.join(timeout=1)
        db.close_connection()


def test_generation_owner_lock_counts_waiter_and_releases_scoped_entry() -> None:
    """The keyed owner entry covers holder+waiter, then is reclaimed."""
    store = ConsoleChatStore()
    session = _arm_session(store)
    assistant = store.append_message(
        session.id,
        role=ConsoleMessageRole.ASSISTANT,
        content="answer",
    )
    holder_entered = threading.Event()
    holder_release = threading.Event()
    waiter_attempted = threading.Event()
    waiter_entered = threading.Event()

    def hold_owner() -> None:
        with store._generation_owner_scope(assistant.id):
            holder_entered.set()
            assert holder_release.wait(timeout=3)

    def wait_for_owner() -> None:
        waiter_attempted.set()
        with store._generation_owner_scope(assistant.id):
            waiter_entered.set()

    holder = threading.Thread(target=hold_owner, daemon=True)
    waiter = threading.Thread(target=wait_for_owner, daemon=True)
    try:
        holder.start()
        assert holder_entered.wait(timeout=3)
        waiter.start()
        assert waiter_attempted.wait(timeout=3)
        deadline = time.monotonic() + 3
        while store._generation_runtime_counts(assistant.id)[1] != 2:
            assert time.monotonic() < deadline
        assert waiter_entered.is_set() is False
        assert store._generation_runtime_counts(assistant.id) == (1, 2, 0)
        holder_release.set()
        holder.join(timeout=3)
        waiter.join(timeout=3)

        assert waiter_entered.is_set()
        assert store._generation_runtime_counts(assistant.id) == (0, 0, 0)
    finally:
        holder_release.set()
        holder.join(timeout=1)
        waiter.join(timeout=1)


def test_generation_runtime_entries_do_not_survive_invalid_or_owner_churn() -> None:
    """Invalid calls, delete, close, and restore retain no lock/token owners."""
    store = ConsoleChatStore()
    for index in range(25):
        with pytest.raises(KeyError):
            store.mark_message_complete(f"missing-{index}")
        assert store._generation_runtime_counts() == (0, 0, 0)

    first = _arm_session(store)
    deleted = store.append_message(
        first.id,
        role=ConsoleMessageRole.ASSISTANT,
        content="delete me",
    )
    store.begin_generation_attempt(deleted.id)
    assert store._generation_runtime_counts() == (0, 0, 1)
    store.delete_message(deleted.id)
    assert store._generation_runtime_counts() == (0, 0, 0)

    closed = store.append_message(
        first.id,
        role=ConsoleMessageRole.ASSISTANT,
        content="close me",
    )
    store.begin_generation_attempt(closed.id)
    store.close_session(first.id)
    assert store._generation_runtime_counts() == (0, 0, 0)

    restored_session = store.create_session(title="restored")
    restored = store.append_message(
        restored_session.id,
        role=ConsoleMessageRole.ASSISTANT,
        content="replace state",
    )
    store.begin_generation_attempt(restored.id)
    store.restore_state(sessions=())
    assert store._generation_runtime_counts() == (0, 0, 0)


def test_generation_attempt_retirement_is_exact_and_fences_late_thinking() -> None:
    """Retirement reclaims only its own token and rejects its late evidence."""
    store = ConsoleChatStore()
    session = _arm_session(store)
    assistant = store.append_message(
        session.id,
        role=ConsoleMessageRole.ASSISTANT,
        content="answer",
    )
    retired = store.begin_generation_attempt(assistant.id)

    assert store.retire_generation_attempt(assistant.id, retired) is True
    assert store._generation_runtime_counts() == (0, 0, 0)
    store.settle_message_thinking(
        assistant.id,
        _terminal_thinking(assistant.id, "complete"),
        generation_token=retired,
    )
    assert store.get_message(assistant.id).thinking is None

    stale = store.begin_generation_attempt(assistant.id)
    current = store.begin_generation_attempt(assistant.id)
    assert store.retire_generation_attempt(assistant.id, stale) is False
    assert store._generation_attempt_tokens[assistant.id] == current
    assert store.retire_generation_attempt(assistant.id, current) is True
    assert store._generation_runtime_counts() == (0, 0, 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_type", [RuntimeError, asyncio.CancelledError])
async def test_direct_setup_failure_retires_issued_generation_token(
    monkeypatch,
    failure_type,
) -> None:
    """Direct setup owns and retires its token before provider dispatch."""
    store = ConsoleChatStore()
    session = _arm_session(store)
    assistant = store.append_message(
        session.id,
        role=ConsoleMessageRole.ASSISTANT,
        content="",
    )
    issued: list[int] = []
    original_begin = store.begin_generation_attempt

    def record_begin(message_id):
        token = original_begin(message_id)
        issued.append(token)
        return token

    def fail_setup(*_args, **_kwargs):
        raise failure_type("setup interrupted")

    monkeypatch.setattr(store, "begin_generation_attempt", record_begin)
    monkeypatch.setattr(store, "begin_variant_stream", fail_setup)
    gateway = StreamingGateway()
    controller = ConsoleChatController(store=store, provider_gateway=gateway)
    resolution = await gateway.resolve_for_send(None)

    with pytest.raises(failure_type, match="setup interrupted"):
        await controller._run_direct_provider_reply(
            resolution=resolution,
            provider_messages=[],
            assistant_message_id=assistant.id,
            prepare_retry=False,
            variant_mode=True,
            prefill=None,
            prefill_from_one_shot=False,
            one_shot_prefill_revision=None,
            citation_repair_session=None,
            stream_signals=None,
        )

    assert len(issued) == 1
    assert store._generation_runtime_counts() == (0, 0, 0)
    store.settle_message_thinking(
        assistant.id,
        _terminal_thinking(assistant.id, "failed"),
        generation_token=issued[0],
    )
    assert store.get_message(assistant.id).thinking is None


@pytest.mark.asyncio
async def test_direct_setup_retirement_cannot_erase_newer_generation(
    monkeypatch,
) -> None:
    store = ConsoleChatStore()
    session = _arm_session(store)
    assistant = store.append_message(
        session.id,
        role=ConsoleMessageRole.ASSISTANT,
        content="",
    )
    original_begin = store.begin_generation_attempt
    issued: list[int] = []

    def record_begin(message_id):
        token = original_begin(message_id)
        issued.append(token)
        return token

    def supersede_then_fail(*_args, **_kwargs):
        original_begin(assistant.id)
        raise RuntimeError("setup superseded")

    monkeypatch.setattr(store, "begin_generation_attempt", record_begin)
    monkeypatch.setattr(store, "begin_variant_stream", supersede_then_fail)
    gateway = StreamingGateway()
    controller = ConsoleChatController(store=store, provider_gateway=gateway)
    resolution = await gateway.resolve_for_send(None)

    with pytest.raises(RuntimeError, match="setup superseded"):
        await controller._run_direct_provider_reply(
            resolution=resolution,
            provider_messages=[],
            assistant_message_id=assistant.id,
            prepare_retry=False,
            variant_mode=True,
            prefill=None,
            prefill_from_one_shot=False,
            one_shot_prefill_revision=None,
            citation_repair_session=None,
            stream_signals=None,
        )

    assert store._generation_attempt_tokens[assistant.id] != issued[0]
    store.retire_generation_attempt(
        assistant.id,
        store._generation_attempt_tokens[assistant.id],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_type", [RuntimeError, asyncio.CancelledError])
@pytest.mark.parametrize("issue_newer_token", [False, True])
async def test_agent_pre_worker_failure_retires_preissued_generation_token(
    monkeypatch,
    failure_type,
    issue_newer_token,
) -> None:
    """A recovery-owned token stays local until an agent worker accepts it."""
    store = ConsoleChatStore()
    session = _arm_session(store)
    store.append_message(session.id, role=ConsoleMessageRole.USER, content="question")
    assistant = store.append_message(
        session.id,
        role=ConsoleMessageRole.ASSISTANT,
        content="",
    )
    gateway = StreamingGateway()
    controller = ConsoleChatController(
        store=store,
        provider_gateway=gateway,
        agent_runtime_enabled=True,
        agent_bridge=SimpleNamespace(run_reply=lambda **_kwargs: None),
    )
    configuration = controller.resolve_turn_configuration_snapshot(session.id)
    (
        resolution,
        turn_context,
    ) = await controller._capture_and_resolve_turn_execution_context(
        session.id,
        configuration,
    )
    assert turn_context is not None
    issued = store.begin_generation_attempt(assistant.id)
    newer_tokens: list[int] = []

    async def fail_before_worker(**_kwargs):
        if issue_newer_token:
            newer_tokens.append(store.begin_generation_attempt(assistant.id))
        raise failure_type("pre-worker interrupted")

    monkeypatch.setattr(
        controller,
        "_compose_agent_request_providers",
        fail_before_worker,
    )
    with pytest.raises(failure_type, match="pre-worker interrupted"):
        await controller._run_agent_reply(
            resolution=resolution,
            provider_messages=[],
            assistant_message_id=assistant.id,
            prepare_retry=False,
            variant_mode=False,
            turn_context=turn_context,
            generation_token=issued,
        )

    if issue_newer_token:
        assert store._generation_attempt_tokens[assistant.id] == newer_tokens[0]
    else:
        assert store._generation_runtime_counts() == (0, 0, 0)
    store.settle_message_thinking(
        assistant.id,
        _terminal_thinking(assistant.id, "failed"),
        generation_token=issued,
    )
    assert store.get_message(assistant.id).thinking is None
    if issue_newer_token:
        assert store.retire_generation_attempt(assistant.id, newer_tokens[0]) is True
    assert store._generation_runtime_counts() == (0, 0, 0)


@pytest.mark.asyncio
async def test_agent_cancellation_before_worker_start_retires_and_rejects_handoff(
    monkeypatch,
) -> None:
    store = ConsoleChatStore()
    gateway = StreamingGateway()
    bridge_calls: list[dict] = []
    controller = ConsoleChatController(
        store=store,
        provider_gateway=gateway,
        agent_runtime_enabled=True,
        agent_bridge=SimpleNamespace(
            run_reply=lambda **kwargs: bridge_calls.append(kwargs)
        ),
    )
    _arm_session(store)
    captured: list[tuple[object, tuple, dict]] = []
    issued: list[tuple[str, int]] = []
    original_begin = store.begin_generation_attempt
    original_to_thread = controller_module.asyncio.to_thread

    def record_begin(message_id, **kwargs):
        token = original_begin(message_id, **kwargs)
        issued.append((message_id, token))
        return token

    async def cancel_before_start(function, *args, **kwargs):
        if "_generation_handoff" not in kwargs:
            return await original_to_thread(function, *args, **kwargs)
        captured.append((function, args, kwargs))
        raise asyncio.CancelledError("worker not started")

    monkeypatch.setattr(store, "begin_generation_attempt", record_begin)
    monkeypatch.setattr(controller_module.asyncio, "to_thread", cancel_before_start)

    await controller.submit_draft("hello")

    assert len(issued) == 1
    assert len(captured) == 1
    assert store._generation_runtime_counts() == (0, 0, 0)
    _function, _args, kwargs = captured[0]
    assert kwargs["_generation_handoff"].accept() is False
    assert bridge_calls == []
    message_id, retired = issued[0]
    store.settle_message_thinking(
        message_id,
        _terminal_thinking(message_id, "failed"),
        generation_token=retired,
    )
    assert store.get_message(message_id).thinking is None


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_agent_teardown_refusal_occurs_before_generation_issuance(
    monkeypatch,
) -> None:
    store = ConsoleChatStore()
    gateway = StreamingGateway()
    bridge_calls: list[dict] = []
    controller = ConsoleChatController(
        store=store,
        provider_gateway=gateway,
        agent_runtime_enabled=True,
        agent_bridge=SimpleNamespace(
            run_reply=lambda **kwargs: bridge_calls.append(kwargs)
        ),
    )
    _arm_session(store)
    monkeypatch.setattr(controller, "_teardown_refuses_turn", lambda _session: True)

    result = await controller.submit_draft("hello")

    assert result.accepted is True
    assert bridge_calls == []
    assert store._generation_runtime_counts() == (0, 0, 0)


def test_edit_fences_detached_thinking_before_generation_evidence_is_cleared(
    tmp_path,
) -> None:
    """Editing an assistant prevents its prior worker from restoring thinking."""
    db, store, session, assistant, _checkpoint, _ = _durable_streaming_generation(
        tmp_path,
        name="edit-fences-worker",
    )
    owned = store._message_or_raise(assistant.id)
    owned.status = "complete"
    owned.assistant_generation_state = "complete"
    owned.thinking = _terminal_thinking(assistant.id, "complete")
    assert store.persist_selected_generation(assistant.id) is True
    old_token = store.begin_generation_attempt(assistant.id)
    worker_entered = threading.Event()
    worker_release = threading.Event()
    errors: list[BaseException] = []

    def settle_old_worker() -> None:
        worker_entered.set()
        assert worker_release.wait(timeout=3)
        try:
            store.settle_message_thinking(
                assistant.id,
                _terminal_thinking(assistant.id, "complete"),
                generation_token=old_token,
            )
        except BaseException as exc:  # pragma: no cover - asserted below
            errors.append(exc)

    worker = threading.Thread(target=settle_old_worker, daemon=True)
    try:
        worker.start()
        assert worker_entered.wait(timeout=3)
        store.update_message_content(assistant.id, "user-edited answer")
        expected_live = copy.deepcopy(store.get_message(assistant.id))
        worker_release.set()
        worker.join(timeout=3)

        assert not worker.is_alive()
        assert errors == []
        assert store.get_message(assistant.id) == expected_live
        assert expected_live.thinking is None
        assert expected_live.provider_continuation is None
        assert store.persist_selected_generation(assistant.id) is True

        reloaded = _reload_console_message(
            db,
            conversation_id=session.persisted_conversation_id,
            active_leaf_persisted_id=assistant.persisted_message_id,
        )
        assert reloaded.content == "user-edited answer"
        assert reloaded.thinking is None
        assert reloaded.provider_continuation is None
    finally:
        worker_release.set()
        worker.join(timeout=1)
        db.close_connection()


@pytest.mark.parametrize("mutation", ["add", "select"])
def test_manual_variant_replacement_fences_detached_thinking(
    tmp_path,
    mutation: str,
) -> None:
    """Manual variant replacement cannot inherit a detached worker's evidence."""
    db, store, session, assistant, _checkpoint, _ = _durable_streaming_generation(
        tmp_path,
        name=f"manual-variant-{mutation}",
    )
    owned = store._message_or_raise(assistant.id)
    owned.status = "complete"
    owned.assistant_generation_state = "complete"
    owned.thinking = _terminal_thinking(assistant.id, "complete")
    assert store.persist_selected_generation(assistant.id) is True
    if mutation == "select":
        owned.variants = ConsoleVariantSet.from_generations(
            turn_id=assistant.id,
            generations=[
                store._generation_variant(owned),
                ConsoleVariant(
                    content="manually selected answer",
                    assistant_generation_state="complete",
                ),
            ],
            selected_index=0,
        )
    old_token = store.begin_generation_attempt(assistant.id)

    if mutation == "add":
        store.add_variant(assistant.id, "manually added answer")
        expected_content = "manually added answer"
    else:
        store.select_variant(assistant.id, 1)
        expected_content = "manually selected answer"
    expected_live = copy.deepcopy(store.get_message(assistant.id))

    store.settle_message_thinking(
        assistant.id,
        _terminal_thinking(assistant.id, "complete"),
        generation_token=old_token,
    )

    assert store.get_message(assistant.id) == expected_live
    assert expected_live.content == expected_content
    assert expected_live.thinking is None
    assert store.persist_selected_generation(assistant.id) is True
    reloaded = _reload_console_message(
        db,
        conversation_id=session.persisted_conversation_id,
        active_leaf_persisted_id=assistant.persisted_message_id,
    )
    assert reloaded.content == expected_content
    assert reloaded.thinking is None
    db.close_connection()


@pytest.mark.asyncio
async def test_dispatch_recovery_reset_reuses_fence_for_no_evidence_reply(
    tmp_path,
) -> None:
    """Recovery reset fences the old worker before the replacement reply starts."""
    db, store, session, assistant, _checkpoint, _ = _durable_streaming_generation(
        tmp_path,
        name="dispatch-recovery-fence",
    )
    owned = store._message_or_raise(assistant.id)
    owned.status = "failed"
    owned.assistant_generation_state = "failed"
    owned.thinking = _terminal_thinking(assistant.id, "failed")
    assert store.persist_selected_generation(assistant.id) is True
    old_token = store.begin_generation_attempt(assistant.id)
    worker_entered = threading.Event()
    worker_release = threading.Event()
    errors: list[BaseException] = []

    def settle_old_worker() -> None:
        worker_entered.set()
        assert worker_release.wait(timeout=3)
        try:
            store.settle_message_thinking(
                assistant.id,
                _terminal_thinking(assistant.id, "failed"),
                generation_token=old_token,
            )
        except BaseException as exc:  # pragma: no cover - asserted below
            errors.append(exc)

    worker = threading.Thread(target=settle_old_worker, daemon=True)
    gateway = StreamingGateway()
    controller = ConsoleChatController(
        store=store,
        provider_gateway=gateway,
        agent_runtime_enabled=False,
    )
    try:
        worker.start()
        assert worker_entered.wait(timeout=3)
        store._dispatch_recoveries_by_session[session.id] = (
            ConsoleDispatchRecoveryState(
                kind=ConsoleDispatchRecoveryKind.EPHEMERAL_DISPATCH_STARTED,
                assistant_message_id=assistant.id,
                conversation_id=session.id,
                visible_copy="Response recovery is active.",
                actions=(),
                in_flight=True,
                runtime_active=True,
            )
        )
        replacement_token = store.begin_generation_attempt(assistant.id)
        store.prepare_dispatch_recovery_message(
            session.id,
            assistant.id,
            generation_token=replacement_token,
        )
        worker_release.set()
        worker.join(timeout=3)
        assert errors == []
        assert store.get_message(assistant.id).thinking is None

        store._dispatch_recoveries_by_session.pop(session.id)
        resolution = await gateway.resolve_for_send(None)
        result = await controller._run_direct_provider_reply(
            resolution=resolution,
            provider_messages=[],
            assistant_message_id=assistant.id,
            prepare_retry=False,
            variant_mode=False,
            prefill=None,
            prefill_from_one_shot=False,
            one_shot_prefill_revision=None,
            citation_repair_session=None,
            stream_signals=None,
            generation_token=replacement_token,
        )

        assert result.accepted is True
        assert store._generation_runtime_counts() == (0, 0, 0)
        store.settle_message_thinking(
            assistant.id,
            _terminal_thinking(assistant.id, "complete"),
            generation_token=replacement_token,
        )
        assert store.get_message(assistant.id).thinking is None
        assert store.get_message(assistant.id).content == "hello"
        assert store.get_message(assistant.id).thinking is None
        reloaded = _reload_console_message(
            db,
            conversation_id=session.persisted_conversation_id,
            active_leaf_persisted_id=assistant.persisted_message_id,
        )
        assert reloaded.content == "hello"
        assert reloaded.thinking is None
    finally:
        worker_release.set()
        worker.join(timeout=1)
        db.close_connection()


def test_empty_continuation_discard_reclaims_generation_runtime_owner(
    tmp_path,
) -> None:
    """Discarding an empty continuation removes its token and tolerates late work."""
    db, store, _session, assistant, _checkpoint, _ = _durable_streaming_generation(
        tmp_path,
        name="continuation-discard-fence",
    )
    owned = store._message_or_raise(assistant.id)
    owned.content = ""
    owned.status = "failed"
    owned.assistant_generation_state = "failed"
    assert store.persist_selected_generation(assistant.id) is True
    old_token = store.begin_generation_attempt(assistant.id)
    expected_version = owned.provider_continuation_message_version
    assert type(expected_version) is int

    assert (
        store.discard_provider_continuation(
            assistant.id,
            expected_message_version=expected_version,
        )
        is True
    )

    with pytest.raises(KeyError):
        store.get_message(assistant.id)
    assert store._generation_runtime_counts() == (0, 0, 0)
    assert (
        store.settle_message_thinking(
            assistant.id,
            _terminal_thinking(assistant.id, "failed"),
            generation_token=old_token,
        )
        is None
    )
    assert store._generation_runtime_counts() == (0, 0, 0)
    db.close_connection()


def test_wrapup_summary_suffix_dropped_when_the_row_already_streamed_it():
    """Review A-2: streaming providers stream the wrap-up summary into the
    row before the finalizer runs; the visible copy must not repeat it."""
    copy = "Agent run stuck: wall-clock budget exhausted.\n\nSummary text here."

    deduped = ConsoleChatController._without_duplicated_summary(
        copy, "Summary text here.", "partial answer...\n\nSummary text here."
    )

    assert deduped == "Agent run stuck: wall-clock budget exhausted."


def test_wrapup_summary_suffix_kept_for_non_streaming_rows():
    copy = "Agent run stuck: wall-clock budget exhausted.\n\nSummary text here."

    kept = ConsoleChatController._without_duplicated_summary(
        copy, "Summary text here.", ""
    )

    assert kept == copy


def test_empty_summary_never_alters_the_copy():
    copy = "Agent run stuck: step budget exhausted."

    assert (
        ConsoleChatController._without_duplicated_summary(copy, "", "anything")
        == copy
    )


# --- TASK-27021: @-reference expansion at the submit seam ---


class _PayloadCapturingGateway(StreamingGateway):
    def __init__(self):
        self.messages = None

    async def stream_chat(self, resolution, messages, **kwargs):
        self.messages = messages
        for chunk in ("ok",):
            yield chunk


@pytest.mark.asyncio
@pytest.mark.usefixtures("owned_workspace_registry")
async def test_reference_expansion_reaches_provider_but_echo_stays_raw(
    monkeypatch, tmp_path
):
    """27021 AC#1 + 26020 AC#6: the provider sees the expanded text; the user
    echo keeps the raw draft; a compact system row records the expansion."""

    from tldw_chatbook.Tools.workspace_file_roots import run_file_sandbox

    (tmp_path / "a.py").write_text("FILE-CONTENT-MARKER")

    store = ConsoleChatStore()
    gateway = _PayloadCapturingGateway()
    controller = ConsoleChatController(store=store, provider_gateway=gateway)

    with run_file_sandbox(tmp_path):
        result = await controller.submit_draft("see @a.py please")
    assert result.accepted is True

    sent_user = [m for m in (gateway.messages or []) if m.get("role") == "user"]
    assert sent_user, "provider payload missing user message"
    assert "FILE-CONTENT-MARKER" in sent_user[-1]["content"]

    rows = store.messages_for_session(store.active_session_id)
    user_rows = [m for m in rows if m.role.value == "user"]
    assert user_rows[-1].content == "see @a.py please", "echo must stay raw"
    system_rows = [m for m in rows if m.role.value == "system" and "@-references" in m.content]
    assert system_rows and "included" in system_rows[-1].content


@pytest.mark.asyncio
async def test_email_at_sign_is_not_expanded(monkeypatch):
    from tldw_chatbook.Chat import console_references as refs

    def _explode():
        raise AssertionError("resolver must not be built for a non-reference draft")
    monkeypatch.setattr(refs, "build_console_reference_resolver", _explode)

    store = ConsoleChatStore()
    gateway = _PayloadCapturingGateway()
    controller = ConsoleChatController(store=store, provider_gateway=gateway)

    result = await controller.submit_draft("mail bob@example.com about it")
    assert result.accepted is True
    sent_user = [m for m in (gateway.messages or []) if m.get("role") == "user"]
    assert sent_user[-1]["content"] == "mail bob@example.com about it"
    rows = store.messages_for_session(store.active_session_id)
    assert not [m for m in rows if m.role.value == "system" and "@-references" in m.content]


@pytest.mark.asyncio
@pytest.mark.usefixtures("owned_workspace_registry")
async def test_expansion_failure_sends_raw_draft(monkeypatch, tmp_path):
    from tldw_chatbook.Chat import console_references as refs
    from tldw_chatbook.Tools.workspace_file_roots import run_file_sandbox

    called = []

    def _boom(**kwargs):
        called.append(True)
        raise RuntimeError("resolver construction exploded")
    monkeypatch.setattr(refs, "build_console_reference_resolver", _boom)

    store = ConsoleChatStore()
    gateway = _PayloadCapturingGateway()
    controller = ConsoleChatController(store=store, provider_gateway=gateway)

    with run_file_sandbox(tmp_path):
        result = await controller.submit_draft("see @a.py please")
    assert called == [True]
    assert result.accepted is True, "expansion failure must never block the send"
    sent_user = [m for m in (gateway.messages or []) if m.get("role") == "user"]
    assert sent_user[-1]["content"] == "see @a.py please"


@pytest.mark.asyncio
@pytest.mark.usefixtures("owned_workspace_registry")
async def test_leading_reference_draft_still_gets_audit_row(monkeypatch, tmp_path):
    """Qodo #7 (PR #2313): a draft STARTING with @ is excluded from ordinary
    library preparation, but its expansion must still leave the audit row."""

    from tldw_chatbook.Tools.workspace_file_roots import run_file_sandbox

    (tmp_path / "a.py").write_text("LEADER-MARKER")

    store = ConsoleChatStore()
    gateway = _PayloadCapturingGateway()
    controller = ConsoleChatController(store=store, provider_gateway=gateway)

    with run_file_sandbox(tmp_path):
        result = await controller.submit_draft("@a.py explain this")
    assert result.accepted is True
    sent_user = [m for m in (gateway.messages or []) if m.get("role") == "user"]
    assert "LEADER-MARKER" in sent_user[-1]["content"]
    rows = store.messages_for_session(store.active_session_id)
    system_rows = [m for m in rows if m.role.value == "system" and "@-references" in m.content]
    assert system_rows, "leading-@ draft lost its audit row"


# --------------------------------------------------------------------------
# task-32344: pre-provider setup is bounded and visible.
# --------------------------------------------------------------------------


def test_personal_context_bootstrap_cannot_hold_the_send_open(monkeypatch):
    """A wedged lazy bootstrap must give up, not stall the first send.

    Reproduces the real trace: the app-owned Personal Context service is
    built lazily on the FIRST agent send, and its constructor talks to the
    OS credential store, which can block indefinitely (macOS Keychain
    authorization UI). ``personalization never blocks chat`` was enforced
    only against exceptions, so a hang sailed straight through it.
    """
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())
    released = threading.Event()
    entered = threading.Event()

    def never_returns():
        entered.set()
        released.wait(30)
        return object()

    bind_app(controller, SimpleNamespace(get_personal_context_service=never_returns))
    # The shipped ceiling; the test then patches it so the wedge is quick.
    assert controller_module.CONSOLE_PRE_PROVIDER_SETUP_BUDGET_SECONDS == 10.0
    monkeypatch.setattr(
        controller_module, "CONSOLE_PRE_PROVIDER_SETUP_BUDGET_SECONDS", 0.05
    )
    monkeypatch.setattr(
        controller_module,
        "_PERSONAL_CONTEXT_BOOTSTRAP_IN_FLIGHT",
        threading.Event(),
    )
    loop = asyncio.new_event_loop()
    try:
        started = time.monotonic()
        resolved = loop.run_until_complete(controller._personal_context_service())
        elapsed = time.monotonic() - started
    finally:
        released.set()
        loop.close()
    assert entered.is_set()
    assert resolved is None
    # Under 1s, not merely under the shipped 10s: this must fail if the
    # patched budget is ever ignored and the real ceiling applies.
    assert elapsed < 1.0, elapsed


def test_expired_budget_warning_names_the_budget_value(monkeypatch):
    """The budget-exceeded WARNING must render the actual number.

    loguru only substitutes kwargs that appear as ``{placeholders}`` in the
    message string itself; ``_forward_loguru_to_standard`` forwards only
    ``record["message"]``, never ``record["extra"]``. A message that carries
    ``budget_seconds=...`` as a bare kwarg (with no ``{budget_seconds}`` in
    the template) ships with no number in it at all.
    """
    from loguru import logger as loguru_logger

    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())
    released = threading.Event()

    def never_returns():
        released.wait(30)
        return object()

    bind_app(controller, SimpleNamespace(get_personal_context_service=never_returns))
    monkeypatch.setattr(
        controller_module, "CONSOLE_PRE_PROVIDER_SETUP_BUDGET_SECONDS", 0.05
    )
    monkeypatch.setattr(
        controller_module,
        "_PERSONAL_CONTEXT_BOOTSTRAP_IN_FLIGHT",
        threading.Event(),
    )
    messages = []
    sink_id = loguru_logger.add(messages.append, level="WARNING", format="{message}")
    loop = asyncio.new_event_loop()
    try:
        resolved = loop.run_until_complete(controller._personal_context_service())
    finally:
        loguru_logger.remove(sink_id)
        released.set()
        loop.close()
    assert resolved is None
    rendered = [str(m) for m in messages if "personal context bootstrap" in str(m)]
    assert rendered, "expected a budget-exceeded WARNING"
    assert "0.05" in rendered[0], rendered[0]


def test_a_wedged_bootstrap_does_not_park_a_second_worker(monkeypatch):
    """The second send must not queue another thread behind the first.

    Expiring the budget abandons the worker; it does not kill it, and
    `get_personal_context_service` holds a process-wide lock for the whole
    bootstrap. Without a guard, send N+1 parks another shared-executor
    worker on that lock permanently -- and that executor also carries
    `run_reply` and ~1100 other `to_thread` calls.
    """
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())
    released = threading.Event()
    calls = []

    def never_returns():
        calls.append(1)
        released.wait(30)
        return object()

    bind_app(controller, SimpleNamespace(get_personal_context_service=never_returns))
    monkeypatch.setattr(
        controller_module, "CONSOLE_PRE_PROVIDER_SETUP_BUDGET_SECONDS", 0.05
    )
    monkeypatch.setattr(
        controller_module,
        "_PERSONAL_CONTEXT_BOOTSTRAP_IN_FLIGHT",
        threading.Event(),
    )
    loop = asyncio.new_event_loop()
    try:
        assert loop.run_until_complete(controller._personal_context_service()) is None
        # TASK-39046: the second call gets a budget far above its bound, so
        # host load cannot reach the bound (it failed at 11 ms against 10),
        # while a second call that waits the budget out still fails it.
        monkeypatch.setattr(
            controller_module, "CONSOLE_PRE_PROVIDER_SETUP_BUDGET_SECONDS", 2.0
        )
        started = time.monotonic()
        second = loop.run_until_complete(controller._personal_context_service())
        second_elapsed = time.monotonic() - started
    finally:
        released.set()
        # Join the wedged worker while the patched guard is still in place:
        # its ``finally`` clears whichever guard is patched in when it ends.
        loop.run_until_complete(loop.shutdown_default_executor())
        loop.close()
    assert second is None
    # One submission, not two: the wedged worker is still holding the lock.
    assert calls == [1], calls
    # And the second send did not even wait out the (patched) budget.
    assert second_elapsed < 1.0, second_elapsed


def test_a_finished_bootstrap_clears_the_in_flight_guard(monkeypatch):
    """The guard is not a one-way latch -- a healthy attempt reopens it."""
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())
    service = object()
    calls = []

    def getter():
        calls.append(1)
        return service

    bind_app(controller, SimpleNamespace(get_personal_context_service=getter))
    monkeypatch.setattr(
        controller_module,
        "_PERSONAL_CONTEXT_BOOTSTRAP_IN_FLIGHT",
        threading.Event(),
    )
    assert asyncio.run(controller._personal_context_service()) is service
    assert asyncio.run(controller._personal_context_service()) is service
    assert calls == [1, 1]
    assert not controller_module._PERSONAL_CONTEXT_BOOTSTRAP_IN_FLIGHT.is_set()


def test_a_cancel_before_the_worker_starts_reopens_the_in_flight_guard(monkeypatch):
    """Stop during the queue wait must not latch the guard for the process.

    Qodo #5 on PR #2586: the guard is set before `to_thread` submits, and
    only the callable cleared it. Cancelling the await while that callable is
    still QUEUED cancels the executor future outright -- it never runs, never
    clears, and every later resolution in the process returns None, silently
    sending without profile tools forever.

    The executor is pinned to one worker and that worker is occupied, so the
    bootstrap callable provably cannot have started when the cancel lands.
    """
    from concurrent.futures import ThreadPoolExecutor

    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())
    service = object()
    calls = []

    def getter():
        calls.append(1)
        return service

    bind_app(controller, SimpleNamespace(get_personal_context_service=getter))
    guard = threading.Event()
    monkeypatch.setattr(
        controller_module, "_PERSONAL_CONTEXT_BOOTSTRAP_IN_FLIGHT", guard
    )

    occupied = threading.Event()
    release = threading.Event()

    def occupy_the_only_worker():
        occupied.set()
        release.wait(30)

    loop = asyncio.new_event_loop()
    executor = ThreadPoolExecutor(max_workers=1)
    loop.set_default_executor(executor)

    async def _cancel_while_queued():
        blocker = loop.run_in_executor(executor, occupy_the_only_worker)
        assert occupied.wait(5), "the blocking job never took the worker"
        task = asyncio.ensure_future(controller._personal_context_service())
        await asyncio.sleep(0.05)
        assert guard.is_set(), "the guard should be held across the submission"
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return blocker

    try:
        blocker = loop.run_until_complete(_cancel_while_queued())
        assert calls == [], "the callable must not have started"
        assert not guard.is_set(), "a cancel before the worker started latched the guard"
        release.set()
        loop.run_until_complete(blocker)
        # The whole point: a later send still gets its profile tools.
        assert loop.run_until_complete(controller._personal_context_service()) is service
        assert calls == [1]
    finally:
        release.set()
        executor.shutdown(wait=False)
        loop.close()


def test_a_raising_bootstrap_clears_the_in_flight_guard(monkeypatch):
    """A bootstrap that raises must not wedge the guard shut either."""
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())

    def boom():
        raise RuntimeError("no credential store")

    bind_app(controller, SimpleNamespace(get_personal_context_service=boom))
    monkeypatch.setattr(
        controller_module,
        "_PERSONAL_CONTEXT_BOOTSTRAP_IN_FLIGHT",
        threading.Event(),
    )
    assert asyncio.run(controller._personal_context_service()) is None
    assert not controller_module._PERSONAL_CONTEXT_BOOTSTRAP_IN_FLIGHT.is_set()


def test_personal_context_bootstrap_returns_its_service_within_budget(monkeypatch):
    """The bound is a ceiling, not a delay: a healthy bootstrap is unchanged."""
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())
    service = object()
    bind_app(controller, SimpleNamespace(get_personal_context_service=lambda: service))
    monkeypatch.setattr(
        controller_module,
        "_PERSONAL_CONTEXT_BOOTSTRAP_IN_FLIGHT",
        threading.Event(),
    )
    assert asyncio.run(controller._personal_context_service()) is service


@pytest.mark.asyncio
async def test_setup_state_covers_the_mcp_catalog_composition(monkeypatch):
    """The row must say "setup" WHILE tools are being composed, not after.

    Qodo #6 on PR #2586: `_compose_agent_request_providers` awaits
    `compose_catalog()`'s discovery I/O, and the setup phase used to open
    only once that returned -- so a slow or unreachable MCP server left the
    assistant row blank for exactly as long as the discovery took, which is
    the failure the setup state exists to end.
    """
    from unittest.mock import MagicMock

    store = ConsoleChatStore()
    controller = ConsoleChatController(
        store=store,
        provider_gateway=StreamingGateway(),
        agent_runtime_enabled=True,
    )
    bridge_store = MagicMock()
    bridge_store.messages_for_session.return_value = []
    bridge = ConsoleAgentBridge(
        agent_runs_db=MagicMock(),
        store=bridge_store,
        provider_gateway=MagicMock(),
    )
    bridge.run_reply = lambda **_kwargs: (
        "run-test",
        RunOutcome(status=RUN_DONE, steps=[], final_text="ok"),
    )
    controller._agent_bridge = bridge
    session = _arm_session(store)
    conversation_id = controller._agent_conversation_id(session.id)
    assert bridge.live_snapshot(conversation_id).status == "idle"

    observed = []
    compose = controller._compose_agent_request_providers

    async def observed_compose(**kwargs):
        observed.append(bridge.live_snapshot(conversation_id).status)
        # Stand in for the discovery I/O: the mark must survive the await,
        # not just the call.
        await asyncio.sleep(0)
        observed.append(bridge.live_snapshot(conversation_id).status)
        return await compose(**kwargs)

    monkeypatch.setattr(
        controller, "_compose_agent_request_providers", observed_compose
    )

    await controller.submit_draft("hello")

    assert observed == ["setup", "setup"], observed
    # And the mark does not outlive the dispatch it was covering.
    assert bridge._setup_started_at == {}


def test_pre_provider_setup_phase_marks_and_clears_the_bridge():
    """The bracket the send runs its setup inside marks, then always clears."""
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())
    bridge = SimpleNamespace(marked=[], cleared=[])
    bridge.begin_setup_phase = lambda cid, **_kw: bridge.marked.append(cid)
    bridge.end_setup_phase = lambda cid: bridge.cleared.append(cid)
    controller._agent_bridge = bridge

    async def _happy():
        async with controller._pre_provider_setup_phase("c1"):
            assert bridge.marked == ["c1"]
            assert bridge.cleared == []

    asyncio.run(_happy())
    assert bridge.cleared == ["c1"]

    async def _raising():
        async with controller._pre_provider_setup_phase("c2"):
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        asyncio.run(_raising())
    assert bridge.cleared == ["c1", "c2"]


# ---------------------------------------------------------------------------
# Run hooks (spec 2026-09-11), Task 7: UserPromptSubmit in the submit path.
# ---------------------------------------------------------------------------


class TestUserPromptSubmitHooks:
    """User-authored sends consult UserPromptSubmit hooks; wake notices never do.

    The engine is injected the Task 5/6 way: a real ``RunHooksEngine`` built
    over a temp config, handed to the controller through the optional
    ``ensure_run_hooks`` accessor -- no ``ConsoleRuntime`` involved. Stub
    commands are ``sys.executable -c`` snippets with real exit codes
    (``raise SystemExit(2)`` -- not ``sys.exit(2)``, which NameErrors
    under ``-c`` without an explicit import).
    """

    @staticmethod
    def _engine(tmp_path, code):
        import sys

        from tldw_chatbook.Agents.run_hooks import load_hooks_config

        config = load_hooks_config(
            {
                "hooks": {
                    "hook": [
                        {
                            "event": "UserPromptSubmit",
                            "command": [sys.executable, "-c", code],
                        }
                    ]
                }
            }
        )
        return trusted_hook_engine(
            config_provider=lambda: config,
            cwd_provider=lambda: str(tmp_path),
        )

    @pytest.mark.asyncio
    async def test_block_rejects_send_without_assistant_row(self, tmp_path):
        engine = self._engine(
            tmp_path,
            'import json; print(json.dumps({"decision": "block", "reason": "after hours"}))',
        )
        persistence = FakePersistence()
        store = ConsoleChatStore(persistence=persistence)
        gateway = RecordingStreamingGateway()
        controller = ConsoleChatController(
            store=store,
            provider_gateway=gateway,
            ensure_run_hooks=lambda: engine,
        )

        result = await controller.submit_draft("hello")

        assert result.accepted is False
        assert result.should_clear_draft is False
        assert result.visible_copy == "Blocked by hook: after hours"
        messages = store.messages_for_session(store.active_session_id)
        assert [message.role for message in messages] == [ConsoleMessageRole.SYSTEM]
        # Releasing a preaccept preparation removes its optimistic echo.
        assert not controller._prepared_send_continuations
        block_row = messages[0]
        assert block_row.content == "Send blocked by hook: after hours"
        assert block_row.metadata is not None
        assert block_row.metadata.origin == MESSAGE_ORIGIN_HOOK
        assert block_row.persisted_message_id is not None
        assert gateway.messages_seen is None

    @pytest.mark.asyncio
    async def test_stdout_injected_as_hook_origin_system_row(self, tmp_path):
        engine = self._engine(tmp_path, "print('hook-supplied ctx')")
        persistence = FakePersistence()
        store = ConsoleChatStore(persistence=persistence)
        gateway = RecordingStreamingGateway()
        controller = ConsoleChatController(
            store=store,
            provider_gateway=gateway,
            ensure_run_hooks=lambda: engine,
        )

        result = await controller.submit_draft("hello")

        assert result.accepted is True
        messages = store.messages_for_session(store.active_session_id)
        # Durable owner publication hydrates both committed message owners
        # before publishing the separate audit record.
        assert [message.role for message in messages] == [
            ConsoleMessageRole.USER,
            ConsoleMessageRole.ASSISTANT,
            ConsoleMessageRole.SYSTEM,
        ]
        injected = messages[2]
        assert injected.content == "hook-supplied ctx"
        assert injected.metadata is not None
        assert injected.metadata.origin == MESSAGE_ORIGIN_HOOK
        assert injected.persisted_message_id is not None
        # R22 (fix round 1): the context must be MODEL-VISIBLE this turn.
        # SYSTEM rows are dropped from provider payloads, so the wake
        # notice's payload-only trailing user-role entry carries it -- the
        # gateway must see it after the user's prompt, and the transcript
        # must hold no second user row for it (the SYSTEM record above is
        # the only store-side trace). Since a96e47e4b9 (TASK-33620.1.18.1.9)
        # the row carries the run-hook origin marker up to the gateway, so
        # trace capture can name it; chat_api_call strips it before the wire.
        from tldw_chatbook.Provider_Contract.provider_continuation import (
            EPHEMERAL_ORIGIN_KEY,
            RUN_HOOK_CONTEXT_ORIGIN,
        )

        assert gateway.messages_seen == [
            {"role": "user", "content": "hello"},
            {
                "role": "user",
                "content": "hook-supplied ctx",
                EPHEMERAL_ORIGIN_KEY: RUN_HOOK_CONTEXT_ORIGIN,
            },
        ]

    @pytest.mark.asyncio
    async def test_exit_two_shorthand_blocks_send(self, tmp_path):
        engine = self._engine(tmp_path, "raise SystemExit(2)")
        store = ConsoleChatStore()
        gateway = RecordingStreamingGateway()
        controller = ConsoleChatController(
            store=store,
            provider_gateway=gateway,
            ensure_run_hooks=lambda: engine,
        )

        result = await controller.submit_draft("hello")

        # Exit 2 is the block shorthand when stdout carries no JSON
        # decision: the send is refused with the fallback reason.
        assert result.accepted is False
        assert result.should_clear_draft is False
        assert result.visible_copy == "Blocked by hook: blocked by hook"
        messages = store.messages_for_session(store.active_session_id)
        assert [message.role for message in messages] == [ConsoleMessageRole.SYSTEM]
        assert messages[0].content == "Send blocked by hook: blocked by hook"
        assert messages[0].metadata is not None
        assert messages[0].metadata.origin == MESSAGE_ORIGIN_HOOK
        assert gateway.messages_seen is None

    @pytest.mark.asyncio
    async def test_wake_notice_fires_nothing(self, tmp_path):
        from tldw_chatbook.Chat import console_fleet_wake
        from tldw_chatbook.Chat.console_chat_models import ConsoleSubmissionOrigin

        # A UserPromptSubmit hook that WOULD block every send: if the wake
        # path ever fired THAT event, this wake turn would come back
        # refused. (Task 8: the terminal Stop fire consults the engine
        # once -- non-blocking, and no Stop hook is configured here.)
        engine = self._engine(tmp_path, "raise SystemExit(2)")
        accessor_calls = []

        def accessor():
            accessor_calls.append("called")
            return engine

        store = ConsoleChatStore()
        controller = ConsoleChatController(
            store=store,
            provider_gateway=RecordingStreamingGateway(),
            ensure_run_hooks=accessor,
        )
        session = store.ensure_session()
        wake = controller.fleet_wake
        token = console_fleet_wake.AgentWakeAuthorization(
            wake, session.id, _key=console_fleet_wake._WAKE_AUTHORIZATION_KEY,
            conversation_id="conv-1", owner_id=wake._owner_id,
        )
        # Register the exact live owner. Durable budget admission is covered
        # by the fleet-wake integration suite; this test isolates hook routing.
        # TASK-39045: by keyword (3176bebc22 put slot_token before
        # authorization), and the stub grants what the real accept grants
        # (09c38664b4 gates the automatic source on ``accepted``).
        wake._active["conv-1"] = console_fleet_wake._WakeDelivery(
            session.id, authorization=token
        )
        async def accept(authorization, session_id):
            assert wake.authorizes(authorization, session_id)
            authorization.acceptance_started = True
            authorization.accepted = True
            return True
        wake.accept = accept
        try:
            result = await controller.submit_draft(
                "Sub-agent finished its run.",
                session_id=session.id,
                origin=ConsoleSubmissionOrigin.AGENT_WAKE,
                wake_authorization=token,
            )
        finally:
            wake._active.pop("conv-1", None)

        assert result.accepted is True
        # Task 8 (run hooks): the wake EXEMPTION is UserPromptSubmit-only.
        # The blocking UserPromptSubmit hook never ran -- the turn was not
        # refused, and no hook-origin row exists below -- but the run's
        # terminal Stop stamp now consults the engine too (spec §3: "Stop/
        # SubagentStop fire for wake turns too -- they report run
        # outcomes, not user input"), which is exactly one accessor call:
        # the non-blocking Stop fire at the COMPLETED transition.
        assert accessor_calls == ["called"]
        messages = store.messages_for_session(session.id)
        assert [message.role for message in messages] == [
            ConsoleMessageRole.SYSTEM,
            ConsoleMessageRole.ASSISTANT,
        ]
        for message in messages:
            origin = message.metadata.origin if message.metadata else ""
            assert origin != MESSAGE_ORIGIN_HOOK

    @pytest.mark.asyncio
    async def test_hook_crash_send_proceeds(self, tmp_path):
        engine = self._engine(tmp_path, "raise SystemExit(1)")
        store = ConsoleChatStore()
        gateway = RecordingStreamingGateway()
        controller = ConsoleChatController(
            store=store,
            provider_gateway=gateway,
            ensure_run_hooks=lambda: engine,
        )

        result = await controller.submit_draft("hello")

        # Fail-open: a crashing hook must not brick the composer -- the send
        # proceeds, no hook SYSTEM row is appended.
        assert result.accepted is True
        messages = store.messages_for_session(store.active_session_id)
        assert [message.role for message in messages] == [
            ConsoleMessageRole.USER,
            ConsoleMessageRole.ASSISTANT,
        ]
        assert gateway.messages_seen == [{"role": "user", "content": "hello"}]
