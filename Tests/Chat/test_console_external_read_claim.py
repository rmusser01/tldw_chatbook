"""Exercise an added read footprint while the original Console turn is live."""

import asyncio
import threading
from contextlib import asynccontextmanager, contextmanager
from types import SimpleNamespace

import pytest

from Tests.Chat.test_console_ordinary_tree import (
    ordinary_host as ordinary_host,  # noqa: PLC0414 - expose pytest fixture
)
from Tests.Chat.test_console_reference_custody import (
    reference_host as reference_host,  # noqa: PLC0414 - expose pytest fixture
)
from Tests.Chat.test_console_reference_custody import until
from Tests.Chat.test_console_skill_substitution import _RecordingGateway
from tldw_chatbook import config
from tldw_chatbook.Agents.execution_capacity import (
    CapacityRefused,
    WorkOrigin,
    current_execution_owner,
)
from tldw_chatbook.Chat.console_ordinary_tree import current_ordinary_tree
from tldw_chatbook.Chat.console_project_instructions import (
    ProjectInstructionControlState,
)
from tldw_chatbook.Utils.filesystem_identity import capture_directory_chain
from tldw_chatbook.Workspaces.worktree_activity import WorktreeFootprint, WorktreeScope

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]

_REQUEST = "Find a file under the selected external folder."


@pytest.fixture
def external_read_case(ordinary_host):
    host = ordinary_host
    parent = host.tmp_path / "external"
    project = parent / "project"
    incoming = parent / "incoming"
    project.mkdir(parents=True)
    incoming.mkdir()
    candidate = incoming / "notes.txt"
    candidate.write_text("SPRING REVIEW\n", encoding="utf-8")
    workspace = host.registry.create_workspace(
        workspace_id="external-reader", name="External reader"
    )
    host.registry.add_folder_binding(workspace.workspace_id, project, allow_write=True)
    unrelated = host.registry.create_workspace(
        workspace_id="external-unrelated", name="Unrelated"
    )
    unrelated_session = host.store.create_session(
        workspace_id=unrelated.workspace_id,
        project_instruction_state=ProjectInstructionControlState.legacy_disabled(),
    )
    config.apply_settings_mutation_to_cli_config(
        {"tools": {"write_file_enabled": True}}
    )
    session = host.store.create_session(
        workspace_id=workspace.workspace_id,
        project_instruction_state=ProjectInstructionControlState.legacy_disabled(),
    )
    return SimpleNamespace(
        host=host,
        parent=parent.resolve(),
        project=project.resolve(),
        candidate=candidate,
        session=session,
        unrelated_session=unrelated_session,
    )


def _scope(path):
    chain = capture_directory_chain(path)
    return WorktreeScope(chain.canonical_root, True, chain)


@asynccontextmanager
async def _live_turn(case, *, late_reply=None):
    host = case.host
    entered, finish_model = threading.Event(), threading.Event()
    observed = []

    class Gateway(_RecordingGateway):
        async def stream_chat(self, resolution, messages, **kwargs):
            self.payloads.append(messages)
            latest_prompt = next(
                message["content"]
                for message in reversed(messages)
                if message["role"] == "user"
            )
            if _REQUEST in latest_prompt:
                observed.append(current_ordinary_tree())
                entered.set()
                assert await asyncio.to_thread(finish_model.wait, 15)
                if late_reply is not None:
                    yield late_reply[0]
                    return
            yield "Done"

    gateway = Gateway()
    host.controller.provider_gateway = gateway
    host.bridge._gateway = gateway
    host.store.switch_session(case.session.id)
    task = asyncio.create_task(
        host.controller.submit_draft(_REQUEST, session_id=case.session.id)
    )
    host.tasks.append(task)
    try:
        await until(lambda: entered.is_set() or task.done())
        assert entered.is_set(), task.result() if task.done() else "model never entered"
        turn = observed[0]
        assert turn is not None and turn.owner.is_admitted
        assert not turn.footprint.opaque
        assert any(
            scope.path == case.project and scope.subtree
            for scope in turn.footprint.writes
        ), turn.footprint
        yield turn
    finally:
        finish_model.set()
        await task


@contextmanager
def _writer(host, path):
    footprint = WorktreeFootprint(writes=(_scope(path),))
    with host.runtime.worktree_activity.prelaunch(footprint=footprint) as claim:
        if claim is None:
            yield False
            return
        owner = host.runtime.execution_capacity.begin_execution(
            origin=WorkOrigin.MANUAL, conversation_id="other-native-writer"
        )
        claim.bind_owner(owner)
        try:
            yield True
        finally:
            owner.finish_root()
            claim.settle(durable=True)


class _HeldRead:
    def __init__(self, turn, case):
        self.turn = turn
        self.case = case
        self.entered, self.release = threading.Event(), threading.Event()
        self.operation = turn.owner.reserve_tool()
        self.owner = None

    def run(self):
        try:
            with (
                self.turn.owner.activate(),
                self.turn.external_read_scope((_scope(self.case.parent),)),
            ):
                self.owner = current_execution_owner()
                self.entered.set()
                assert self.release.wait(15), "external read probe was never released"
                return self.case.candidate.read_text(encoding="utf-8")
        finally:
            self.operation.finish()


async def test_mid_turn_read_claim_from_console(external_read_case):
    case = external_read_case
    host = case.host
    async with _live_turn(case) as turn:
        original_claim, original_footprint = turn.claim, turn.footprint
        worker = _HeldRead(turn, case)
        read = asyncio.create_task(asyncio.to_thread(worker.run))
        try:
            await until(lambda: worker.entered.is_set() or read.done())
            assert worker.entered.is_set(), read.result() if read.done() else None
            assert worker.owner is turn.owner
            assert turn.claim is original_claim and turn.footprint is original_footprint
            with _writer(host, case.candidate.parent) as admitted:
                assert not admitted, "a foreign writer crossed the active external read"
            unrelated = await host.controller.submit_draft(
                "Unrelated chat", session_id=case.unrelated_session.id
            )
            assert unrelated.accepted, unrelated.visible_copy
        finally:
            worker.release.set()
            assert await read == "SPRING REVIEW\n"

        with _writer(host, case.candidate.parent) as admitted:
            assert admitted, "completed external read remained held by the live turn"
        with _writer(host, case.project) as admitted:
            assert not admitted, "the original writable project claim was released"


async def test_mid_turn_read_claim_refuses_a_foreign_writer(external_read_case):
    case = external_read_case
    async with _live_turn(case) as turn:
        with _writer(case.host, case.candidate.parent) as admitted:
            assert admitted, "the turn reserved external files before approval"
            with pytest.raises(CapacityRefused, match="worktree_activity_busy"):
                with turn.external_read_scope((_scope(case.parent),)):
                    pytest.fail("external reader started despite a live writer")


async def test_stop_holds_external_read_claim_through_drain(external_read_case):
    case = external_read_case
    host = case.host
    late_reply = []
    async with _live_turn(case, late_reply=late_reply) as turn:
        worker = _HeldRead(turn, case)
        read = asyncio.create_task(asyncio.to_thread(worker.run))
        try:
            await until(lambda: worker.entered.is_set() or read.done())
            assert worker.entered.is_set(), read.result() if read.done() else None
            assert host.controller.stop_active_run()
            with _writer(host, case.candidate.parent) as admitted:
                assert not admitted, "Stop released the live reader's claim"
        finally:
            worker.release.set()
            late_reply.append(await read)

    with _writer(host, case.candidate.parent) as admitted:
        assert admitted
    assert all(
        "SPRING REVIEW" not in (message.content or "")
        for message in host.store.messages_for_session(case.session.id)
    ), "Console published text delivered after Stop"
