"""Exercise independent workspace pin approval and its committed outcome."""

import asyncio
import threading

import pytest

from Tests.Agents.test_agent_service import fence
from Tests.Chat.test_console_ordinary_tree import (
    catalog_store as catalog_store,  # noqa: PLC0414 - expose fixture
    local_root as local_root,  # noqa: PLC0414 - expose fixture
    mcp_sources as mcp_sources,  # noqa: PLC0414 - expose fixture
    native_ordinary_host as native_ordinary_host,  # noqa: PLC0414 - expose fixture
    snapshot_case as snapshot_case,  # noqa: PLC0414 - expose fixture
)
from Tests.Chat.test_console_reference_custody import until
from Tests.Chat.test_console_skill_substitution import _RecordingGateway
from tldw_chatbook.Chat.console_external_file_access import FolderAccessDecision
from tldw_chatbook.Chat.console_project_instructions import (
    ProjectInstructionControlState,
)

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]


@pytest.mark.parametrize(
    ("change_review", "stop_after_commit", "decision"),
    [
        (False, False, "pin"),
        (True, False, "pin"),
        (False, True, "pin"),
        (False, False, "skip"),
    ],
)
async def test_console_pin_is_separate_and_available_on_a_later_turn(
    native_ordinary_host, change_review, stop_after_commit, decision
):
    host = native_ordinary_host
    directory = host.root / "pin-fixture"
    directory.mkdir()
    workspace = host.registry.create_workspace(
        workspace_id="pin-target", name="Pin target"
    )
    host.registry.set_change_review_enabled(workspace.workspace_id, change_review)
    session = host.store.create_session(
        workspace_id=workspace.workspace_id,
        project_instruction_state=ProjectInstructionControlState.legacy_disabled(),
    )
    host.store.switch_session(session.id)
    cards, receipts = [], []
    published, stopped = [], []
    loop = asyncio.get_running_loop()

    class Observer:
        def binding_added(self, workspace_id, binding):
            assert workspace_id == workspace.workspace_id
            assert host.registry.get_runtime_binding(binding.binding_id) == binding
            published.append(binding)
            if stop_after_commit:
                answered = threading.Event()

                def stop():
                    try:
                        stopped.append(host.controller.stop_active_run())
                    finally:
                        answered.set()

                loop.call_soon_threadsafe(stop)
                assert answered.wait(5)

    host.registry.attach_change_review_consent_service(Observer())
    host.app.call_from_thread = lambda callback, *args, **kwargs: callback(
        *args, **kwargs
    )
    host.app.notify = lambda message, **_options: receipts.append(str(message))
    interrupt = host.controller._interrupt_host
    interrupt.set_view_visible(True)
    host.controller.mcp_approval_timeout_seconds = lambda: 5.0

    def project(projection):
        if projection is None or not projection.payload.get("folder_access"):
            return False
        assert host.registry.list_folder_bindings(workspace.workspace_id) == ()
        token, review = interrupt.claim_folder_access_presentation(
            projection.decision_id
        )
        cards.append(review)
        assert interrupt.resolve_folder_access(
            FolderAccessDecision(
                review.request_id, review.attempt_id, review.revision, decision
            ),
            presentation_token=token,
        )
        return True

    host.controller.set_pending_decision = project

    class Gateway(_RecordingGateway):
        async def stream_chat(self, resolution, messages, **kwargs):
            self.payloads.append(messages)
            if len(self.payloads) == 1:
                yield fence("load_tools", {"ids": ["local:propose_workspace_folder"]})
            elif len(self.payloads) == 2:
                yield fence(
                    "propose_workspace_folder",
                    {"reason": "Use the fixture next time", "path": str(directory)},
                )
            else:
                yield "Ready for the next turn"

    gateway = Gateway()
    host.controller.provider_gateway = gateway
    host.bridge._gateway = gateway
    task = asyncio.create_task(
        host.controller.submit_draft("Pin the project", session_id=session.id)
    )
    host.tasks.append(task)
    assert (await asyncio.wait_for(task, 25)).accepted
    assert len(cards) == 1, gateway.payloads[-1][-4:]
    assert cards[0].operation == "pin"
    assert cards[0].paths == (directory.resolve(),)
    assert cards[0].change_review_enabled is change_review
    bindings = host.registry.list_folder_bindings(workspace.workspace_id)
    if decision == "skip":
        assert not bindings
        assert not published
        assert not receipts
        result = gateway.payloads[2][-1]["content"]
        assert "user skipped" in result
        assert "Do not retry" in result
        assert "could not be approved" not in result
        return
    assert len(bindings) == 1
    assert bindings[0].locator == str(directory.resolve())
    assert bindings[0].metadata["access"] == "ro"
    await until(lambda: receipts)
    assert any("Settings → Workspaces" in receipt for receipt in receipts)
    assert published == list(bindings)
    assert stopped == ([True] if stop_after_commit else [])
    captured = await host.controller.capture_turn_configuration_snapshot(session.id)
    (later_choice,) = captured.project_authority.options
    assert later_choice.binding_id == bindings[0].binding_id
    assert later_choice.root == str(directory.resolve())
    assert not later_choice.allow_write
