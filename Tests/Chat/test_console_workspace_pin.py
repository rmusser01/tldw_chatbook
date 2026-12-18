"""Exercise independent workspace pin approval and its committed outcome."""

import asyncio
import re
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
from tldw_chatbook.Tools.external_file_scan import external_file_worker_available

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
        assert "another path or reference to the same folder" in result
        assert "Continue the remaining work without pinning" in result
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


@pytest.mark.skipif(
    not external_file_worker_available(), reason="requires native file handles"
)
async def test_skip_pin_preserves_the_approved_match_for_reading(native_ordinary_host):
    host = native_ordinary_host
    folder = host.root / "incoming"
    folder.mkdir()
    (folder / "notes.txt").write_text(
        "supplier renewal\n" + "data\n" * 40 + "Code: 7319"
    )
    session = host.store.create_session(
        workspace_id=host.session.workspace_id,
        project_instruction_state=ProjectInstructionControlState.legacy_disabled(),
    )
    host.store.switch_session(session.id)
    bindings = host.registry.list_folder_bindings(session.workspace_id)
    interrupt = host.controller._interrupt_host
    host.app.call_from_thread = lambda callback, *args: callback(*args)
    host.controller.mcp_approval_timeout_seconds = lambda: 5.0
    interrupt.set_view_visible(True)
    decisions = []

    def project(projection):
        if projection is None or not projection.payload.get("folder_access"):
            return False
        request_id = projection.decision_id
        token, review = interrupt.claim_folder_access_presentation(request_id)
        if review.operation == "search":
            review = interrupt.stage_folder_selection(
                request_id, token, (folder,), expected_revision=review.revision
            )
            action = "allow_search"
        else:
            assert review.paths == (folder.resolve(),)
            action = "skip"
        decisions.append(action)
        return interrupt.resolve_folder_access(
            FolderAccessDecision(
                request_id, review.attempt_id, review.revision, action
            ),
            presentation_token=token,
        )

    host.controller.set_pending_decision = project

    class Gateway(_RecordingGateway):
        async def stream_chat(self, resolution, messages, **kwargs):
            self.payloads.append(messages)
            if len(self.payloads) == 1:
                yield fence(
                    "load_tools",
                    {
                        "ids": [
                            "local:search_external_files",
                            "local:propose_workspace_folder",
                            "local:read_external_match",
                        ]
                    },
                )
            elif len(self.payloads) == 2:
                yield fence("search_external_files", {"query": "supplier renewal"})
            elif len(self.payloads) == 3:
                match = re.search(
                    r'"match_id"\s*:\s*"([0-9a-f]+)"', messages[-1]["content"]
                )
                assert match
                self.match_id = match[1]
                yield fence(
                    "propose_workspace_folder",
                    {"match_id": self.match_id, "reason": "Use these notes next time"},
                )
            elif len(self.payloads) == 4:
                yield fence("read_external_match", {"match_id": self.match_id})
            else:
                yield "Finished reading"

    gateway = Gateway()
    host.controller.provider_gateway = host.bridge._gateway = gateway
    task = asyncio.create_task(
        host.controller.submit_draft(
            "Find the supplier renewal, offer to pin its folder, then read the code.",
            session_id=session.id,
        )
    )
    host.tasks.append(task)
    assert (await asyncio.wait_for(task, 30)).accepted
    assert decisions == ["allow_search", "skip"], [
        str(messages[-1]["content"])[:250] for messages in gateway.payloads
    ]
    assert "Code: 7319" not in gateway.payloads[2][-1]["content"]
    assert "user skipped" in gateway.payloads[3][-1]["content"]
    assert "Code: 7319" in gateway.payloads[4][-1]["content"]
    assert host.registry.list_folder_bindings(session.workspace_id) == bindings
