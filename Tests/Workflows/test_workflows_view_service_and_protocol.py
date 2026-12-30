"""Tests for app-free WorkflowsViewService and strict v3 workflows.* protocol (TASK-51268)."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tldw_chatbook.Canvas.control_protocol import (
    CanvasControlBroker,
    CanvasControlClient,
    ControlMessage,
    ControlProtocolError,
    decode_control_frame,
    encode_control_frame,
)
from tldw_chatbook.DB.Workflows_DB import WorkflowsDB
from tldw_chatbook.Workflows.document_service import DocumentService
from tldw_chatbook.Workflows.draft_session import DraftSession
from tldw_chatbook.Workflows.protocol import (
    WorkflowsChangedEvent,
    WorkflowsCommandRequest,
    WorkflowsCommandResponse,
    WorkflowsProtocolHostHandler,
    WorkflowsSnapshotRequest,
    WorkflowsSnapshotResponse,
)
from tldw_chatbook.Workflows.session import RunView
from tldw_chatbook.Workflows.workflows_view_service import WorkflowsViewService

_FIXTURES_DIR = (
    Path(__file__).resolve().parents[1] / "fixtures" / "protocol" / "workflows"
)


def _load_fixture_message(name: str) -> ControlMessage:
    raw = json.loads((_FIXTURES_DIR / name).read_text(encoding="utf-8"))
    return ControlMessage(
        version=raw["version"],
        message_type=raw["type"],
        request_id=raw["request_id"],
        deadline_ms=raw["deadline_ms"],
        payload=raw["payload"],
    )


def test_workflows_service_and_protocol_are_textual_free() -> None:
    root = Path(__file__).resolve().parents[2] / "tldw_chatbook" / "Workflows"
    for filename in ("workflows_view_service.py", "protocol.py"):
        tree = ast.parse((root / filename).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("textual")
                    assert not alias.name.startswith("tldw_chatbook.UI")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("textual")
                assert not mod.startswith("tldw_chatbook.UI")


def test_workflows_protocol_golden_fixtures_roundtrip() -> None:
    snap_req = WorkflowsSnapshotRequest.from_control_message(
        _load_fixture_message("workflows_snapshot_request.json")
    )
    assert snap_req.refresh is True
    assert (
        WorkflowsSnapshotRequest.from_control_message(
            decode_control_frame(
                encode_control_frame(snap_req.to_control_message("r1", 5000))[4:]
            )
        )
        == snap_req
    )

    snap_resp = WorkflowsSnapshotResponse.from_control_message(
        _load_fixture_message("workflows_snapshot_response.json")
    )
    assert snap_resp.snapshot.total_workflows_count == 2
    assert len(snap_resp.snapshot.step_rows) == 2
    assert snap_resp.snapshot.selected_workflow_detail is not None
    assert snap_resp.snapshot.selected_step_detail is not None
    rt_snap = WorkflowsSnapshotResponse.from_control_message(
        decode_control_frame(encode_control_frame(snap_resp.to_control_message("r2"))[4:])
    )
    assert rt_snap == snap_resp

    cmd_req = WorkflowsCommandRequest.from_control_message(
        _load_fixture_message("workflows_command_request.json")
    )
    assert cmd_req.action == "add_step"
    assert cmd_req.step_type == "prompt"
    assert (
        WorkflowsCommandRequest.from_control_message(
            decode_control_frame(
                encode_control_frame(cmd_req.to_control_message("r3", 5000))[4:]
            )
        )
        == cmd_req
    )

    cmd_resp = WorkflowsCommandResponse.from_control_message(
        _load_fixture_message("workflows_command_response.json")
    )
    assert cmd_resp.accepted is True
    assert (
        WorkflowsCommandResponse.from_control_message(
            decode_control_frame(encode_control_frame(cmd_resp.to_control_message("r4"))[4:])
        )
        == cmd_resp
    )

    changed = WorkflowsChangedEvent.from_control_message(
        _load_fixture_message("workflows_changed.json")
    )
    assert changed.revision == 6
    assert changed.draft_status == "dirty"
    assert (
        WorkflowsChangedEvent.from_control_message(
            decode_control_frame(encode_control_frame(changed.to_control_message("r5"))[4:])
        )
        == changed
    )


def test_workflows_invalid_message_fixtures_match_exact_error_codes() -> None:
    cases = json.loads(
        (_FIXTURES_DIR / "workflows_invalid_messages.json").read_text(encoding="utf-8")
    )
    assert len(cases) >= 15
    parsers = {
        "workflows.snapshot.request": WorkflowsSnapshotRequest.from_control_message,
        "workflows.snapshot.response": WorkflowsSnapshotResponse.from_control_message,
        "workflows.command.request": WorkflowsCommandRequest.from_control_message,
        "workflows.command.response": WorkflowsCommandResponse.from_control_message,
        "workflows.changed": WorkflowsChangedEvent.from_control_message,
    }
    for case in cases:
        raw = case["message"]
        parser = parsers[raw["type"]]
        with pytest.raises(ControlProtocolError) as exc_info:
            msg = ControlMessage(
                version=raw["version"],
                message_type=raw["type"],
                request_id=raw["request_id"],
                deadline_ms=raw["deadline_ms"],
                payload=raw["payload"],
            )
            parser(msg)
        assert exc_info.value.code == case["expected_code"], case["case"]


@pytest.mark.asyncio
async def test_workflows_view_service_full_sqlite_lifecycle() -> None:
    db = WorkflowsDB(Path(":memory:"))
    docs = DocumentService(db)
    drafts = DraftSession(docs)
    svc = WorkflowsViewService(documents=docs, drafts=drafts)
    events: list[int] = []
    unsub = svc.subscribe(lambda s: events.append(s.revision))

    try:
        # 1. Empty state
        empty = await svc.snapshot(refresh=True)
        assert empty.total_workflows_count == 0
        assert empty.capabilities.authoring_available is True
        assert empty.capabilities.can_create is True

        # 2. Create workflow + reject blank name
        bad_name = await svc.create_workflow("   ")
        assert bad_name.accepted is False
        assert bad_name.reason == "invalid_workflow_name"

        created = await svc.create_workflow("Research Pipeline")
        assert created.accepted is True
        assert created.snapshot is not None
        assert created.snapshot.total_workflows_count == 1
        wf_id = created.snapshot.selected_workflow_id
        first_rev = created.snapshot.selected_revision_id
        assert wf_id and first_rev

        # 3. Add prompt step, edit field, duplicate, move, save revision
        added = await svc.add_step("prompt")
        assert added.accepted is True
        assert added.snapshot is not None
        assert added.snapshot.step_count == 1
        assert added.snapshot.draft_status == "dirty"
        step1 = added.snapshot.selected_step_id

        edited = await svc.edit_field(
            "/steps/0/config/template", "Summarize {{inputs.topic}}"
        )
        assert edited.accepted is True
        assert edited.snapshot is not None
        assert edited.snapshot.selected_step_detail is not None
        assert (
            edited.snapshot.selected_step_detail.fields[0].value_text
            == "Summarize {{inputs.topic}}"
        )

        dup = await svc.duplicate_step(step1)
        assert dup.accepted is True
        assert dup.snapshot is not None
        assert dup.snapshot.step_count == 2
        step2 = dup.snapshot.selected_step_id
        assert step2 != step1

        moved = await svc.move_step(step2, "up")
        assert moved.accepted is True
        assert moved.snapshot is not None
        assert moved.snapshot.step_rows[0].step_id == step2

        saved = await svc.save_revision()
        assert saved.accepted is True
        assert saved.snapshot is not None
        assert saved.snapshot.draft_status == "clean"
        assert saved.snapshot.revision_count == 2

        # 4. Delete step -> dirty -> discard_draft restores clean saved head
        deleted = await svc.delete_step(step2)
        assert deleted.accepted is True
        assert deleted.snapshot is not None
        assert deleted.snapshot.step_count == 1
        assert deleted.snapshot.draft_status == "dirty"

        discarded = await svc.discard_draft()
        assert discarded.accepted is True
        assert discarded.snapshot is not None
        assert discarded.snapshot.step_count == 2
        assert discarded.snapshot.draft_status == "clean"

        # 5. Inspect historical revision, verify edits declined while inspecting,
        # copy inspected revision to head, and return to draft.
        insp = await svc.inspect_revision(first_rev)
        assert insp.accepted is True
        assert insp.snapshot is not None
        assert insp.snapshot.draft_status == "inspecting"
        assert insp.snapshot.step_count == 0
        blocked_edit = await svc.add_step("notes")
        assert blocked_edit.accepted is False
        assert blocked_edit.reason == "inspecting_revision"

        copied = await svc.copy_inspected_to_head()
        assert copied.accepted is True
        assert copied.snapshot is not None
        assert copied.snapshot.draft_status == "dirty"
        assert copied.snapshot.step_count == 0

        # 6. Second workflow, search filter, nav context, and validation
        wf2 = await svc.create_workflow("Incident Triage")
        assert wf2.accepted is True
        assert wf2.snapshot is not None
        wf2_id = wf2.snapshot.selected_workflow_id

        filtered = await svc.set_filter("Research")
        assert filtered.accepted is True
        assert filtered.snapshot is not None
        assert len(filtered.snapshot.workflow_rows) == 1
        assert filtered.snapshot.workflow_rows[0].workflow_id == wf_id

        deep = await svc.apply_nav_context(workflow_id=wf2_id, view="steps")
        assert deep.accepted is True
        assert deep.snapshot is not None
        assert deep.snapshot.view == "steps"
        assert deep.snapshot.selected_workflow_id == wf2_id
        assert deep.snapshot.filter_text == ""

        val = await svc.validate_draft()
        assert val.accepted is True
        assert val.snapshot is not None
        assert val.snapshot.issue_count >= 1  # empty steps issue

        assert len(events) > 0
    finally:
        unsub()
        await drafts.close()
        db.close()


@pytest.mark.asyncio
async def test_workflows_view_service_unavailable_and_run_controls() -> None:
    class _FakeSession:
        def __init__(self) -> None:
            self.cancelled: list[str] = []
            self.review_updates: list[tuple[str, str, str]] = []
            self.reviews: list[tuple[str, str, bool]] = []
            self.effects: list[tuple[str, str, bool]] = []
            self._rv = RunView(
                run_id="run-7",
                workflow_id="wf-1",
                revision_id="rev-1",
                step_id="step-human",
                state="waiting_review",
                message_code="awaiting_review",
                review_instructions="Verify summary accuracy",
                review_text="Draft text",
                pending_effect=SimpleNamespace(action="notes.create", summary="Save note"),
            )

        def view(self) -> RunView | None:
            return self._rv

        def cancel(self, run_id: str) -> None:
            self.cancelled.append(run_id)

        def update_review(self, run_id: str, step_id: str, text: str) -> bool:
            self.review_updates.append((run_id, step_id, text))
            return True

        def answer_review(self, run_id: str, step_id: str, *, accept: bool) -> bool:
            self.reviews.append((run_id, step_id, accept))
            return True

        def answer_effect(self, run_id: str, step_id: str, *, approved: bool) -> bool:
            self.effects.append((run_id, step_id, approved))
            return True

    fake_sess = _FakeSession()
    svc = WorkflowsViewService(documents=None, drafts=None, session=fake_sess)  # type: ignore[arg-type]

    # Listener exception must never crash service
    svc.subscribe(lambda _s: (_ for _ in ()).throw(RuntimeError("boom")))

    snap = await svc.snapshot(refresh=True)
    assert snap.capabilities.authoring_available is False
    assert snap.capabilities.session_available is True
    assert snap.draft_status == "unavailable"
    assert snap.run_view is not None
    assert snap.run_view.can_answer_review is True
    assert snap.run_view.pending_effect_summary == "notes.create: Save note"

    ans = await svc.answer_review(
        "run-7", "step-human", accept=True, review_text="Approved text"
    )
    assert ans.accepted is True
    assert fake_sess.review_updates == [("run-7", "step-human", "Approved text")]
    assert fake_sess.reviews == [("run-7", "step-human", True)]

    eff = await svc.answer_effect("run-7", "step-human", approved=True)
    assert eff.accepted is True
    assert fake_sess.effects == [("run-7", "step-human", True)]

    can = await svc.cancel_run("run-7")
    assert can.accepted is True
    assert fake_sess.cancelled == ["run-7"]

    missing_cancel = await svc.cancel_run("run-999")
    assert missing_cancel.accepted is False
    assert missing_cancel.reason == "run_not_found"


@pytest.mark.asyncio
@pytest.mark.loopback_network
async def test_workflows_protocol_roundtrips_over_canvas_control_broker() -> None:
    db = WorkflowsDB(Path(":memory:"))
    docs = DocumentService(db)
    drafts = DraftSession(docs)
    svc = WorkflowsViewService(documents=docs, drafts=drafts)
    handler = WorkflowsProtocolHostHandler(svc)
    snapshot_id = "c" * 64

    broker = CanvasControlBroker(runtime_snapshot_id=snapshot_id)
    await broker.start()
    launch = broker.issue_child("workflows-proto-child")
    client = CanvasControlClient(
        launch.environment,
        runtime_snapshot_id=snapshot_id,
        handler=handler.handle_message,
    )
    try:
        await client.start()
        await broker.wait_connected("workflows-proto-child", timeout=5.0)

        create_msg = await broker.request(
            "workflows-proto-child",
            "workflows.command.request",
            {"action": "create_workflow", "name": "Broker Workflow"},
            timeout=5.0,
        )
        created = WorkflowsCommandResponse.from_control_message(create_msg)
        assert created.accepted is True
        assert created.snapshot is not None
        assert created.snapshot.total_workflows_count == 1

        snap_msg = await broker.request(
            "workflows-proto-child",
            "workflows.snapshot.request",
            {"refresh": True},
            timeout=5.0,
        )
        snap = WorkflowsSnapshotResponse.from_control_message(snap_msg)
        assert snap.snapshot.workflow_rows[0].name == "Broker Workflow"

        await client.send_workflows_changed_event(
            handler.changed_event_from_snapshot(snap.snapshot)
        )
        evt_msg = await broker.next_event("workflows-proto-child", timeout=2.0)
        evt = WorkflowsChangedEvent.from_control_message(evt_msg)
        assert evt.revision == snap.revision
        assert evt.total_workflows_count == 1
    finally:
        await client.aclose()
        await broker.aclose()
        await drafts.close()
        db.close()
