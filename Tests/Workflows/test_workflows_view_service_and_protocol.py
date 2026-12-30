"""Tests for app-free WorkflowsViewService and strict v3 workflows.* protocol (TASK-51268)."""

from __future__ import annotations

import ast
from dataclasses import replace
import hashlib
import json
from pathlib import Path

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
from tldw_chatbook.Workflows.session_permissions import EffectRequest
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
    assert len(cases) >= 25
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
    """Exercise real RunView states, EffectRequest fields, and WorkflowSession signatures."""

    class _SessionMatchingRealContract:
        def __init__(self) -> None:
            self.cancelled: list[str] = []
            self.review_updates: list[tuple[str, str, str]] = []
            self.reviews: list[tuple[str, str, bool]] = []
            self.effects: list[tuple[str, str, str, bool]] = []
            self.reject_review_update = False
            self._rv: RunView | None = RunView(
                run_id="run-7",
                workflow_id="wf-1",
                revision_id="rev-1",
                step_id="step-human",
                state="review",
                message_code="awaiting_review",
                review_instructions="Verify summary accuracy",
                review_text="Draft text",
                pending_effect=None,
            )

        def view(self) -> RunView | None:
            return self._rv

        def cancel(self, run_id: str) -> None:
            self.cancelled.append(run_id)
            assert self._rv is not None
            self._rv = RunView(
                run_id=self._rv.run_id,
                workflow_id=self._rv.workflow_id,
                revision_id=self._rv.revision_id,
                step_id=self._rv.step_id,
                state="stopping",
                message_code="cancelling",
            )

        def update_review(self, run_id: str, step_id: str, text: str) -> bool:
            self.review_updates.append((run_id, step_id, text))
            return not self.reject_review_update

        def answer_review(self, run_id: str, step_id: str, *, accept: bool) -> bool:
            self.reviews.append((run_id, step_id, accept))
            return True

        def answer_effect(
            self, run_id: str, step_id: str, payload_json: str, *, approve: bool
        ) -> bool:
            self.effects.append((run_id, step_id, payload_json, approve))
            return True

    fake_sess = _SessionMatchingRealContract()
    svc = WorkflowsViewService(documents=None, drafts=None, session=fake_sess)  # type: ignore[arg-type]

    # Listener exception must never crash service
    svc.subscribe(lambda _s: (_ for _ in ()).throw(RuntimeError("boom")))

    snap = await svc.snapshot(refresh=True)
    assert snap.capabilities.authoring_available is False
    assert snap.capabilities.session_available is True
    assert snap.draft_status == "unavailable"
    assert snap.run_view is not None
    assert snap.run_view.state == "review"
    assert snap.run_view.can_answer_review is True
    assert snap.run_view.can_answer_effect is False
    assert snap.run_view.can_cancel is True

    # Failed update_review must decline with review_invalid and NOT call answer_review.
    fake_sess.reject_review_update = True
    bad_rev = await svc.answer_review(
        "run-7", "step-human", accept=True, review_text="bad"
    )
    assert bad_rev.accepted is False
    assert bad_rev.reason == "review_invalid"
    assert fake_sess.reviews == []

    fake_sess.reject_review_update = False
    ans = await svc.answer_review(
        "run-7", "step-human", accept=True, review_text="Approved text"
    )
    assert ans.accepted is True
    assert fake_sess.review_updates[-1] == ("run-7", "step-human", "Approved text")
    assert fake_sess.reviews == [("run-7", "step-human", True)]

    # Switch to real approval state with real EffectRequest; ensure payload is not leaked.
    secret_payload = '{"path":"/private/secret/file.txt","content":"sensitive"}'
    expected_digest = hashlib.sha256(secret_payload.encode("utf-8")).hexdigest()
    fake_sess._rv = RunView(
        run_id="run-7",
        workflow_id="wf-1",
        revision_id="rev-1",
        step_id="step-note",
        state="approval",
        message_code="awaiting_approval",
        pending_effect=EffectRequest(
            run_id="run-7",
            step_id="step-note",
            kind="note",
            payload_json=secret_payload,
        ),
    )
    snap2 = await svc.snapshot(refresh=True)
    assert snap2.run_view is not None
    assert snap2.run_view.can_answer_effect is True
    assert snap2.run_view.can_answer_review is False
    assert snap2.run_view.pending_effect_summary == "note: Create local note"
    assert "/private/secret" not in snap2.run_view.pending_effect_summary
    assert snap2.run_view.pending_effect_digest == expected_digest

    # Mismatched digest must be rejected without calling session.answer_effect.
    bad_eff = await svc.answer_effect(
        "run-7", "step-note", approved=True, effect_digest="0" * 64
    )
    assert bad_eff.accepted is False
    assert bad_eff.reason == "effect_mismatch"
    assert fake_sess.effects == []

    # Matching digest passes exact payload_json and approve=bool to real signature.
    eff = await svc.answer_effect(
        "run-7", "step-note", approved=True, effect_digest=expected_digest
    )
    assert eff.accepted is True
    assert fake_sess.effects == [("run-7", "step-note", secret_payload, True)]

    # Cancel active run transitions to stopping; cancelling terminal/stopping state declines.
    can = await svc.cancel_run("run-7")
    assert can.accepted is True
    assert fake_sess.cancelled == ["run-7"]

    can_again = await svc.cancel_run("run-7")
    assert can_again.accepted is False
    assert can_again.reason == "run_not_active"

    missing_cancel = await svc.cancel_run("run-999")
    assert missing_cancel.accepted is False
    assert missing_cancel.reason == "run_not_found"


@pytest.mark.asyncio
async def test_workflows_edge_cases_opaque_float_large_field_locked_draft_and_surrogates() -> None:
    db = WorkflowsDB(Path(":memory:"))
    docs = DocumentService(db)
    svc = WorkflowsViewService(documents=docs)
    try:
        # 1. Create workflow with float OpaqueNumber in step config + >1 KiB field value.
        created = await svc.create_workflow("Float & Large Field WF")
        assert created.accepted is True
        assert created.snapshot is not None
        wf1_id = created.snapshot.selected_workflow_id

        added = await svc.add_step("llm")
        assert added.accepted is True
        large_prompt = "Summarize: " + ("x" * 3000)
        edit_large = await svc.edit_field("/steps/0/config/prompt", large_prompt)
        assert edit_large.accepted is True
        assert edit_large.snapshot is not None
        assert edit_large.snapshot.selected_step_detail is not None
        # Roundtrip >1 KiB value_text over wire protocol (verifies 16 KiB ceiling)
        wire = WorkflowsSnapshotResponse(snapshot=edit_large.snapshot).to_control_message("large-1")
        rt = WorkflowsSnapshotResponse.from_control_message(
            decode_control_frame(encode_control_frame(wire)[4:])
        )
        prompt_field = next(
            f for f in rt.snapshot.selected_step_detail.fields if f.pointer.endswith("/prompt")  # type: ignore[union-attr]
        )
        assert prompt_field.value_text == large_prompt
        assert prompt_field.multiline is True
        assert prompt_field.value_type == "string"

        # Inject a float token via JSON fragment edit -> OpaqueNumber must still render raw_json_excerpt
        edit_temp = await svc.edit_field(
            "/steps/0/config/temperature", "0.7500", as_json=True
        )
        assert edit_temp.accepted is True
        assert edit_temp.snapshot is not None
        assert edit_temp.snapshot.selected_step_detail is not None
        assert "0.7500" in edit_temp.snapshot.selected_step_detail.raw_json_excerpt

        # 2. set_filter > 512 chars must decline without poisoning _filter_text
        too_long = await svc.set_filter("a" * 600)
        assert too_long.accepted is False
        assert too_long.reason == "invalid_workflows_query"
        snap_after_bad_filter = await svc.snapshot(refresh=True)
        assert snap_after_bad_filter.filter_text == ""

        # 3. Draft error via broken JSON fragment + recovery via discard_draft
        saved = await svc.save_revision()
        assert saved.accepted is True
        broken = await svc.edit_field("/steps/0/config/max_tokens", "{bad", as_json=True)
        assert broken.accepted is True
        assert broken.snapshot is not None
        assert broken.snapshot.draft_status == "invalid_json"
        assert broken.snapshot.selected_workflow_detail is not None
        assert broken.snapshot.selected_workflow_detail.draft_error != ""
        recovered = await svc.discard_draft()
        assert recovered.accepted is True
        assert recovered.snapshot is not None
        assert recovered.snapshot.draft_status == "clean"

        # 4. Second workflow + editing_locked gating (no orphan created; filter hides locked wf safely)
        wf2 = await svc.create_workflow("Locked Target WF")
        assert wf2.accepted is True
        assert wf2.snapshot is not None
        wf2_id = wf2.snapshot.selected_workflow_id
        assert svc.drafts is not None
        svc.drafts._editing_locked = True  # trigger editing_locked=True
        assert svc.drafts.editing_locked is True

        before_count = len(docs.list_workflow_summaries(page_size=100, offset=0, query=""))
        locked_create = await svc.create_workflow("Should Not Orphan")
        assert locked_create.accepted is False
        assert locked_create.reason == "draft_locked"
        after_count = len(docs.list_workflow_summaries(page_size=100, offset=0, query=""))
        assert after_count == before_count

        # Filter hides the locked workflow (wf2); invariants must stay valid & draft_status == "locked"
        hidden_locked = await svc.set_filter("Float")
        assert hidden_locked.accepted is True
        assert hidden_locked.snapshot is not None
        assert hidden_locked.snapshot.draft_status == "locked"
        assert hidden_locked.snapshot.selected_workflow_id == ""
        assert hidden_locked.snapshot.selected_workflow_detail is None

        # Deep-nav to wf1 while locked must decline without mutating view
        locked_nav = await svc.apply_nav_context(workflow_id=wf1_id, view="revisions")
        assert locked_nav.accepted is False
        assert locked_nav.reason == "draft_locked"
        assert locked_nav.snapshot is not None
        assert locked_nav.snapshot.view == "library"

        # Unlock and clear filter
        svc.drafts._editing_locked = False
        await svc.clear_filters()
        assert wf2_id != wf1_id

        # 5. Lone surrogate sanitization on serialization & rejection on validation
        surrogate_rev = docs.create(
            '{"name":"Bad \\ud800 Name","steps":[],"inputs":{}}'
        )
        assert surrogate_rev.workflow_id
        snap_sur = await svc.snapshot(refresh=True)
        # Also inject a raw Python lone surrogate directly into a snapshot field
        # to exercise _clip_utf8_bytes(errors="replace") end-to-end through UTF-8 framing.
        snap_with_raw_surrogate = replace(snap_sur, status_line="Bad \ud800 Status")
        wire_sur = WorkflowsSnapshotResponse(
            snapshot=snap_with_raw_surrogate
        ).to_control_message("sur-1")
        frame = encode_control_frame(wire_sur)
        decoded_sur = WorkflowsSnapshotResponse.from_control_message(
            decode_control_frame(frame[4:])
        )
        assert decoded_sur.snapshot.status_line == "Bad ? Status"
        assert any(r.name == "Bad ? Name" for r in decoded_sur.snapshot.workflow_rows)

        with pytest.raises(ControlProtocolError) as sur_err:
            WorkflowsCommandRequest.from_control_message(
                ControlMessage(
                    version=3,
                    message_type="workflows.command.request",
                    request_id="bad-sur",
                    deadline_ms=5000,
                    payload={"action": "create_workflow", "name": "Bad \ud800 Name"},
                )
            )
        assert sur_err.value.code == "invalid_payload_field"

        from tldw_chatbook.Workflows.protocol import _validate_text

        with pytest.raises(ControlProtocolError) as direct_sur_err:
            _validate_text("Bad \ud800 Name")
        assert direct_sur_err.value.code == "invalid_payload_field"
    finally:
        await svc.aclose()
        db.close()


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
