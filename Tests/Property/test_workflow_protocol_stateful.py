"""Stateful Hypothesis model checker for Protocol 1: Console Workflow Lifecycle.

Drives randomized interleavings against the REAL ``AgentRunsDB`` (temp SQLite
file), ``WorkflowRunsStore``, ``WorkflowRunService``, and native workflow phase
/ change-window custody seams (``Docs/Architecture/protocol-invariants.md``,
WF-1 through WF-6).
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, precondition, rule

from Tests.Agents.workflow_support import make_workflow_request, plan_data
from tldw_chatbook.Agents import automatic_work_runtime, run_log
from tldw_chatbook.Agents.execution_capacity import WorkOrigin
from tldw_chatbook.Agents.workflow_models import (
    WorkflowCheck,
    WorkflowDecision,
    WorkflowPlan,
    WorkflowTaskAttempt,
    WorkflowTaskResult,
)
from tldw_chatbook.Agents.workflow_phase import native_workflow_qualified
from tldw_chatbook.Agents.workflow_run_service import WorkflowRunService
from tldw_chatbook.DB.AgentRuns_DB import AgentRunsDB
from tldw_chatbook.DB.workflow_runs import _WindowPublication
from tldw_chatbook.Workspaces.models import ChangeReviewReservation

pytestmark = [
    pytest.mark.property,
    pytest.mark.stateful,
    pytest.mark.bootstrap_profile,
    pytest.mark.skipif(
        not native_workflow_qualified(),
        reason="native workflow phase/custody requires POSIX process groups",
    ),
]

_TERMINAL_STATUSES = ("completed", "stopped", "closed")
_NON_TERMINAL_STATUSES = (
    "awaiting_approval",
    "running",
    "paused",
    "awaiting_resume",
    "recovery_required",
)
_PHASE_BLOCKED_STATUSES = frozenset(
    {"paused", "stopped", "closed", "completed", "recovery_required", "removed"}
)

#: Module-level non-vacuity counters reset and asserted once per full property
#: run by ``TestWorkflowProtocolStateMachine.runTest``.
_COUNTERS: dict[str, int] = {
    "plans": 0,
    "attempts": 0,
    "publications": 0,
    "duplicate_publish_refusals": 0,
    "stale_cas_refusals": 0,
    "premature_close_refusals": 0,
    "forged_proof_refusals": 0,
    "retirement_unproven_refusals": 0,
    "window_transitions": 0,
    "window_mutex_refusals": 0,
    "decisions": 0,
    "terminal_closures": 0,
    "payload_removals": 0,
    "reopens": 0,
}

_REQUIRED_COUNTERS = (
    "plans",
    "attempts",
    "publications",
    "duplicate_publish_refusals",
    "stale_cas_refusals",
    "premature_close_refusals",
    "forged_proof_refusals",
    "retirement_unproven_refusals",
    "window_transitions",
    "window_mutex_refusals",
    "decisions",
    "terminal_closures",
    "payload_removals",
    "reopens",
)


@dataclass
class _AttemptModel:
    attempt_id: str
    plan_revision: int
    phase_id: str
    task_id: str
    ordinal: int
    run_id: str
    status: str = "prepared"
    retirement: str = "pending"
    reserved: bool = False
    reservation_state: str | None = None
    reserved_bytes: int = 0
    published: bool = False
    result: WorkflowTaskResult | None = None


@dataclass
class _WindowModel:
    window_id: str
    phase_row_id: str
    state: str = "active"
    baseline: str = "pending"
    ending: str = "pending"
    anchor_attempt_id: str | None = None
    anchor_run_id: str | None = None
    snapshot_count: int | None = None


@dataclass
class _PhaseModel:
    db: AgentRunsDB
    service: WorkflowRunService
    native_attempt_id: str
    phase_row_id: str
    plan_revision: int
    control_revision: int
    task_attempt_id: str
    run_id: str
    phase_auth: object
    task_auth: object
    owner: object
    settled: bool = False


def _workflow_setting(key: str, default: object) -> object:
    if key == "workflow_runs_enabled":
        return True
    return default


def _build_authority(root: Path):
    from tldw_chatbook.Agents.local_tool_provider import RunAdmittedWorkspaceRoot

    resolved = root.resolve()
    identities = []
    for component in (*reversed(resolved.parents), resolved):
        stat_value = os.lstat(component)
        identities.append(
            (str(component), stat_value.st_dev, stat_value.st_ino, stat_value.st_mode)
        )
    return RunAdmittedWorkspaceRoot(
        workspace_id="w",
        binding_id="b",
        alias="selected",
        root=resolved,
        locator_fingerprint="f" * 64,
        root_identity=tuple(identities),
        allow_write=True,
        guard=lambda write: resolved.is_dir(),
    )


def _forged_result(
    workflow_id: str, attempt_id: str, run_id: str
) -> WorkflowTaskResult:
    return WorkflowTaskResult(
        workflow_id=workflow_id,
        attempt_id=attempt_id,
        run_id=run_id,
        status="completed",
        summary="Model claims verified",
        handoff="Forged handoff without native custody",
        checks=(
            WorkflowCheck(
                id="unit-tests",
                status="passed",
                verifier="unit-tests",
                arguments=("true",),
                input_manifest="0" * 64,
                output_manifest="0" * 64,
                exit_code=0,
                reason="model_claim",
            ),
        ),
    )


class WorkflowProtocolStateMachine(RuleBasedStateMachine):
    """Stateful model checker for Console workflow lifecycle invariants (WF-1..WF-6)."""

    def __init__(self) -> None:
        super().__init__()
        self._tmp_dir = Path(tempfile.mkdtemp(prefix="wf_proto_"))
        self._db_path = self._tmp_dir / "runs.db"
        self._root = self._tmp_dir / "workspace"
        self.db: AgentRunsDB | None = None
        self._active_owners: list[object] = []
        try:
            self._root.mkdir(parents=True, exist_ok=True)
            (self._root / "source.py").write_text("value = 1\n", encoding="utf-8")

            self.db = AgentRunsDB(self._db_path)
            self.db.automatic_work.recover(current_owner_id="owner")
            self.service = WorkflowRunService(
                self.db, SimpleNamespace(workspace_registry=None)
            )

            self._request = make_workflow_request(self._root)
            initial = self.db.workflow_runs.create(
                self._request, launch_id="launch-0"
            )
            self.workflow_id = initial.id
            self.chain_id = initial.chain_id

            self._status: str = initial.status
            self._control_revision: int = initial.control_revision
            self._progress_cursor: int = initial.progress_cursor
            self._plans_count: int = 0

            self._attempts: dict[str, _AttemptModel] = {}
            self._windows: dict[str, _WindowModel] = {}
            self._decisions: dict[str, WorkflowDecision] = {}
            self._next_ordinal: dict[tuple[int, str], int] = {}
            self._used_phase_revisions: set[int] = set()
            self._phase: _PhaseModel | None = None

            self._attempt_seq = 0
            self._window_seq = 0
            self._decision_seq = 0
            self._phase_seq = 0
            self._reopen_count = 0
            self._stale_cas_count = 0
            self._premature_close_count = 0
            self._status_change_count = 0
            self._retirement_ops = 0
            self._remove_refusal_count = 0
        except BaseException:
            self.teardown()
            raise

    def teardown(self) -> None:
        with ExitStack() as stack:
            stack.callback(shutil.rmtree, self._tmp_dir, ignore_errors=True)
            if self.db is not None:
                stack.callback(self.db.close)
            while self._active_owners:
                owner = self._active_owners.pop()
                stack.callback(owner.finish_root)

    # ------------------------------------------------------------------
    # Reference model predicates
    # ------------------------------------------------------------------

    def _is_terminal(self) -> bool:
        return self._status in _TERMINAL_STATUSES or self._status == "removed"

    def _has_active_evidence(self) -> bool:
        if any(
            attempt.status in {"prepared", "accepted", "uncertain"}
            or attempt.retirement != "drained"
            for attempt in self._attempts.values()
        ):
            return True
        if any(
            window.state in {"active", "unresolved"}
            for window in self._windows.values()
        ):
            return True
        return self._phase is not None and not self._phase.settled

    def _build_valid_plan(self) -> WorkflowPlan:
        data = plan_data(self._root)
        data["request"] = self._request.model_dump(mode="json")
        return WorkflowPlan.model_validate_json(json.dumps(data))

    def _unreserved_attempt_ids(self) -> list[str]:
        return [
            aid for aid, attempt in self._attempts.items() if not attempt.reserved
        ]

    def _reserved_attempt_ids(self) -> list[str]:
        return [aid for aid, attempt in self._attempts.items() if attempt.reserved]

    def _unpublished_attempt_ids(self) -> list[str]:
        return [
            aid for aid, attempt in self._attempts.items() if not attempt.published
        ]

    def _can_open_change_window(self) -> bool:
        if self._is_terminal() or self._plans_count < 1 or len(self._windows) >= 3:
            return False
        if self._phase is None:
            return (
                self._status in {"awaiting_approval", "awaiting_resume"}
                and self._plans_count not in self._used_phase_revisions
            )
        return (
            not self._phase.settled
            and self._phase.db is self.db
            and self._phase.control_revision == self._control_revision
            and self._status not in _PHASE_BLOCKED_STATUSES
        )

    def _anchorable_window_ids(self) -> list[str]:
        if (
            self._phase is None
            or self._phase.settled
            or self._phase.db is not self.db
            or self._phase.control_revision != self._control_revision
            or self._status in _PHASE_BLOCKED_STATUSES
            or self._attempts[self._phase.task_attempt_id].published
        ):
            return []
        return [
            wid
            for wid, window in self._windows.items()
            if window.state == "active"
            and window.anchor_attempt_id is None
            and window.phase_row_id == self._phase.phase_row_id
        ]

    def _baselineable_window_ids(self) -> list[str]:
        return [
            wid
            for wid, window in self._windows.items()
            if window.state == "active" and window.baseline == "pending"
        ]

    def _publishable_window_ids(self) -> list[str]:
        return [
            wid
            for wid, window in self._windows.items()
            if window.state == "active" and window.anchor_attempt_id is not None
        ]

    def _unused_eligible_window_ids(self) -> list[str]:
        return [
            wid
            for wid, window in self._windows.items()
            if window.state == "active"
            and window.anchor_attempt_id is None
            and window.baseline in {"completed", "disclosed_failure"}
        ]

    def _can_settle_phase(self) -> bool:
        if self._is_terminal() or self._phase is None or self._phase.settled:
            return False
        task = self._attempts[self._phase.task_attempt_id]
        if (
            not task.published
            or task.status not in {"completed", "failed"}
            or task.retirement != "drained"
        ):
            return False
        return all(
            window.state in {"unused", "completed"}
            for window in self._windows.values()
            if window.phase_row_id == self._phase.phase_row_id
        )

    def _start_phase(self) -> _PhaseModel:
        from tldw_chatbook.Agents.agent_service import WorkflowChildReceipt
        from tldw_chatbook.Agents.local_tool_provider import LocalToolProvider
        from tldw_chatbook.Agents.tool_catalog import ToolCatalogRegistry
        from tldw_chatbook.Agents.workflow_phase import accept_workflow_phase
        from tldw_chatbook.Agents.workflow_task_scope import _prepare_workflow_task
        from tldw_chatbook.Chat.console_runtime import ConsoleRuntime
        from tldw_chatbook.MCP.permission_store import EffectiveToolState

        self._phase_seq += 1
        plan_rev = self._plans_count
        phase_attempt = self.db.automatic_work.prepare_workflow_phase(
            self.workflow_id,
            revision_id=plan_rev,
            phase_id="phase-1",
            owner_id="owner",
            session_id="session",
            command_id=f"phase-cmd-{self._phase_seq}",
        )
        session = SimpleNamespace(
            id="session",
            persisted_conversation_id=self._request.conversation_id,
        )
        runtime = ConsoleRuntime(None)
        controller = SimpleNamespace(
            _disposed=False,
            _shutdown_requested=Event(),
            _agent_bridge=SimpleNamespace(runs_db=self.db),
            _fleet_wake=SimpleNamespace(runtime_owner_id="owner"),
            store=SimpleNamespace(sessions=lambda: [session]),
            app=SimpleNamespace(console_runtime=runtime),
        )
        runtime.set_agent_bridge(controller._agent_bridge)
        runtime.set_chat_controller(controller)
        phase_auth = accept_workflow_phase(
            controller, phase_attempt.id, session_id="session"
        )
        assert phase_auth is not None

        binding = _build_authority(self._root)
        provider = LocalToolProvider(
            workspace_root=self._root.resolve(),
            admitted_roots=(binding,),
            allow_write=True,
            resolve_state=lambda _hub: EffectiveToolState.ALLOW,
            kill_switch=lambda: False,
        )
        registry = ToolCatalogRegistry()
        registry.register_provider(provider)
        task_auth = _prepare_workflow_task(
            phase_auth,
            task_id="task-1",
            registry=registry,
            binding=binding,
        )
        self.service.prepare_task_inputs(task_auth)

        owner = runtime.execution_capacity.begin_execution(
            origin=WorkOrigin.AUTOMATIC,
            conversation_id=self._request.conversation_id,
            child=True,
        )
        self._active_owners.append(owner)
        activity_claim = runtime.worktree_activity.try_acquire(
            owner=owner, footprint=task_auth.physical_footprint
        )
        assert activity_claim is not None
        run_id = self.db.create_run(
            conversation_id=self._request.conversation_id,
            agent_kind="subagent",
            run_id=task_auth.claim.launch_run_id,
            work_chain_id=self.chain_id,
        )
        self.db.automatic_work.commit(
            task_auth.claim.reservation_id, owner_id="owner"
        )
        owner.bind_run(run_id)
        task_auth.bind_native(owner=owner, activity_claim=activity_claim)

        receipt = WorkflowChildReceipt(
            attempt_id=task_auth.claim.id,
            run_id=run_id,
            handle_id=f"handle-{self._phase_seq}",
            owner=owner,
            activity_claim=activity_claim,
            failure=None,
        )
        task_auth._native_preparation.append(
            SimpleNamespace(activity_claims={activity_claim})
        )
        task_auth._native_launch.append(receipt)
        self.service.bind_native_receipt(task_auth, receipt)

        with self.db.connection() as conn:
            phase_row = conn.execute(
                "SELECT id FROM workflow_phase_attempts WHERE native_attempt_id=?",
                (phase_attempt.id,),
            ).fetchone()
            task_row = conn.execute(
                "SELECT ordinal FROM workflow_task_attempts WHERE id=?",
                (task_auth.claim.id,),
            ).fetchone()
        assert phase_row is not None and task_row is not None
        task_ordinal = int(task_row["ordinal"])
        key = (plan_rev, "task-1")
        self._next_ordinal[key] = max(self._next_ordinal.get(key, 1), task_ordinal + 1)
        self._attempts[task_auth.claim.id] = _AttemptModel(
            attempt_id=task_auth.claim.id,
            plan_revision=plan_rev,
            phase_id="phase-1",
            task_id="task-1",
            ordinal=task_ordinal,
            run_id=run_id,
            status="accepted",
            retirement="pending",
            reserved=True,
            reservation_state="reserved",
            reserved_bytes=131072,
            published=False,
            result=None,
        )
        self._used_phase_revisions.add(plan_rev)
        self._phase = _PhaseModel(
            db=self.db,
            service=self.service,
            native_attempt_id=phase_attempt.id,
            phase_row_id=str(phase_row["id"]),
            plan_revision=plan_rev,
            control_revision=self._control_revision,
            task_attempt_id=task_auth.claim.id,
            run_id=run_id,
            phase_auth=phase_auth,
            task_auth=task_auth,
            owner=owner,
            settled=False,
        )
        return self._phase

    # ------------------------------------------------------------------
    # Protocol rules
    # ------------------------------------------------------------------

    @precondition(
        lambda self: (
            not self._is_terminal()
            and not self._has_active_evidence()
            and self._plans_count < 2
        )
    )
    @rule()
    def save_plan(self) -> None:
        plan = self._build_valid_plan()
        before = self.db.workflow_runs.get(self.workflow_id)
        with pytest.raises(ValueError, match="revision_conflict"):
            self.db.workflow_runs.save_plan(
                self.workflow_id,
                plan,
                expected_control_revision=self._control_revision + 1,
            )
        assert self.db.workflow_runs.get(self.workflow_id) == before
        _COUNTERS["stale_cas_refusals"] += 1

        snapshot = self.db.workflow_runs.save_plan(
            self.workflow_id,
            plan,
            expected_control_revision=self._control_revision,
        )
        self._plans_count += 1
        self._control_revision += 1
        self._progress_cursor += 1
        self._status = "awaiting_approval"
        assert snapshot.control_revision == self._control_revision
        assert snapshot.status == "awaiting_approval"
        assert len(snapshot.plans) == self._plans_count
        _COUNTERS["plans"] += 1

    @precondition(
        lambda self: (
            not self._is_terminal()
            and self._plans_count >= 1
            and len(self._attempts) < 4
        )
    )
    @rule()
    def record_attempt(self) -> None:
        self._attempt_seq += 1
        attempt_id = f"attempt-{self._attempt_seq}"
        plan_rev = self._plans_count
        key = (plan_rev, "task-1")
        ordinal = self._next_ordinal.get(key, 1)
        self._next_ordinal[key] = ordinal + 1

        run_id = self.db.create_run(
            conversation_id=self._request.conversation_id,
            agent_kind="subagent",
            work_chain_id=self.chain_id,
        )
        attempt = WorkflowTaskAttempt(
            id=attempt_id,
            workflow_id=self.workflow_id,
            plan_revision=plan_rev,
            phase_id="phase-1",
            task_id="task-1",
            ordinal=ordinal,
            run_id=run_id,
        )
        saved = self.db.workflow_runs.record_attempt(attempt)
        assert saved == attempt
        assert self.db.workflow_runs.record_attempt(attempt) == saved
        with pytest.raises(ValueError, match="attempt_identity_conflict"):
            self.db.workflow_runs.record_attempt(
                attempt.model_copy(update={"ordinal": ordinal + 100})
            )

        # WF-3: publishing without a payload reservation fails closed.
        unreserved_result = WorkflowTaskResult(
            workflow_id=self.workflow_id,
            attempt_id=attempt_id,
            run_id=run_id,
            status="completed",
            summary="unreserved-probe",
            handoff="unreserved-handoff",
            checks=(),
        )
        with pytest.raises(ValueError, match="workflow_result_unreserved"):
            self.db.workflow_runs.publish_result(unreserved_result)
        with pytest.raises(ValueError, match="workflow_required_result_missing"):
            self.db.workflow_runs.read_result(self.workflow_id, attempt_id)

        self._attempts[attempt_id] = _AttemptModel(
            attempt_id=attempt_id,
            plan_revision=plan_rev,
            phase_id="phase-1",
            task_id="task-1",
            ordinal=ordinal,
            run_id=run_id,
        )
        self._progress_cursor += 1
        _COUNTERS["attempts"] += 1

    @precondition(
        lambda self: not self._is_terminal() and bool(self._unreserved_attempt_ids())
    )
    @rule(
        idx=st.integers(min_value=0, max_value=11),
        capacity=st.sampled_from([4096, 8192]),
    )
    def reserve_result(self, idx: int, capacity: int) -> None:
        candidates = self._unreserved_attempt_ids()
        attempt_id = candidates[idx % len(candidates)]
        reservation = self.db.workflow_runs.reserve_result(
            self.workflow_id, attempt_id, bytes=capacity
        )
        assert reservation.state == "reserved"
        assert reservation.bytes == capacity
        assert (
            self.db.workflow_runs.reserve_result(
                self.workflow_id, attempt_id, bytes=capacity
            )
            == reservation
        )
        with pytest.raises(ValueError, match="reservation_conflict"):
            self.db.workflow_runs.reserve_result(
                self.workflow_id, attempt_id, bytes=capacity + 64
            )
        model = self._attempts[attempt_id]
        model.reserved = True
        model.reservation_state = "reserved"
        model.reserved_bytes = capacity

    @precondition(
        lambda self: not self._is_terminal() and bool(self._reserved_attempt_ids())
    )
    @rule(
        idx=st.integers(min_value=0, max_value=11),
        status=st.sampled_from(["completed", "failed"]),
        tag=st.integers(min_value=1, max_value=99),
    )
    def publish_result(self, idx: int, status: str, tag: int) -> None:
        candidates = self._reserved_attempt_ids()
        attempt_id = candidates[idx % len(candidates)]
        model = self._attempts[attempt_id]
        if not model.published:
            result = WorkflowTaskResult(
                workflow_id=self.workflow_id,
                attempt_id=attempt_id,
                run_id=model.run_id,
                status=status,
                summary=f"task-summary-{tag}",
                handoff=f"task-handoff-{tag}",
                checks=(),
            )
            # WF-3: mismatched run_id ownership refuses without persisting.
            with pytest.raises(ValueError, match="invalid_workflow_result_ownership"):
                self.db.workflow_runs.publish_result(
                    result.model_copy(update={"run_id": f"foreign-run-{tag}"})
                )
            with pytest.raises(ValueError, match="workflow_required_result_missing"):
                self.db.workflow_runs.read_result(self.workflow_id, attempt_id)

            snapshot = self.db.workflow_runs.publish_result(result)
            model.published = True
            model.reservation_state = "published"
            model.status = status
            model.result = result
            self._progress_cursor += 1
            assert snapshot.progress_cursor == self._progress_cursor
            assert (
                self.db.workflow_runs.read_result(self.workflow_id, attempt_id)
                == result
            )
            replay = self.db.workflow_runs.publish_result(result)
            assert replay.progress_cursor == self._progress_cursor
            conflicting = result.model_copy(
                update={"summary": f"{result.summary}-duplicate-{tag}"}
            )
            with pytest.raises(ValueError, match="result_identity_conflict"):
                self.db.workflow_runs.publish_result(conflicting)
            assert (
                self.db.workflow_runs.read_result(self.workflow_id, attempt_id)
                == result
            )
            _COUNTERS["publications"] += 1
            _COUNTERS["duplicate_publish_refusals"] += 1
        else:
            assert model.result is not None
            conflicting = model.result.model_copy(
                update={"summary": f"{model.result.summary}-duplicate-{tag}"}
            )
            with pytest.raises(ValueError, match="result_identity_conflict"):
                self.db.workflow_runs.publish_result(conflicting)
            assert (
                self.db.workflow_runs.read_result(self.workflow_id, attempt_id)
                == model.result
            )
            _COUNTERS["duplicate_publish_refusals"] += 1

    @precondition(
        lambda self: (
            not self._is_terminal()
            and bool(self._attempts)
            and self._retirement_ops < 5
        )
    )
    @rule(
        idx=st.integers(min_value=0, max_value=11),
        drained=st.booleans(),
    )
    def record_retirement(self, idx: int, drained: bool) -> None:
        candidates = [
            aid
            for aid, attempt in self._attempts.items()
            if attempt.retirement != "drained"
        ]
        if not candidates:
            candidates = list(self._attempts)
        attempt_id = candidates[idx % len(candidates)]
        model = self._attempts[attempt_id]
        self._retirement_ops += 1
        if model.retirement == "drained" and not drained:
            with pytest.raises(ValueError, match="retirement_conflict"):
                self.db.workflow_runs.record_retirement(
                    self.workflow_id,
                    attempt_id,
                    run_id=model.run_id,
                    drained=False,
                )
            return
        self.db.workflow_runs.record_retirement(
            self.workflow_id,
            attempt_id,
            run_id=model.run_id,
            drained=drained,
        )
        model.retirement = "drained" if drained else "unknown"

    @precondition(
        lambda self: not self._is_terminal() and bool(self._unpublished_attempt_ids())
    )
    @rule(idx=st.integers(min_value=0, max_value=11))
    def attempt_forged_checkpoint_fails_closed(self, idx: int) -> None:
        candidates = self._unpublished_attempt_ids()
        attempt_id = candidates[idx % len(candidates)]
        model = self._attempts[attempt_id]
        forged = _forged_result(self.workflow_id, attempt_id, model.run_id)
        before = self.service.get(self.workflow_id)
        has_live_native_receipt = (
            self._phase is not None
            and not self._phase.settled
            and self._phase.service is self.service
            and attempt_id == self._phase.task_attempt_id
        )
        if has_live_native_receipt:
            # WF-4: bound native receipt still refuses without proven physical drain.
            with pytest.raises(ValueError, match="native_retirement_unproven"):
                self.service.checkpoint_task(forged, drained=False)
            with pytest.raises(ValueError, match="native_retirement_unproven"):
                self.service.checkpoint_task(forged, drained=True)
            _COUNTERS["retirement_unproven_refusals"] += 1
        else:
            with pytest.raises(ValueError, match="native_receipt_custody_required"):
                self.service.checkpoint_task(forged, drained=True)
        with pytest.raises(ValueError, match="workflow_required_result_missing"):
            self.db.workflow_runs.read_result(self.workflow_id, attempt_id)
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT 1 FROM workflow_checkpoints WHERE workflow_id=? AND attempt_id=?",
                (self.workflow_id, attempt_id),
            ).fetchone()
        assert row is None
        assert self.service.get(self.workflow_id) == before
        _COUNTERS["forged_proof_refusals"] += 1

    @precondition(lambda self: self._can_open_change_window())
    @rule()
    def open_change_window(self) -> None:
        from tldw_chatbook.Agents.activation import execution

        phase = self._phase if self._phase is not None else self._start_phase()
        self._window_seq += 1
        window_id = f"window-{self._window_seq}"
        root_str = str(self._root.resolve())
        reservation = ChangeReviewReservation(
            id=window_id,
            roots=(root_str,),
            _handle=SimpleNamespace(),
        )
        with execution(self.db.automatic_work):
            publication = self.db.workflow_runs.open_change_window(
                phase.phase_auth, reservation, (root_str,)
            )
        assert type(publication) is _WindowPublication
        self._windows[window_id] = _WindowModel(
            window_id=window_id,
            phase_row_id=phase.phase_row_id,
        )
        # WF-5: publishing an unanchored active window fails closed.
        with pytest.raises(ValueError, match="workflow_window_anchor_required"):
            self.db.workflow_runs.publish_change_window(
                window_id,
                run_id=phase.run_id,
                records=({"root": root_str},),
                kind="workflow",
            )
        _COUNTERS["window_transitions"] += 1
        _COUNTERS["window_mutex_refusals"] += 1

    @precondition(lambda self: bool(self._anchorable_window_ids()))
    @rule(idx=st.integers(min_value=0, max_value=5))
    def anchor_change_window(self, idx: int) -> None:
        assert self._phase is not None
        candidates = self._anchorable_window_ids()
        window_id = candidates[idx % len(candidates)]
        with self._phase.owner.activate():
            self.db.workflow_runs.anchor_change_window(
                window_id, self._phase.task_auth, self._phase.owner
            )
        window = self._windows[window_id]
        window.anchor_attempt_id = self._phase.task_attempt_id
        window.anchor_run_id = self._phase.run_id
        # WF-5: marking an anchored active window unused fails closed.
        with pytest.raises(ValueError, match="workflow_window_not_unused"):
            self.db.workflow_runs.unused_change_window(window_id)
        _COUNTERS["window_transitions"] += 1
        _COUNTERS["window_mutex_refusals"] += 1

    @precondition(
        lambda self: not self._is_terminal() and bool(self._baselineable_window_ids())
    )
    @rule(
        idx=st.integers(min_value=0, max_value=5),
        disposition=st.sampled_from(
            [
                "completed",
                "completed",
                "completed",
                "completed",
                "disclosed_failure",
                "unresolved",
            ]
        ),
    )
    def baseline_change_window(self, idx: int, disposition: str) -> None:
        candidates = self._baselineable_window_ids()
        window_id = candidates[idx % len(candidates)]
        root_str = str(self._root.resolve())
        self.db.workflow_runs.baseline_change_window(
            window_id, (root_str,), disposition
        )
        window = self._windows[window_id]
        window.baseline = disposition
        with pytest.raises(ValueError, match="workflow_window_baseline_conflict"):
            self.db.workflow_runs.baseline_change_window(
                window_id, (root_str,), "completed"
            )
        if disposition == "unresolved":
            with pytest.raises(ValueError, match="workflow_window_not_unused"):
                self.db.workflow_runs.unused_change_window(window_id)
            _COUNTERS["window_mutex_refusals"] += 1
        _COUNTERS["window_transitions"] += 1

    @precondition(
        lambda self: not self._is_terminal() and bool(self._publishable_window_ids())
    )
    @rule(idx=st.integers(min_value=0, max_value=5))
    def publish_change_window(self, idx: int) -> None:
        candidates = self._publishable_window_ids()
        window_id = candidates[idx % len(candidates)]
        window = self._windows[window_id]
        assert window.anchor_run_id is not None
        root_str = str(self._root.resolve())
        with pytest.raises(ValueError, match="workflow_window_foreign_root"):
            self.db.workflow_runs.publish_change_window(
                window_id,
                run_id=window.anchor_run_id,
                records=({"root": "/unadmitted/foreign/root"},),
                kind="workflow",
            )
        record = {
            "root": root_str,
            "baseline_sha": "a" * 40,
            "end_sha": "b" * 40,
            "files_changed": 1,
            "adds": 2,
            "dels": 1,
            "tracking_error": "",
        }
        self.db.workflow_runs.publish_change_window(
            window_id,
            run_id=window.anchor_run_id,
            records=(record,),
            kind="workflow",
        )
        expected = "completed" if window.baseline == "completed" else "disclosed_failure"
        window.state = expected
        window.ending = expected
        window.snapshot_count = 1
        with pytest.raises(ValueError, match="workflow_window_not_unused"):
            self.db.workflow_runs.unused_change_window(window_id)
        with pytest.raises(ValueError, match="workflow_window_anchor_required"):
            self.db.workflow_runs.publish_change_window(
                window_id,
                run_id=window.anchor_run_id,
                records=(record,),
                kind="workflow",
            )
        _COUNTERS["window_transitions"] += 1
        _COUNTERS["window_mutex_refusals"] += 1

    @precondition(
        lambda self: not self._is_terminal() and bool(self._unused_eligible_window_ids())
    )
    @rule(idx=st.integers(min_value=0, max_value=5))
    def unused_change_window(self, idx: int) -> None:
        candidates = self._unused_eligible_window_ids()
        window_id = candidates[idx % len(candidates)]
        window = self._windows[window_id]
        self.db.workflow_runs.unused_change_window(window_id)
        window.state = (
            "unused" if window.baseline == "completed" else "disclosed_failure"
        )
        window.ending = "unused"
        window.snapshot_count = 0
        probe_run_id = next(iter(self._attempts.values())).run_id
        with pytest.raises(ValueError, match="workflow_window_anchor_required"):
            self.db.workflow_runs.publish_change_window(
                window_id,
                run_id=probe_run_id,
                records=({"root": str(self._root.resolve())},),
                kind="workflow",
            )
        _COUNTERS["window_transitions"] += 1
        _COUNTERS["window_mutex_refusals"] += 1

    @precondition(lambda self: self._can_settle_phase())
    @rule()
    def settle_phase(self) -> None:
        assert self._phase is not None
        settled = self.db.automatic_work.settle_workflow_phase(
            self._phase.native_attempt_id,
            owner_id="owner",
            drained=True,
        )
        assert settled is True
        if self._phase.owner in self._active_owners:
            self._active_owners.remove(self._phase.owner)
            self._phase.owner.finish_root()
        self._phase.settled = True
        self._phase = None

    @precondition(
        lambda self: (
            not self._is_terminal()
            and self._plans_count >= 1
            and self._decision_seq < 3
        )
    )
    @rule(
        action=st.sampled_from(
            ["approve", "revise", "pause", "stop", "complete", "resume"]
        )
    )
    def save_decision(self, action: str) -> None:
        self._decision_seq += 1
        published_refs = tuple(
            aid for aid, attempt in self._attempts.items() if attempt.published
        )[:12]
        decision = WorkflowDecision(
            id=f"decision-{self._decision_seq}",
            workflow_id=self.workflow_id,
            plan_revision=self._plans_count,
            control_revision=self._control_revision,
            phase_id="phase-1",
            action=action,
            reason="stateful_review",
            result_refs=published_refs,
        )
        # WF-2: stale control_revision on save_decision refuses with zero mutation.
        before = self.db.workflow_runs.get(self.workflow_id)
        with pytest.raises(ValueError, match="revision_conflict"):
            self.db.workflow_runs.save_decision(
                decision.model_copy(
                    update={
                        "id": f"{decision.id}-stale",
                        "control_revision": self._control_revision + 1,
                    }
                )
            )
        assert self.db.workflow_runs.get(self.workflow_id) == before
        _COUNTERS["stale_cas_refusals"] += 1

        snapshot = self.db.workflow_runs.save_decision(decision)
        self._control_revision += 1
        self._decisions[decision.id] = decision
        assert snapshot.control_revision == self._control_revision
        assert snapshot.status == self._status
        replay = self.db.workflow_runs.save_decision(decision)
        assert replay.control_revision == self._control_revision
        with pytest.raises(ValueError, match="decision_identity_conflict"):
            self.db.workflow_runs.save_decision(
                decision.model_copy(update={"reason": "tampered_review"})
            )
        _COUNTERS["decisions"] += 1

    @precondition(
        lambda self: not self._is_terminal() and self._status_change_count < 4
    )
    @rule(
        target_status=st.sampled_from(_NON_TERMINAL_STATUSES),
    )
    def set_status_valid(self, target_status: str) -> None:
        snapshot = self.db.workflow_runs.set_status(
            self.workflow_id,
            status=target_status,
            expected_control_revision=self._control_revision,
        )
        self._status = target_status
        self._control_revision += 1
        self._status_change_count += 1
        assert snapshot.status == self._status
        assert snapshot.control_revision == self._control_revision

    @precondition(
        lambda self: (
            not self._is_terminal()
            and not self._has_active_evidence()
            and self._plans_count >= 1
        )
    )
    @rule(target_status=st.sampled_from(_TERMINAL_STATUSES))
    def close_workflow_valid(self, target_status: str) -> None:
        snapshot = self.db.workflow_runs.set_status(
            self.workflow_id,
            status=target_status,
            expected_control_revision=self._control_revision,
        )
        self._status = target_status
        self._control_revision += 1
        assert snapshot.status == self._status
        assert snapshot.control_revision == self._control_revision
        with pytest.raises(ValueError, match="workflow_terminal"):
            self.db.workflow_runs.set_status(
                self.workflow_id,
                status="paused",
                expected_control_revision=self._control_revision,
            )
        _COUNTERS["terminal_closures"] += 1

    @precondition(
        lambda self: (
            self._status != "removed"
            and (
                self._status in _TERMINAL_STATUSES
                or self._remove_refusal_count < 2
            )
        )
    )
    @rule()
    def remove_payloads(self) -> None:
        before = self.db.workflow_runs.get(self.workflow_id)
        if self._status not in _TERMINAL_STATUSES:
            with pytest.raises(ValueError, match="workflow_has_active_evidence"):
                self.db.workflow_runs.remove_payloads(
                    self.workflow_id,
                    expected_control_revision=self._control_revision,
                )
            assert self.db.workflow_runs.get(self.workflow_id) == before
            self._remove_refusal_count += 1
            return

        # WF-2: stale and invalid expected_control_revision on remove_payloads refuse.
        with pytest.raises(ValueError, match="revision_conflict"):
            self.db.workflow_runs.remove_payloads(
                self.workflow_id,
                expected_control_revision=self._control_revision + 1,
            )
        with pytest.raises(ValueError, match="invalid_revision"):
            self.db.workflow_runs.remove_payloads(
                self.workflow_id,
                expected_control_revision=0,
            )
        assert self.db.workflow_runs.get(self.workflow_id) == before
        _COUNTERS["stale_cas_refusals"] += 1

        removed = self.db.workflow_runs.remove_payloads(
            self.workflow_id,
            expected_control_revision=self._control_revision,
        )
        self._status = "removed"
        self._control_revision += 1
        for attempt in self._attempts.values():
            attempt.published = False
            attempt.result = None
            if attempt.reservation_state is not None:
                attempt.reservation_state = "removed"
        for window in self._windows.values():
            window.state = "removed"
            window.snapshot_count = 0
        assert removed.status == "removed"
        assert removed.control_revision == self._control_revision
        assert removed.results == ()
        assert len(removed.plans) == self._plans_count
        with pytest.raises(ValueError, match="workflow_terminal"):
            self.db.workflow_runs.set_status(
                self.workflow_id,
                status="paused",
                expected_control_revision=self._control_revision,
            )
        with pytest.raises(ValueError, match="workflow_has_active_evidence"):
            self.db.workflow_runs.remove_payloads(
                self.workflow_id,
                expected_control_revision=self._control_revision,
            )
        _COUNTERS["payload_removals"] += 1

    @precondition(
        lambda self: (
            self._stale_cas_count < 3
            or self._is_terminal()
            or self._status_change_count >= 4
        )
    )
    @rule(
        delta=st.sampled_from([-1, 1]),
        target_status=st.sampled_from(["paused", "running", "awaiting_resume"]),
    )
    def set_status_stale_revision_fails(
        self, delta: int, target_status: str
    ) -> None:
        bad_revision = self._control_revision + delta
        expected_error = "invalid_revision" if bad_revision < 1 else "revision_conflict"
        before = self.db.workflow_runs.get(self.workflow_id)
        with pytest.raises(ValueError, match=expected_error):
            self.db.workflow_runs.set_status(
                self.workflow_id,
                status=target_status,
                expected_control_revision=bad_revision,
            )
        assert self.db.workflow_runs.get(self.workflow_id) == before
        self._stale_cas_count += 1
        _COUNTERS["stale_cas_refusals"] += 1

    @precondition(
        lambda self: (
            not self._is_terminal()
            and self._has_active_evidence()
            and self._premature_close_count < 3
        )
    )
    @rule(target_status=st.sampled_from(["completed", "stopped", "closed"]))
    def set_status_premature_close_fails(self, target_status: str) -> None:
        before = self.db.workflow_runs.get(self.workflow_id)
        with pytest.raises(ValueError, match="workflow_has_active_evidence"):
            self.db.workflow_runs.set_status(
                self.workflow_id,
                status=target_status,
                expected_control_revision=self._control_revision,
            )
        assert self.db.workflow_runs.get(self.workflow_id) == before
        self._premature_close_count += 1
        _COUNTERS["premature_close_refusals"] += 1

    @precondition(lambda self: self._reopen_count < 3)
    @rule()
    def reopen_db(self) -> None:
        before = self.db.workflow_runs.get(self.workflow_id)
        self.db.close()
        self.db = AgentRunsDB(self._db_path)
        self.service = WorkflowRunService(
            self.db, SimpleNamespace(workspace_registry=None)
        )
        after = self.db.workflow_runs.get(self.workflow_id)
        assert after == before
        # WF-4 + WF-6: process-local native receipt custody never survives reopen,
        # even when passive retirement rows exist in SQLite.
        if (
            self._phase is not None
            and not self._phase.settled
            and not self._attempts[self._phase.task_attempt_id].published
        ):
            phase_task = self._attempts[self._phase.task_attempt_id]
            forged = _forged_result(
                self.workflow_id, phase_task.attempt_id, phase_task.run_id
            )
            with pytest.raises(ValueError, match="native_receipt_custody_required"):
                self.service.checkpoint_task(forged, drained=True)
            assert self.db.workflow_runs.get(self.workflow_id) == after
            _COUNTERS["forged_proof_refusals"] += 1
        self._reopen_count += 1
        _COUNTERS["reopens"] += 1

    # ------------------------------------------------------------------
    # Invariants checked after every rule step
    # ------------------------------------------------------------------

    @invariant()
    def snapshot_and_storage_match_model(self) -> None:
        snapshot = self.db.workflow_runs.get(self.workflow_id)
        assert snapshot.id == self.workflow_id
        assert snapshot.chain_id == self.chain_id
        assert snapshot.status == self._status
        assert snapshot.control_revision == self._control_revision
        assert snapshot.progress_cursor == self._progress_cursor
        assert len(snapshot.plans) == self._plans_count

        expected_results = {
            aid: attempt.result
            for aid, attempt in self._attempts.items()
            if attempt.published and attempt.result is not None
        }
        actual_results = {res.attempt_id: res for res in snapshot.results}
        assert actual_results == expected_results

        for aid, attempt in self._attempts.items():
            if attempt.published:
                assert (
                    self.db.workflow_runs.read_result(self.workflow_id, aid)
                    == attempt.result
                )
            else:
                with pytest.raises(ValueError, match="workflow_required_result_missing"):
                    self.db.workflow_runs.read_result(self.workflow_id, aid)

        with self.db.connection() as conn:
            attempt_rows = {
                row["id"]: dict(row)
                for row in conn.execute(
                    "SELECT id,plan_revision,phase_id,task_id,ordinal,run_id,status,retirement "
                    "FROM workflow_task_attempts WHERE workflow_id=?",
                    (self.workflow_id,),
                ).fetchall()
            }
            reservation_rows = {
                row["attempt_id"]: dict(row)
                for row in conn.execute(
                    "SELECT attempt_id,bytes,state "
                    "FROM workflow_payload_reservations WHERE workflow_id=?",
                    (self.workflow_id,),
                ).fetchall()
            }
            decision_rows = {
                row["id"]: dict(row)
                for row in conn.execute(
                    "SELECT id,plan_revision,phase_id,control_revision,payload_json "
                    "FROM workflow_decisions WHERE workflow_id=?",
                    (self.workflow_id,),
                ).fetchall()
            }
            window_rows = {
                row["id"]: dict(row)
                for row in conn.execute(
                    "SELECT id,phase_attempt_id,anchor_attempt_id,state,baseline,ending,snapshot_count,reserved_bytes "
                    "FROM workflow_change_windows WHERE workflow_id=?",
                    (self.workflow_id,),
                ).fetchall()
            }
            window_ref_counts = {
                row["window_id"]: int(row["cnt"])
                for row in conn.execute(
                    "SELECT r.window_id, COUNT(*) AS cnt "
                    "FROM workflow_change_window_refs r "
                    "JOIN workflow_change_windows w ON w.id=r.window_id "
                    "WHERE w.workflow_id=? GROUP BY r.window_id",
                    (self.workflow_id,),
                ).fetchall()
            }

        assert set(attempt_rows) == set(self._attempts)
        for aid, expected in self._attempts.items():
            actual = attempt_rows[aid]
            assert (
                actual["plan_revision"],
                actual["phase_id"],
                actual["task_id"],
                actual["ordinal"],
                actual["run_id"],
                actual["status"],
                actual["retirement"],
            ) == (
                expected.plan_revision,
                expected.phase_id,
                expected.task_id,
                expected.ordinal,
                expected.run_id,
                expected.status,
                expected.retirement,
            )

        expected_reservations = {
            aid: (attempt.reservation_state, attempt.reserved_bytes)
            for aid, attempt in self._attempts.items()
            if attempt.reservation_state is not None
        }
        assert set(reservation_rows) == set(expected_reservations)
        for aid, (expected_state, expected_bytes) in expected_reservations.items():
            actual_res = reservation_rows[aid]
            assert (actual_res["state"], actual_res["bytes"]) == (
                expected_state,
                expected_bytes,
            )

        assert set(decision_rows) == set(self._decisions)
        for did, expected_decision in self._decisions.items():
            actual_decision = decision_rows[did]
            assert actual_decision["plan_revision"] == expected_decision.plan_revision
            assert actual_decision["phase_id"] == expected_decision.phase_id
            assert (
                actual_decision["control_revision"]
                == expected_decision.control_revision
            )
            assert (
                WorkflowDecision.model_validate_json(actual_decision["payload_json"])
                == expected_decision
            )

        assert set(window_rows) == set(self._windows)
        for wid, expected_window in self._windows.items():
            actual_window = window_rows[wid]
            assert (
                actual_window["phase_attempt_id"],
                actual_window["anchor_attempt_id"],
                actual_window["state"],
                actual_window["baseline"],
                actual_window["ending"],
                actual_window["snapshot_count"],
            ) == (
                expected_window.phase_row_id,
                expected_window.anchor_attempt_id,
                expected_window.state,
                expected_window.baseline,
                expected_window.ending,
                expected_window.snapshot_count,
            )
            ref_count = window_ref_counts.get(wid, 0)
            if actual_window["state"] == "removed":
                assert actual_window["snapshot_count"] == 0
                assert actual_window["reserved_bytes"] == 0
                assert ref_count == 0
            elif actual_window["ending"] == "unused":
                assert actual_window["anchor_attempt_id"] is None
                assert actual_window["snapshot_count"] == 0
                assert actual_window["state"] in {"unused", "disclosed_failure"}
                assert ref_count == 0
            elif actual_window["ending"] in {"completed", "disclosed_failure"}:
                assert actual_window["anchor_attempt_id"] is not None
                assert actual_window["state"] == actual_window["ending"]
                assert actual_window["snapshot_count"] == ref_count
                assert ref_count >= 1
            else:
                assert actual_window["state"] == "active"
                assert actual_window["ending"] == "pending"
                assert actual_window["snapshot_count"] is None
                assert ref_count == 0

    @invariant()
    def terminal_workflow_has_no_active_evidence(self) -> None:
        snapshot = self.db.workflow_runs.get(self.workflow_id)
        if snapshot.status not in _TERMINAL_STATUSES and snapshot.status != "removed":
            return
        assert not self._has_active_evidence()
        with self.db.connection() as conn:
            active_tasks = conn.execute(
                "SELECT count(*) FROM workflow_task_attempts "
                "WHERE workflow_id=? AND (status IN ('prepared','accepted','uncertain') OR retirement!='drained')",
                (self.workflow_id,),
            ).fetchone()[0]
            active_phases = conn.execute(
                "SELECT count(*) FROM workflow_phase_attempts "
                "WHERE workflow_id=? AND (status IN ('prepared','accepted','uncertain') OR retirement!='drained')",
                (self.workflow_id,),
            ).fetchone()[0]
            active_windows = conn.execute(
                "SELECT count(*) FROM workflow_change_windows "
                "WHERE workflow_id=? AND state IN ('active','unresolved')",
                (self.workflow_id,),
            ).fetchone()[0]
            open_intervals = conn.execute(
                "SELECT count(*) FROM workflow_active_intervals "
                "WHERE workflow_id=? AND ended_at IS NULL",
                (self.workflow_id,),
            ).fetchone()[0]
        assert active_tasks == 0
        assert active_phases == 0
        assert active_windows == 0
        assert open_intervals == 0


class TestWorkflowProtocolStateMachine(WorkflowProtocolStateMachine.TestCase):
    """Wraps Hypothesis's generated TestCase with non-vacuity assertions."""

    def runTest(self) -> None:
        for key in _COUNTERS:
            _COUNTERS[key] = 0
        with (
            patch.object(run_log, "_setting", _workflow_setting),
            patch.object(automatic_work_runtime, "_setting", _workflow_setting),
        ):
            super().runTest()
        missing = {
            key: _COUNTERS[key] for key in _REQUIRED_COUNTERS if _COUNTERS[key] <= 0
        }
        assert not missing, (
            f"Vacuous workflow protocol state-machine run; zero hits for {missing}; "
            f"all counters={_COUNTERS!r}"
        )
