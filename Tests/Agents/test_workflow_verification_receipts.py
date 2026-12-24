"""Unit tests for workflow verification receipt projection and blinded fresh-verifier handoff."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tldw_chatbook.Agents.automatic_work_budget import (
    AutomaticWorkLimits,
    AutomaticWorkSnapshot,
)
from tldw_chatbook.Agents.goal_models import (
    GoalBindingRef,
    GoalProviderRef,
    VerificationSpec,
)
from tldw_chatbook.Agents.workflow_models import (
    WorkflowCheck,
    WorkflowCheckpoint,
    WorkflowFootprint,
    WorkflowPhaseSpec,
    WorkflowPlan,
    WorkflowRequest,
    WorkflowRuntimeTask,
    WorkflowSnapshot,
    WorkflowTaskAttempt,
    WorkflowTaskResult,
    WorkflowTaskSpec,
    WorkflowVerifierEvidence,
)
from tldw_chatbook.Agents.workflow_verification_receipts import (
    READ_ONLY_VERIFIER_TOOLS,
    FreshVerifierHandoff,
    VerificationReceiptRow,
    WorkflowVerificationSummary,
    _bound_output,
    build_fresh_verifier_handoff,
    format_verification_summary_text,
    loading_verification_summary,
    summarize_workflow_verification,
    unavailable_verification_summary,
)

SHA_A = "a" * 64
SHA_B = "b" * 64
SHA_C = "c" * 64
SHA_D = "d" * 64
SHA_E = "e" * 64
SHA_F = "f" * 64


def _provider() -> GoalProviderRef:
    return GoalProviderRef(
        provider="openai",
        model="gpt-5-mini",
        config_ref="api_settings.openai",
        authority_ref="unauthenticated",
        endpoint_ref="provider-default",
    )


def _accounting() -> AutomaticWorkSnapshot:
    limits = AutomaticWorkLimits(generations=8, child_launches=12)
    return AutomaticWorkSnapshot(
        chain_id="chain-1",
        conversation_id="conv-1",
        limits=limits,
        status="active",
        pause_reason=None,
        started_at=100.0,
        deadline_at=1000.0,
        used={"generation": 1, "child_launch": 1, "model_call": 2, "tokens": 500},
        reserved={"generation": 0, "child_launch": 0, "model_call": 0, "tokens": 0},
        available={
            "generation": 7,
            "child_launch": 11,
            "model_call": 30,
            "tokens": 499500,
        },
        uncertain=False,
    )


def _make_snapshot(
    root: Path,
    *,
    access: str = "rw",
    expected_checks: tuple[str, ...] = ("unit_tests",),
    verifiers: tuple[VerificationSpec, ...] | None = None,
    outputs: tuple[str, ...] = ("src/app.py",),
    footprint: tuple[WorkflowFootprint, ...] | None = None,
    results: tuple[WorkflowTaskResult, ...] = (),
    include_plan: bool = True,
    extra_tasks: tuple[WorkflowTaskSpec, ...] = (),
) -> WorkflowSnapshot:
    locator = str(root.resolve())
    target = _provider()
    request = WorkflowRequest(
        conversation_id="conv-1",
        objective="Implement verification receipts safely",
        binding=GoalBindingRef(
            workspace_id="ws-1",
            binding_id="bind-1",
            locator=locator,
            access=access,
        ),
        targets=(target,),
    )
    if verifiers is None and expected_checks:
        verifiers = (
            VerificationSpec(
                id=expected_checks[0],
                executor_tool_id="shell_exec",
                verifier_path=f"{locator}/scripts/verify.sh",
                verifier_sha256=SHA_A,
                arguments=("--strict",),
                input_paths=("src/app.py",),
                expected_exit_code=0,
            ),
        )
    elif verifiers is None:
        verifiers = ()

    if footprint is None:
        fp_items = [WorkflowFootprint(path="src/app.py", access="write" if access == "rw" else "read")]
        if verifiers:
            fp_items.append(WorkflowFootprint(path="scripts/verify.sh", access="read"))
        footprint = tuple(fp_items)

    allowed_tools = (
        ("fs_read", "fs_write", "fs_edit", "shell_exec")
        if access == "rw"
        else ("fs_read", "shell_exec")
    )
    if not verifiers:
        allowed_tools = ("fs_read", "fs_write") if access == "rw" else ("fs_read",)

    task_outputs = outputs if access == "rw" else ()
    task = WorkflowTaskSpec(
        id="task-1",
        role="implementer",
        instructions="Update src/app.py and run verification.",
        outputs=task_outputs,
        footprint=footprint,
        allowed_tools=allowed_tools,
        execution_mode="exclusive" if verifiers else "scoped",
        target=target,
        expected_checks=expected_checks,
        verifiers=verifiers,
    )
    all_plan_tools = tuple(
        dict.fromkeys(
            (*allowed_tools, *(t for extra in extra_tasks for t in extra.allowed_tools))
        )
    )
    plans = ()
    if include_plan:
        plans = (
            WorkflowPlan(
                request=request,
                root_identity="directory-chain:" + SHA_F,
                roles=("implementer",),
                tools=all_plan_tools,
                deliverables=("verified src/app.py",),
                phases=(WorkflowPhaseSpec(id="phase-1", tasks=(task, *extra_tasks)),),
            ),
        )
    return WorkflowSnapshot(
        id="wf-1",
        launch_id="launch-1",
        chain_id="chain-1",
        request=request,
        control_revision=2,
        progress_cursor=3,
        status="awaiting_result_review",
        plans=plans,
        results=results,
        accounting=_accounting(),
    )


def _make_evidence(
    *,
    verifier_id: str = "unit_tests",
    verifier_sha256: str = SHA_A,
    input_manifest: str | None = SHA_B,
    output_manifest: str | None = SHA_C,
    output_digest: str = SHA_D,
    exit_code: int | None = 0,
    complete: bool = True,
    cleanup_proven: bool = True,
    fresh: bool = True,
    stdout: str = "12 passed in 0.42s",
    stderr: str = "",
) -> WorkflowVerifierEvidence:
    return WorkflowVerifierEvidence(
        verifier_id=verifier_id,
        invocation_id="inv-1",
        verifier_sha256=verifier_sha256,
        arguments_digest=SHA_E,
        shell_path="/bin/bash",
        shell_manifest=SHA_F,
        input_manifest=input_manifest,
        output_manifest=output_manifest,
        exit_code=exit_code,
        complete=complete,
        cleanup_proven=cleanup_proven,
        fresh=fresh,
        stdout=stdout,
        stderr=stderr,
        output_digest=output_digest,
    )


def _make_result(
    *,
    attempt_id: str = "att-1",
    run_id: str = "run-1",
    status: str = "completed",
    summary: str = "SECRET_IMPLEMENTER_SUMMARY: I fixed everything brilliantly!",
    handoff: str = "SECRET_WORKER_HANDOFF: Trust me, all checks passed easily.",
    checks: tuple[WorkflowCheck, ...] = (),
) -> WorkflowTaskResult:
    return WorkflowTaskResult(
        workflow_id="wf-1",
        attempt_id=attempt_id,
        run_id=run_id,
        status=status,
        summary=summary,
        handoff=handoff,
        checks=checks,
    )


def _make_checkpoint(
    *,
    attempt_id: str = "att-1",
    run_id: str = "run-1",
    verifiers: tuple[WorkflowVerifierEvidence, ...] = (),
    change_window_refs: tuple[int, ...] = (101, 102),
) -> WorkflowCheckpoint:
    return WorkflowCheckpoint(
        workflow_id="wf-1",
        attempt_id=attempt_id,
        run_id=run_id,
        result_digest=SHA_A,
        submitted_digest=SHA_B,
        input_manifest=SHA_C,
        output_manifest=SHA_D,
        verifiers=verifiers,
        change_window_refs=change_window_refs,
    )


def test_verified_native_receipt_and_formatted_text(tmp_path: Path) -> None:
    check = WorkflowCheck(
        id="unit_tests",
        status="passed",
        verifier="unit_tests",
        arguments=("--strict",),
        input_manifest=SHA_B,
        output_manifest=SHA_C,
        exit_code=0,
        reason="native_evidence",
    )
    result = _make_result(checks=(check,))
    evidence = _make_evidence(stdout="12 passed in 0.42s\n", stderr="1 warning\n")
    checkpoint = _make_checkpoint(verifiers=(evidence,))
    snapshot = _make_snapshot(tmp_path, results=(result,))
    windows = (
        {
            "phase_id": "phase-1",
            "ordinal": 1,
            "state": "closed",
            "baseline": "clean",
            "ending": "captured",
            "snapshots": [("run-1", 101)],
        },
    )

    summary = summarize_workflow_verification(
        snapshot, result=result, checkpoint=checkpoint, windows=windows
    )

    assert isinstance(summary, WorkflowVerificationSummary)
    assert summary.verdict == "verified"
    assert summary.css_variant == "verified"
    assert summary.verified_count == 1
    assert summary.unverified_claim_count == 0
    assert summary.failed_count == 0
    assert summary.incomplete_count == 0
    assert summary.stale_count == 0
    assert summary.missing_count == 0
    assert len(summary.rows) == 1

    row = summary.rows[0]
    assert isinstance(row, VerificationReceiptRow)
    assert row.check_id == "unit_tests"
    assert row.status == "verified"
    assert row.is_native_verified is True
    assert row.exit_code == 0
    assert row.expected_exit_code == 0
    assert "verify.sh" in row.command_display
    assert "--strict" in row.command_display
    assert "stdout: 12 passed in 0.42s" in row.bounded_output
    assert "stderr: 1 warning" in row.bounded_output

    rendered = format_verification_summary_text(summary)
    assert "[VERIFIED]" in rendered
    assert "unit_tests" in rendered
    assert "verify.sh" in rendered
    assert "exit 0" in rendered
    assert SHA_A[:12] in rendered
    assert SHA_D[:12] in rendered
    assert "12 passed in 0.42s" in rendered
    assert "2 checkpoint" in summary.change_window_summary
    assert "1 phase" in summary.change_window_summary
    assert checkpoint.change_review_disclosure in rendered


def test_verified_supports_custom_expected_exit_code(tmp_path: Path) -> None:
    locator = str(tmp_path.resolve())
    spec = VerificationSpec(
        id="expect_two",
        executor_tool_id="shell_exec",
        verifier_path=f"{locator}/scripts/verify.sh",
        verifier_sha256=SHA_A,
        input_paths=("src/app.py",),
        expected_exit_code=2,
    )
    check = WorkflowCheck(
        id="expect_two",
        status="passed",
        verifier="expect_two",
        input_manifest=SHA_B,
        output_manifest=SHA_C,
        exit_code=2,
        reason="native_evidence",
    )
    result = _make_result(checks=(check,))
    checkpoint = _make_checkpoint(
        verifiers=(_make_evidence(verifier_id="expect_two", exit_code=2),)
    )
    snapshot = _make_snapshot(
        tmp_path,
        expected_checks=("expect_two",),
        verifiers=(spec,),
        results=(result,),
    )

    summary = summarize_workflow_verification(
        snapshot, result=result, checkpoint=checkpoint
    )
    assert summary.verdict == "verified"
    assert summary.rows[0].status == "verified"
    assert summary.rows[0].expected_exit_code == 2


def test_model_passed_check_without_native_evidence_is_unverified_claim(
    tmp_path: Path,
) -> None:
    check = WorkflowCheck(
        id="unit_tests",
        status="passed",
        verifier="unit_tests",
        input_manifest=SHA_B,
        output_manifest=SHA_C,
        exit_code=0,
        reason="model_claimed_pass",
    )
    result = _make_result(checks=(check,))
    checkpoint = _make_checkpoint(verifiers=())
    snapshot = _make_snapshot(tmp_path, results=(result,))

    summary = summarize_workflow_verification(
        snapshot, result=result, checkpoint=checkpoint
    )

    assert summary.verdict == "unverified_claim"
    assert summary.css_variant == "warning"
    assert summary.verified_count == 0
    assert summary.unverified_claim_count == 1
    assert summary.rows[0].status == "unverified_claim"
    assert summary.rows[0].is_native_verified is False
    rendered = format_verification_summary_text(summary)
    assert "[UNVERIFIED CLAIM]" in rendered
    assert "[VERIFIED]" not in rendered


@pytest.mark.parametrize(
    ("overrides", "expected_status"),
    [
        ({"complete": False}, "incomplete"),
        ({"cleanup_proven": False}, "incomplete"),
        ({"verifier_sha256": ""}, "incomplete"),
        ({"output_digest": ""}, "incomplete"),
        ({"input_manifest": None}, "incomplete"),
        ({"output_manifest": None}, "incomplete"),
        ({"exit_code": None}, "incomplete"),
        ({"fresh": False}, "stale"),
        ({"exit_code": 1}, "failed"),
    ],
)
def test_non_passing_native_evidence_classifications(
    tmp_path: Path, overrides: dict, expected_status: str
) -> None:
    check = WorkflowCheck(
        id="unit_tests",
        status="passed",
        verifier="unit_tests",
        input_manifest=SHA_B,
        output_manifest=SHA_C,
        exit_code=0,
        reason="native_evidence",
    )
    result = _make_result(checks=(check,))
    checkpoint = _make_checkpoint(verifiers=(_make_evidence(**overrides),))
    snapshot = _make_snapshot(tmp_path, results=(result,))

    summary = summarize_workflow_verification(
        snapshot, result=result, checkpoint=checkpoint
    )

    assert summary.verdict == expected_status
    assert summary.rows[0].status == expected_status
    assert summary.rows[0].is_native_verified is False
    assert summary.verified_count == 0
    assert summary.css_variant == ("error" if expected_status == "failed" else "warning")


def test_missing_plan_declared_expected_checks_synthesized(tmp_path: Path) -> None:
    locator = str(tmp_path.resolve())
    spec_a = VerificationSpec(
        id="unit_tests",
        executor_tool_id="shell_exec",
        verifier_path=f"{locator}/scripts/verify.sh",
        verifier_sha256=SHA_A,
        input_paths=("src/app.py",),
    )
    check = WorkflowCheck(
        id="unit_tests",
        status="passed",
        verifier="unit_tests",
        input_manifest=SHA_B,
        output_manifest=SHA_C,
        exit_code=0,
        reason="native_evidence",
    )
    result = _make_result(checks=(check,))
    checkpoint = _make_checkpoint(verifiers=(_make_evidence(verifier_id="unit_tests"),))
    snapshot = _make_snapshot(
        tmp_path,
        expected_checks=("unit_tests", "lint"),
        verifiers=(spec_a,),
        results=(result,),
    )

    summary = summarize_workflow_verification(
        snapshot, result=result, checkpoint=checkpoint
    )

    assert summary.verdict == "missing"
    assert summary.css_variant == "warning"
    assert summary.verified_count == 1
    assert summary.missing_count == 1
    statuses = {row.check_id: row.status for row in summary.rows}
    assert statuses == {"unit_tests": "verified", "lint": "missing"}
    assert "[MISSING]" in format_verification_summary_text(summary)


def test_extra_native_evidence_not_referenced_by_checks_is_retained(
    tmp_path: Path,
) -> None:
    result = _make_result(checks=())
    checkpoint = _make_checkpoint(
        verifiers=(_make_evidence(verifier_id="extra_native_check"),)
    )
    snapshot = _make_snapshot(
        tmp_path, expected_checks=(), verifiers=(), results=(result,)
    )

    summary = summarize_workflow_verification(
        snapshot, result=result, checkpoint=checkpoint
    )

    assert summary.verdict == "verified"
    assert summary.verified_count == 1
    assert [row.check_id for row in summary.rows] == ["extra_native_check"]
    assert summary.rows[0].is_native_verified is True


def test_skipped_check_does_not_fail_verified_or_pass_alone(tmp_path: Path) -> None:
    skipped = WorkflowCheck(
        id="optional_lint",
        status="skipped",
        verifier="optional_lint",
        reason="not_applicable",
    )
    passed = WorkflowCheck(
        id="unit_tests",
        status="passed",
        verifier="unit_tests",
        input_manifest=SHA_B,
        output_manifest=SHA_C,
        exit_code=0,
        reason="native_evidence",
    )
    snapshot = _make_snapshot(tmp_path, expected_checks=(), verifiers=())

    only_skipped = summarize_workflow_verification(
        snapshot,
        result=_make_result(checks=(skipped,)),
        checkpoint=_make_checkpoint(verifiers=()),
    )
    assert only_skipped.verdict == "none"
    assert only_skipped.css_variant == "warning"
    assert only_skipped.rows[0].status == "skipped"
    assert "[SKIPPED]" in format_verification_summary_text(only_skipped)

    verified_plus_skipped = summarize_workflow_verification(
        snapshot,
        result=_make_result(checks=(passed, skipped)),
        checkpoint=_make_checkpoint(verifiers=(_make_evidence(verifier_id="unit_tests"),)),
    )
    assert verified_plus_skipped.verdict == "verified"
    assert verified_plus_skipped.css_variant == "verified"
    assert verified_plus_skipped.verified_count == 1


def test_overall_verdict_fail_closed_precedence(tmp_path: Path) -> None:
    snapshot = _make_snapshot(tmp_path, expected_checks=(), verifiers=())

    def _run(checks, verifiers):
        return summarize_workflow_verification(
            snapshot,
            result=_make_result(checks=tuple(checks)),
            checkpoint=_make_checkpoint(verifiers=tuple(verifiers)),
        )

    c_verified = WorkflowCheck(
        id="c_verified",
        status="passed",
        verifier="c_verified",
        input_manifest=SHA_B,
        output_manifest=SHA_C,
        exit_code=0,
        reason="native_evidence",
    )
    e_verified = _make_evidence(verifier_id="c_verified")

    c_claim = WorkflowCheck(
        id="c_claim",
        status="passed",
        verifier="c_claim",
        input_manifest=SHA_B,
        output_manifest=SHA_C,
        exit_code=0,
        reason="model_only",
    )
    c_stale = WorkflowCheck(
        id="c_stale",
        status="stale",
        verifier="c_stale",
        reason="inputs_changed",
    )
    e_incomplete = _make_evidence(verifier_id="c_incomplete", cleanup_proven=False)
    c_missing = WorkflowCheck(
        id="c_missing",
        status="missing",
        verifier="c_missing",
        reason="not_run",
    )
    e_failed = _make_evidence(verifier_id="c_failed", exit_code=1)

    assert _run([c_verified], [e_verified]).verdict == "verified"
    assert _run([c_verified, c_claim], [e_verified]).verdict == "unverified_claim"
    assert _run([c_claim, c_stale], []).verdict == "stale"
    assert _run([c_stale], [e_incomplete]).verdict == "incomplete"
    assert _run([c_missing], [e_incomplete]).verdict == "missing"
    assert _run([c_missing], [e_incomplete, e_failed]).verdict == "failed"


def test_zero_checks_and_zero_evidence_reports_honest_none(tmp_path: Path) -> None:
    snapshot = _make_snapshot(tmp_path, expected_checks=(), verifiers=())

    no_result = summarize_workflow_verification(snapshot, result=None, checkpoint=None)
    assert no_result.verdict == "none"
    assert no_result.css_variant == "warning"
    assert no_result.rows == ()
    assert "No verified native receipts recorded" in no_result.headline
    assert "No verified native receipts recorded" in no_result.honesty_note

    empty_result = summarize_workflow_verification(
        snapshot,
        result=_make_result(checks=()),
        checkpoint=_make_checkpoint(verifiers=(), change_window_refs=()),
    )
    assert empty_result.verdict == "none"
    assert empty_result.css_variant == "warning"


def _make_extra_task(
    root: Path,
    *,
    task_id: str = "task-2",
    check_id: str = "task2_check",
    path: str = "src/task2.py",
    include_checks: bool = True,
) -> WorkflowTaskSpec:
    locator = str(root.resolve())
    expected_checks = (check_id,) if include_checks else ()
    verifiers = (
        (
            VerificationSpec(
                id=check_id,
                executor_tool_id="shell_exec",
                verifier_path=f"{locator}/scripts/verify.sh",
                verifier_sha256=SHA_A,
                input_paths=(path,),
                expected_exit_code=0,
            ),
        )
        if include_checks
        else ()
    )
    footprint = [WorkflowFootprint(path=path, access="write")]
    if include_checks:
        footprint.append(WorkflowFootprint(path="scripts/verify.sh", access="read"))
    return WorkflowTaskSpec(
        id=task_id,
        role="implementer",
        instructions=f"Run {task_id} check.",
        outputs=(path,),
        footprint=tuple(footprint),
        allowed_tools=(
            ("fs_read", "fs_write", "shell_exec")
            if include_checks
            else ("fs_read", "fs_write")
        ),
        execution_mode="exclusive" if include_checks else "scoped",
        target=_provider(),
        expected_checks=expected_checks,
        verifiers=verifiers,
    )


def test_matching_task_via_real_runtime_tasks_in_multi_task_plan(
    tmp_path: Path,
) -> None:
    task_two = _make_extra_task(tmp_path, task_id="task-2", check_id="task2_check")
    snapshot = _make_snapshot(tmp_path, extra_tasks=(task_two,))
    assert isinstance(snapshot, WorkflowSnapshot)

    runtime_tasks = (
        WorkflowRuntimeTask(task_id="task-1", status="completed", run_id="run-1"),
        WorkflowRuntimeTask(task_id="task-2", status="completed", run_id="run-2"),
    )
    result_two = _make_result(attempt_id="att-2", run_id="run-2", checks=())
    checkpoint_two = _make_checkpoint(attempt_id="att-2", run_id="run-2", verifiers=())

    summary = summarize_workflow_verification(
        snapshot,
        result=result_two,
        checkpoint=checkpoint_two,
        runtime_tasks=runtime_tasks,
        runtime_phase_id="phase-1",
    )
    assert summary.verdict == "missing"
    assert [row.check_id for row in summary.rows] == ["task2_check"]

    handoff = build_fresh_verifier_handoff(
        snapshot,
        result=result_two,
        checkpoint=checkpoint_two,
        runtime_tasks=runtime_tasks,
        runtime_phase_id="phase-1",
    )
    assert handoff.phase_id == "phase-1"
    assert "src/task2.py" in handoff.staged_prompt
    assert "task2_check" in handoff.staged_prompt
    assert "src/app.py" not in handoff.staged_prompt


def test_matching_task_via_workflow_task_attempt_in_runtime_tasks(
    tmp_path: Path,
) -> None:
    task_two = _make_extra_task(tmp_path, task_id="task-2", check_id="task2_check")
    snapshot = _make_snapshot(tmp_path, extra_tasks=(task_two,))
    attempt = WorkflowTaskAttempt(
        id="att-2",
        workflow_id="wf-1",
        plan_revision=1,
        phase_id="phase-1",
        task_id="task-2",
        ordinal=1,
        run_id="run-2",
        status="completed",
    )

    summary = summarize_workflow_verification(
        snapshot,
        result=_make_result(attempt_id="att-2", run_id="run-2", checks=()),
        checkpoint=_make_checkpoint(attempt_id="att-2", run_id="run-2", verifiers=()),
        runtime_tasks=(attempt,),
    )
    assert summary.verdict == "missing"
    assert [row.check_id for row in summary.rows] == ["task2_check"]


def test_unidentifiable_result_in_multi_task_plan_fails_closed_to_missing(
    tmp_path: Path,
) -> None:
    task_two = _make_extra_task(tmp_path, task_id="task-2", check_id="task2_check")
    snapshot = _make_snapshot(tmp_path, extra_tasks=(task_two,))

    summary = summarize_workflow_verification(
        snapshot,
        result=_make_result(attempt_id="att-unknown", run_id="run-unknown", checks=()),
        checkpoint=_make_checkpoint(
            attempt_id="att-unknown", run_id="run-unknown", verifiers=()
        ),
        runtime_tasks=(),
        runtime_phase_id="phase-1",
    )
    assert summary.verdict == "missing"
    assert summary.css_variant == "warning"
    assert summary.missing_count == 1
    assert summary.verified_count == 0
    assert len(summary.rows) == 1
    assert summary.rows[0].check_id == "plan_required_checks"
    assert summary.rows[0].status == "missing"
    assert summary.rows[0].is_native_verified is False

    # If at least one candidate task declares no required checks, an unidentifiable
    # empty result remains "none" rather than falsely claiming missing checks.
    task_unchecked = _make_extra_task(
        tmp_path, task_id="task-unchecked", include_checks=False
    )
    mixed_snapshot = _make_snapshot(tmp_path, extra_tasks=(task_unchecked,))
    mixed_summary = summarize_workflow_verification(
        mixed_snapshot,
        result=_make_result(attempt_id="att-unknown", run_id="run-unknown", checks=()),
        checkpoint=_make_checkpoint(
            attempt_id="att-unknown", run_id="run-unknown", verifiers=()
        ),
    )
    assert mixed_summary.verdict == "none"


def test_multi_phase_fresh_verifier_handoff_resolves_selected_result_phase(
    tmp_path: Path,
) -> None:
    locator = str(tmp_path.resolve())
    target = _provider()
    request = WorkflowRequest(
        conversation_id="conv-1",
        objective="Two-phase workflow",
        binding=GoalBindingRef(
            workspace_id="ws-1",
            binding_id="bind-1",
            locator=locator,
            access="rw",
        ),
        targets=(target,),
    )
    task_p1 = _make_extra_task(
        tmp_path, task_id="task-1", check_id="p1_check", path="src/phase1.py"
    )
    task_p2 = _make_extra_task(
        tmp_path, task_id="task-2", check_id="p2_check", path="src/phase2.py"
    )
    plan = WorkflowPlan(
        request=request,
        root_identity="directory-chain:" + SHA_F,
        roles=("implementer",),
        tools=("fs_read", "fs_write", "shell_exec"),
        deliverables=("src/phase1.py", "src/phase2.py"),
        phases=(
            WorkflowPhaseSpec(id="phase-1", tasks=(task_p1,)),
            WorkflowPhaseSpec(id="phase-2", tasks=(task_p2,)),
        ),
    )
    p1_check = WorkflowCheck(
        id="p1_check",
        status="passed",
        verifier="p1_check",
        input_manifest=SHA_B,
        output_manifest=SHA_C,
        exit_code=0,
        reason="native_evidence",
    )
    result_p1 = _make_result(attempt_id="att-1", run_id="run-1", checks=(p1_check,))
    checkpoint_p1 = _make_checkpoint(
        attempt_id="att-1",
        run_id="run-1",
        verifiers=(_make_evidence(verifier_id="p1_check"),),
    )
    snapshot = WorkflowSnapshot(
        id="wf-1",
        launch_id="launch-1",
        chain_id="chain-1",
        request=request,
        control_revision=2,
        progress_cursor=3,
        status="awaiting_phase_review",
        plans=(plan,),
        results=(result_p1,),
        accounting=_accounting(),
    )

    handoff = build_fresh_verifier_handoff(
        snapshot,
        result=result_p1,
        checkpoint=checkpoint_p1,
        phase_id=None,
        runtime_tasks=(
            WorkflowRuntimeTask(task_id="task-2", status="completed", run_id="run-2"),
        ),
        runtime_phase_id="phase-2",
    )
    assert handoff.phase_id == "phase-1"
    assert "src/phase1.py" in handoff.staged_prompt
    assert "p1_check" in handoff.staged_prompt
    assert "src/phase2.py" not in handoff.staged_prompt
    assert "p2_check" not in handoff.staged_prompt


def test_long_stdout_and_stderr_are_bounded_with_truncation_marker(
    tmp_path: Path,
) -> None:
    snapshot = _make_snapshot(tmp_path, expected_checks=(), verifiers=())

    many_lines = "\n".join(f"line-{idx}" for idx in range(1, 25))
    summary_lines = summarize_workflow_verification(
        snapshot,
        result=_make_result(checks=()),
        checkpoint=_make_checkpoint(
            verifiers=(_make_evidence(stdout=many_lines, stderr=""),)
        ),
    )
    bounded_lines = summary_lines.rows[0].bounded_output
    assert "… (truncated)" in bounded_lines
    assert len(bounded_lines.splitlines()) <= 8
    assert len(bounded_lines) <= 400

    long_single = "x" * 700
    summary_chars = summarize_workflow_verification(
        snapshot,
        result=_make_result(checks=()),
        checkpoint=_make_checkpoint(
            verifiers=(_make_evidence(stdout="", stderr=long_single),)
        ),
    )
    bounded_chars = summary_chars.rows[0].bounded_output
    assert bounded_chars.startswith("stderr:")
    assert "… (truncated)" in bounded_chars
    assert len(bounded_chars) <= 400
    assert len(bounded_chars.splitlines()) <= 8


def test_loading_and_unavailable_summaries_never_claim_verified(tmp_path: Path) -> None:
    snapshot = _make_snapshot(tmp_path)
    result = _make_result()

    loading = loading_verification_summary(snapshot, result=result)
    assert loading.verdict == "loading"
    assert loading.css_variant == "info"
    assert loading.verified_count == 0
    assert "[VERIFIED]" not in format_verification_summary_text(loading)

    unavailable = unavailable_verification_summary("SQLite busy while reading checkpoint")
    assert unavailable.verdict == "unavailable"
    assert unavailable.css_variant == "error"
    assert unavailable.verified_count == 0
    assert "SQLite busy" in unavailable.honesty_note
    assert "[VERIFIED]" not in format_verification_summary_text(unavailable)


def test_build_fresh_verifier_handoff_is_blinded_read_only_and_non_mutating(
    tmp_path: Path,
) -> None:
    from tldw_chatbook.Agents.code_review_verification import VerificationUnitSet

    src_dir = tmp_path / "src"
    src_dir.mkdir()
    app_file = src_dir / "app.py"
    original_content = "def answer() -> int:\n    return 42\n"
    app_file.write_text(original_content, encoding="utf-8")
    before_files = sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*"))

    check = WorkflowCheck(
        id="unit_tests",
        status="passed",
        verifier="unit_tests",
        input_manifest=SHA_B,
        output_manifest=SHA_C,
        exit_code=0,
        reason="native_evidence",
    )
    result = _make_result(
        summary="UNIQUE_WORKER_PRAISE_TOKEN_98765: Everything works flawlessly!",
        handoff="UNIQUE_WORKER_HANDOFF_TOKEN_54321: Ship it without checking!",
        checks=(check,),
    )
    checkpoint = _make_checkpoint(verifiers=(_make_evidence(),))
    snapshot = _make_snapshot(tmp_path, access="rw", results=(result,))

    handoff = build_fresh_verifier_handoff(
        snapshot,
        result=result,
        checkpoint=checkpoint,
        phase_id="phase-1",
    )

    assert isinstance(handoff, FreshVerifierHandoff)
    assert handoff.workflow_id == "wf-1"
    assert handoff.phase_id == "phase-1"
    assert handoff.attempt_id == "att-1"
    assert handoff.binding_locator == str(tmp_path.resolve())
    assert handoff.access == "ro"
    assert handoff.allowed_tools == READ_ONLY_VERIFIER_TOOLS
    assert set(handoff.allowed_tools).isdisjoint(
        {"fs_write", "fs_edit", "shell_exec", "apply_patch", "git_commit"}
    )
    assert isinstance(handoff.verification_units, VerificationUnitSet)
    assert len(handoff.verification_units.public_units) >= 1
    assert len(handoff.target_digest) == 64

    public_json = json.dumps(handoff.verification_units.public_units)
    for forbidden in (
        "UNIQUE_WORKER_PRAISE_TOKEN_98765",
        "UNIQUE_WORKER_HANDOFF_TOKEN_54321",
        "Everything works flawlessly",
        "Ship it without checking",
        "access=rw",
    ):
        assert forbidden not in handoff.staged_prompt
        assert forbidden not in public_json

    assert "access=ro" in handoff.staged_prompt
    assert str(tmp_path.resolve()) in handoff.staged_prompt
    assert handoff.target_digest[:12] in handoff.staged_prompt
    assert "src/app.py" in handoff.staged_prompt
    assert "unit_tests" in handoff.staged_prompt
    for unit in handoff.verification_units.public_units:
        unit_id = unit["verification_unit_id"]
        assert len(unit_id) == 32
        assert unit_id in handoff.staged_prompt

    after_files = sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*"))
    assert after_files == before_files
    assert app_file.read_text(encoding="utf-8") == original_content


def test_build_fresh_verifier_handoff_handles_no_declared_paths_or_plans(
    tmp_path: Path,
) -> None:
    snapshot_empty_paths = _make_snapshot(
        tmp_path,
        access="ro",
        expected_checks=(),
        verifiers=(),
        outputs=(),
        footprint=(),
    )
    handoff_empty = build_fresh_verifier_handoff(snapshot_empty_paths)
    assert handoff_empty.access == "ro"
    assert handoff_empty.allowed_tools == READ_ONLY_VERIFIER_TOOLS
    assert len(handoff_empty.verification_units.public_units) == 1
    assert len(handoff_empty.target_digest) == 64

    snapshot_no_plan = _make_snapshot(
        tmp_path,
        access="rw",
        include_plan=False,
    )
    handoff_no_plan = build_fresh_verifier_handoff(snapshot_no_plan)
    assert handoff_no_plan.access == "ro"
    assert handoff_no_plan.phase_id is None
    assert len(handoff_no_plan.verification_units.public_units) == 1


def test_model_check_cannot_alias_another_native_verifier(tmp_path: Path) -> None:
    check = WorkflowCheck(
        id="security_tests",
        status="passed",
        verifier="unit_tests",
        input_manifest=SHA_B,
        output_manifest=SHA_C,
        exit_code=0,
        reason="model_claimed_security_pass",
    )
    result = _make_result(checks=(check,))
    checkpoint = _make_checkpoint(
        verifiers=(_make_evidence(verifier_id="unit_tests"),)
    )
    snapshot = _make_snapshot(
        tmp_path, expected_checks=("unit_tests",), results=(result,)
    )

    summary = summarize_workflow_verification(
        snapshot, result=result, checkpoint=checkpoint
    )

    statuses = {row.check_id: row.status for row in summary.rows}
    assert statuses["security_tests"] == "unverified_claim"
    assert statuses["unit_tests"] == "verified"
    assert summary.verdict == "unverified_claim"
    assert summary.css_variant == "warning"
    assert summary.unverified_claim_count == 1
    assert summary.verified_count == 1


def test_row_level_precedence_with_native_evidence(tmp_path: Path) -> None:
    snapshot = _make_snapshot(tmp_path)

    # 1) fresh=False + cleanup_proven=False -> incomplete (incomplete > stale)
    passed_check = WorkflowCheck(
        id="unit_tests",
        status="passed",
        verifier="unit_tests",
        input_manifest=SHA_B,
        output_manifest=SHA_C,
        exit_code=0,
        reason="native_evidence",
    )
    summary_incomplete = summarize_workflow_verification(
        snapshot,
        result=_make_result(checks=(passed_check,)),
        checkpoint=_make_checkpoint(
            verifiers=(_make_evidence(fresh=False, cleanup_proven=False),)
        ),
    )
    assert summary_incomplete.rows[0].status == "incomplete"
    assert summary_incomplete.verdict == "incomplete"

    # 2) check.exit_code mismatch + fresh=False -> failed (failed > stale)
    bad_exit_check = WorkflowCheck(
        id="unit_tests",
        status="passed",
        verifier="unit_tests",
        input_manifest=SHA_B,
        output_manifest=SHA_C,
        exit_code=1,
        reason="mismatched_exit",
    )
    summary_failed = summarize_workflow_verification(
        snapshot,
        result=_make_result(checks=(bad_exit_check,)),
        checkpoint=_make_checkpoint(
            verifiers=(_make_evidence(fresh=False, exit_code=0),)
        ),
    )
    assert summary_failed.rows[0].status == "failed"
    assert summary_failed.verdict == "failed"

    # 3) spec_digest_mismatch -> stale
    summary_digest_mismatch = summarize_workflow_verification(
        snapshot,
        result=_make_result(checks=(passed_check,)),
        checkpoint=_make_checkpoint(
            verifiers=(_make_evidence(verifier_sha256=SHA_E),)
        ),
    )
    assert summary_digest_mismatch.rows[0].status == "stale"
    assert summary_digest_mismatch.verdict == "stale"

    # 4) check.status == "missing" + complete=False -> incomplete (incomplete > missing)
    missing_check = WorkflowCheck(
        id="unit_tests",
        status="missing",
        verifier="unit_tests",
        reason="missing_check",
    )
    summary_missing_incomplete = summarize_workflow_verification(
        snapshot,
        result=_make_result(checks=(missing_check,)),
        checkpoint=_make_checkpoint(
            verifiers=(_make_evidence(complete=False),)
        ),
    )
    assert summary_missing_incomplete.rows[0].status == "incomplete"
    assert summary_missing_incomplete.verdict == "incomplete"


@pytest.mark.parametrize(
    ("result_overrides", "checkpoint_overrides", "expected_fragment"),
    [
        ({}, {"workflow_id": "wf-other"}, "workflow_id"),
        ({}, {"attempt_id": "att-other"}, "attempt_id"),
        ({}, {"run_id": "run-other"}, "run_id"),
        ({"workflow_id": "wf-other"}, {}, "workflow_id"),
    ],
)
def test_checkpoint_and_result_identity_mismatch_fails_closed(
    tmp_path: Path,
    result_overrides: dict,
    checkpoint_overrides: dict,
    expected_fragment: str,
) -> None:
    check = WorkflowCheck(
        id="unit_tests",
        status="passed",
        verifier="unit_tests",
        input_manifest=SHA_B,
        output_manifest=SHA_C,
        exit_code=0,
        reason="native_evidence",
    )
    result = WorkflowTaskResult(
        workflow_id=result_overrides.get("workflow_id", "wf-1"),
        attempt_id=result_overrides.get("attempt_id", "att-1"),
        run_id=result_overrides.get("run_id", "run-1"),
        status="completed",
        summary="done",
        handoff="handoff",
        checks=(check,),
    )
    checkpoint = WorkflowCheckpoint(
        workflow_id=checkpoint_overrides.get("workflow_id", "wf-1"),
        attempt_id=checkpoint_overrides.get("attempt_id", "att-1"),
        run_id=checkpoint_overrides.get("run_id", "run-1"),
        result_digest=SHA_A,
        submitted_digest=SHA_B,
        input_manifest=SHA_C,
        output_manifest=SHA_D,
        verifiers=(_make_evidence(),),
    )
    snapshot = _make_snapshot(tmp_path)

    summary = summarize_workflow_verification(
        snapshot, result=result, checkpoint=checkpoint
    )

    assert summary.verdict == "unavailable"
    assert summary.css_variant == "error"
    assert summary.verified_count == 0
    assert summary.rows == ()
    assert expected_fragment in summary.honesty_note


def test_unknown_check_status_without_native_evidence_fails_closed(
    tmp_path: Path,
) -> None:
    snapshot = _make_snapshot(tmp_path, expected_checks=(), verifiers=())
    unknown_check = SimpleNamespace(
        id="custom_check",
        status="unexpected_status",
        verifier="custom_check",
        arguments=(),
        input_manifest=None,
        output_manifest=None,
        exit_code=None,
        reason="future_status",
    )
    duck_result = SimpleNamespace(
        workflow_id="wf-1",
        attempt_id="att-1",
        run_id="run-1",
        status="completed",
        summary="summary",
        handoff="handoff",
        checks=(unknown_check,),
    )
    summary = summarize_workflow_verification(
        snapshot,
        result=duck_result,
        checkpoint=_make_checkpoint(verifiers=()),
    )
    assert summary.rows[0].status == "unverified_claim"
    assert summary.rows[0].is_native_verified is False
    assert summary.verdict == "unverified_claim"


def test_bound_output_degenerate_bounds_and_combined_truncation() -> None:
    assert _bound_output("hello", "err", max_lines=0) == ""
    assert _bound_output("hello", "err", max_chars=0) == ""
    assert _bound_output("hello", "err", max_lines=-3, max_chars=100) == ""
    assert _bound_output("hello", "err", max_lines=8, max_chars=-1) == ""

    # Combined stdout + stderr crossing > 8 lines
    out_lines = "\n".join(f"out-{idx}" for idx in range(1, 7))
    err_lines = "\n".join(f"err-{idx}" for idx in range(1, 7))
    combined = _bound_output(out_lines, err_lines)
    assert "… (truncated)" in combined
    assert len(combined.splitlines()) <= 8
    assert len(combined) <= 400

    # Exact 8 lines total whose combined length > 400 chars:
    # "stdout:\n" (1) + 4 lines (4) + "stderr:\n" (1) + 2 lines (2) = 8 lines
    out_exact = "\n".join("A" * 70 for _ in range(4))
    err_exact = "\n".join("B" * 70 for _ in range(2))
    bounded_exact = _bound_output(out_exact, err_exact)
    assert "… (truncated)" in bounded_exact
    assert len(bounded_exact.splitlines()) <= 8
    assert len(bounded_exact) <= 400


def test_fresh_verifier_handoff_rejects_write_access_and_mutating_tools() -> None:
    from tldw_chatbook.Agents.code_review_verification import VerificationUnitSet

    empty_units = VerificationUnitSet(original_to_unit={}, public_units=())
    with pytest.raises(ValueError, match="access='ro'"):
        FreshVerifierHandoff(
            workflow_id="wf-1",
            phase_id="phase-1",
            attempt_id="att-1",
            binding_locator="/tmp/repo",
            verification_units=empty_units,
            target_digest=SHA_A,
            staged_prompt="prompt",
            read_only_notice="notice",
            access="rw",
        )

    with pytest.raises(ValueError, match="read-only"):
        FreshVerifierHandoff(
            workflow_id="wf-1",
            phase_id="phase-1",
            attempt_id="att-1",
            binding_locator="/tmp/repo",
            verification_units=empty_units,
            target_digest=SHA_A,
            staged_prompt="prompt",
            read_only_notice="notice",
            allowed_tools=("fs_write",),
        )

    with pytest.raises(ValueError, match="non-empty read-only"):
        FreshVerifierHandoff(
            workflow_id="wf-1",
            phase_id="phase-1",
            attempt_id="att-1",
            binding_locator="/tmp/repo",
            verification_units=empty_units,
            target_digest=SHA_A,
            staged_prompt="prompt",
            read_only_notice="notice",
            allowed_tools=(),
        )


def test_required_plan_check_marked_skipped_fails_closed_as_missing(
    tmp_path: Path,
) -> None:
    locator = str(tmp_path.resolve())
    unit_spec = VerificationSpec(
        id="unit_tests",
        executor_tool_id="shell_exec",
        verifier_path=f"{locator}/scripts/verify.sh",
        verifier_sha256=SHA_A,
        arguments=("--strict",),
        input_paths=("src/app.py",),
        expected_exit_code=0,
    )
    sec_spec = VerificationSpec(
        id="security_scan",
        executor_tool_id="shell_exec",
        verifier_path=f"{locator}/scripts/sec.sh",
        verifier_sha256=SHA_B,
        arguments=(),
        input_paths=("src/app.py",),
        expected_exit_code=0,
    )
    snapshot = _make_snapshot(
        tmp_path,
        expected_checks=("unit_tests", "security_scan"),
        verifiers=(unit_spec, sec_spec),
        footprint=(
            WorkflowFootprint(path="src/app.py", access="write"),
            WorkflowFootprint(path="scripts/verify.sh", access="read"),
            WorkflowFootprint(path="scripts/sec.sh", access="read"),
        ),
    )
    result = _make_result(
        checks=(
            WorkflowCheck(
                id="unit_tests",
                status="passed",
                verifier="unit_tests",
                arguments=("--strict",),
                input_manifest=SHA_A,
                output_manifest=SHA_B,
                exit_code=0,
                reason="native_evidence",
            ),
            WorkflowCheck(
                id="security_scan",
                status="skipped",
                verifier="security_scan",
                arguments=(),
                input_manifest=None,
                output_manifest=None,
                exit_code=None,
                reason="model_skipped",
            ),
        )
    )
    checkpoint = _make_checkpoint(verifiers=(_make_evidence(),))
    summary = summarize_workflow_verification(
        snapshot, result=result, checkpoint=checkpoint
    )
    assert summary.verdict == "missing"
    assert summary.css_variant == "warning"
    by_id = {row.check_id: row for row in summary.rows}
    assert by_id["unit_tests"].status == "verified"
    assert by_id["security_scan"].status == "missing"


def test_build_fresh_verifier_handoff_rejects_identity_mismatches(
    tmp_path: Path,
) -> None:
    snapshot = _make_snapshot(tmp_path)
    good_res = _make_result()
    good_cp = _make_checkpoint()

    with pytest.raises(ValueError, match="result workflow_id mismatch"):
        build_fresh_verifier_handoff(
            snapshot,
            result=good_res.model_copy(update={"workflow_id": "wf-other"}),
            checkpoint=good_cp,
        )
    with pytest.raises(ValueError, match="checkpoint workflow_id mismatch"):
        build_fresh_verifier_handoff(
            snapshot,
            result=good_res,
            checkpoint=good_cp.model_copy(update={"workflow_id": "wf-other"}),
        )
    with pytest.raises(ValueError, match="checkpoint attempt_id mismatch"):
        build_fresh_verifier_handoff(
            snapshot,
            result=good_res,
            checkpoint=good_cp.model_copy(update={"attempt_id": "att-other"}),
        )
    with pytest.raises(ValueError, match="checkpoint run_id mismatch"):
        build_fresh_verifier_handoff(
            snapshot,
            result=good_res,
            checkpoint=good_cp.model_copy(update={"run_id": "run-other"}),
        )

    handoff = build_fresh_verifier_handoff(
        snapshot, result=good_res, checkpoint=good_cp
    )
    assert "Active chat workspace permissions" in handoff.read_only_notice


def test_ambiguous_multi_task_shared_check_id_does_not_merge_unrelated_tasks(
    tmp_path: Path,
) -> None:
    locator = str(tmp_path.resolve())
    unit_spec = VerificationSpec(
        id="unit_tests",
        executor_tool_id="shell_exec",
        verifier_path=f"{locator}/scripts/verify.sh",
        verifier_sha256=SHA_A,
        arguments=("--strict",),
        input_paths=("src/app.py",),
        expected_exit_code=0,
    )
    extra_task = WorkflowTaskSpec(
        id="task-b",
        instructions="Check b",
        role="implementer",
        outputs=("src/b.py",),
        footprint=(
            WorkflowFootprint(path="src/b.py", access="write"),
            WorkflowFootprint(path="src/app.py", access="read"),
            WorkflowFootprint(path="scripts/verify.sh", access="read"),
        ),
        allowed_tools=("fs_read", "fs_write", "shell_exec"),
        execution_mode="exclusive",
        target=_provider(),
        expected_checks=("unit_tests", "lint_b"),
        verifiers=(unit_spec,),
    )
    snapshot = _make_snapshot(
        tmp_path,
        expected_checks=("unit_tests", "lint_a"),
        verifiers=(unit_spec,),
        extra_tasks=(extra_task,),
    )
    result = _make_result(
        attempt_id="att-historic",
        run_id="run-historic",
        checks=(
            WorkflowCheck(
                id="unit_tests",
                status="passed",
                verifier="unit_tests",
                arguments=("--strict",),
                input_manifest=SHA_A,
                output_manifest=SHA_B,
                exit_code=0,
                reason="native_evidence",
            ),
        ),
    )
    checkpoint = _make_checkpoint(
        attempt_id="att-historic",
        run_id="run-historic",
        verifiers=(_make_evidence(),),
    )
    summary = summarize_workflow_verification(
        snapshot, result=result, checkpoint=checkpoint
    )
    row_ids = {row.check_id for row in summary.rows}
    # Ambiguous tie on shared "unit_tests" must NOT merge lint_a & lint_b from unrelated tasks.
    assert "lint_a" not in row_ids
    assert "lint_b" not in row_ids
    assert row_ids == {"unit_tests"}


def test_module_has_zero_ui_imports() -> None:
    module_path = (
        Path(__file__).resolve().parents[2]
        / "tldw_chatbook"
        / "Agents"
        / "workflow_verification_receipts.py"
    )
    tree = ast.parse(module_path.read_text(encoding="utf-8"))
    forbidden_roots = {"textual", "rich"}
    forbidden_subpackages = ("tldw_chatbook.UI", "tldw_chatbook.Widgets")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden_roots
                assert not alias.name.startswith(forbidden_subpackages)
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in forbidden_roots
            assert not node.module.startswith(forbidden_subpackages)
