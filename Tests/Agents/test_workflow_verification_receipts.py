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


def test_matching_task_via_snapshot_attempts_in_multi_task_plan(tmp_path: Path) -> None:
    locator = str(tmp_path.resolve())
    target = _provider()
    task_two = WorkflowTaskSpec(
        id="task-2",
        role="implementer",
        instructions="Run second task check.",
        outputs=("src/app.py",),
        footprint=(
            WorkflowFootprint(path="src/app.py", access="write"),
            WorkflowFootprint(path="scripts/verify.sh", access="read"),
        ),
        allowed_tools=("fs_read", "fs_write", "shell_exec"),
        execution_mode="exclusive",
        target=target,
        expected_checks=("task2_check",),
        verifiers=(
            VerificationSpec(
                id="task2_check",
                executor_tool_id="shell_exec",
                verifier_path=f"{locator}/scripts/verify.sh",
                verifier_sha256=SHA_A,
                input_paths=("src/app.py",),
                expected_exit_code=0,
            ),
        ),
    )
    base_snapshot = _make_snapshot(tmp_path, extra_tasks=(task_two,))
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
    enriched_snapshot = SimpleNamespace(
        id=base_snapshot.id,
        request=base_snapshot.request,
        control_revision=base_snapshot.control_revision,
        plans=base_snapshot.plans,
        results=base_snapshot.results,
        attempts=(attempt,),
    )

    summary = summarize_workflow_verification(
        enriched_snapshot,
        result=_make_result(attempt_id="att-2", run_id="run-2", checks=()),
        checkpoint=_make_checkpoint(attempt_id="att-2", run_id="run-2", verifiers=()),
    )
    assert summary.verdict == "missing"
    assert [row.check_id for row in summary.rows] == ["task2_check"]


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
