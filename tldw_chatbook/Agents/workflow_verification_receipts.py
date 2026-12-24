"""Pure workflow verification receipt projection and blinded read-only verifier handoff.

Projects native ``WorkflowCheckpoint`` / ``WorkflowVerifierEvidence`` records and
model ``WorkflowCheck`` claims into honest, fail-closed verification summaries
(ADR-356) and constructs strictly read-only, blinded verification handoffs
reusing ``code_review_verification.build_verification_units`` (ADR-281).

This module is strictly UI-free (zero Textual, Rich, UI, or Widgets imports).
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from .code_review_models import (
    FindingRecord,
    SourceEvidence,
    SourceLocation,
    canonical_record_bytes,
)
from .goal_models import VerificationSpec
from .workflow_models import (
    WorkflowCheck,
    WorkflowCheckpoint,
    WorkflowPlan,
    WorkflowSnapshot,
    WorkflowTaskResult,
    WorkflowTaskSpec,
    WorkflowVerifierEvidence,
)

if TYPE_CHECKING:
    from .code_review_verification import VerificationUnitSet

VerificationCheckStatus = Literal[
    "verified",
    "unverified_claim",
    "failed",
    "incomplete",
    "stale",
    "missing",
    "skipped",
]
OverallVerificationVerdict = Literal[
    "verified",
    "unverified_claim",
    "failed",
    "incomplete",
    "stale",
    "missing",
    "none",
    "loading",
    "unavailable",
]
ReceiptCssVariant = Literal["verified", "warning", "error", "info"]

READ_ONLY_VERIFIER_TOOLS: tuple[str, ...] = (
    "fs_read",
    "fs_list",
    "fs_glob",
    "fs_grep",
)

_TRUNCATION_MARKER = "… (truncated)"

_STATUS_BADGES: dict[VerificationCheckStatus, str] = {
    "verified": "[VERIFIED]",
    "unverified_claim": "[UNVERIFIED CLAIM]",
    "failed": "[FAILED]",
    "incomplete": "[INCOMPLETE]",
    "stale": "[STALE]",
    "missing": "[MISSING]",
    "skipped": "[SKIPPED]",
}

_VERDICT_CSS_VARIANT: dict[OverallVerificationVerdict, ReceiptCssVariant] = {
    "verified": "verified",
    "failed": "error",
    "unavailable": "error",
    "missing": "warning",
    "incomplete": "warning",
    "stale": "warning",
    "unverified_claim": "warning",
    "none": "warning",
    "loading": "info",
}


@dataclass(frozen=True)
class VerificationReceiptRow:
    """Single check or native verifier receipt classification row."""

    check_id: str
    status: VerificationCheckStatus
    command_display: str
    exit_code: int | None
    expected_exit_code: int
    verifier_digest: str
    output_digest: str
    manifest_summary: str
    detail: str
    bounded_output: str
    is_native_verified: bool


@dataclass(frozen=True)
class WorkflowVerificationSummary:
    """Aggregated fail-closed verification projection for a workflow view."""

    verdict: OverallVerificationVerdict
    headline: str
    css_variant: ReceiptCssVariant
    rows: tuple[VerificationReceiptRow, ...]
    verified_count: int
    unverified_claim_count: int
    failed_count: int
    incomplete_count: int
    stale_count: int
    missing_count: int
    change_window_summary: str
    honesty_note: str


@dataclass(frozen=True)
class FreshVerifierHandoff:
    """Blinded, strictly read-only verification handoff for a fresh verifier pass."""

    workflow_id: str
    phase_id: str | None
    attempt_id: str | None
    binding_locator: str
    verification_units: VerificationUnitSet
    target_digest: str
    staged_prompt: str
    read_only_notice: str
    access: Literal["ro"] = "ro"
    allowed_tools: tuple[str, ...] = READ_ONLY_VERIFIER_TOOLS

    def __post_init__(self) -> None:
        if self.access != "ro":
            raise ValueError("FreshVerifierHandoff requires access='ro'")
        if not self.allowed_tools or not set(self.allowed_tools) <= set(
            READ_ONLY_VERIFIER_TOOLS
        ):
            raise ValueError(
                "FreshVerifierHandoff may only allow non-empty read-only verifier tools"
            )


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _short_digest(value: str | None, length: int = 12) -> str:
    if not value:
        return ""
    cleaned = value.strip()
    if cleaned.startswith("sha256:"):
        cleaned = cleaned[7:]
    return cleaned[:length]


def _bound_output(
    stdout: str,
    stderr: str,
    *,
    max_lines: int = 8,
    max_chars: int = 400,
) -> str:
    """Format and bound combined stdout/stderr preview with explicit truncation."""
    if max_lines <= 0 or max_chars <= 0:
        return ""
    sections: list[str] = []
    out_clean = stdout.rstrip() if stdout else ""
    err_clean = stderr.rstrip() if stderr else ""
    if out_clean:
        sections.append(
            f"stdout:\n{out_clean}" if "\n" in out_clean else f"stdout: {out_clean}"
        )
    if err_clean:
        sections.append(
            f"stderr:\n{err_clean}" if "\n" in err_clean else f"stderr: {err_clean}"
        )
    if not sections:
        return ""

    combined = "\n".join(sections)
    lines = combined.splitlines()
    truncated = False

    if len(lines) > max_lines:
        truncated = True
        keep = max(0, max_lines - 1)
        kept_lines = lines[:keep]
        if keep == 0:
            body = ""
        else:
            body = "\n".join(kept_lines)
    else:
        body = combined

    if len(body) > max_chars or (
        truncated and len(body) + (1 if body else 0) + len(_TRUNCATION_MARKER) > max_chars
    ):
        truncated = True
        # Reserve space for either newline or space separator + truncation marker.
        sep = "\n" if "\n" in body and len(body.splitlines()) < max_lines else " "
        budget = max(0, max_chars - len(sep) - len(_TRUNCATION_MARKER))
        trimmed = body[:budget].rstrip()
        if trimmed:
            result = f"{trimmed}{sep}{_TRUNCATION_MARKER}"
        else:
            result = _TRUNCATION_MARKER[:max_chars]
        result_lines = result.splitlines()
        if len(result_lines) > max_lines:
            keep = max(0, max_lines - 1)
            prefix = "\n".join(result_lines[:keep])
            sep_nl = "\n" if prefix else ""
            budget_nl = max(0, max_chars - len(sep_nl) - len(_TRUNCATION_MARKER))
            prefix = prefix[:budget_nl].rstrip()
            result = (
                f"{prefix}\n{_TRUNCATION_MARKER}"
                if prefix
                else _TRUNCATION_MARKER[:max_chars]
            )
        return result

    if truncated:
        return f"{body}\n{_TRUNCATION_MARKER}" if body else _TRUNCATION_MARKER[:max_chars]
    return body


def _latest_plan(snapshot: WorkflowSnapshot) -> WorkflowPlan | None:
    plans = getattr(snapshot, "plans", ())
    return plans[-1] if plans else None


def _all_plan_tasks(plan: WorkflowPlan) -> tuple[tuple[str, WorkflowTaskSpec], ...]:
    return tuple(
        (phase.id, task) for phase in plan.phases for task in phase.tasks
    )


def _resolve_matching_tasks(
    snapshot: WorkflowSnapshot,
    result: WorkflowTaskResult | None,
    checkpoint: WorkflowCheckpoint | None,
    *,
    runtime_tasks: Sequence[Any] = (),
    runtime_phase_id: str | None = None,
) -> tuple[tuple[str, WorkflowTaskSpec], ...]:
    """Resolve matching ``(phase_id, WorkflowTaskSpec)`` pairs from the latest plan."""
    plan = _latest_plan(snapshot)
    if plan is None:
        return ()
    all_pairs = _all_plan_tasks(plan)
    if not all_pairs:
        return ()

    attempt_id = (
        result.attempt_id
        if result is not None
        else (checkpoint.attempt_id if checkpoint is not None else None)
    )
    run_id = (
        result.run_id
        if result is not None
        else (checkpoint.run_id if checkpoint is not None else None)
    )

    if runtime_tasks and (attempt_id is not None or run_id is not None):
        matched_entry = next(
            (
                entry
                for entry in runtime_tasks
                if attempt_id is not None and getattr(entry, "id", None) == attempt_id
            ),
            None,
        )
        if matched_entry is None and run_id is not None:
            matched_entry = next(
                (
                    entry
                    for entry in runtime_tasks
                    if getattr(entry, "run_id", None) == run_id
                ),
                None,
            )
        if matched_entry is not None:
            target_task = getattr(matched_entry, "task_id", None)
            target_phase = getattr(matched_entry, "phase_id", None) or runtime_phase_id
            if target_task is not None:
                if target_phase is not None:
                    exact = tuple(
                        pair
                        for pair in all_pairs
                        if pair[0] == target_phase and pair[1].id == target_task
                    )
                    if exact:
                        return exact
                by_task = tuple(pair for pair in all_pairs if pair[1].id == target_task)
                if by_task:
                    return by_task

    if result is None and checkpoint is None:
        return ()

    observed_ids: set[str] = set()
    if result is not None:
        for check in result.checks:
            observed_ids.add(check.id)
    if checkpoint is not None:
        for evidence in checkpoint.verifiers:
            observed_ids.add(evidence.verifier_id)

    if observed_ids:
        scored: list[tuple[bool, int, tuple[str, WorkflowTaskSpec]]] = []
        for pair in all_pairs:
            task_checks = set(pair[1].expected_checks) | {
                v.id for v in pair[1].verifiers
            }
            overlap = len(observed_ids & task_checks)
            if overlap > 0:
                scored.append((observed_ids <= task_checks, overlap, pair))
        if scored:
            superset_matches = [item for item in scored if item[0]]
            pool = superset_matches if superset_matches else scored
            best_overlap = max(item[1] for item in pool)
            best_pairs = tuple(item[2] for item in pool if item[1] == best_overlap)
            if len(best_pairs) == 1:
                return best_pairs
            # Ambiguous multi-task tie on shared check IDs: fail closed instead
            # of merging unrelated tasks into one receipt/handoff scope.
            return ()

    if len(all_pairs) == 1:
        return all_pairs

    if runtime_phase_id is not None:
        phase_pairs = tuple(pair for pair in all_pairs if pair[0] == runtime_phase_id)
        if len(phase_pairs) == 1:
            return phase_pairs

    if attempt_id is not None or run_id is not None:
        by_id = tuple(
            pair for pair in all_pairs if pair[1].id in {attempt_id, run_id}
        )
        if by_id:
            return by_id

    return ()


def _command_display(
    check_id: str,
    spec: VerificationSpec | None,
    evidence: WorkflowVerifierEvidence | None,
    check: WorkflowCheck | None,
) -> str:
    if spec is not None:
        args = f" {' '.join(spec.arguments)}" if spec.arguments else ""
        return f"{spec.executor_tool_id} {spec.verifier_path}{args}"
    if evidence is not None:
        args = (
            f" {' '.join(check.arguments)}"
            if check is not None and check.arguments
            else ""
        )
        shell_part = evidence.shell_path or check_id
        return f"{shell_part}{args}"
    if check is not None:
        args = f" {' '.join(check.arguments)}" if check.arguments else ""
        return f"{check.verifier}{args}"
    return check_id


def _manifest_summary(
    evidence: WorkflowVerifierEvidence | None,
    check: WorkflowCheck | None,
) -> str:
    if evidence is not None:
        in_short = _short_digest(evidence.input_manifest) or "missing"
        out_short = _short_digest(evidence.output_manifest) or "missing"
        parts = [f"in:{in_short}", f"out:{out_short}"]
        if evidence.shell_manifest:
            parts.append(f"shell:{_short_digest(evidence.shell_manifest)}")
        return " ".join(parts)
    if check is not None and (check.input_manifest or check.output_manifest):
        in_short = _short_digest(check.input_manifest) or "none"
        out_short = _short_digest(check.output_manifest) or "none"
        return f"claimed in:{in_short} out:{out_short}"
    return "manifests unavailable"


def _classify_row(
    check_id: str,
    check: WorkflowCheck | None,
    evidence: WorkflowVerifierEvidence | None,
    spec: VerificationSpec | None,
    *,
    is_required: bool = False,
) -> VerificationReceiptRow:
    expected_exit_code = spec.expected_exit_code if spec is not None else 0
    command_display = _command_display(check_id, spec, evidence, check)
    manifest_summary = _manifest_summary(evidence, check)

    if evidence is not None:
        exit_code = evidence.exit_code
        verifier_digest = evidence.verifier_sha256
        output_digest = evidence.output_digest
        bounded_output = _bound_output(evidence.stdout, evidence.stderr)

        has_verifier_sha = bool(evidence.verifier_sha256 and evidence.verifier_sha256.strip())
        has_output_digest = bool(evidence.output_digest and evidence.output_digest.strip())
        has_input_manifest = bool(evidence.input_manifest and evidence.input_manifest.strip())
        has_output_manifest = bool(evidence.output_manifest and evidence.output_manifest.strip())
        has_exit_int = type(evidence.exit_code) is int

        native_exit_failed = has_exit_int and evidence.exit_code != expected_exit_code
        spec_digest_mismatch = (
            spec is not None
            and has_verifier_sha
            and evidence.verifier_sha256 != spec.verifier_sha256
        )

        missing_parts: list[str] = []
        if not evidence.complete:
            missing_parts.append("complete=False")
        if not evidence.cleanup_proven:
            missing_parts.append("cleanup_proven=False")
        if not has_exit_int:
            missing_parts.append("exit_code missing")
        if not has_verifier_sha:
            missing_parts.append("verifier_sha256 missing")
        if not has_output_digest:
            missing_parts.append("output_digest missing")
        if not has_input_manifest:
            missing_parts.append("input_manifest missing")
        if not has_output_manifest:
            missing_parts.append("output_manifest missing")

        native_complete = not missing_parts

        check_exit_mismatch = (
            check is not None
            and check.status == "passed"
            and check.exit_code != expected_exit_code
        )

        if (
            native_exit_failed
            or (check is not None and check.status == "failed")
            or check_exit_mismatch
        ):
            status: VerificationCheckStatus = "failed"
            if native_exit_failed:
                detail = (
                    f"Native verifier exited {evidence.exit_code} "
                    f"(expected {expected_exit_code})."
                )
            elif check_exit_mismatch and check is not None:
                detail = (
                    f"Check exit mismatch (passed with exit {check.exit_code}; "
                    f"expected {expected_exit_code})."
                )
            else:
                reason = check.reason if check is not None else "unknown"
                detail = f"Check reported failed ({reason})."
        elif not native_complete:
            status = "incomplete"
            detail = f"Native verifier receipt incomplete ({', '.join(missing_parts)})."
        elif (
            not evidence.fresh
            or spec_digest_mismatch
            or (check is not None and check.status == "stale")
        ):
            status = "stale"
            if spec_digest_mismatch:
                detail = "Native verifier digest does not match the approved plan verifier."
            else:
                detail = "Native verifier evidence is stale relative to current inputs/outputs."
        elif check is not None and check.status == "missing":
            status = "missing"
            detail = f"Check reported missing ({check.reason})."
        elif check is not None and check.status == "skipped":
            if is_required:
                status = "missing"
                detail = (
                    "Plan-declared required check was skipped without passing "
                    f"native verification ({check.reason})."
                )
            else:
                status = "skipped"
                detail = f"Check skipped ({check.reason})."
        elif check is not None and check.status != "passed":
            status = "failed"
            detail = f"Unrecognized check status '{check.status}' ({check.reason})."
        else:
            status = "verified"
            detail = "Native receipt verified (complete, cleanup proven, fresh)."

        return VerificationReceiptRow(
            check_id=check_id,
            status=status,
            command_display=command_display,
            exit_code=exit_code,
            expected_exit_code=expected_exit_code,
            verifier_digest=verifier_digest,
            output_digest=output_digest,
            manifest_summary=manifest_summary,
            detail=detail,
            bounded_output=bounded_output,
            is_native_verified=(status == "verified"),
        )

    # No matching native WorkflowVerifierEvidence record.
    if check is None:
        return VerificationReceiptRow(
            check_id=check_id,
            status="missing",
            command_display=command_display,
            exit_code=None,
            expected_exit_code=expected_exit_code,
            verifier_digest="",
            output_digest="",
            manifest_summary=manifest_summary,
            detail="Plan-declared expected check is absent from results and native verifier evidence.",
            bounded_output="",
            is_native_verified=False,
        )

    if check.status == "passed":
        status = "unverified_claim"
        detail = (
            "Model claimed passed without qualifying native verifier evidence "
            f"({check.reason})."
        )
    elif check.status == "failed":
        status = "failed"
        detail = f"Check reported failed without native verifier receipt ({check.reason})."
    elif check.status == "stale":
        status = "stale"
        detail = f"Check reported stale ({check.reason})."
    elif check.status == "missing":
        status = "missing"
        detail = f"Check reported missing ({check.reason})."
    elif check.status == "skipped":
        if is_required:
            status = "missing"
            detail = (
                "Plan-declared required check was skipped without passing "
                f"native verification ({check.reason})."
            )
        else:
            status = "skipped"
            detail = f"Check skipped ({check.reason})."
    else:
        status = "unverified_claim"
        detail = (
            f"Unrecognized check status '{check.status}' ({check.reason}); "
            "treated as unverified."
        )

    return VerificationReceiptRow(
        check_id=check_id,
        status=status,
        command_display=command_display,
        exit_code=check.exit_code,
        expected_exit_code=expected_exit_code,
        verifier_digest="",
        output_digest="",
        manifest_summary=manifest_summary,
        detail=detail,
        bounded_output="",
        is_native_verified=False,
    )


def _summarize_change_windows(
    checkpoint: WorkflowCheckpoint | None,
    windows: Sequence[Mapping[str, Any]],
) -> str:
    ref_count = len(checkpoint.change_window_refs) if checkpoint is not None else 0
    window_count = len(windows)
    parts: list[str] = []
    if ref_count:
        parts.append(f"{ref_count} checkpoint window ref(s)")
    if window_count:
        parts.append(f"{window_count} phase change window(s)")
    counts_text = ", ".join(parts) if parts else "none recorded"
    disclosure = (
        checkpoint.change_review_disclosure.strip()
        if checkpoint is not None and checkpoint.change_review_disclosure
        else ""
    )
    if disclosure:
        return f"Change windows: {counts_text}. {disclosure}"
    return f"Change windows: {counts_text}."


def _verdict_copy(
    verdict: OverallVerificationVerdict,
    *,
    total: int,
    verified_count: int,
    unverified_claim_count: int,
    failed_count: int,
    incomplete_count: int,
    stale_count: int,
    missing_count: int,
) -> tuple[str, str]:
    if verdict == "verified":
        return (
            f"Verified native receipts ({verified_count}/{total})",
            "All non-skipped checks are backed by complete, fresh native verifier receipts with proven cleanup.",
        )
    if verdict == "failed":
        return (
            f"Verification failed ({failed_count} failed, {verified_count} verified)",
            "One or more verification checks failed. Do not treat this result as verified.",
        )
    if verdict == "missing":
        return (
            f"Verification missing checks ({missing_count} missing, {verified_count} verified)",
            "One or more plan-declared expected checks have no recorded native verifier receipt.",
        )
    if verdict == "incomplete":
        return (
            f"Verification incomplete ({incomplete_count} incomplete, {verified_count} verified)",
            "Native verifier receipts are incomplete, missing required digests/manifests, or lack proven cleanup.",
        )
    if verdict == "stale":
        return (
            f"Verification stale ({stale_count} stale, {verified_count} verified)",
            "Native verifier receipts are stale relative to current workspace inputs or outputs.",
        )
    if verdict == "unverified_claim":
        return (
            f"Unverified model claims ({unverified_claim_count} unverified, {verified_count} verified)",
            "Model-reported passed checks lack matching native verifier receipts and are NOT verified.",
        )
    return (
        "No verified native receipts recorded",
        "No verified native receipts recorded for this workflow state.",
    )


def summarize_workflow_verification(
    snapshot: WorkflowSnapshot,
    *,
    result: WorkflowTaskResult | None = None,
    checkpoint: WorkflowCheckpoint | None = None,
    windows: Sequence[Mapping[str, Any]] = (),
    runtime_tasks: Sequence[Any] = (),
    runtime_phase_id: str | None = None,
) -> WorkflowVerificationSummary:
    """Project native verifier receipts and model checks into a fail-closed summary.

    Args:
        snapshot: Workflow snapshot containing plans and workflow metadata.
        result: Selected task result whose checks are being inspected, if any.
        checkpoint: Loaded native checkpoint containing verifier evidence, if any.
        windows: Phase Change Review window summaries, if available.
        runtime_tasks: Runtime task or attempt metadata entries (e.g.
            ``WorkflowRuntimeTask`` or ``WorkflowTaskAttempt``) for matching
            multi-task plans.
        runtime_phase_id: Current runtime phase identifier, if known.

    Returns:
        An immutable ``WorkflowVerificationSummary`` with strict fail-closed verdict.
    """
    if result is not None and result.workflow_id != snapshot.id:
        return unavailable_verification_summary(
            f"result workflow_id mismatch ({result.workflow_id} != {snapshot.id})"
        )
    if checkpoint is not None:
        if checkpoint.workflow_id != snapshot.id:
            return unavailable_verification_summary(
                f"checkpoint workflow_id mismatch ({checkpoint.workflow_id} != {snapshot.id})"
            )
        if result is not None and checkpoint.attempt_id != result.attempt_id:
            return unavailable_verification_summary(
                f"checkpoint attempt_id mismatch ({checkpoint.attempt_id} != {result.attempt_id})"
            )
        if result is not None and checkpoint.run_id != result.run_id:
            return unavailable_verification_summary(
                f"checkpoint run_id mismatch ({checkpoint.run_id} != {result.run_id})"
            )

    plan = _latest_plan(snapshot)
    matched_pairs = _resolve_matching_tasks(
        snapshot,
        result,
        checkpoint,
        runtime_tasks=runtime_tasks,
        runtime_phase_id=runtime_phase_id,
    )

    # Plan-wide verifier specs, with matched tasks taking precedence.
    specs_by_id: dict[str, VerificationSpec] = {}
    if plan is not None:
        for _, task in _all_plan_tasks(plan):
            for spec in task.verifiers:
                specs_by_id.setdefault(spec.id, spec)
    for _, task in matched_pairs:
        for spec in task.verifiers:
            specs_by_id[spec.id] = spec

    checks_by_id: dict[str, WorkflowCheck] = {}
    check_order: list[str] = []
    if result is not None:
        for check in result.checks:
            if check.id not in checks_by_id:
                check_order.append(check.id)
            checks_by_id[check.id] = check

    # Keep the latest native evidence record per verifier_id (matching WorkflowRunService).
    evidence_by_id: dict[str, WorkflowVerifierEvidence] = {}
    evidence_order: list[str] = []
    if checkpoint is not None:
        for evidence in checkpoint.verifiers:
            if evidence.verifier_id not in evidence_by_id:
                evidence_order.append(evidence.verifier_id)
            evidence_by_id[evidence.verifier_id] = evidence

    ordered_ids: list[str] = []
    seen_ids: set[str] = set()

    def _add_id(item_id: str) -> None:
        if item_id not in seen_ids:
            seen_ids.add(item_id)
            ordered_ids.append(item_id)

    required_ids: set[str] = set()
    if result is not None or checkpoint is not None:
        for _, task in matched_pairs:
            for check_id in task.expected_checks:
                required_ids.add(check_id)
                _add_id(check_id)
            for spec in task.verifiers:
                required_ids.add(spec.id)
                _add_id(spec.id)

    for check_id in check_order:
        _add_id(check_id)

    consumed_evidence: set[str] = set()
    rows: list[VerificationReceiptRow] = []
    for check_id in ordered_ids:
        row_check = checks_by_id.get(check_id)
        row_evidence = evidence_by_id.get(check_id)
        if row_evidence is not None:
            consumed_evidence.add(row_evidence.verifier_id)
        row_spec = specs_by_id.get(check_id)
        rows.append(
            _classify_row(
                check_id,
                row_check,
                row_evidence,
                row_spec,
                is_required=(check_id in required_ids),
            )
        )

    # Retain extra native verifier records not referenced by expected_checks or result.checks.
    for verifier_id in evidence_order:
        if verifier_id in consumed_evidence:
            continue
        extra_evidence = evidence_by_id[verifier_id]
        extra_spec = specs_by_id.get(verifier_id)
        rows.append(
            _classify_row(
                verifier_id,
                None,
                extra_evidence,
                extra_spec,
                is_required=(verifier_id in required_ids),
            )
        )

    # Fail-closed guard for multi-task plans: if a result/checkpoint could not be
    # matched to a specific task and produced zero rows while every candidate task
    # declares required verification checks, surface missing checks rather than "none".
    if (
        (result is not None or checkpoint is not None)
        and not matched_pairs
        and plan is not None
        and not rows
    ):
        all_pairs = _all_plan_tasks(plan)
        if runtime_phase_id is not None:
            phase_pairs = tuple(
                pair for pair in all_pairs if pair[0] == runtime_phase_id
            )
            candidate_pairs = phase_pairs if phase_pairs else all_pairs
        else:
            candidate_pairs = all_pairs
        if candidate_pairs and all(
            bool(task.expected_checks or task.verifiers)
            for _, task in candidate_pairs
        ):
            rows.append(
                VerificationReceiptRow(
                    check_id="plan_required_checks",
                    status="missing",
                    command_display="plan required checks (unresolved task)",
                    exit_code=None,
                    expected_exit_code=0,
                    verifier_digest="",
                    output_digest="",
                    manifest_summary="manifests unavailable",
                    detail=(
                        "Result could not be matched to a specific task in this "
                        "multi-task plan while all candidate tasks declare "
                        "required verification checks."
                    ),
                    bounded_output="",
                    is_native_verified=False,
                )
            )

    row_tuple = tuple(rows)
    verified_count = sum(1 for r in row_tuple if r.status == "verified")
    unverified_claim_count = sum(1 for r in row_tuple if r.status == "unverified_claim")
    failed_count = sum(1 for r in row_tuple if r.status == "failed")
    incomplete_count = sum(1 for r in row_tuple if r.status == "incomplete")
    stale_count = sum(1 for r in row_tuple if r.status == "stale")
    missing_count = sum(1 for r in row_tuple if r.status == "missing")
    non_skipped = tuple(r for r in row_tuple if r.status != "skipped")

    if failed_count > 0:
        verdict: OverallVerificationVerdict = "failed"
    elif missing_count > 0:
        verdict = "missing"
    elif incomplete_count > 0:
        verdict = "incomplete"
    elif stale_count > 0:
        verdict = "stale"
    elif unverified_claim_count > 0:
        verdict = "unverified_claim"
    elif verified_count > 0 and all(r.status == "verified" for r in non_skipped):
        verdict = "verified"
    else:
        verdict = "none"

    headline, honesty_note = _verdict_copy(
        verdict,
        total=len(row_tuple),
        verified_count=verified_count,
        unverified_claim_count=unverified_claim_count,
        failed_count=failed_count,
        incomplete_count=incomplete_count,
        stale_count=stale_count,
        missing_count=missing_count,
    )

    return WorkflowVerificationSummary(
        verdict=verdict,
        headline=headline,
        css_variant=_VERDICT_CSS_VARIANT[verdict],
        rows=row_tuple,
        verified_count=verified_count,
        unverified_claim_count=unverified_claim_count,
        failed_count=failed_count,
        incomplete_count=incomplete_count,
        stale_count=stale_count,
        missing_count=missing_count,
        change_window_summary=_summarize_change_windows(checkpoint, windows),
        honesty_note=honesty_note,
    )


def loading_verification_summary(
    snapshot: WorkflowSnapshot,
    *,
    result: WorkflowTaskResult | None = None,
    windows: Sequence[Mapping[str, Any]] = (),
) -> WorkflowVerificationSummary:
    """Return an honest non-verified summary while checkpoint receipts are loading."""
    attempt_suffix = f" ({result.attempt_id})" if result is not None else ""
    return WorkflowVerificationSummary(
        verdict="loading",
        headline=f"Loading native verification receipts{attempt_suffix}…",
        css_variant="info",
        rows=(),
        verified_count=0,
        unverified_claim_count=0,
        failed_count=0,
        incomplete_count=0,
        stale_count=0,
        missing_count=0,
        change_window_summary=_summarize_change_windows(None, windows),
        honesty_note=(
            f"Reading native checkpoint evidence for workflow {snapshot.id}; "
            "checks are unverified until native receipts finish loading."
        ),
    )


def unavailable_verification_summary(reason: str) -> WorkflowVerificationSummary:
    """Return an honest error summary when native verification receipts cannot be read."""
    detail = reason.strip() or "checkpoint unavailable"
    return WorkflowVerificationSummary(
        verdict="unavailable",
        headline="Verification receipts unavailable",
        css_variant="error",
        rows=(),
        verified_count=0,
        unverified_claim_count=0,
        failed_count=0,
        incomplete_count=0,
        stale_count=0,
        missing_count=0,
        change_window_summary="Change windows: unavailable.",
        honesty_note=f"Could not read native verification receipts: {detail}. Result is NOT verified.",
    )


def format_verification_summary_text(summary: WorkflowVerificationSummary) -> str:
    """Render a crisp, markup-free plain-text summary of verification receipts."""
    lines: list[str] = [summary.honesty_note]
    for row in summary.rows:
        badge = _STATUS_BADGES[row.status]
        lines.append(f"{badge} {row.check_id} · {row.command_display}")
        exit_part = (
            f"exit {row.exit_code} (expected {row.expected_exit_code})"
            if row.exit_code is not None
            else f"exit none (expected {row.expected_exit_code})"
        )
        verifier_short = _short_digest(row.verifier_digest) or "none"
        output_short = _short_digest(row.output_digest) or "none"
        lines.append(
            f"  {exit_part} · verifier {verifier_short} · output {output_short}"
        )
        lines.append(f"  manifests: {row.manifest_summary}")
        lines.append(f"  {row.detail}")
        if row.bounded_output:
            for output_line in row.bounded_output.splitlines():
                lines.append(f"  {output_line}")
    if summary.change_window_summary:
        lines.append(summary.change_window_summary)
    return "\n".join(lines)


def build_fresh_verifier_handoff(
    snapshot: WorkflowSnapshot,
    *,
    result: WorkflowTaskResult | None = None,
    checkpoint: WorkflowCheckpoint | None = None,
    phase_id: str | None = None,
    windows: Sequence[Mapping[str, Any]] = (),
    runtime_tasks: Sequence[Any] = (),
    runtime_phase_id: str | None = None,
) -> FreshVerifierHandoff:
    """Build a strictly read-only, blinded fresh-verifier handoff.

    Reuses ``code_review_verification.build_verification_units`` to project
    substantive target claims into opaque verification unit IDs while
    deliberately excluding worker ``summary`` and ``handoff`` prose. Never
    mutates workspace files or widens access beyond ``access="ro"``.

    Args:
        snapshot: Workflow snapshot whose binding and plan scope verification.
        result: Optional task result (only structural IDs/check IDs are read;
            ``summary`` and ``handoff`` prose are strictly excluded).
        checkpoint: Optional native checkpoint supplying structural digests.
        phase_id: Optional phase identifier to narrow task selection.
        windows: Optional Change Review window summaries.
        runtime_tasks: Runtime task or attempt metadata entries for matching
            multi-task plans.
        runtime_phase_id: Current runtime phase identifier, if known.

    Returns:
        An immutable, read-only ``FreshVerifierHandoff``.
    """
    from .code_review_source import SourceDocument, SourceManifest
    from .code_review_verification import build_verification_units

    if result is not None and result.workflow_id != snapshot.id:
        raise ValueError(
            f"result workflow_id mismatch ({result.workflow_id} != {snapshot.id})"
        )
    if checkpoint is not None:
        if checkpoint.workflow_id != snapshot.id:
            raise ValueError(
                f"checkpoint workflow_id mismatch ({checkpoint.workflow_id} != {snapshot.id})"
            )
        if result is not None and checkpoint.attempt_id != result.attempt_id:
            raise ValueError(
                f"checkpoint attempt_id mismatch ({checkpoint.attempt_id} != {result.attempt_id})"
            )
        if result is not None and checkpoint.run_id != result.run_id:
            raise ValueError(
                f"checkpoint run_id mismatch ({checkpoint.run_id} != {result.run_id})"
            )

    plan = _latest_plan(snapshot)
    matched_pairs = _resolve_matching_tasks(
        snapshot,
        result,
        checkpoint,
        runtime_tasks=runtime_tasks,
        runtime_phase_id=runtime_phase_id,
    )

    effective_phase_id = phase_id
    selected_tasks: list[WorkflowTaskSpec] = []
    if plan is not None:
        if effective_phase_id is not None:
            for phase in plan.phases:
                if phase.id == effective_phase_id:
                    selected_tasks.extend(phase.tasks)
                    break
        if not selected_tasks and matched_pairs:
            if effective_phase_id is None:
                effective_phase_id = matched_pairs[0][0]
            selected_tasks.extend(task for _, task in matched_pairs)
        if not selected_tasks:
            for phase in plan.phases:
                selected_tasks.extend(phase.tasks)
            if effective_phase_id is None and plan.phases:
                effective_phase_id = plan.phases[-1].id

    attempt_id = (
        result.attempt_id
        if result is not None
        else (checkpoint.attempt_id if checkpoint is not None else None)
    )

    declared_paths_list: list[str] = []
    seen_paths: set[str] = set()

    def _add_path(path: str) -> None:
        cleaned = path.strip()
        if cleaned and cleaned not in seen_paths:
            seen_paths.add(cleaned)
            declared_paths_list.append(cleaned)

    check_ids_list: list[str] = []
    seen_checks: set[str] = set()

    def _add_check(check_id: str) -> None:
        cleaned = check_id.strip()
        if cleaned and cleaned not in seen_checks:
            seen_checks.add(cleaned)
            check_ids_list.append(cleaned)

    for task in selected_tasks:
        for path in task.outputs:
            _add_path(path)
        for fp in task.footprint:
            _add_path(fp.path)
        for spec in task.verifiers:
            for path in spec.input_paths:
                _add_path(path)
            _add_check(spec.id)
        for check_id in task.expected_checks:
            _add_check(check_id)

    if result is not None:
        for check in result.checks:
            _add_check(check.id)
    if checkpoint is not None:
        for evidence in checkpoint.verifiers:
            _add_check(evidence.verifier_id)

    declared_paths = tuple(declared_paths_list)
    check_ids = tuple(check_ids_list)

    # Structural provenance only — worker result.summary and result.handoff are excluded.
    target_payload = {
        "workflow_id": snapshot.id,
        "phase_id": effective_phase_id,
        "attempt_id": attempt_id,
        "workspace_id": snapshot.request.binding.workspace_id,
        "binding_id": snapshot.request.binding.binding_id,
        "locator": snapshot.request.binding.locator,
        "root_identity": plan.root_identity if plan is not None else "",
        "checkpoint_result_digest": (
            checkpoint.result_digest if checkpoint is not None else ""
        ),
        "checkpoint_submitted_digest": (
            checkpoint.submitted_digest if checkpoint is not None else ""
        ),
        "checkpoint_input_manifest": (
            checkpoint.input_manifest if checkpoint is not None else None
        ),
        "checkpoint_output_manifest": (
            checkpoint.output_manifest if checkpoint is not None else None
        ),
        "verifier_digests": [
            (
                v.verifier_id,
                v.verifier_sha256,
                v.output_digest,
                v.input_manifest,
                v.output_manifest,
            )
            for v in (checkpoint.verifiers if checkpoint is not None else ())
        ],
        "paths": list(declared_paths),
        "check_ids": list(check_ids),
        "window_count": len(windows),
    }
    target_digest = _sha256_hex(canonical_record_bytes(target_payload))

    source_docs: list[SourceDocument] = []
    originals: list[dict[str, Any]] = []

    if declared_paths:
        for idx, rel_path in enumerate(declared_paths):
            doc_digest = _sha256_hex(
                canonical_record_bytes(
                    {"target_digest": target_digest, "path": rel_path}
                )
            )
            source_docs.append(
                SourceDocument(
                    source_ref=rel_path,
                    relative_path=rel_path,
                    side="worktree",
                    digest=doc_digest,
                    byte_count=0,
                    line_count=1,
                )
            )
            finding = FindingRecord(
                schema_version=1,
                local_key=f"path-{idx}",
                title=f"Independent check of {rel_path}",
                locations=(SourceLocation(source_ref=rel_path, start_line=1, end_line=1),),
                trigger=(
                    f"Inspect declared path '{rel_path}' under target digest "
                    f"{target_digest[:12]} using read-only tools"
                ),
                impact=(
                    "Unverified changes in declared workflow paths may be incomplete "
                    "or regress expected behavior"
                ),
                evidence=(
                    SourceEvidence(
                        kind="source",
                        source_ref=rel_path,
                        start_line=1,
                        end_line=1,
                        digest=doc_digest,
                    ),
                ),
                severity="medium",
                uncertainty="Fresh read-only verification has not yet inspected workspace files",
            )
            originals.append(
                {
                    "original_id": f"path:{idx}:{rel_path}",
                    "finding": finding.model_dump(mode="json"),
                }
            )
    else:
        fallback_ref = "workflow:manifest"
        source_docs.append(
            SourceDocument(
                source_ref=fallback_ref,
                relative_path=".",
                side="worktree",
                digest=target_digest,
                byte_count=0,
                line_count=1,
            )
        )
        finding = FindingRecord(
            schema_version=1,
            local_key="manifest-0",
            title="Independent workflow manifest verification",
            locations=(SourceLocation(source_ref=fallback_ref, start_line=1, end_line=1),),
            trigger=(
                f"Inspect workflow workspace under target digest {target_digest[:12]} "
                "using read-only tools"
            ),
            impact="Workflow scope lacks declared paths and requires independent read-only inspection",
            evidence=(
                SourceEvidence(
                    kind="source",
                    source_ref=fallback_ref,
                    start_line=1,
                    end_line=1,
                    digest=target_digest,
                ),
            ),
            severity="medium",
            uncertainty="No declared paths were provided; inspect workspace read-only",
        )
        originals.append(
            {
                "original_id": "manifest:0",
                "finding": finding.model_dump(mode="json"),
            }
        )

    anchor_ref = declared_paths[0] if declared_paths else "workflow:manifest"
    anchor_digest = source_docs[0].digest
    for idx, check_id in enumerate(check_ids):
        check_digest = _sha256_hex(
            canonical_record_bytes(
                {
                    "target_digest": target_digest,
                    "check_id": check_id,
                    "anchor_digest": anchor_digest,
                }
            )
        )
        finding = FindingRecord(
            schema_version=1,
            local_key=f"check-{idx}",
            title=f"Independent verification of check {check_id}",
            locations=(SourceLocation(source_ref=anchor_ref, start_line=1, end_line=1),),
            trigger=(
                f"Independently verify check '{check_id}' against current workspace files "
                f"(target digest {target_digest[:12]})"
            ),
            impact=(
                f"Check '{check_id}' must be corroborated independently without relying "
                "on prior worker claims"
            ),
            evidence=(
                SourceEvidence(
                    kind="source",
                    source_ref=anchor_ref,
                    start_line=1,
                    end_line=1,
                    digest=check_digest,
                ),
            ),
            severity="medium",
            uncertainty="Independent verification of check criteria has not yet run",
        )
        originals.append(
            {
                "original_id": f"check:{idx}:{check_id}",
                "finding": finding.model_dump(mode="json"),
            }
        )

    manifest = SourceManifest(
        review_id=f"workflow-verify:{snapshot.id}",
        target_digest=target_digest,
        binding_ref=snapshot.request.binding.binding_id,
        source_epoch=snapshot.control_revision,
        kind="working_tree",
        scope=".",
        comparison="workflow_checkpoint",
        revisions=(("checkpoint", target_digest),),
        initial_sources=tuple(source_docs),
        gaps=(),
        absent_sources=(),
    )

    verification_units = build_verification_units(tuple(originals), manifest)

    locator = snapshot.request.binding.locator
    tools_text = ", ".join(READ_ONLY_VERIFIER_TOOLS)
    prompt_lines: list[str] = [
        "Fresh Verifier Pass (Blinded, Read-Only)",
        f"Workflow: {snapshot.id}"
        + (f" · phase: {effective_phase_id}" if effective_phase_id else "")
        + (f" · attempt: {attempt_id}" if attempt_id else ""),
        f"Workspace: {locator} (access=ro)",
        f"Allowed tools (read-only): {tools_text}",
        f"Target digest: {target_digest} ({target_digest[:12]})",
        "",
        "Constraints:",
        "- Operate strictly read-only (access=ro). Do NOT modify, create, or delete files, and do NOT run shell or mutating tools.",
        "- Verify directly from workspace source using only the allowed read-only tools.",
        "- Prior implementer summaries and handoff prose have been intentionally omitted.",
        "",
        "Declared paths:",
    ]
    if declared_paths:
        prompt_lines.extend(f"- {path}" for path in declared_paths)
    else:
        prompt_lines.append("- none declared (inspect workspace scope read-only)")

    if check_ids:
        prompt_lines.extend(["", "Checks to independently verify:"])
        prompt_lines.extend(f"- {check_id}" for check_id in check_ids)

    prompt_lines.extend(["", "Verification units:"])
    for unit in verification_units.public_units:
        unit_id = unit["verification_unit_id"]
        claim = unit["claim"]
        loc_ref = claim["locations"][0]["source_ref"]
        prompt_lines.append(f"- {unit_id} · {loc_ref} · {claim['trigger']}")

    prompt_lines.extend(
        [
            "",
            "Report a verdict (confirmed / refuted / unresolved) for each verification unit with exact file and line evidence.",
        ]
    )

    read_only_notice = (
        f"Fresh verifier prompt staged (read-only requested: access=ro; tools: {tools_text}). "
        "Active chat workspace permissions and approval prompts still govern execution. "
        "Review and send when ready."
    )

    return FreshVerifierHandoff(
        workflow_id=snapshot.id,
        phase_id=effective_phase_id,
        attempt_id=attempt_id,
        binding_locator=locator,
        verification_units=verification_units,
        target_digest=target_digest,
        staged_prompt="\n".join(prompt_lines),
        read_only_notice=read_only_notice,
        access="ro",
        allowed_tools=READ_ONLY_VERIFIER_TOOLS,
    )
