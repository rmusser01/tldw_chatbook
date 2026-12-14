# TASK-45711 Design Spec: Surface Verification Receipts & Fresh-Verifier Pass in Console Workflows

Date: 2026-12-14
Task: [TASK-45711](../../../backlog/tasks/task-45711%20-%20Surface-verification-receipts-and-fresh-verifier-pass-in-Console-workflows.md)

## ADR Assessment

```text
ADR required: no
ADR path: N/A
Reason: Direct UI and read-only projection implementation of existing ADR-356 (native phase orchestration & verification wrapper receipts) and ADR-281 (blinded independent verification in code_review_verification.py) without modifying storage schemas, permission floors, or runtime custody boundaries.
```

## Problem Statement

Under ADR-356, native workflow checkpoints already record structured `WorkflowVerifierEvidence` and `WorkflowCheck` records, and ADR-281 already provides blinded independent verification projection in `code_review_verification.py`. However, `ConsoleWorkflowStatus` dumps raw unformatted checkpoint text only after a user manually inspects a result, does not clearly distinguish verified native receipts from unverified model claims or missing/failed/incomplete checks at approval/completion time, and offers no read-only fresh-verifier handoff.

## Goals & Non-Goals

### Goals
- **AC #1:** Display structured verification receipts inline on workflow approval and completion views (`ConsoleWorkflowStatus`), showing approved check command/wrapper, exit status, short SHA-256 digests, bounded stdout/stderr preview, and change-window summary using `$ds-*` design tokens and canonical `ds-panel` composition — clearly separating verified native receipts from unverified model claims.
- **AC #2:** Provide an explicit `"Run fresh verifier"` action (`#workflow-fresh-verify`) on review-ready and completed workflows that builds a strictly read-only (`access="ro"`, read-only tools only) blinded verification handoff reusing `code_review_verification.build_verification_units()` and stages it non-destructively into the Console chat composer without widening permissions or mutating workspace files.
- **AC #3:** Surface missing, failed, stale, incomplete, unavailable, or unverified checks honestly with clear semantic status indicators (`$ds-status-warning-readable` / `$ds-status-error-readable`) and never present them as verified.
- **AC #4:** Verify keyboard navigation, screen-level tests, design-token/CSS governance, zero boot-module regression, and real-app layout without regressing Console layout or idle storage budgets.

### Non-Goals
- Do not modify `tldw_chatbook/UI/Screens/chat_screen.py` (reuse existing `_insert_prompt_text_into_composer` and `_focus_console_composer_if_needed` seams).
- Do not auto-execute unapproved LLM calls or modify workspace files on `"Run fresh verifier"`.
- Do not add any module to the ADR-097 boot import graph or add idle timers/storage writes.

## Detailed Design

### 1. Pure Verification Receipt Projection & Blinded Handoff (`tldw_chatbook/Agents/workflow_verification_receipts.py`)
- **Types (frozen dataclasses):**
  - `VerificationCheckStatus = Literal["verified", "unverified_claim", "failed", "incomplete", "stale", "missing", "skipped"]`
  - `OverallVerificationVerdict = Literal["verified", "unverified_claim", "failed", "incomplete", "stale", "missing", "none", "loading", "unavailable"]`
  - `VerificationReceiptRow`: `check_id`, `status`, `command_display`, `exit_code`, `expected_exit_code`, `verifier_digest`, `output_digest`, `manifest_summary`, `detail`, `bounded_output`, `is_native_verified`.
  - `WorkflowVerificationSummary`: `verdict`, `headline`, `css_variant` (`"verified" | "warning" | "error" | "info"`), `rows: tuple[VerificationReceiptRow, ...]`, `verified_count`, `unverified_claim_count`, `failed_count`, `incomplete_count`, `stale_count`, `missing_count`, `change_window_summary`, `honesty_note`.
  - `FreshVerifierHandoff`: `workflow_id`, `phase_id`, `attempt_id`, `binding_locator`, `access: Literal["ro"] = "ro"`, `allowed_tools: tuple[str, ...] = ("fs_read", "fs_list", "fs_glob", "fs_grep")`, `verification_units: VerificationUnitSet`, `target_digest: str`, `staged_prompt: str`, `read_only_notice: str`.
- **Classification rules (`summarize_workflow_verification`):**
  - Match each `WorkflowCheck` (and each plan-declared `expected_checks` / `verifiers` spec for the attempt's task) against `checkpoint.verifiers` (`WorkflowVerifierEvidence`).
  - A row is `"verified"` **iff** a matching native `WorkflowVerifierEvidence` exists AND `complete is True` AND `cleanup_proven is True` AND `fresh is True` AND `exit_code == expected_exit_code` (default `0`) AND `verifier_sha256`, `output_digest`, `input_manifest`, and `output_manifest` are all non-empty.
  - A model `WorkflowCheck(status="passed")` lacking a qualifying native record becomes `"unverified_claim"` (never `"verified"`).
  - Native evidence with `exit_code != expected_exit_code` or `check.status == "failed"` -> `"failed"`.
  - Native evidence with `not fresh` or `check.status == "stale"` -> `"stale"`.
  - Native evidence with `not complete` or `not cleanup_proven` or missing digests -> `"incomplete"`.
  - Plan-declared expected checks absent from results/verifiers -> synthesized `"missing"` rows.
  - Overall verdict precedence (fail-closed): `"failed"` > `"missing"` > `"incomplete"` > `"stale"` > `"unverified_claim"` > `"verified"` (only when `verified_count > 0` and all non-skipped rows are verified) > `"none"`.
  - `bounded_output`: caps combined stdout/stderr preview to at most 8 lines and 400 characters with explicit `… (truncated)` marker.
- **Blinded Read-Only Handoff (`build_fresh_verifier_handoff`):**
  - Collects declared output/footprint paths and check IDs from the workflow plan/snapshot/result/checkpoint.
  - Builds schema-valid `SourceManifest` and `FindingRecord` objects (each with `locations` `min_length=1` and `SourceEvidence(kind="source", digest=<64-hex sha256>)`, stripping worker summary/handoff self-claims and provenance).
  - Invokes `tldw_chatbook.Agents.code_review_verification.build_verification_units(originals, manifest)` to assign opaque `verification_unit_id` values and coalesce duplicate projections.
  - Formats a deterministic, strictly read-only `staged_prompt` referencing only the workspace locator (`access="ro"`), read-only tool allowlist `("fs_read", "fs_list", "fs_glob", "fs_grep")`, `target_digest`, declared paths, and opaque verification unit IDs.

### 2. Console Workflow Receipt UI & Fresh-Verifier Handoff
- **`tldw_chatbook/Widgets/Console/console_workflow_status.py`:**
  - Add optional `open_fresh_verifier=None` parameter to `ConsoleWorkflowStatus.__init__`.
  - Inside `#workflow-scroll` (above `#workflow-evidence`), compose:
    ```python
    with Vertical(id="workflow-receipts", classes="ds-panel workflow-receipts"):
        yield Static("", id="workflow-receipt-status", classes="workflow-receipt-status", markup=False)
        yield Static("", id="workflow-receipt-body", classes="workflow-receipt-body", markup=False)
        with Horizontal(id="workflow-receipt-actions", classes="workflow-actions"):
            yield Button(
                "Run fresh verifier",
                id="workflow-fresh-verify",
                disabled=True,
                classes="workflow-action",
            )
    ```
  - `_render_receipts(summary)` updates `#workflow-receipt-status` (toggling exactly one of `.workflow-receipt-verified`, `.workflow-receipt-warning`, `.workflow-receipt-error`, `.workflow-receipt-info`), updates `#workflow-receipt-body` with `format_verification_summary_text(summary)`, and updates `#workflow-fresh-verify` visibility/disabled state.
  - Async load honesty: while `self.checkpoint` is loading for a selected result, render `WorkflowVerificationSummary` in `"loading"` state (`.workflow-receipt-info`, never `"verified"`). On `read_checkpoint` error, render `"unavailable"` (`.workflow-receipt-error`). Once loaded, render full `summarize_workflow_verification(...)`.
  - Pressing `#workflow-fresh-verify` builds `FreshVerifierHandoff` via `build_fresh_verifier_handoff(...)` and calls `self.open_fresh_verifier(self, self.snapshot, handoff)`.
- **`tldw_chatbook/UI/Console_Modules/workflows.py`:**
  - Wire `open_fresh_verifier=self.open_fresh_verifier` in `ConsoleWorkflowsController.open_detail(...)`.
  - Implement `open_fresh_verifier(self, modal, snapshot, handoff)`:
    - Verify active Console session matches `snapshot.request.conversation_id` (notify warning if different chat).
    - Dismiss `modal` safely (`modal.dismiss_safe_once(None)`).
    - Stage `handoff.staged_prompt` into the Console composer via `self.screen._insert_prompt_text_into_composer(handoff.staged_prompt, replace=False)` and focus via `self.screen._focus_console_composer_if_needed(force=True)`, notifying `handoff.read_only_notice` (no workspace mutation, no auto-send).
- **`tldw_chatbook/css/features/_console_panels.tcss` (+ rebuilt `tldw_chatbook/css/tldw_cli_modular.tcss`):**
  - Token-only rules (no raw hex, no literals, no redefining `ds-panel`):
    - `.workflow-receipts { margin-bottom: $ds-space-stack; padding: $ds-space-0 $ds-space-inset; background: $ds-surface-panel; border: solid $ds-control-edge; }`
    - `.workflow-receipt-status { text-style: $ds-text-strong; }`
    - `.workflow-receipt-verified { color: $ds-status-ready; }`
    - `.workflow-receipt-warning { color: $ds-status-warning-readable; }`
    - `.workflow-receipt-error { color: $ds-status-error-readable; }`
    - `.workflow-receipt-info { color: $ds-status-info; }`
    - `.workflow-receipt-body { color: $ds-text-primary; }`

## Verification Plan
- `Tests/Agents/test_workflow_verification_receipts.py`
- `Tests/UI/test_console_workflow_verification_receipts.py`
- `Tests/UI/test_design_token_governance.py`
- `Tests/UI/test_css_bundle_sync_guard.py`
- `Tests/UI/test_component_pattern_governance.py`
- `Tests/Performance/test_app_import_weight.py -k module_count`
- `Tests/Architecture/test_layer_direction.py`, `test_module_size_ratchet.py`, `test_screen_size_ratchet.py`, `suppression_gate.py`, `check_ui_pr_gate_census.py`, `check_backlog_task_files.py`, `ruff check`.
