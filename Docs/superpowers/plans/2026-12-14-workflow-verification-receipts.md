# TASK-45711 Implementation Plan: Surface Verification Receipts & Fresh-Verifier Pass in Console Workflows

```text
ADR required: no
ADR path: N/A
Reason: Direct UI and read-only projection implementation of existing ADR-356 (native phase orchestration & verification wrapper receipts) and ADR-281 (blinded independent verification in code_review_verification.py) without modifying storage schemas, permission floors, or runtime custody boundaries.
```

> **Worktree:** `/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.worktrees/task-45711-workflow-verification-receipts`
> **Branch:** `feat/task-45711-workflow-verification-receipts` (branched from `feat/task-45705-lint-suppression-hardening`)
> **Python invocation rule:** Always invoke pytest/python from the worktree root with `PYTHONPATH=.` using `/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.venv/bin/pytest`.
> **Design spec:** `Docs/superpowers/specs/2026-12-14-workflow-verification-receipts-design.md`

---

## Task 1: Pure Verification Receipt Projection & Read-Only Blinded Fresh-Verifier Handoff (ACs #1–#3)

**Files:**
- Create: `tldw_chatbook/Agents/workflow_verification_receipts.py`
- Create: `Tests/Agents/test_workflow_verification_receipts.py`

**Steps:**
1. **TDD — Write failing tests in `Tests/Agents/test_workflow_verification_receipts.py`:**
   - Verified native receipt (`complete=True`, `cleanup_proven=True`, `fresh=True`, matching exit code, non-empty digests & manifests) -> `verdict == "verified"`, `css_variant == "verified"`, formatted text includes command/wrapper, exit code, short digests, bounded stdout/stderr, and change-window summary.
   - Model `WorkflowCheck(status="passed")` with NO matching native `WorkflowVerifierEvidence` -> `verdict == "unverified_claim"`, `css_variant == "warning"`, row `status == "unverified_claim"` (NEVER `"verified"`!).
   - Incomplete (`complete=False` or `cleanup_proven=False`), stale (`fresh=False`), failed (`exit_code != expected_exit_code`), and plan-declared `expected_checks` missing from results -> honest non-passing classifications (`"incomplete"`, `"stale"`, `"failed"`, `"missing"`), with strict fail-closed verdict precedence.
   - Zero checks and zero native evidence -> `verdict == "none"`, `css_variant == "warning"`, honest `"No verified native receipts recorded"` message.
   - Long stdout/stderr (> 8 lines or > 400 chars) truncated cleanly with explicit truncation marker.
   - `build_fresh_verifier_handoff(...)`:
     - Reuses `code_review_verification.build_verification_units(...)`, producing opaque `verification_unit_id` values and stripping worker `summary`/`handoff` prose from the blinded prompt.
     - Enforces `handoff.access == "ro"` even when the workflow binding had `access == "rw"`, and `handoff.allowed_tools == ("fs_read", "fs_list", "fs_glob", "fs_grep")` (zero mutating tools).
     - Handles both tasks with declared outputs/footprints and tasks with no declared paths (synthesizing a deterministic manifest-level claim cleanly without raising `ValidationError`/`ReviewRefused`).
     - Does not mutate any workspace files.
2. **Implement `tldw_chatbook/Agents/workflow_verification_receipts.py`:**
   - Pure stdlib + `workflow_models` + `code_review_models` + `code_review_source` + `code_review_verification` (zero Textual/UI imports; obeys `test_layer_direction.py`!).
   - Export `VerificationCheckStatus`, `OverallVerificationVerdict`, `VerificationReceiptRow`, `WorkflowVerificationSummary`, `FreshVerifierHandoff`, `READ_ONLY_VERIFIER_TOOLS`, `summarize_workflow_verification`, `loading_verification_summary`, `unavailable_verification_summary`, `format_verification_summary_text`, and `build_fresh_verifier_handoff`.
3. **Verify:**
   - `PYTHONPATH=. /Users/macbook-dev/Documents/GitHub/tldw_chatbook/.venv/bin/pytest --noconftest -o addopts="" Tests/Agents/test_workflow_verification_receipts.py -v`
   - `ruff check tldw_chatbook/Agents/workflow_verification_receipts.py Tests/Agents/test_workflow_verification_receipts.py`
   - `python Tests/Architecture/test_layer_direction.py`

---

## Task 2: Console Workflow Receipt Panel, `$ds-*` Token Styles & Fresh-Verifier Handoff Wiring (ACs #1–#3)

**Files:**
- Modify: `tldw_chatbook/Widgets/Console/console_workflow_status.py`
- Modify: `tldw_chatbook/UI/Console_Modules/workflows.py`
- Modify: `tldw_chatbook/css/features/_console_panels.tcss`
- Rebuild: `tldw_chatbook/css/tldw_cli_modular.tcss` (via `python tldw_chatbook/css/build_css.py`)

**Steps:**
1. Update `tldw_chatbook/Widgets/Console/console_workflow_status.py`:
   - Add optional `open_fresh_verifier=None` parameter to `ConsoleWorkflowStatus.__init__`.
   - Compose `#workflow-receipts` (`classes="ds-panel workflow-receipts"`) inside `#workflow-scroll` containing:
     - `#workflow-receipt-status` (`classes="workflow-receipt-status"`, `markup=False`),
     - `#workflow-receipt-body` (`classes="workflow-receipt-body"`, `markup=False`),
     - `#workflow-receipt-actions` (`classes="workflow-actions"`) with `#workflow-fresh-verify` (`Button("Run fresh verifier", id="workflow-fresh-verify", disabled=True, classes="workflow-action")`).
   - Include `"fresh-verify"` in `_disable_commands()`.
   - Add `_render_receipts(summary)` setting exact semantic class (`.workflow-receipt-verified` / `.workflow-receipt-warning` / `.workflow-receipt-error` / `.workflow-receipt-info`), updating `#workflow-receipt-status` and `#workflow-receipt-body`, and setting `#workflow-fresh-verify` visibility/disabled state (`eligible = snapshot.status in {"awaiting_phase_review", "awaiting_result_review", "completed", "stopped", "closed"} and open_fresh_verifier is not None and not disabled and (bool(snapshot.results) or bool(snapshot.plans))`).
   - Keep async checkpoint loading honest:
     - In `_render_state()`: if `snapshot.results` is non-empty and `self.checkpoint` is not loaded for the currently selected result, call `_render_receipts(loading_verification_summary(...))` (`.workflow-receipt-info`, never `.workflow-receipt-verified`); if `snapshot.results` is empty, call `_render_receipts(summarize_workflow_verification(snapshot, result=None, checkpoint=None, windows=self.windows))`.
     - In `_select_result()`: on `read_checkpoint` error, render `unavailable_verification_summary(message)` (`.workflow-receipt-error`); on success, render `summarize_workflow_verification(self.snapshot, result=result, checkpoint=evidence, windows=self.windows)` while keeping existing `#workflow-evidence` output intact!
   - Handle `action == "fresh-verify"` in `on_button_pressed`: build `FreshVerifierHandoff` via `build_fresh_verifier_handoff(...)` and invoke `self.open_fresh_verifier(self, self.snapshot, handoff)`.
2. Update `tldw_chatbook/UI/Console_Modules/workflows.py`:
   - Pass `open_fresh_verifier=self.open_fresh_verifier` in `ConsoleWorkflowsController.open_detail(...)`.
   - Implement `ConsoleWorkflowsController.open_fresh_verifier(self, modal, snapshot, handoff)`:
     - Verify active Console session matches `snapshot.request.conversation_id` (notify warning if different chat).
     - Dismiss modal cleanly via `modal.dismiss_safe_once(None)`.
     - Stage `handoff.staged_prompt` into the Console composer via `self.screen._insert_prompt_text_into_composer(handoff.staged_prompt, replace=False)` and focus via `self.screen._focus_console_composer_if_needed(force=True)`, then notify `handoff.read_only_notice` (`severity="information"`, `markup=False`). Zero edits to `chat_screen.py`!
3. Update `tldw_chatbook/css/features/_console_panels.tcss` using ONLY existing `$ds-*` tokens (`$ds-surface-panel`, `$ds-control-edge`, `$ds-space-0`, `$ds-space-inset`, `$ds-space-stack`, `$ds-text-strong`, `$ds-text-primary`, `$ds-status-ready`, `$ds-status-warning-readable`, `$ds-status-error-readable`, `$ds-status-info`) and rebuild `tldw_chatbook/css/tldw_cli_modular.tcss` with `python tldw_chatbook/css/build_css.py`.
4. Verify CSS governance (`test_design_token_governance.py`, `test_css_bundle_sync_guard.py`, `test_component_pattern_governance.py`), `test_layer_direction.py`, `suppression_gate.py`, and `ruff check`.

---

## Task 3: Mounted UI/Keyboard/Layout Tests, Real-App Verification & Backlog Closeout (AC #4)

**Files:**
- Create: `Tests/UI/test_console_workflow_verification_receipts.py`
- Modify: `backlog/tasks/task-45711 - Surface-verification-receipts-and-fresh-verifier-pass-in-Console-workflows.md`

**Steps:**
1. Create `Tests/UI/test_console_workflow_verification_receipts.py` testing real mounted `ConsoleWorkflowStatus` under Textual `run_test()` (both standard 120×36 and compact 80×24 viewports!):
   - Verified native receipt renders `.workflow-receipt-verified`, command/wrapper, exit code, short digests, bounded stdout/stderr, and change-window summary.
   - Model `"passed"` check without native `WorkflowVerifierEvidence` renders `.workflow-receipt-warning` (`UNVERIFIED CLAIM`, NEVER `.workflow-receipt-verified`).
   - Failed, incomplete (`complete=False`), stale (`fresh=False`), missing expected checks, and `read_checkpoint` errors render honestly with `.workflow-receipt-error` / `.workflow-receipt-warning` (NEVER `.workflow-receipt-verified`).
   - Keyboard traversal (Tab/focus to `#workflow-fresh-verify` + Enter) triggers `open_fresh_verifier` with strictly read-only blinded `FreshVerifierHandoff` (`access == "ro"`, read-only tools only, worker prose stripped, opaque unit IDs).
   - `ConsoleWorkflowsController.open_fresh_verifier` dismisses modal, stages blinded prompt into composer non-destructively (`replace=False`), notifies read-only notice, refuses mismatched chat sessions cleanly, and never mutates workspace files.
   - Compact 80×24 geometry check verifying `#workflow-receipts` and `#workflow-fresh-verify` render with non-zero visible geometry and zero clipping/overlap against the bottom decision buttons.
2. Run full verification matrix:
   - `Tests/Agents/test_workflow_verification_receipts.py`
   - `Tests/UI/test_console_workflow_verification_receipts.py`
   - `Tests/UI/test_design_token_governance.py`
   - `Tests/UI/test_css_bundle_sync_guard.py`
   - `Tests/UI/test_component_pattern_governance.py`
   - `Tests/Performance/test_app_import_weight.py -k module_count`
   - `Tests/Architecture/test_layer_direction.py`, `test_module_size_ratchet.py`, `test_screen_size_ratchet.py`, `suppression_gate.py`, `check_ui_pr_gate_census.py`, `check_backlog_task_files.py`, `ruff check`.
3. Close `backlog/tasks/task-45711*.md` (`status: Done`, check ACs `#1`–`#4`, link spec/plan and exact verification results).
