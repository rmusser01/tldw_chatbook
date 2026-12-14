---
id: TASK-32743
title: Resolve the vLLM handoff rollback projection regression test
status: To Do
assignee: []
created_date: '2026-09-17 17:37'
updated_date: '2026-12-11 18:05'
labels:
  - llamacpp
  - catapult-review
  - test-debt
  - bug
dependencies:
  - TASK-32721
documentation:
  - Docs/superpowers/plans/2026-09-17-llamacpp-management-roadmap.md
  - Docs/superpowers/reviews/2026-09-17-catapult-llamacpp-management-review.md
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Restore meaningful rollback coverage for a pre-existing failure reproduced during llama.cpp milestone verification.

### Scope

Investigate Tests/UI/test_console_provider_apply_defaults_flow.py::test_vllm_console_handoff_restores_projections_when_rollback_sync_fails[_sync_console_chat_core_state], which expected two sync calls but observed one when fault injection occurred before adoption.

### Explicit exclusions

No assumed production bug, weakening rollback assertions, broad Console fixture cleanup or changes to accepted endpoint/default ownership.

### Architecture gate

ADR required: no new ADR for a contract-preserving repair. ADR path: backlog/decisions/117-vllm-lab-console-readiness-and-profiles.md. Reason: reproduce and repair test setup or implementation under the existing transaction contract.

### Affected areas

- `Tests/UI/test_console_provider_apply_defaults_flow.py`
- `tldw_chatbook/UI/Screens/chat_screen.py`

### Validation contract

Primary targeted run after implementing the scoped behavior:

```bash
.venv/bin/python -m pytest -q Tests/UI/test_console_provider_apply_defaults_flow.py Tests/UI/test_llamacpp_consumers.py
```

New test paths are planned deliverables. Run Ruff on changed Python files, `git diff --check`, and mounted/CSS governance checks for affected UI. Live cases are opt-in with isolated state and explicit assets; skips are not qualification. No full suite without user opt-in.

### Execution boundary

This is a scoped To Do ticket. Read its dependencies and the linked roadmap before starting. Move it to In Progress, then add its detailed Implementation Plan (including the actual governing ADR path) before changing application code. Acceptance criteria and evidence govern completion; this planning pass authorizes no automatic execution.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The recorded node is reproduced against the current checkout and a baseline without the llama.cpp change, or evidence records that it was independently resolved.
- [x] #2 Fault injection distinguishes pre-adoption projection construction from transaction/rollback failure; a successful control proves the actual handoff path was reached.
- [x] #3 The test or a proven production defect is repaired without losing provider/model/endpoint/generation and UI projection rollback assertions.
- [ ] #4 The named file and neighboring llama.cpp consumer tests pass; the verification report links the root cause, command and outcome instead of retaining an unexplained exclusion.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Close-out, 2026-12-11 (branch docs/backlog-close-out-fixed-flake-tasks, base origin/dev 647f3e6484). No code changed here. The repair is a335a35e29 (2026-10-04, PR #2995 Task 7, "fix(console): honor verified provider adoption and canonical rebase").

**Root cause.** The fault injection counted sync calls, and the first call it counted was not part of the handoff transaction. Building the settings summary ensures the Console controller, and controller initialisation syncs live settings, all before any adoption. That preparation call reached the patched `_sync_console_chat_core_state` (or `_sync_console_settings_summary`), and the injected failure fired there, before adoption. So the test counted one call where it expected two, the forward sync and the rollback sync. The rollback itself had no defect. PR #2995's Task 7 report records the attribution (`Docs/superpowers/qa/2026-10-04-console-pr2995-latest-dev-integration/task-7-report.md`): "The original vLLM rollback injection fired during summary preparation before adoption", reproduced on its immutable base. The overlay proof and trace files that report links are not in the repository.

**AC#1.** This is the criterion's second branch: the failure was resolved independently by a335a35e29, with the reproduction recorded above. The node passes on the current checkout (run below).

**AC#2.** The test now wraps the real `adopt_session_ephemeral_endpoint` and `rollback_session_ephemeral_endpoint_adoption`. It arms one failure for a phase only after that call has returned, and preparation calls go straight to the original sync. It asserts:
- `failed_phases == ["forward", "rollback"]`, so the injected failures hit the transaction, not projection construction;
- exactly one real adoption entered, carrying the vLLM target's provider, model and URL. This is the successful control.

In the same commit, `chat_screen.py` takes the compensation snapshot after controller initialisation.

**AC#3.** Every rollback assertion is still there:
- session settings equal `before`, which covers provider, model, endpoint and generation settings;
- the controller's provider, model and base_url are unchanged;
- the summary widget's state is unchanged;
- the claim stays pending and replays.

**AC#4 is not met, so this task stays open.** Windows 10, private-profile runner (`run_private.py <worktree> ...` -> `Tests.windows_private_fixture_runner`). Load is from `typeperf "\Processor(_Total)\% Processor Time"` every 10 s on 20 logical CPUs; other sessions' test runs made most of it, and this work added two pytest processes at most.
- The task's own validation command: `Tests/UI/test_console_provider_apply_defaults_flow.py Tests/UI/test_llamacpp_consumers.py -q -p no:xdist -rA`, in one process from 16:59 to 17:47 (CPU min 42, median 66, max 91 %). Result: `7 failed, 66 passed`.
- The named node passed in both cases, `[_sync_console_chat_core_state]` and `[_sync_console_settings_summary]`. So the exclusion this task was filed for is gone.
- Each of the seven failures was rerun alone in its own process, 17:48 to 17:56, at CPU medians of 55-66 %. This tree is origin/dev 647f3e6484 with docs-only edits, so these are the origin/dev runs. The two commits dev gained since then touch none of these files.
- Three fail alone too, all with `RuntimeError: Console preparation source unavailable; Send again.`. That error comes from `turn_admission.capture_authority` when the app has a managed Console runtime and no precaptured authority matches; it was added on 2026-11-02 in 11d71e5db5. The three:
  - `test_apply_closes_and_changes_only_later_send_context[mouse]` and `[keyboard]`, which call `_build_console_turn_execution_context` directly.
  - `test_vllm_console_handoff_replaces_only_active_session_without_config_write`. In the file run its child failed on `('llama_cpp', ..., 'derived') == ('vllm', ..., 'user')`.
- One more fails alone too, with a different message: `test_existing_chat_action_routes_ignore_later_new_chat_default`. Two of its four action routes did not complete ("Mix-in attempt could not be saved; response was not sent." and "Only assistant messages can be regenerated.").
- Three passed alone. Each failed only in the long run, under load or in file order:
  - `test_quick_save_of_a_stale_blank_max_tokens_keeps_chat_and_profile_in_step`: its `_refresh_console_hooks` worker was cancelled.
  - `test_default_worker_settlement_survives_owned_scope_shutdown[scope-cancel]`: its 15 s subprocess timeout expired.
  - `test_llamacpp_consumers.py::test_console_adopts_verified_llamacpp_for_active_session_only`: `('llama_cpp', 'model-a') == ('llama_cpp', 'served-model')`.
- None of the seven is in `scripts/ui_pr_gate_census.txt`. That file lists only one node of the defaults-flow file and nine of the llama.cpp file, and no other lane runs these files. These failures need their own task, which is not filed here.

The report half of AC#4 also cannot be met as written. The milestone verification report that TASK-32721 cites for "known unrelated failures" (`Docs/superpowers/reviews/2026-09-17-llamacpp-milestone-verification.md`) is in no git ref (`git log --all -- <path>` prints nothing), so there is no report to update. This note records the root cause, command and outcome instead, and TASK-32721's notes now point here and to TASK-32744. Whether that counts as the report is the owner's call.
<!-- SECTION:NOTES:END -->
