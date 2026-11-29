---
id: TASK-43190
title: Make code, docs and tests agree that legacy run hooks are refused on Windows
status: Done
assignee:
  - '@claude'
created_date: '2026-11-29T19:20:00Z'
updated_date: '2026-11-29T19:45:00Z'
labels:
  - security
  - agents
  - hooks
  - windows
  - docs
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
In the shipped app, legacy `[[hooks.hook]]` run hooks never launch on Windows, and the documents said they do. `ConsoleRuntime.ensure_run_hooks` attaches native custody whenever the runtime is the app's published one, with no platform condition, and native custody refuses to start a hook where `supports_native_process_groups()` is False. A configured, approved `PreToolUse` hook therefore blocks every tool call, and other events skip their hooks. `Docs/Architecture/console-run-hooks.md` and ADR-285 both said Windows keeps ordinary hooks without custody, and `test_unqualified_policy_keeps_actual_granted_ordinary_hooks` claimed to hold that, but it built `ConsoleRuntime(None)`, which never attaches, so it could not see the refusal.

The owner was asked (2026-11-29) whether to restore the documented behaviour or keep the refusal, then asked again after being shown that ADR-285 and the 2026-11-04 D2B1 review (finding I1) both called the refusal a regression. Both times the owner chose to keep the refusal. This task makes the documents, the ADR and the test match that decision. Found while closing the `taskkill` planting hole (TASK-43170, draft PR #3830).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A test builds the Console runtime the way the app does (published on its app object) on a host without process groups and shows that an approved `PreToolUse` hook is refused before launch and a `Stop` hook does not run; it runs on Linux CI as well as Windows.
- [x] #2 That test fails if the attachment again depends on the platform, or if the launch-time process-group check is removed.
- [x] #3 The misleading test that built an unattached runtime is gone.
- [x] #4 `Docs/Architecture/console-run-hooks.md`, ADR-285 and the User Guide's run-hooks section say what Windows does now, quoting the owner's decision.
- [x] #5 No production code changes.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce the measurement on Windows with a runtime published on an app object and with `ConsoleRuntime(None)`.
2. Read 39231aac3e, TASK-39147 and its plan to learn whether dropping the platform condition was intended.
3. Ask the owner: restore or keep the refusal.
4. Keep the refusal (owner's answer): replace the misleading test, run mutation controls, correct the architecture document, the User Guide and ADR-285.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Measurement (Windows 10, dev `3b7af8cd64`, 2026-11-29).** Published runtime: engine attached; `fire("PreToolUse")` returned blocked, "hook raised; failing closed", the hook's marker file was not written, log `hook failed (exception_type=RuntimeError)`; `notify("Stop")` did not run its hook. `ConsoleRuntime(None)`: not attached; both hooks ran (`exit=0`).

**History.** e3634a51a6 made attachment depend on `native_workflow_qualified()` after the 2026-11-04 D2B1 review rated the refusal "Important I1 — Windows ordinary hooks are disabled even with workflows off". 39231aac3e (TASK-39147, 2026-11-07) replaced that condition with `getattr(self._app, "console_runtime", None) is self`. Its message says "bind saved legacy hook custody to its published owner"; neither it, the TASK-39147 notes ("binds legacy hook custody to the published runtime") nor the plan mention the platform or Windows. Its new test `test_hook_custody_attaches_when_runtime_is_published` asserts attachment with no platform condition.

**Owner's answers (2026-11-29).** First question (restore the documented behaviour, or keep the refusal and correct the document and test): "Keep refusal". Second question, after being shown ADR-285's sentence and the D2B1 finding I1: "Keep refusal, amend ADR".

**Changes.**
- `Tests/Chat/test_workflow_platform_qualification.py`: `test_unqualified_policy_keeps_actual_granted_ordinary_hooks` replaced by `test_unqualified_published_runtime_refuses_legacy_hooks_before_launch` (workflow flag off and on). It patches `supports_native_process_groups` to False with a spy, publishes the runtime as `TldwCli.__init__` does, goes through `wrap_review` as the agent run does, and checks the verdict, that the inner review was not reached, that the process-group check ran, and that neither marker was written. A standalone control engine then runs the same approved hook.
- `Docs/Architecture/console-run-hooks.md`, `Docs/User_Guide/console/agent-runs-and-tools.md`, `backlog/decisions/285-native-phased-agent-workflows.md` (struck sentence plus a dated amendment).

**Evidence.** The new test passes on dev's code (2 passed, Windows, private-profile runner). Mutation controls: putting back e3634a51a6's `native_workflow_qualified()` condition in `ensure_run_hooks` made both cases red (`engine._native_attached` False) while the old test stayed green, so the old test could not tell the two apart; removing the launch-time process-group check in `_capture_hook` made both cases red ("PreToolUse hook launched without groups"; on Windows the hook ran and cleanup then raised `AttributeError` for `os.killpg`). Linux has not run the new test locally (no Docker or WSL here); read the pull request's CI.

**Not done / not verified.** The real app was not driven live. The refusal still reaches the user only as a log line and the tool-call refusal text; an explicit user-facing reason (like the v2 `unsupported_platform` refusal) is not part of this task.
<!-- SECTION:NOTES:END -->
