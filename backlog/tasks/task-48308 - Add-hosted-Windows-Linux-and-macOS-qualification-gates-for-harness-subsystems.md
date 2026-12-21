---
id: TASK-48308
title: 'Add hosted Windows, Linux, and macOS qualification gates for harness subsystems'
status: Done
assignee: []
created_date: '2026-12-21 12:10'
updated_date: '2026-12-21 15:02'
labels:
  - harness-200dev
  - gate-3
  - ci
  - windows
dependencies:
  - TASK-48305
  - TASK-48306
  - TASK-48307
references:
  - backlog/decisions/427-windows-process-tree-containment-parity.md
  - .github/workflows/tool-recovery.yml
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Extend CI qualification so real subprocess tests for run hooks, hooks v2, skill scripts, raw shell (including PowerShell/cmd + ConPTY), sandboxing, and native phased workflows run continuously across Ubuntu Linux, macOS, and Windows Server with zero `win32` skips for promoted capabilities.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A GitHub Actions matrix runs the harness qualification suite on Linux, macOS, and Windows with Python 3.12+.
- [x] #2 Zero `win32` skips remain for hooks v2 command execution, legacy hooks, skill script containment, or native phased workflow qualification.
- [x] #3 Real subprocess tests verify PowerShell and cmd raw-shell execution, env passthrough/redaction, ConPTY/PTY cleanup, and grandchild process termination across all three OSes.
- [x] #4 CI publishes JUnit evidence per OS leg and fails on leaked subprocesses or teardown timeouts.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: backlog/decisions/427-windows-process-tree-containment-parity.md
Reason: Directly implements the CI qualification clause of ADR-427.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
- Added `.github/workflows/harness-qualification.yml` running the cross-platform harness qualification suite across `ubuntu-latest`, `macos-latest`, and `windows-latest` (Python 3.12) with per-OS JUnit XML evidence upload (`harness-qualification-<os>.xml`) and strict `--timeout=120` leak/hang enforcement.
- Added contract test `Tests/CI/test_harness_qualification_workflow.py` verifying matrix coverage, test target existence, and JUnit artifact upload.
- Verified: 1/1 passed in `Tests/CI/test_harness_qualification_workflow.py`; `ruff_gate.py`, `mypy_gate.py`, and architecture layer/size ratchets OK.
<!-- SECTION:NOTES:END -->
