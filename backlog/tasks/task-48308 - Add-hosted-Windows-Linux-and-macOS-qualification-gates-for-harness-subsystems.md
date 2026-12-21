---
id: TASK-48308
title: 'Add hosted Windows, Linux, and macOS qualification gates for harness subsystems'
status: To Do
assignee: []
created_date: '2026-12-21 12:10'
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
- [ ] #1 A GitHub Actions matrix runs the harness qualification suite on Linux, macOS, and Windows with Python 3.12+.
- [ ] #2 Zero `win32` skips remain for hooks v2 command execution, legacy hooks, skill script containment, or native phased workflow qualification.
- [ ] #3 Real subprocess tests verify PowerShell and cmd raw-shell execution, env passthrough/redaction, ConPTY/PTY cleanup, and grandchild process termination across all three OSes.
- [ ] #4 CI publishes JUnit evidence per OS leg and fails on leaked subprocesses or teardown timeouts.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: backlog/decisions/427-windows-process-tree-containment-parity.md
Reason: Directly implements the CI qualification clause of ADR-427.
<!-- SECTION:PLAN:END -->
