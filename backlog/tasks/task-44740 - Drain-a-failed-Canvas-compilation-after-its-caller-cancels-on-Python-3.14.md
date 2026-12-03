---
id: TASK-44740
title: Drain a failed Canvas compilation after its caller cancels on Python 3.14
status: To Do
assignee: []
created_date: '2026-12-03 01:53'
labels:
  - code-audit
dependencies: []
references:
  - 'tldw_chatbook/Canvas/native_authority.py:493'
  - 'tldw_chatbook/Canvas/native_authority.py:752'
  - 'tldw_chatbook/Canvas/compilation.py:125'
  - 'tldw_chatbook/Canvas/compilation.py:141'
  - 'Tests/Canvas/test_compiler_scheduling.py:326'
documentation:
  - Docs/Development/codebase-audit.md
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remote dev cc4b278db5f5 · audit canvas-cancel (P2).

Cancelling a native open or mutation awaiting run_async leaves its executor worker running. When that worker later fails, Python 3.14.3's shield callback reports the exception to the loop despite the owner's exception-drain callback. The parametrized repository test failed twice on the cancelled case; the ordinary error and slot-recovery controls passed.

Let the owner observe the worker once while retaining prompt caller cancellation, eventual slot release, and error propagation for a caller still awaiting its result.

Related work and boundaries

TASK-31934/31937 handle snapshot admission and diagram compilation, and TASK-43102 handles storage-policy reads. The scheduling test specifically exercises this cancellation case.

Evidence locations

- tldw_chatbook/Canvas/native_authority.py:493
- tldw_chatbook/Canvas/native_authority.py:752
- tldw_chatbook/Canvas/compilation.py:125
- tldw_chatbook/Canvas/compilation.py:141
- Tests/Canvas/test_compiler_scheduling.py:326
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 On Python 3.14 the existing cancelled-then-failing-worker case exits promptly and the event-loop exception handler receives no diagnostic.
- [ ] #2 The noncancelled path returns a successful result or propagates the original error. The available compiler slots fully recover after a cancelled worker finishes.
<!-- AC:END -->
