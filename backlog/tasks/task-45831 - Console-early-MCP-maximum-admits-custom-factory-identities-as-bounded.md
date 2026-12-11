---
id: TASK-45831
title: Console early MCP maximum admits custom factory identities as bounded
status: To Do
assignee: []
created_date: '2026-12-10 23:37'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - security
dependencies: []
priority: medium
references:
  - backlog/decisions/285-native-phased-agent-workflows.md
  - Tests/Chat/test_console_ssh_custody.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
ADR-285 says unknown factory, spec, handler and service identities require OPAQUE, and that a caller-set effect field never proves boundedness. TASK-41060 built a closed stock-MCP test setup for the ssh custody tests (bound stock MCP stores with the built-in tools denied). Under that setup, three params that expect OPAQUE are admitted bounded instead:
- a replaced `_default_specs` factory runs once under the bounded tree;
- a custom `VirtualCliProvider` is built under the bounded tree, and its read returns the file body;
- the skills param is also admitted bounded, but for skills that is what the TASK-40715 owner decision requires (skill availability is bounded and widens on use), so that expectation is stale.

The early maximum reads `local.native_worktree_effects()` and does not check those factory identities. On the old test setup every turn stays OPAQUE, so these three params pass without testing anything.

Found by TASK-41060's round 2 (arch/bl-old-dev-reds).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A turn whose local tool source carries a replaced or unknown factory, spec, handler or service identity is admitted OPAQUE, as ADR-285 requires, and the custom factory does not run under a bounded claim
- [ ] #2 The two custom-factory params and the skills param run on the closed stock-MCP setup; each fails before the fix if the identity check is removed
- [ ] #3 The skills param expects the bounded admission TASK-40715 decided, citing it
- [ ] #4 Stock local sources with no replaced identity keep their bounded admission (TASK-41060's bounded nodes stay green)
<!-- AC:END -->
