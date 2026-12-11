---
id: TASK-45960
title: Console modal inventory and skill-child test still red after tool toggles
status: Done
assignee:
  - '@claude'
created_date: '2026-12-11 17:22'
updated_date: '2026-12-11 17:31'
labels:
  - console
  - tests
  - nightly
  - bug
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
PR #4017 (ADR-373, Inspector tool toggles), merged on 12-09, left three tests red on dev. The two modal nodes failed in the 12-10 and 12-11 nightlies, and all three still fail locally at dev 967ed291ad.
- Two nodes in `Tests/UI/test_console_modal_dismissal.py` fail because the modal inventory does not know `ConsoleToolDetailsModal`, which #4017 added.
- `Tests/Chat/test_console_agent_bridge_local.py::test_skill_run_child_still_approval_gated` builds a parent that does not allow `web_fetch`. Since #4017, a skill's child may only narrow the parent's allowlist, never widen it.

PR #4050 had the fix but stalled. It has been unarmed and behind dev since 12-09 22:42Z, so this task lands it.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The Console modal inventory and launch-declaration tests pass with `ConsoleToolDetailsModal` registered
- [x] #2 The skill-child approval test models a parent allowlist the Console bridge actually builds, and still proves the child's local call is approval-gated
- [x] #3 No product code changes: the child allowlist stays narrow-only
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Confirm the three nodes fail on current dev and that #4050's diff still applies.
2. Check that the narrow-only rule is intended, so the test, not the product, is what changes.
3. Cherry-pick #4050's commit, run the affected files, and open an unarmed PR that supersedes #4050.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Cherry-picked PR #4050's commit (49105eccf5) unchanged; the original author keeps the credit.

- `Tests/UI/test_console_modal_dismissal.py`:
  - imports `ConsoleToolDetailsModal` and lists it in `_ROOT_INVENTORY_ONLY_MODAL_TYPES`;
  - raises the reachable-modal count from 82 to 83.
- `Tests/Chat/test_console_agent_bridge_local.py`: adds `web_fetch` to the parent's `allowed_tools`.
  - Since #4017 (8caaeb5a75), `agent_native_execution.py` narrows a skill child's allowlist to `parent_permitted`, deliberately: an override "may narrow further but must never re-admit tools stripped from the parent".
  - A real Console parent includes local tools (`console_agent_bridge.py` adds `local_names` to `allowed_tools`), so the old fixture modelled a parent the product never builds.
  - The test still asserts exactly one approval for the child's `web_fetch` call; a comment on the new line says why the parent lists it.

Verified on dev 967ed291ad:
- All three nodes fail on plain dev.
- With the fix, `test_console_modal_dismissal.py`, `test_modal_wide_tier.py` and `test_console_agent_bridge_local.py` give 275 passed, at load 46.
- preflight, `ruff --select F`, `Tests/lint/ruff_gate.py` and all of `Tests/CI` (2450 passed, 2 skipped) pass.
- Local review: ready to merge, no Critical or Important findings; its three Minors are fixed (nightly dates, frontmatter, the `web_fetch` comment).
<!-- SECTION:NOTES:END -->
