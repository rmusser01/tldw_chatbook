---
id: TASK-43750
title: "Directory-bootstrap Tests/DB nodes run before sandboxed targets in the sandboxed Console P0 step, and the order pin cannot see them"
status: To Do
assignee: []
created_date: '2026-12-01 01:57'
updated_date: '2026-12-01 01:57'
labels:
- follow-up
- ci
- tests
priority: low
references:
- .github/workflows/derived-artifacts.yml
- Tests/CI/test_console_p0_regression_gate.py
- Tests/conftest.py
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by round 30's lanes review (round 2, 2026-11-30, on fu/r30-ci c6722a4e9a). It was already so on dev a1e85a8fc9.

`Tests/conftest.py` keeps the bootstrap profile for every test whose directory is `Tests/DB` or `Tests/ChaChaNotesDB` (`keep_bootstrap_profile`: `request.node.path.parent.name in {"DB", "ChaChaNotesDB"}`). In console-p0-gate's "Run the sandboxed Console P0 regression tests" step, four such targets run before sandboxed ones, against the step's order rule (sandboxed first, bootstrap_profile last; TASK-32873):
- target 9, `Tests/DB/test_chachanotes_v74_auxiliary_failure_reason.py`, is followed by the sandboxed UI and Chat targets;
- targets 24, 25 and 28 are `Tests/DB/test_response_rules_migration.py`'s two nodes and `Tests/DB/test_private_sqlite_inventory.py`'s node.

`test_no_sandboxed_target_follows_a_bootstrap_profile_one` and the split pin rely on `_uses_bootstrap_profile` in `Tests/CI/test_console_p0_regression_gate.py`. That helper reads the marker and the conftest's file-name set, but not the directory rule, so the pin passes. The order was harmless in the runs seen. The reviewer's `order2.py` (pin rule plus directory rule) found no other step of console-p0-gate, architecture-guards or the Dreams admission step with this problem.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 `_uses_bootstrap_profile` also applies the conftest's directory rule, with a test that a Tests/DB target counts
- [ ] #2 The sandboxed step lists its Tests/DB targets after every sandboxed target (or they move to a bootstrap step), and the pins match
<!-- AC:END -->
