---
id: TASK-43750
title: "Directory-bootstrap Tests/DB nodes run before sandboxed targets in the sandboxed Console P0 step, and the order pin cannot see them"
status: Done
assignee:
- '@claude'
created_date: '2026-12-01 01:57'
updated_date: '2026-12-03 19:02'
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
- [x] #1 `_uses_bootstrap_profile` also applies the conftest's directory rule, with a test that a Tests/DB target counts
- [x] #2 The sandboxed step lists its Tests/DB targets after every sandboxed target (or they move to a bootstrap step), and the pins match
<!-- AC:END -->

## Implementation Plan

1. Read the conftest's directory set (`request.node.path.parent.name in {...}`) the way `_conftest_bootstrap_filenames` reads its file-name set, and apply it in `_uses_bootstrap_profile`; pin that a Tests/DB target counts (red first).
2. Move the sandboxed step's four Tests/DB targets after its last sandboxed target (before the bootstrap trace-recovery file), and update the token-order pin in `Tests/CI/test_response_rules_critical_gate.py`.
3. Let the bootstrap-case pin accept the two mixed steps, whose order the order pin now sees.

## Implementation Notes

Round 31 (ci stream).

- **AC#1.** `_conftest_bootstrap_filenames` takes the compared expression (`left`), so the same AST read gives the conftest's directory set (`request.node.path.parent.name in {"DB", "ChaChaNotesDB"}`); `_uses_bootstrap_profile` applies it. New pin `test_bootstrap_detection_applies_the_conftest_directory_rule`: red first on `assert _uses_bootstrap_profile('Tests/DB/test_chachanotes_v74_auxiliary_failure_reason.py')` (False), green after.
- With the rule alone, the existing pins went red exactly where the description said: `test_no_sandboxed_target_follows_a_bootstrap_profile_one[sandboxed]` (the UI and Chat targets after target 9) and the four Tests/DB P0 cases of `test_bootstrap_profile_p0_tests_stay_out_of_sandboxed_invocations`.
- **AC#2.** The sandboxed step now lists its four Tests/DB targets after its last sandboxed target (the async MCP snapshot file), before the bootstrap trace-recovery file. `Tests/CI/test_response_rules_critical_gate.py`'s token-order pin moves the v74 file to match (the response-rule nodes are SELECTION targets, whose order it does not pin). The bootstrap-case pin now also accepts the two mixed steps (`_MIXED_OK`: sandboxed, restore), whose bootstrap-last order the order pin checks; it still refuses every other sandboxed step.
- Checks (load 26-36): `test_console_p0_regression_gate.py` + `test_response_rules_critical_gate.py` 395 passed; `test_derived_artifacts_workflow.py`, `test_ci_queue_pressure_contract.py`, `test_tiered_ci.py`, `test_self_hosted_runner_routing.py` 861 passed. No runtime change: the same targets run in the same profile, only their order moved.

Files: `.github/workflows/derived-artifacts.yml`, `Tests/CI/test_console_p0_regression_gate.py`, `Tests/CI/test_response_rules_critical_gate.py`.

**Review round 1 (2026-12-03).** `_uses_bootstrap_profile` read the 2,550-line conftest twice per call once the directory rule joined it. `_conftest_bootstrap_filenames` is now `@lru_cache`d per (file, expression): loading the module through its spec, as `test_ci_queue_pressure_contract.py` does, went from 2.69 s to 0.67 s (measured through the scratch wrapper at load ~18).

