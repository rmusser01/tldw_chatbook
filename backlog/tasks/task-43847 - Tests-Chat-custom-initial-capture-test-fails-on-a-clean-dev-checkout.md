---
id: TASK-43847
title: "Tests/Chat test_custom_initial_capture_keeps_its_original_sync_route fails on a clean origin/dev checkout on one machine: the snapshot's MCP capture mapping is empty"
status: To Do
assignee: []
created_date: '2026-12-01 15:40'
updated_date: '2026-12-01 15:40'
labels:
- follow-up
- tests
priority: low
references:
- Tests/Chat/test_console_composition_tool_ceiling.py
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/Chat/test_console_composition_tool_ceiling.py::test_custom_initial_capture_keeps_its_original_sync_route` fails on a clean `origin/dev` checkout (`b6af34c6f1`, no local changes, 2026-12-01) with:

```text
AssertionError: assert 'local:one::first' in mappingproxy({})
 +  where mappingproxy({}) = ConsoleTurnConfigurationSnapshot(session_id=..., persona_policy_rules=(), tool_policy_profile_id='default', mcp_definition_capture='captured').mc...
```

It is deterministic on that machine: it fails the same way on the PR branch built on that commit. The attribute name after `.mc` is cut off in pytest's output; the test was not read further before filing.

This is the weakest of the five tasks filed together, and the first step is to find out whether it is real:
- **No CI observation either way.** This file was not selected by the "Dev smoke and affected contracts" lane on PR #3860 (checked in that job's log), so CI has neither passed nor failed it here.
- **The machine is not a clean environment.** On the same machine, tests that boot the app against the real profile report `RecoveryRequired: raw_source_selection_changed`. Whether that is related to this failure is a guess, not a finding.

Not known: whether the test fails anywhere other than that machine.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The test is run on a second machine and in a CI lane, and the result of each is recorded here.
- [ ] #2 If it fails outside the original machine, the cause is identified, fixed and recorded here.
- [ ] #3 If it fails only on the original machine, the machine-specific trigger is identified and recorded here, and the test is either made robust to it or documents why it cannot be.
<!-- AC:END -->
