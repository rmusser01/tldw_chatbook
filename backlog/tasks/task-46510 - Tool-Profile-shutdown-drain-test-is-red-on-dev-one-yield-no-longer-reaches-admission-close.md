---
id: TASK-46510
title: Tool Profile shutdown drain test is red on dev - one yield no longer reaches admission close
status: Done
assignee: []
created_date: '2026-12-13 01:50'
labels:
  - dev-red
  - tests
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/UI/test_tool_profile_app_ownership.py::test_tool_writes_drain_before_a_later_owner_can_fail` fails on dev dc428ba9d5 with `DID NOT RAISE ToolProfileWriteUnavailable`. The test starts app shutdown, yields once, and expects new Tool Profile writes to be refused. App shutdown now awaits the project index, actor-pack recovery and the workflow session before it closes Tool Profile admission, so a single yield returns before admission closes and the second write is admitted.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The test passes on dev without weakening what it checks: admission refuses during shutdown, admitted writes drain before a later owner runs
- [x] #2 The test still fails when shutdown does not drain admitted writes
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The test now waits, bounded at 5 s, until the app marks Tool Profile operations closed, instead of one `sleep(0)`. The flag and `close_admission()` are set in the same synchronous step, so admission is closed once the flag is seen. Every assertion is unchanged.

Verified 2026-12-13 on dev dc428ba9d5, serially:
- before: 1 failed, 3 passed (`DID NOT RAISE`);
- after: 4 passed;
- control (shutdown skips `close_and_drain()`): fails at `assert not shutdown.done() and later == []`. Removing only `close_admission()` is not a control: `close_and_drain()` closes admission too.
<!-- SECTION:NOTES:END -->
