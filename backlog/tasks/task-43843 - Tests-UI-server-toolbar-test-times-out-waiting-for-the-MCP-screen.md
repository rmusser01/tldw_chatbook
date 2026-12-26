---
id: TASK-43843
title: "Tests/UI server-toolbar visibility test times out waiting for the MCP screen: on every run on one machine, intermittently in CI"
status: To Do
assignee: []
created_date: '2026-12-01 15:40'
updated_date: '2026-12-01 15:40'
labels:
- follow-up
- ci
- tests
- flaky
priority: low
references:
- Tests/UI/test_mcp_server_action_ownership.py
- Tests/UI/test_tool_profile_review_lifetime.py
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/UI/test_mcp_server_action_ownership.py::test_server_toolbar_and_confirmation_are_fully_visible` fails with `TimeoutError` from `_wait` (`Tests/UI/test_tool_profile_review_lifetime.py:28`, a 5 s budget) at the test's line 218:

```python
await app.handle_screen_navigation(NavigateToScreen("mcp"))
await _wait(pilot, lambda: getattr(app.screen, "screen_name", None) == "mcp")
```

The wait before it (the initial screen pushed) passes; the MCP screen never reports `screen_name == "mcp"` within 5 s. All four cases fail: both sizes (80x24 and 170x48) and both themes.

Where it was seen (2026-12-01):
- **In CI, once.** "Dev smoke and affected contracts" on PR #3860, run for head `81fcd475fb`, all four cases. The same job passed on that PR's next run (head `909d3b28c4`).
- **On one machine, every run.** All four cases fail in about 9 s each, on a clean `origin/dev` checkout (`b6af34c6f1`, no local changes) as well as on that PR's branch, so it is not a regression from the branch.

Not known: why the navigation does not complete within the budget, and whether the CI failure and the local one have the same cause. The test runs under `private_profile_test`. The test file last changed on dev on 2026-09-20 (`4b61a5ca8f`).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 On the machine where all four cases fail on every run, the cause of the 5 s wait at line 218 is identified and recorded here, with the evidence that shows it.
- [ ] #2 The four cases pass on three consecutive runs of a PR lane in CI, and on the clean checkout where they fail today, or the test is retired or quarantined with a recorded reason.
- [ ] #3 If the product rather than the test is at fault, the product defect is filed as its own task and linked here.
<!-- AC:END -->
