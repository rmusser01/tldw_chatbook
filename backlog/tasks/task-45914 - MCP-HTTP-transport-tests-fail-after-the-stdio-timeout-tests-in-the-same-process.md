---
id: TASK-45914
title: MCP HTTP transport tests fail after the stdio timeout tests in the same process
status: To Do
assignee: []
created_date: '2026-12-11 12:23'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - tests
dependencies: []
priority: low
references:
  - Tests/MCP/test_streamable_http.py
  - Tests/MCP/test_owned_mcp_tools.py
  - Tests/MCP/test_stdio_request_timeout.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found while fixing TASK-43105 (dev 2bb0e6277d, 2026-12-11). In covering runs, 14 `Tests/MCP/test_streamable_http.py` nodes and 3 `Tests/MCP/test_owned_mcp_tools.py` nodes failed depending on test order. The two HTTP files alone pass (129 passed). At the base commit, running `Tests/MCP/test_stdio_request_timeout.py` first in the same process makes the HTTP connects fail. A fixed-order serial run of 8 files gave the same 81 failing ids with and without the TASK-43105 product change, so that change does not cause it. Some process-wide state left by the stdio timeout tests breaks later HTTP transport tests, which hides real results whenever the files share a worker.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The state that leaks from the stdio timeout tests into the HTTP transport tests is named, with evidence
- [ ] #2 Running test_stdio_request_timeout.py and then the two HTTP files in one process passes every node, and the leak is fixed at its source (test or product, as the cause decides)
- [ ] #3 A check fails if the leak comes back
<!-- AC:END -->
