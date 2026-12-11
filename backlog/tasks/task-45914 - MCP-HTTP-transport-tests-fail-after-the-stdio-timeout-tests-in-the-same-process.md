---
id: TASK-45914
title: MCP HTTP transport tests fail after the stdio timeout tests in the same process
status: Done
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
- [x] #1 The state that leaks from the stdio timeout tests into the HTTP transport tests is named, with evidence
- [x] #2 Running test_stdio_request_timeout.py and then the two HTTP files in one process passes every node, and the leak is fixed at its source (test or product, as the cause decides)
- [x] #3 A check fails if the leak comes back
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The leak is a class definition, not runtime state.
- `tldw_chatbook/MCP/streamable_http.py` does `from .client import _StdioJSONRPCConnection` and defines `class StreamableHTTPConnection(_StdioJSONRPCConnection)`.
- `client.py` imports `streamable_http` lazily at three sites. The one every disconnect reaches is `_finish_connection_cleanup` (`client.py:2267`, via `disconnect_all` / `disconnect_from_server`), and that is how the stdio test reached it. The other two are the HTTP profile connect path and the maintenance drain/settle path.
- `test_stdio_request_timeout.py::test_configured_timeout_reaches_stdio_session` monkeypatches `client_module._StdioJSONRPCConnection` to its `_RecordingSession` fake, then connects. When that is the process's first import of `streamable_http`, the HTTP class is built on the fake and stays that way after the monkeypatch is undone.
- Every later HTTP connect then fails in capability discovery with `AttributeError: 'StreamableHTTPConnection' object has no attribute 'list_resources'`. `connect_to_server` swallows the message as `mcp_connection_failed`.

The pair `test_configured_timeout_reaches_stdio_session` then any HTTP node reproduces it. Each of the other five stdio tests leaves the HTTP node green.

Fix, at the source in the test: import `streamable_http` before any test patches the base. The same test now asserts `_RecordingSession.__subclasses__() == []` after its patch window. That check fails if anything subclasses the fake while it stands in (negative control: without the pre-import, the test fails alone). The product needs no change; a lazy import binding a module attribute is ordinary.

Review found that `Tests/MCP/test_client_catalog_pagination.py` swaps the same base for local fake classes at 11 sites, and its first test disconnects inside the swap. So running that file and then `test_streamable_http.py` reproduced the leak with the stdio fix in place: 72 failed / 152 passed. That file now pre-imports `streamable_http` too, and an autouse fixture asserts after each test that `StreamableHTTPConnection`'s base is still the real `_StdioJSONRPCConnection`. That fixture does not depend on the pre-import. `Tests/MCP/test_mcp_unified_stdio.py` swaps in a plain function, so a class built on it fails to build and nothing is cached; it cannot leak. No other test in `Tests/` replaces this base. A shared `Tests/MCP/conftest.py` would be more general, but a conftest change puts the PR on the full CI tier (`scripts/ci/tier_policy.py` `FULL_NAMES`), which runs every known dev red; the two per-file guards cover every swapping file that exists today.

Verification (dev d8e6e3b175):
- Serial run of the stdio timeout file, then `test_streamable_http.py`, then `Tests/Plugins/test_owned_mcp_tools.py`: 80 failed / 56 passed on dev, 136 passed on the branch.
- `Tests/MCP` plus `test_owned_mcp_tools.py` at `-n 4`: 60 failed on dev, 22-23 on the branch, with 39 dev failures gone (34 streamable_http, 3 owned_mcp_tools, 1 transport_auth, 1 media_db_path).
- The one branch-only failure, `test_control_plane_tool_execute.py::test_agent_bridge_outer_timeout_has_one_bridge_owned_audit_row`, came from a 19-minute run under heavy load and passes alone 3/3.
- After review (base 82280a724f): the catalog file then `test_streamable_http.py`, serially, 224 passed (unfixed: 72 failed). Negative control: with the catalog file's pre-import removed, that file alone gives 139 teardown errors from the new guard ("StreamableHTTPConnection was built on a test's fake"), starting at `test_init_failure_retains_private_owner_until_retry_reaps_child`; restored byte for byte.
- The remaining reds are the same as on dev (redirect-family files such as `test_store_default_paths.py`, TASK-45911 territory).
<!-- SECTION:NOTES:END -->
