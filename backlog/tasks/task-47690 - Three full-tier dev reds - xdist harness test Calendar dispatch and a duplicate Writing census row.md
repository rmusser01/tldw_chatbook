---
id: TASK-47690
title: 'Three full-tier dev reds: xdist harness test, Calendar dispatch, and a duplicate Writing census row'
status: Done
assignee:
  - '@claude'
created_date: '2026-12-17 17:04'
updated_date: '2026-12-17 17:04'
labels:
  - ci
  - architecture-review-2026-10-25
dependencies: []
priority: high
references:
  - Tests/CI/test_private_profile_child_deadline.py
  - tldw_chatbook/Calendar_Interop/server_calendar_service.py
  - tldw_chatbook/Chat/console_trace_provenance.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Three tests fail on dev 4b2bd65944 for every PR that selects the full tier. Each came from a merge whose own run skipped the lane. They failed Roleplay frame B3's (#3981) queue run 50090841947, which evicted it at 16:59Z.

1. `Tests/CI/test_private_profile_child_deadline.py::test_an_xdist_worker_fails_each_refused_case_at_setup`, in the PR Fast Lane: "Error importing plugin xdist.plugin: No module named 'xdist'". It was added by 5f66c49715 (TASK-47114). The test runs a pytest child with `-p xdist.plugin`, and the PR Fast Lane installs no xdist. It passes locally, where the venv has xdist.
2. `Tests/Research/test_server_research_search_service.py::test_no_interop_module_calls_private_client_request`, in the PR lane (recovered suites). It names `Calendar_Interop/server_calendar_service.py`, from Calendar #4193: `getattr(client, spec.client_method)` matches the test's dynamic-getattr guard for client-named receivers.
3. `Tests/Chat/test_console_request_provenance_routes.py::test_gateway_callsite_census_matches_ast_discovery_bidirectionally`, in the PR Fast Lane. Writing's `_consume_gateway_stream` `stream_chat` call is listed twice in `CONSOLE_GATEWAY_CALLSITE_CENSUS`, against one real call site. b2b42acfc8 and 43cc3928d5 each added the same record, a merge race.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The xdist harness test skips where xdist is not installed and still runs where it is.
- [x] #2 No `*_Interop` module trips the private-request guard, and Calendar's operations still dispatch to the client methods its specs name.
- [x] #3 The gateway call-site census lists Writing's stream once, matching the code.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Confirm each red on dev alone, and look for an open fix (none; #4250 happens to drop the same census row, unarmed since 01:40Z).
2. Apply the smallest fix that follows an existing precedent in each case.
3. Run the three files, the client-protocol scan and the Calendar tests; preflight.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
1. **xdist test:** `pytest.importorskip("xdist")` at the top of the test, the same line `Tests/CI/test_git_repository_env_isolation.py` uses ("the PR fast lane installs no xdist"). The derived-artifacts `Tests/CI` lane installs pytest-xdist (TASK-42628), so the test still runs there.
   - Locally it passes with xdist installed.
   - A local no-xdist reproduction did not take: the test's child run resets `PYTHONPATH`, and the blocker's `-p` flags never reached pytest. So the skip is evidenced by this PR's own PR Fast Lane run, not locally.
2. **Calendar dispatch:** `getattr(self._require_client(), spec.client_method)`, the form `server_kanban_service` already uses.
   - The research guard is a coarse regex over client-named receivers; its own comment says a static check cannot close dynamic dispatch. The real guarantee is the client-protocol scan, which resolves every `spec.client_method` literal through `CALENDAR_OPERATION_SPECS` and checks it against `ServerCalendarClient` (green).
   - Behaviour is unchanged: the same method resolved from the same client.
3. **Writing census:** the trailing duplicate `GatewayCallsiteRecord` for `writing_assistant_controller._consume_gateway_stream` is deleted.

Evidence (plain pytest, isolated profile):
- On dev, items 2 and 3 fail; item 1 passes locally and fails only in CI.
- After: the three files plus `Tests/Architecture/test_server_service_client_protocols.py` and `Tests/Calendar`: 214 passed, 3 skipped.
- Preflight is green.

All three reds exist on dev, and this change fixes them.
<!-- SECTION:NOTES:END -->
