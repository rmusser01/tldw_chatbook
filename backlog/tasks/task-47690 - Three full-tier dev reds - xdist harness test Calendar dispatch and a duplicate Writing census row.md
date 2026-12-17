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
  - Tests/Architecture/test_server_service_client_protocols.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Three tests fail on dev 4b2bd65944 for every PR that selects the full tier. Each came from a merge whose own run skipped the lane. Together with the backup-owner red that #4263 fixes, they failed Roleplay frame B3's (#3981) queue run 50090841947, and the queue evicted #3981 at 16:59Z.

1. `Tests/CI/test_private_profile_child_deadline.py::test_an_xdist_worker_fails_each_refused_case_at_setup`, in the PR Fast Lane: "Error importing plugin xdist.plugin: No module named 'xdist'". It was added by 5f66c49715 (TASK-47114). The test runs a pytest child with `-p xdist.plugin`, and the full-tier PR Fast Lane installs no xdist.
2. `Tests/Research/test_server_research_search_service.py::test_no_interop_module_calls_private_client_request`, in the PR Fast Lane (a rider). It names `Calendar_Interop/server_calendar_service.py`, from Calendar #4193, because `getattr(client, spec.client_method)` matches its guard on client-named receivers.
3. `Tests/Chat/test_console_request_provenance_routes.py::test_gateway_callsite_census_matches_ast_discovery_bidirectionally`, in the PR lane (recovered suites). Writing's `_consume_gateway_stream` `stream_chat` record appears twice in `CONSOLE_GATEWAY_CALLSITE_CENSUS`, against one real call site. b2b42acfc8 and 43cc3928d5 each added it, a merge race.

The fourth red in that run, `test_backup_owner_inventory.py`, is not part of this task; #4263 fixes it. B3 needs both PRs.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The xdist harness test skips where xdist is not installed and still runs where it is (the dev-light `Tests/CI` run installs xdist).
- [x] #2 No `*_Interop` module trips the private-request guard, and Calendar's operations still dispatch to the client methods its specs name.
- [x] #3 No service's client Protocol may list a private (`_`-prefixed) member, so a spec-driven dispatch cannot reach `_request`; a test fails when one does.
- [x] #4 The gateway call-site census lists Writing's stream once, matching the code.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Confirm each red on dev alone, and look for an open fix. There was none, except that #4250, unarmed since 01:40Z, happens to drop the same census record.
2. Apply the smallest fix that follows an existing precedent in each case.
3. Close the gap the Calendar fix exposes: the regex guard cannot see a spec-driven `getattr`, so the protocol scan must refuse private members.
4. Run the three files, the client-protocol scan and the Calendar tests; preflight.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
1. **xdist test:** `pytest.importorskip("xdist")` at the top of the test, the same line `Tests/CI/test_git_repository_env_isolation.py` uses.
   - The dev-light job installs pytest-xdist, and `scripts/ci/run_light.py` runs `Tests/CI` with `-n 4`, so the test still runs on every light run and nightly.
   - Full-tier runs (`ci:full` PRs, PRs into main) now skip it. They could not run it before either, and failed instead.
   - Locally it passes with xdist installed. A local no-xdist reproduction did not take, so AC #1's skip is to be confirmed on this PR's own PR Fast Lane run.
2. **Calendar dispatch:** `getattr(self._require_client(), spec.client_method)`, the form `server_kanban_service` already uses. Behaviour is identical: `_require_client()` is called once per `invoke`, at the same point.
   - **This alone only dodges the guard's regex.** That regex matches a client-named name directly followed by a comma.
   - The client-protocol scan did not cover the guarded property either. It checks that a dispatched name is a Protocol member that `TLDWAPIClient` has, and `_request` passes both checks (review finding).
3. **Private-member rule (AC #3):** `test_service_protocol_lists_exactly_its_client_calls` now also fails when a Protocol lists a `_`-prefixed member (`protocol_private_members`). This closes the gap for Calendar and Kanban alike.
   - Tested first: `test_a_private_protocol_member_is_reported` failed with a `NameError` before the helper existed.
   - Mutation P1 adds a Calendar spec naming `_request` plus a matching Protocol member. The research regex stays green, and the new assertion fails ("Protocol lists private client members: ['_request']").
   - All 45 client Protocols pass.
4. **Writing census:** the trailing duplicate `GatewayCallsiteRecord` for `writing_assistant_controller._consume_gateway_stream` is deleted. It is field-identical to the kept record, and there is one `stream_chat` call, at line 421.

Evidence (plain pytest, isolated profile):
- On dev, items 2 and 4 fail; item 1 passes locally and fails only in CI.
- After the first commit, the three files plus `Tests/Architecture/test_server_service_client_protocols.py` and `Tests/Calendar`: 214 passed, 3 skipped.
- After the second, the protocol file passes 99.
- Preflight is green.
- An Opus review approved the PR and found the regex-only Calendar fix, the swapped lanes and the missing fourth red; all three are corrected here.

All of these reds exist on dev, and this change fixes them.
<!-- SECTION:NOTES:END -->
