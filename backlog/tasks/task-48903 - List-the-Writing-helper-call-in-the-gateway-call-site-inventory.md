---
id: TASK-48903
title: List the Writing helper call in the gateway call-site inventory
status: Done
assignee:
- '@claude'
created_date: 2026-12-25 00:31
updated_date: 2026-12-25 01:31
labels:
- testing
- writing
- bug
dependencies: []
priority: high
references:
- tldw_chatbook/Chat/console_trace_provenance.py
- tldw_chatbook/UI/Writing_Modules/writing_assistant_controller.py
- Tests/Chat/test_console_request_provenance_routes.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The inventory of model calls that can enter Console tracing is incomplete on `dev`, so `test_gateway_callsite_census_matches_ast_discovery_bidirectionally` fails there. The test runs only in the full CI tier, not the light one, so the change that caused it merged without showing the failure, and pull requests that do run the full tier, such as #3981, fail for something they did not change.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The inventory lists every gateway call in the app, and its test passes
- [x] #2 It is established whether the unlisted call is meant to be traced, and its entry says so
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Find the commit that added the unlisted call, and what the call passes for tracing.
2. Add the matching entry, or fix the call if it should be traced.
3. Run the inventory test, the other tests that use the inventory's module, the Writing helper's tests, Ruff and preflight.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Cause.** 690d1d23bb gave the Writing helper its own model call, in `_collect_isolated_stream`, without listing it in `CONSOLE_GATEWAY_CALLSITE_CENSUS`.

**Is it meant to be traced?** No. It passes `route=None`, capture stays off by default, and `complete_isolated_messages` builds its gateway without a trace recorder. `Docs/Development/console-request-provenance-route-census.md` already names this file among the excluded users of the gateway.

**Change.** One entry in `tldw_chatbook/Chat/console_trace_provenance.py`, excluded and with no routes, like `_consume_gateway_stream`. Data only; no behaviour changes.

**Verification (2026-12-25, scratch profile).** On dev 7160e61f4b: the inventory test file, the route capture and trace projection tests, Ruff, the Ruff gate and preflight pass. With the same change on dev dec03fe2b7: the inventory test failed before it, and 39 Writing tests and 175 CI contract tests pass after it. The rest of the full-tier CI job was not run locally.
<!-- SECTION:NOTES:END -->
