---
id: TASK-41044
title: "Server research search probes a client method that never existed"
status: Done
assignee:
- '@claude'
created_date: 2026-11-15 02:03
updated_date: 2026-11-28 20:21
labels:
- follow-up
- architecture-review-2026-10-25
- cleanup
- research
priority: low
references:
- tldw_chatbook/Research_Interop/server_research_search_service.py
- Tests/Architecture/test_server_service_client_protocols.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Research_Interop/server_research_search_service.py:150` reads `getattr(client, "run_research_websearch", None)` and falls back to `research_websearch`. `TLDWAPIClient` has never had `run_research_websearch`, so the fallback always runs.

The probe exists only for test fakes (`Tests/Research_Interop/test_research_search_scope_service.py`). It is also the one `ABSENT_PROBES` entry in `Tests/Architecture/test_server_service_client_protocols.py`.

Found by TASK-36953.1 and endorsed by its review; still present on dev ecad404bd4 (2026-11-15).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The service calls `research_websearch` directly
- [x] #2 Neither the test fakes nor `ABSENT_PROBES` name `run_research_websearch`
- [x] #3 The research search and client-protocol tests pass
<!-- AC:END -->

## Implementation Plan

1. Still present on dev cf788f548e: the probe (`server_research_search_service.py:150`), the fake's `run_research_websearch` and its two call-name assertions, and the one `ABSENT_PROBES` row. The service Protocol already lists only `research_websearch`.
2. Remove the `ABSENT_PROBES` mechanism from `Tests/Architecture/test_server_service_client_protocols.py` (the table, its use in the scan, its table check). With the probe still in place this must go red: the scan then counts `run_research_websearch` as a use the Protocol does not list.
3. Make `websearch` call `client.research_websearch(request)` directly.
4. Rename the fake's method and its assertions to `research_websearch`.
5. Run the research search and client-protocol tests (the Architecture file serially).

## Implementation Notes

- `ServerResearchSearchService.websearch` now calls `client.research_websearch(request)`. The dead `getattr(client, "run_research_websearch", None)` probe is gone (it also cleared ruff B009 on that line).
- The fake in `Tests/Research_Interop/test_research_search_scope_service.py` defines `research_websearch`, and its two call-name assertions expect it. Nothing in `Tests/` names `run_research_websearch` any more.
- Ruff ratchet: the probe line was a B009 finding (76 to 75 at head). `Tests/lint/ruff_baseline.txt`'s `B009` row is lowered from 79 to the measured 75 in this commit; the other 3 were dev's own unlocked gain.
- `ABSENT_PROBES` was removed, not emptied: its only row was this probe. An empty table would have left its `<= paths` check trivially true. The scan now counts a 3-argument `getattr(client, name, None)` like any other use. A future dead probe therefore fails `test_service_protocol_lists_exactly_its_client_calls` until the Protocol lists the method, and then `test_protocol_lists_only_methods_the_client_defines` fails too. The service Protocol already listed only `research_websearch`, so it needed no edit.
- Red/green: with the mechanism removed and the probe still in place, `test_service_protocol_lists_exactly_its_client_calls[server_research_search_service.py]` failed with "calls client methods its Protocol does not list: ['run_research_websearch']" (1 failed, 91 passed). After the service fix, 92 passed (serial).
- Covering runs: `Tests/Research_Interop/`, `Tests/Research/test_server_research_search_service.py`, `Tests/Research/test_app_research_wiring.py` and `Tests/tldw_api/test_research_search_client.py` gave 26 passed and 3 failed. All 3 fail on `RecoveryRequired: raw_source_selection_changed` and fail identically at base cf788f548e with the same command. `test_server_research_search_service.py` passed in full (10) under a temporary `bootstrap_profile` marker, which was then removed.
- Files: `tldw_chatbook/Research_Interop/server_research_search_service.py`, `Tests/Research_Interop/test_research_search_scope_service.py`, `Tests/Architecture/test_server_service_client_protocols.py`.

