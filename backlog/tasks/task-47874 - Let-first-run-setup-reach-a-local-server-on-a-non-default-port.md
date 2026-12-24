---
id: TASK-47874
title: Let first-run setup reach a local server on a non-default port
status: Done
created_date: 2026-12-19 21:20
labels:
- first-run
- providers
- ux
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). First-run auto-detect probes a fixed port list; it found a server on :8080 but would not find one on :9931. Trace and record the cause (file:line) before changing behaviour.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 First-run setup offers a plain way to enter a local server address when auto-detect finds nothing suitable, and checks it
- [x] #2 Regression test covers a non-default port
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Trace why :9931 is never found and whether a manual address path already exists.
2. Failing test: no-server state names the typed-address path, and that path probes the typed port.
3. Make the existing path discoverable from 'nothing answered' (no second address entry); update the pinned copy test and First_Run_Setup.md.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Cause (base f8f53b7bbd): auto-detect probes a fixed list only. `build_local_server_candidates` (tldw_chatbook/Chat/local_server_discovery.py:385-440) adds 127.0.0.1/localhost :8080 and :9099 (llama.cpp), :11434 (Ollama), `ENGINE_DISCOVERY_DEFAULTS` (:54; LM Studio 1234, Jan 1337, KoboldCpp 5001) and configured endpoints; nothing else is scanned, so :9931 is never found. A manual path already exists: picking an engine shows its Endpoint field and Test connection (tldw_chatbook/UI/Wizards/first_run_provider_step.py:285-310), which probes any typed address. But the 'nothing answered' copy (tldw_chatbook/UI/Wizards/first_run_provider_detection.py:196-199) never points to it and the Endpoint field stays hidden until an engine is picked, so the path is undiscoverable.

Fix: the 'nothing answered' line now ends "On another port? Pick its engine, type its address in Endpoint and press Test connection." -- the existing Endpoint + Test connection path, made discoverable; no second address entry was added. Test connection probes the typed address (test pins :9931).
- Pinned copy updated deliberately: `test_no_local_server_lists_the_addresses_checked_and_how_to_go_on` (it pinned the line ending at "nothing answered.").
- Test: `Tests/Wizards/test_first_run_provider_detection.py::test_a_server_on_another_port_is_reached_by_typing_its_address` (scan stubbed, probe an AsyncMock; no real ports).
- Docs: `Docs/User_Guide/First_Run_Setup.md` (Local servers).
- Review r1: the hint said "Endpoint" but a local engine's field reads "Server address". `endpoint_field_label` (new, `first_run_provider_detection.py`) is the one rule for the form label and the hint; the test now requires the hint to name the label the form shows.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
