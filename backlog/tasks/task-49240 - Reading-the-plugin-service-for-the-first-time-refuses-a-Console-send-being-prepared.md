---
id: TASK-49240
title: Reading the plugin service for the first time refuses a Console send being prepared
status: Done
assignee:
- '@claude'
created_date: '2026-12-25 10:20'
labels:
- bug
- console
dependencies: []
references:
- tldw_chatbook/Chat/console_configuration_preparation.py
- tldw_chatbook/Skills_Interop/local_skills_service.py
- tldw_chatbook/UI/Console_Modules/tools_inspector_wiring.py
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A Console send can be refused with "Chat or settings changed while preparing Send. Your draft was kept; send again." although the user changed nothing. The app builds its plugin service the first time something reads it. If that happens while a send is capturing its configuration, the send takes the new service for a changed source. Opening the Inspector's Tools section just before the first send of a run is enough. Found while investigating TASK-49013; it is not the known cause of that CI failure.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A send is answered when the app builds its plugin service for the first time while that send is prepared, on the ordinary and the received route.
- [x] #2 A send is still refused when a recorded plugin service is replaced during its preparation, or when a service the app did not build appears.
- [x] #3 A send that is prepared does not build the plugin service itself.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. List what builds the service and measure on a mounted Console which of it can run during a send.
2. Add failing tests for the first build on both routes, with a replaced and a foreign service as controls.
3. Treat the app's own first build as no change where a capture re-reads its sources.
4. Run the affected test files and preflight.

ADR required: no
Reason: applies the existing rule for the skill trust service to the plugin service.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
A send now treats the app's own first build of its plugin service as no change.

**Can a user cause it?** Yes, on the mounted Console with a real Enter, on both routes. Open the Inspector's Tools section, then press Enter before its inventory has loaded: the inventory reads the plugin service on a worker thread, and the old code refused the send. It needs the first read of the process, so it can happen once per run.

Pointing at Send does not cause it. Working out the price does read the service, but Send is disabled as soon as Enter is acknowledged, and a disabled Send shows no price.

**Cause.** A capture records its sources without building any (`_ready_published_plugin`), then reads them again and compares. A service that did not exist at the first read and did at the second counted as a changed source.

**Fix.** `_source_references` takes the earlier read (`_captured`). If that had no plugin service and the current one is the app's own, the plugin source is unchanged. All five places that read again pass it. The skill trust service already had this rule. A replaced service, or one the app did not build, still refuses the send. The change is in `Chat/console_configuration_preparation.py`.

Building the service before every capture was rejected: it would do that work on the UI loop, and `test_exact_stock_cold_plugin_factory_is_not_called_for_published_read` pins that a capture never builds it.

**Tests.** `test_the_first_plugin_build_during_a_send_does_not_refuse_it` (mounted, both routes) and the `first_build` cases of `test_only_the_apps_first_plugin_build_may_happen_during_a_capture` fail on the old code and pass now. The `replaced` and `foreign` cases pass on both. The affected suites had other failures on a heavily loaded machine; each failing test was run again on the old and the new code, and none failed only on the new code.

Not checked in a live terminal session. The cause of TASK-49013 is still unknown.
<!-- SECTION:NOTES:END -->
