---
id: TASK-44332
title: tldw-cli --serve returns success when the optional web dependencies are missing
status: Done
created_date: 2026-12-02 17:29
priority: medium
references:
- tldw_chatbook/app_entry.py
- tldw_chatbook/cli.py
- tldw_chatbook/Web_Server/serve.py
assignee:
- '@codex'
updated_date: 2026-12-02 19:30
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding PKG-06 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Request web serving with an installation that lacks the optional textual-serve dependency. The process logs that it cannot start the server, but returns 0. Service supervisors, startup scripts and health automation can interpret the failed launch as successful.

Reached through The published tldw-cli entry point calls cli.main_cli_runner, which returns the app_entry main_cli_runner result to the generated console script. The alternative tldw-serve entry and python -m tldw_chatbook.app also expose server startup.. Affected code is main_cli_runner (app_entry.py:726–737), run_web_server (serve.py:2558).

Evidence (measured). From the staged wheel in an isolated profile, a dependency-boundary shim made only textual_serve unavailable. tldw-cli --serve printed the unavailable message and exited 0. tldw-serve and python -m tldw_chatbook.app --serve printed the corresponding error and exited 1. An audit hook prohibited socket bind/connect; none was attempted.

Smallest improvement. Propagate a nonzero startup status through the shared --serve unavailability path consistently with the standalone server command.

Related work. Searched check_web_server_available, tldw-cli --serve, web availability, command exit codes and missing web dependencies in active, Done, archived and draft tasks. The closest release entry-point checks verify help and successful dispatch. No matching failure-status follow-up found.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 With the web extra absent, both published server entry routes report the missing dependency and return a nonzero exit status.
- [x] #2 The module invocation reports the same availability outcome, and --help continues to return 0.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Run all packaged web server entry routes with textual-serve absent in an isolated profile. Check missing-extra, help and successful dispatch.

ADR required: no
ADR path: N/A
Reason: Restore established launch arguments, optional components and process exit codes.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The installed tldw-cli now returns status 1 for missing web support. Isolated subprocesses loading a staged wheel checked tldw-cli, tldw-serve and the module entry with textual-serve absent. All three returned 1 with a diagnostic and all three help commands returned 0. An offline check excluded socket use.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
