---
id: TASK-47843
title: Resolve a self-hosted model's context window before it decides the tool plan
status: In Progress
created_date: 2026-12-19 20:37
labels:
- console
- agents
- ux
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A 2026-12-19 live UX walkthrough (Console, llama.cpp serving a 262,144-token Qwen 27B) found every Console send planned against the unverified 32,000-token fallback and the 4,096-token unverified self-hosted plan: the window is probed only in the background after a send and a successful probe is kept for 60 s, so plain chat sent zero tools and full-tools chats got a compact find/load surface with a 3,072-token input ceiling that failed two rounds later with 'request exceeds model context budget'. Settings showed 'override · nothing detected' while the server reported n_ctx. A user running a local model cannot get tools or a working agent run without hand-entering a context window.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A context window the server reported stays in effect for later sends after the probe cache's freshness window passes, while a refresh still runs in the background (no send waits on metadata)
- [ ] #2 Choosing a provider/model for a chat or opening a session starts the context-window probe, so the first send after selection can use the server-reported window
- [ ] #3 With a llama.cpp server reporting n_ctx, a Console send made after selection advertises the direct tool surface instead of the 4,096-token compact or empty plan (regression test)
- [ ] #4 Existing behaviour that a send never waits on metadata stays pinned
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Regression tests first (RED): cache keeps a server-reported window past its freshness TTL, a failed re-probe keeps it, other targets never borrow it; opening a chat / choosing a model starts the probe with no send; a chat opened before `_ui_ready` is probed only after it; a llama.cpp send after selection (past the TTL) carries the served 262,144 window and plans the direct tool surface (window stated explicitly, TASK-45920).
2. `ContextWindowCache` (Chat/console_context_window.py): `cached()` returns the last server-reported value for the exact target regardless of age; `needs_refresh()` keeps the TTL so the send path still re-probes in the background; a probe that finds no window keeps the previous success. Key (owner, family, models URL, model, credential digest) is unchanged.
3. Selection trigger: the store calls a new `on_session_settings_changed(session_id)` slot from `_bump_settings_revision` (every settings write: switcher, Chat settings, prompts, endpoint adoption, mobile); the runtime wires it and also calls the warm from `_on_active_session_changed` (open/restore/new chat). The warm (resident `console_provider_support`) schedules a task that waits for `_ui_ready` (ADR-097 census), then calls the gateway's existing `_schedule_context_window_refresh(_context_window_target(settings))` for server-reported families only. Never blocks, never raises. Gateway file untouched (at its size budget; sibling tasks edit it).
4. Update Docs/User_Guide/console/agent-runs-and-tools.md (the "planned as 4,096 tokens" sentence).
5. Run touched/importer test files (-n 4), size ratchets serially (compare to base reds by node id), ruff F + ruff_gate.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->

<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
