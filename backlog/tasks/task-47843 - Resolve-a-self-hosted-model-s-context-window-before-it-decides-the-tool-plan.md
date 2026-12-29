---
id: TASK-47843
title: Resolve a self-hosted model's context window before it decides the tool plan
status: Done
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
- [x] #1 A context window the server reported stays in effect for later sends after the probe cache's freshness window passes, while a refresh still runs in the background (no send waits on metadata)
- [x] #2 Choosing a provider/model for a chat or opening a session starts the context-window probe, so the first send after selection can use the server-reported window
- [x] #3 With a llama.cpp server reporting n_ctx, a Console send made after selection advertises the direct tool surface instead of the 4,096-token compact or empty plan (regression test)
- [x] #4 Existing behaviour that a send never waits on metadata stays pinned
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
Cause (base df15d46b33): `resolve_for_send` read `cache.cached(target)` and only then scheduled `_schedule_context_window_refresh` (console_provider_gateway.py:4381-4388, :4421), so the first send of a chat never had a server window; and `ContextWindowCache.cached()` dropped a successful answer once `METADATA_SUCCESS_TTL = 60` passed (console_context_window.py:35, :211, written at :275). Without it a self-hosted send fell back to `SYSTEM_CONTEXT_WINDOW = 32000` (Utils/token_counter.py:498) and planned on `UNVERIFIED_PLANNING_WINDOW_TOKENS = 4096` (Agents/first_request_window.py:29).

- Stale-while-revalidate: `cached()` returns the last value this exact target (owner, family, models URL, model, credential digest; key unchanged) reported, at any age. `needs_refresh()` keeps the TTL, so the send path still re-probes in the background. A re-probe that finds no window (server restarting) keeps the previous one.
- Probe on selection: `ConsoleChatStore._bump_settings_revision` (the funnel every settings write already goes through) calls a new `on_session_settings_changed(session_id)` slot (default no-op). `ConsoleRuntime.set_chat_store` wires it to `warm_session_context_window`, and `_on_active_session_changed` calls the same warm when a chat is opened, restored or created. The warm lives in `console_provider_support` (already loaded at boot). It runs on a later loop turn and polls `_ui_ready` every 50 ms before touching serving metadata, so `console_context_window` stays off the ADR-097 boot census. Only server-reported families are probed. It calls the gateway's existing `_context_window_target` / `_schedule_context_window_refresh`, never blocks or raises, and skips a worker-thread write (no running loop); that chat's first send refreshes as before. The gateway file is untouched (at its size budget, and sibling tasks edit it).
- The added debug line logs only the exception class. Diagnostic inventory row for console_provider_support.py re-pinned after `--statements` review (5 -> 6 calls).
- Docs: Docs/User_Guide/console/agent-runs-and-tools.md (the "planned as 4,096 tokens" sentence).
- Tests: 3 in Tests/Chat/test_console_context_window.py (SWR + failed re-probe + cross-target isolation; selection/open starts the probe; pre-`_ui_ready` chat probed only after it), 1 in Tests/Agents/test_first_request_window_honest_plan.py (llama.cpp send after selection, past the TTL, carries 262,144 and plans the direct surface; 32,000 "application fallback" negative control plans compact). Negative control: with base runtime/store the 3 selection tests fail and 89 pass.
- Verification (2026-12-20, branch fix/task-47843-ctxwin on df15d46b33): touched files 92 passed. The 227 direct importer files gave 92 failed / 7701 passed under load ~75. The 95 red ids reran to 68 red on HEAD, and all 68 are also red on base (base: 67 failed, 1 error, plus one base-only red). `test_roleplay_writer_startup_failure_releases_fork_transition[constructor]` crashes the xdist worker on base too. Architecture importers run serially: only chat_screen.py's screen budget is red (24710 > 24690, pre-existing on base), and the TASK-15103 ledger test needed a longer timeout under load. The 300 store-only importer files: 235 failed / 10026 passed under load; 222 reproduce on HEAD, and 221 of those are also red on base. The one HEAD-only red (character avatar settle budget, 55 <= 54 after two pauses) passes 6/6 alone. ruff F clean; ruff_gate RATCHET OK; markup check OK; preflight exit 0.
- Not in scope: the Settings ▸ Providers & Models "unknown here / nothing detected" display reads only the model catalog, not this probe.
**P0 integration review fixes (2026-12-20, `fix/console-local-reasoning-p0`):**

- Major: the warm keyed on the settings' Model, so a llama.cpp chat with a
  blank Model, or one using the configured default, warmed the `""` key and
  its first send still planned on 4,096 tokens. The warm now builds the
  send's own selection (`build_console_provider_selection_from_settings`)
  and resolves it through `resolve_for_send`, which schedules the probe for
  the send's exact target. llama.cpp/llamafile `/props` reports the server's
  own window, so the probe no longer needs a model id (`PER_SERVER_WINDOW_FAMILIES`).
- A kept window lasts at most `STALE_WINDOW_TTLS` (3) TTLs after the server
  last reported it, then reads unverified (Max tokens capped). A probe that
  answers without a window keeps the old value on its original clock rather
  than relabelling it fresh server metadata.
- A settings write on a worker thread's own `asyncio.run` loop warmed on that
  loop, whose closing cancelled the probe and left a failure-TTL record. The
  warm now goes to the app's loop with `call_soon_threadsafe`.
- Tests: blank-model and configured-default first sends plan on the probed
  window (`test_first_request_window_honest_plan.py`); a restart with a
  smaller `-c`, a probe reporting no window, a model-less probe, and a
  worker-loop write (`test_console_context_window.py`). One `logger.debug`
  site remains, so the diagnostic inventory row is unchanged.
**Review round 2 (2026-12-21):** every chat switch and settings write ran
`resolve_for_send` (an uncached llama.cpp GET) with nothing coalescing them.
Now one warm per chat at a time (a trigger during it queues one more pass,
for a target changed meanwhile); a settings write whose window target is the
one last resolved does not warm; an opened chat warms only when that
target's window is stale; `needs_refresh` is False while a probe is in
flight. Test: `test_the_warm_coalesces_and_skips_a_fresh_or_unchanged_target`
(11 resolves per chat before, 1 after).
**PR #4319 review fixes (2026-12-26):** Critical: a kept window expired
three TTLs after the last successful probe even when no re-probe had failed.
Probes are rare (a send past the 60 s freshness, a chat opened or switched, a
settings write), so after a five-minute run the next send, and a sub-agent
spawn re-resolving mid-run, planned on the unverified fallback again (AC#1).
The stale clock now starts at the first re-probe that failed or found no
window and a report clears it; the window drops 3 TTLs after that probe.
Tests: 10x TTL idle keeps the window in the cache and at `resolve_for_send`
(the plan stays direct); the stale test counts from the first unconfirmed
probe and shows a report clearing it. The warm keeps only window keys
(credential digest, never the raw key) for the 64 chats warmed last
(`test_the_warm_keeps_no_raw_key_and_a_bounded_memory`), and calls two public
gateway methods (`context_window_warm_inputs`, `track_context_window_task`)
instead of four privates. User Guide: the stale sentence, and only llama.cpp
accepts a blank Model.
**PR #4319 review round 2 (2026-12-27):** Minor 1: the stale bound was
wall time since the first unconfirmed re-probe, so one 503 during a
llama.cpp reload followed by a four-minute idle gap dropped the window, and
the next send planned on the unverified fallback (`resolve_for_send` reads
`cached()` before it re-probes). The cache record now counts consecutive
re-probes that failed or reported no window; the third in a row drops the
window and a report resets the count, so idle time never counts.
`STALE_WINDOW_TTLS` became `STALE_WINDOW_PROBES` (3); its only users were in
`console_context_window.py`. Accepted trade-off (reviewer's): a window lasts
indefinitely while a chat is idle, so a server restarted with a smaller `-c`
costs one send that fails with a context-overflow error. Test:
`test_a_kept_window_drops_after_three_unconfirmed_probes_in_a_row` replaces
the three-TTL test (one 503 then idle keeps the window; three misses in a
row drop it; a report resets the count). User Guide: the stale sentence in
`console/agent-runs-and-tools.md`. Nit: `context_window_warm_inputs` and
`track_context_window_task` have Google-style Args/Returns sections. Also
dropped a pre-existing unused `third =` in the same test file (ruff F841).

**PR #4319 review round 3 (2026-12-28), Nit 1:** a cancelled re-probe (the
settings modal's exclusive worker cancels one when it restarts) counted as a
miss, so three cancellations could drop a window the server never denied. A
cancelled probe now leaves the miss count unchanged (it still takes the short
failure TTL). Test: `test_a_cancelled_re_probe_is_not_a_miss` (three
cancellations keep the window; three real misses still drop it).

**Verification (2026-12-28, head 71fed2480b on dev 51c7766b23):** preflight,
`ruff check --select F`, `ruff_gate.py` and the markup check pass;
`test_console_context_window.py` with `test_console_agent_context_overflow_copy.py`:
60 passed. The CI light tier's 32 targets, each run alone on 3b82206880
(71fed2480b only wraps a line): 31 pass; the other,
`test_console_agent_bridge.py::test_builtin_child_binds_its_own_native_continuation_under_custom_parent`,
also fails alone on a `git archive` copy of dev 51c7766b23.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
