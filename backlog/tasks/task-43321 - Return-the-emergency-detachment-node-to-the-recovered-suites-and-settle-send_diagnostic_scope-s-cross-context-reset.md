---
id: TASK-43321
title: >-
  Return the emergency-detachment node to the recovered suites and settle
  send_diagnostic_scope's cross-context reset
status: To Do
assignee: []
created_date: '2026-11-29 15:22'
labels:
  - console
  - ci
  - tests
  - p2
dependencies: []
references:
  - tldw_chatbook/Chat/console_send_diagnostics.py
  - Tests/Chat/test_console_automatic_library_preparation.py
  - .github/workflows/derived-artifacts.yml
  - Tests/CI/test_ci_queue_pressure_contract.py
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Split from TASK-33621.36 AC#3 on 2026-11-29.

The node `Tests/Chat/test_console_automatic_library_preparation.py::test_closed_loop_pending_submit_is_emergency_detachment` has been deselected from the recovered-suites step since f343b7ed1b (2026-11-12 08:44). The deselect sits in two places:
- `.github/workflows/derived-artifacts.yml`: the comment at lines 2173-2175 and the `--deselect` at line 2277;
- `RECOVERED_SUITES_DESELECTED` in `Tests/CI/test_ci_queue_pressure_contract.py`, lines 976-980.

Both comments name TASK-33621.36 AC#3 as the owner. The node pins the Console's emergency shutdown with a send still pending, so no lane checks that behaviour while it stays deselected.

**The node is green on dev d7bab8ee25 (2026-11-29).**
- It passed 5 of 5 serial runs.
- The whole file (90 tests) passed under `-n 4` at load 15.
- The likely fix is 0649782ceb (2026-11-12 14:52, merged by #3496 on 2026-11-13). It landed six hours after the deselect. Before it, the test left the abandoned submit coroutine to garbage collection. Now the test closes that coroutine inside the Context that created its diagnostic token (`submit_context.run(submit.get_coro().close)`).
- The pre-fix failure was not reproduced here, so the attribution rests on commit order alone.

**Is the reset a product bug? Probably not, for a live send.**
- `send_diagnostic_scope` sets `_CURRENT` at `Chat/console_send_diagnostics.py:423` and resets it in its `finally` at `:448`.
- `ContextVar.reset` raises `ValueError: ... was created in a different Context` only when that `finally` runs in another Context than the `set` did.
- An asyncio Task runs every step, cancellation included, in its own Context. A live send therefore always resets in the right one.
- The foreign Context needs a coroutine abandoned on a closed loop and later finalised by garbage collection. `coroutine.close()` runs the `finally` in whatever Context is current at that moment. The old test fixture did exactly this.
- In production that could only appear at interpreter teardown, as an "Exception ignored" message for a send left pending on a closed loop. The same `finally` awaits `asyncio.to_thread(...)` when the scope owns its monitor (`:449-451`). That await cannot complete during such a close either, so it falls in the same teardown-only class.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The node runs in the recovered-suites step again: its --deselect and its RECOVERED_SUITES_DESELECTED entry are removed together, and the step passes
- [ ] #2 Either send_diagnostic_scope tolerates being finalised outside its token's Context (pinned by a test that closes the scope's coroutine in a foreign Context and was red before the change), or a note at the reset records why a live send cannot reach it
- [ ] #3 No comment in .github/workflows or Tests/CI still names TASK-33621.36 AC#3 as this node's owner
<!-- AC:END -->
