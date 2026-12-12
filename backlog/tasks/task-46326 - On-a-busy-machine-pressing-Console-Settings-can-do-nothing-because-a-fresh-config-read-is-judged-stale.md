---
id: TASK-46326
title: On a busy machine pressing Console Settings can do nothing because a fresh config read is judged stale
status: To Do
assignee: []
created_date: '2026-12-12 10:16'
labels:
  - console
  - ui
  - bug
  - follow-up
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On a loaded machine, pressing the Console's Settings control (or the Workbench "settings" action) can do nothing at all: no dialog and no message.

On origin/dev 87e7233194:
- `ChatScreen._open_console_settings` (`UI/Screens/chat_screen.py:3031+`) returns False without a word when `prepare_console_settings_context` returns None (line 3087-3092). Both callers ignore the result (line 4556, 4582).
- `prepare_console_settings_context` (`UI/Console_Modules/console_spend_projection.py:1720+`) returns None when `ConsoleContextReadSnapshot.warm()` is False (line 1757). That is False whenever `ConsoleReadinessConfigProjection.warm()` is (line 1583-1586).
- `ConsoleReadinessConfigProjection.warm()` (line 524-545) starts or joins a config read, awaits it, and then accepts the value only if it is younger than `max_age`, 1.0 s by default (line 236, 543).

On a starved event loop, the coroutine waiting in `warm()` can resume more than a second after its read settled. A read made for this very call then counts as stale and the open is dropped.

Measured during TASK-35902's investigation, 2026-12-12, with an instrumented run: `waited=3.91s ... age=1.16 max_age=1.00` on that task's branch, and `waited=2.69s ... age=2.12 max_age=1.00` on dev. Under load it made `Tests/UI/test_console_session_settings.py::test_console_settings_are_isolated_between_native_tabs` fail 3 of 3 on dev. That node is not in the UI lane census (`scripts/ui_pr_gate_census.txt`), so CI never showed it.

TASK-38967 handled a different case: a proof handed back just before it expires, so the render after it refuses it.

Source: TASK-35902 investigation, 2026-12-12.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A config read that settled during the same `warm()` call is accepted as fresh, however late the waiting coroutine resumes
- [ ] #2 If the Settings open is still refused for another reason, the user is told, or the open retries once; a press never silently does nothing
- [ ] #3 A test that delays the loop between the read settling and `warm()` resuming fails on dev and passes with the fix, and shows the press opening Settings or explaining why not
- [ ] #4 Values older than `max_age` that were not read for this call are still re-read, as today
<!-- AC:END -->
