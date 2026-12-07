---
id: TASK-45537
title: >-
  Console fresh-profile send test waits for a refusal that only one order of the
  send and the Console sync produces
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-07T08:38:00Z'
labels:
  - console
  - tests
  - flaky
  - ci
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found while handling PR 3985 (TASK-43527). `Tests/UI/test_console_send_draft_snapshot.py::test_console_fresh_profile_first_send_resolves_real_session_not_sentinel` timed out in UI Fast Lane shard 3 on two pull requests that do not touch the Console send path: PR 4024 (run 47729484648, 2026-12-07 01:30Z) and PR 3985 (run 47760435462, job 146435149016, 06:00Z). Both times `await until(lambda: notices)` ran out (15 s) after Enter, and the captured send stages ended `ui_submit accepted`, `ui_dispatch sent`, `ui_action dispatched` with no notice. The red took the required check with it.

The test pins TASK-43748's rule: with no active chat at Enter, the Console's own sync gives the store an active chat and shows it, and the send is refused by name with its text kept in its chat. It has to be settled whether the refusal can be lost under load (a send that neither goes out nor tells the user, a product defect) or whether the test depends on an order it does not force. The owner's rules apply: no longer timeouts, no retries, no skips.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The cause of the two UI Fast Lane timeouts of test_console_fresh_profile_first_send_resolves_real_session_not_sentinel is named with evidence from the CI logs and a local reproduction
- [x] #2 Whether a send with no active chat at Enter can end neither sent nor refused with a notice is settled by a measurement
- [x] #3 The test's arrangement holds at Enter and the test forces the order it pins; under a perturbation that reproduces the CI order the old test fails and the new one passes
- [x] #4 The test still fails when that refusal is silent or names another reason
- [x] #5 The test passes in repeated runs under CPU load; no timeout is lengthened, no retry is added and no node is skipped
<!-- AC:END -->

## Implementation Plan

1. Read every shard-3 run of the last 200 derived-artifacts runs: the node's call time, pass or fail, and the dev base each run merged onto.
2. Trace the test locally (a probe copy): every blank-chat creation, every visible-chat switch and the worker that made it, each send stage, notice and submit, timed from Enter.
3. Force the CI order (the Console's sync after the send's checks) and record where the send goes; settle product defect or test order.
4. Fix the test at its cause: make its arrangement hold at Enter and force the order it pins; keep every assertion.
5. Check: the old test fails and the new one passes under a perturbation that reproduces the CI order; mutants (silent refusal, other copy); repeated runs under CPU load; the whole file at the lane's flags.

## Implementation Notes

**Cause: the test pinned one side of a race it did not force, and its arrangement did not hold at Enter.** Not a product defect: in the CI order the send goes out to the chat it was pressed in.

- *The race.* Enter's acknowledgement (`send_acknowledgement._request_resync` -> `request_console_repaint`, or the coalesced control-bar sync) starts a `console-sync` worker, `_sync_native_console_chat_ui`, whose `_sync_console_session_draft` binds the composer to the store's active chat. The send meanwhile runs its chat checks: the visible-action checks (`chat_screen.py`, before and after command parsing), then the hook gate's `self._session() != session_id` after its snapshot await, then admission. Whichever comes first decides the outcome. Sync first: "Console chat changed before send; ..." (or, when it lands during the hook snapshot, "Draft, chat or hooks changed; Send again."). Admission first: the send goes out under the composer's chat id, which `refuse_send_from_unbound_composer` documents as intended ("until anything else is painted the composer's chat is still on screen").
- *The arrangement.* The test set `store.active_session_id = None` and then called `console._ensure_console_chat_controller()`, which re-derives the provider selection (`_sync_console_chat_core_state` -> `_build_console_provider_selection` -> `_ensure_active_console_session_settings`) and creates and activates a blank chat. So no Enter had "no active chat"; it had an active chat that was not shown.

**Evidence.**
- CI, the last 200 derived-artifacts runs (2026-12-05 08:19Z to 2026-12-07 08:03Z): 26 UI Fast Lane (3) jobs, 21 of them held the node. 19 passed, call 3.14-5.69 s (median 4.01); 2 failed, call 18.44 and 18.51 s (about 3.4 s plus the 15 s wait). Shard wall time of the failures (2295 s, 2400 s) was within the green range (1496-2618 s), so the runner was not slower. Each failing dev base (1188295bde, 27776ffd51) also had a green shard-3 run. The failures' send stages: `ui_dispatch entered` (2 ms), `ui_submit entered/accepted` (487 ms), `ui_dispatch sent`, `ui_action dispatched`, no notice: the runtime accepted the turn.
- Local trace (Windows, a probe copy of the test, 5 quiet runs): the controller call created the blank active chat before Enter in 5 of 5; the composer switched 15-169 ms after Enter, from the `console-sync` worker; 3 runs got the first copy and 2 the hook-gate copy. One-CPU starvation (4 first runs): 4 of 4 the first copy.
- CI order forced (the Console's sync workers held until the send settled, the test's own arrangement), 2 of 2: `ui_submit accepted` at 0.67-0.97 s, `submitted == [("hello fresh", <composer's chat>)]`, one turn, no notice, composer cleared, the chat's draft committed. That is CI's stage signature. So the refusal is not lost; the send goes out, to the right chat, never under `""`. (With the null moved to just before Enter, one run sent the same way and one waited 15 s, because the send awaits a sync the probe held: the hold's artifact, which also rules holding syncs out as a test seam.)
- The 15.0 s local call on PR 3985's tree (not re-traced here) is most likely not the 15 s notice wait running close: in these runs the notice came 0.04-0.35 s after Enter, of a 7-10 s call that is mostly the app's mount and setup (green Linux calls took 3.1-5.7 s in all).

**Fix (test only).** The null moves to the last line before Enter, after the tools-check wait, with no call or await between. The send is held at its hand-off (`_capture_scheduled_sends`) until the Console's sync has shown another chat (`until` on `_console_visible_draft_session_id`), then run: it is refused with the first copy, now the only one accepted. Every assertion is kept (nothing submitted or launched, one warning, the draft kept in its chat, a new active chat, no screen-owned run worker), and the held send's False is asserted. No timeout, retry or skip changed; the new waits use `until`'s default 15 s bound like the test's other waits.

**Checks.**
- Old vs new, the Console's sync workers started 1.5 s late after Enter (scratch plugin `late_sync`): old 0 of 3 (CI's error and stage signature), new 3 of 3.
- Mutants of `chat_screen.py`: the refusal without its notice, red (`assert [] == [('Console ch...', 'warning')]`); both visible chat checks removed, red (the hook gate's copy); only the first check removed stays green, because the check after parsing refuses with the same copy.
- Quiet: the node 5 of 5; the whole file at the lane's flags (`-p no:xdist --timeout=180`), 35 passed in 315 s.
- Load: four private-profile processes at once beside 14 busy loops (machine CPU 93-94 %), three runs each: 12 of 12 passed, and 12 of 12 with the Console's sync started 1.5 s late (calls 24.6-41.9 s, against 7-10 s quiet). One-CPU starvation (four processes each pinned with a busy loop) is not usable for this test on Windows: 6 of 8 processes timed out at 600 s before Enter, in the private profile's config load and save (`storage_admission` -> `windows_files.open_handle`), and the other two passed 3 of 3 each, their first call taking 380 and 568 s and the later ones 10-14 s.
- The light plan for this change also runs `Tests/Chat/test_console_approval_scope_journeys.py`, `Tests/MCP/test_approval_timeout_policy.py`, `Tests/UI/test_console_send_without_mcp_store.py` and `Tests/test_smoke.py`. Here 6 of `test_console_send_without_mcp_store.py`'s 31 fail with dev's version of this file too (the five `-agent` send cases, and one Inspector MCP row case whose parametrization changes from run to run); the same file passed 24 of 24 in PR 3985's Linux shard-3 run. Not caused by this change; not looked into.
- Not verified here: Linux. The only Linux evidence for the fix is this PR's own CI run.

Files: Tests/UI/test_console_send_draft_snapshot.py, backlog/docs/lessons-testing-evidence.md. Harness (probe, `late_sync`, A/B, mutants, CI census scripts) in the shared notes folder `TASK-45537-harness`.
