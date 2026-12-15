---
id: TASK-47111
title: Sibling-probe guards can race a removal in four views
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-14 05:50'
labels:
  - ui
  - bug
  - textual
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-47106's survey found four places that probe one child to decide whether the view is still live, then look up siblings. During a removal the probed child can outlive the siblings, so the probe passes and a later lookup raises `NoMatches`. Line numbers are from the TASK-47106 branch (base dbac09a11f).
- `UI/Chunking_Lab_Modules/results_region.py` `update` (631, default `exit_on_error`, so fatal if hit): it truth-tests `#mapping-status` (635-639), then looks up siblings (643, 645, 655, 669). Only the same-depth TextArea can race it.
- `Widgets/Console/console_session_switcher_modal.py` `_request_is_current` (974): `_closed` is set in `on_unmount`, which is too late, and the Input probe can outlive `#console-switcher-recovery` (919).
- `UI/Screens/chunking_lab_screen.py` `_refresh_session` (523, non-fatal): probes `#lab-message` (595) before 605-634.
- `Widgets/Console/response_rules_modal.py` `_buttons` (449): truth-tests `#rr-test`, then looks up its sibling buttons. It is reached from `_action`'s `finally` after a navigation dismiss.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each probe also refuses while its view is pruning or closing, shown by a test that holds the window open and fails on dev
- [ ] #2 No lookup after a passed probe can raise NoMatches during a removal
<!-- AC:END -->

## Implementation Plan

1. Collision check: PR #4030 rewrites `response_rules_modal.py` `_buttons` and changes `_action`, so site (4) waits for it (no edit to that file here). PR #4031 changes `console_session_switcher_modal.py` but not `_request_is_current` or the `_closed` handling, so site (2) is fixed with a one-line hunk.
2. For sites (1)-(3), write a removal-window test first (Tests/UI/removal_window.py: hold the probed child's exit, remove the view while the worker's await is held, release it in the window) and show it fails on the unfixed code.
3. Add the TASK-47106 guard (`self._pruning or self._closing`) to the post-await probe in `ResultsRegion._inspect.update`, `ConsoleSessionSwitcherModal._request_is_current` and `ChunkingLabScreen._refresh_session`; UI only, nothing persisted is skipped.
4. Census the new test nodes, raise the floor, run Tests/CI, size rows, ruff, preflight and the light-job selection CI-like.


## Implementation Notes

Status stays **In Progress**: sites (1)-(3) are done, site (4) waits for PR #4030, so neither AC is ticked.

- **(1) `ResultsRegion` inspection (`results_region.py`, `_inspect.update`)**: the post-await probe also refuses on `self._pruning or self._closing`. Test `Tests/UI/test_chunking_lab_removal_window.py::test_inspection_finishing_while_the_region_is_removed_paints_nothing` holds `#mapping-status`'s exit, removes the region while the worker's `asyncio.to_thread(inspect)` is held, and releases it once the probe is the region's only child. Unfixed: `WorkerFailed: NoMatches('#status-a')` (default `exit_on_error`, the app ends); fixed: passes.
- **(3) `ChunkingLabScreen._refresh_session` (`chunking_lab_screen.py`)**: the same guard on the post-await `#lab-message` probe. Test `...::test_render_finishing_while_the_lab_is_removed_paints_nothing` (`@private_profile_test`, the censused Lab harness shape) holds `#lab-message`, pops the Lab while `_validation` is held on its thread, releases once `#lab-status` has left. Unfixed: the `lab-render` worker ends in `ERROR`, `NoMatches('#lab-sample-text')`; fixed: `SUCCESS`. Both guards skip only repaints; nothing persisted sits behind them.
- **(2) `ConsoleSessionSwitcherModal._request_is_current`: already defended, no product change.** The task's premise is wrong: the modal's `_closed` is Textual's own `MessagePump._closed`, which goes `True` when the screen's queue closes, before its `_message_loop_exit` lets any child leave (the modal's `on_unmount` only repeats it). The new test `Tests/UI/test_console_session_switcher_trust.py::test_history_page_finishing_while_the_switcher_closes_does_nothing` (History page held, `hold_exit` on the query Input, `dismiss(None)` as navigation does, release once the results list is gone) passes on the base; a debug print in the window showed `_closed=True` with only the held Input left. Negative control: replacing `self._closed` in `_request_is_current` with a flag set in `on_unmount` turned it red with `WorkerFailed: NoMatches('#console-switcher-results')`; the file was restored from a copy and `git status` showed no product change. The test is kept as that pin. PR #4031 touches this file but not `_request_is_current` or `_closed`; no hunk here now either way.
- **(4) `ResponseRulesModal._buttons`: not done, waits for PR #4030.** #4030 rewrites `_buttons` (new `#rr-new` button, Exclude/Promote tooltips, Save label) and changes `_action` (the new-rule path, the promote lookup off the loop), the two functions this fix touches, so `response_rules_modal.py` is not edited here. #4030 keeps the `if not self.query("#rr-test"): return` probe and adds sibling lookups after it, so after it merges the guard (`self._pruning or self._closing` beside that probe) and a removal-window test (navigation `dismiss(None)` during an `_action`, `_buttons` from its `finally`) are still needed. Unlike (2), `_buttons` never reads `_closed`.
- **Scope**: the same views have three more probe-then-sibling sites the task did not name (Lab `_load`'s except path, `_refresh_action_support` from `_load`'s `finally`, `ResultsRegion._load.prepare`); filed as TASK-47512. The whole of `Tests/UI/test_chunking_lab_results.py` (14/14), `test_chunking_lab_screen.py` (26 setup errors) and `test_chunking_lab_recovery_flow.py` (21) are red on this base under the per-test config redirect and no lane runs them; filed as TASK-47511. That is why the two Lab tests live in a new file, with `bootstrap_profile` / `@private_profile_test`, rather than in those files.
- **Census**: `Tests/UI/test_chunking_lab_removal_window.py` whole (2 tests, 8 s serial at load 13) and the switcher node; floor 3221 -> 3223.
- **Lesson**: `lessons-textual-ui-verification.md`, the `_closed` entry.

**Review round 1 (clean; nits applied).** `_request_is_current` now also names `self._pruning or self._closing` beside `_closed`, so the switcher's guard no longer rests only on its flag sharing Textual's `MessagePump._closed` name (the pin `test_history_page_finishing_while_the_switcher_closes_does_nothing` still guards that name; the switcher file and the two Lab tests: 9 passed CI-like). TASK-47512 now cross-references TASK-47112. **AC #1 and site 2:** no test can fail on dev for the switcher, because dev already refuses there (Textual sets `_closed` when the screen's queue closes, before any child leaves); its evidence is the pin plus the reviewer-reproduced negative control (an Unmount-only flag turns the pin red with `NoMatches('#console-switcher-results')`). AC #1 is left as written and judged with that evidence once site 4 lands after #4030.
