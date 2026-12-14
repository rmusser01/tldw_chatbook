---
id: TASK-47111
title: Sibling-probe guards can race a removal in four views
status: To Do
assignee: []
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
