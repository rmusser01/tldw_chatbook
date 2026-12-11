---
id: TASK-45970
title: Watchlists UI tests fail on the config redirect and on bootstrap creation under load
status: To Do
assignee: []
created_date: '2026-12-11 21:45'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - testing
dependencies: []
priority: high
references:
  - Tests/conftest.py
  - Tests/UI/test_watchlists_overview_loading_state.py
  - tldw_chatbook/Backup_Recovery/raw_participants.py
---

## Description

Reported by another session working on the Watchlists reds (2026-12-11) and partly reproduced here.

1. **Config redirect in Tests/UI.** `Tests/UI/test_watchlists_overview_loading_state.py` fails 3 of 4 nodes on dev d8e6e3b175 locally on macOS, run alone too, with `RecoveryRequired: raw_source_selection_changed` raised at `raw_participants.py:375`. This is the same signature TASK-45911 removed from unlaned directories, but Tests/UI was outside that sweep. The other session counted 387 of 403 failures with this signature across the 42 Tests/UI files that open the Watchlists screen (at -n 6). The largest are:
   - `test_watchlists_destination_shell.py` (97);
   - `test_destination_shells.py` (65);
   - `test_watchlists_run_detail.py` (47);
   - `test_watchlists_source_create_form.py` (35);
   - `test_watchlists_content_pane.py` (28).

   None of those five files is in `scripts/ui_pr_gate_census.txt`, so no pull-request lane sees them.
2. **Bootstrap creation under load in Tests/Watchlists.** `bootstrap_creation_unsettled`, raised from `_seed_watchlist` and `_build_test_app`, caused 4 of 12 intermittent failures across two whole-directory runs at -n 6 under load, on different nodes each time. One example is `test_watchlists_artifacts_pane.py::test_keep_button_disabled_without_a_complete_selection_or_chachanotes`.

## Acceptance Criteria
- [ ] The cause of the Tests/UI redirect failures is named, including why the macOS run trips it and whether a Linux run does
- [ ] Every Tests/UI file that opens the Watchlists screen passes the redirect check, through the same fix family as TASK-45911 (enrollment or a source-selection call), with no node weakened
- [ ] The cause of `bootstrap_creation_unsettled` under load is named, and the Watchlists seed path waits for its condition rather than failing on a race, or the product race is fixed
- [ ] The affected files run on a pull-request lane, or the task notes say why not
