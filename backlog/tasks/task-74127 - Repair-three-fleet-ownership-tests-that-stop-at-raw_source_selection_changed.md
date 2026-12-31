---
id: TASK-74127
title: Repair three fleet ownership tests that stop at raw_source_selection_changed
status: Done
assignee:
  - '@claude'
created_date: '2026-12-30 23:50'
labels:
  - testing
  - agents
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Three tests in `Tests/Chat/test_fleet_execution_ownership.py` fail on `dev`, also when the file runs alone: `test_inline_child_keeps_its_delayed_model_cleanup_without_fleet_counters` and both cases (manual, automatic) of `test_survivor_inherits_origin_and_stays_owned_across_bridge_replacement`. Each stops with `RecoveryRequired: raw_source_selection_changed` at a settings read near the start of the reply, before it reaches what it is meant to check. So nothing checks today that a sub-agent's model work stays accounted for after its turn ends.

Found on 2026-12-30 while testing PR 4672, which is not the cause.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The cause is stated with evidence: test profile or app fault, and whether a preset `TLDW_CONFIG_PATH` plays a part
- [x] #2 Every test in the file passes when the file runs alone
- [x] #3 The refusal in `raw_participants.py` is unchanged
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Run the file alone with and without a preset `TLDW_CONFIG_PATH`, printing the bound and the selected settings path at each refusal.
2. Fix the cause that shows, then run the whole file alone again.

ADR required: no. ADR-126 stays as it is.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Cause: the test profile, not the app. `Tests/conftest.py` selects a private settings file before collection, and importing the Console bridge binds the settings reader to it. For a test without the `bootstrap_profile` marker, the per-test sandbox then points `TLDW_CONFIG_PATH` at that test's own folder. The next guarded read sees another path than the bound one and is refused, as ADR-126 intends. A probe that printed both paths at every refusal showed this in all three tests: bound `tldw_test_config_*/config/config.toml`, selected `<tmp_path>/test_data/config/config.toml`.

A preset `TLDW_CONFIG_PATH` plays no part: `Tests/conftest.py` overwrites it before the app is imported. The original file gave the same 3 failed, 3 passed with and without it.

The test file dates from 2026-09-11 (827b622638) and the refusal from 2026-09-16 (b5251e9a6e).

Fix: both test functions carry `bootstrap_profile`, as the other tests on the same bridge helpers do. They also use `owned_workspace_registry`, because they now get far enough to open the shared workspace database. With the marker alone, `--storage-lease-guard` reported that database left open; with the fixture it reports nothing.

Checked: the whole file alone passed twice, 6 of 6: once with `--storage-lease-guard`, once with a preset `TLDW_CONFIG_PATH`. The three tests repeated: 90 of 90 passed (30 each, three processes at once).

Changed: `Tests/Chat/test_fleet_execution_ownership.py`. `raw_participants.py` and all other app code are unchanged.
<!-- SECTION:NOTES:END -->
