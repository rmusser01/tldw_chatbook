---
id: TASK-49035
title: Make the Console hand-off tests reliable on slow CI machines
status: Done
assignee:
  - '@claude'
created_date: '2026-12-25 16:04'
labels:
  - tests
  - console
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Tests in `Tests/UI/test_console_live_work_handoffs.py` that wait a fixed 0.1 s fail when the machine is slow, and a full run of the file on slow cores failed five more. Such failures block unrelated PRs, and a test that is red for another reason hides behind them.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The cause of each listed failure is named from its own evidence
- [x] #2 Each changed test waits for the state it checks, not for a fixed time
- [x] #3 Each timing fix is shown: the old version fails with the gap forced, the new one passes with it, and the new one fails when the feature is broken
- [x] #4 Each listed test in the file passes 10 of 10 on slow cores, and the whole file passes at normal speed
- [x] #5 An app fault found on the way is filed, not hidden by a wait
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Apply the saved patch for the three Workflows tests.
2. Run the five other tests on unmodified dev at normal speed and on slow cores to tell timing faults from tests that are simply red.
3. Fix each at its cause with the wait helpers the destination tests already have.
4. Force each gap and break each feature, then repeat on slow cores.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Test changes only. Three of the five tests filed as timing failures were red on dev at any speed.

**Causes**
- **Three Workflows tests and two Schedules tests: timing.** Workflows rebuilds its page once after loading, and a worker enables the Schedules button once its queue has loaded. A fixed 0.1 s could end before either.
- **Watchlists retry: not timing.** The stub service lacked `list_reader_items_page` (needed since 0bde972ca8), so the page's refresh crashed. It now uses the contract stub from the destination tests.
- **Artifacts target: not timing.** Since 02754e28f7 (ADR-172) the `artifacts` route opens Library, and the test waited for the old screen. It now checks that Library opens the requested, older Chatbook and passes it to the Console.
- **Staged launch: not timing.** Staged evidence belongs to a chat since 64bf16dcce, and the test's helper replaced the app's chat store with an empty one. It now keeps the app's store, and also restores into a screen with its own empty runtime.

**Also changed.** Most other fixed pauses and short limits in the file now wait for the state they check, with one shared 30 s limit. The app's first settle gets 120 s, because Textual allows 30 s and starting the full app took about 36 s on throttled cores; later pauses keep 30 s.

**Evidence** (dev b1fa51f79b)
- *Forced gaps:* the old Schedules and Workflows tests fail with the gap forced, and the new ones pass.
- *Inspector rail test:* found by a full run. The rail opens in a deferred refresh that puts itself off until it has a settings copy under 1 s old. With that forced, the old version failed 2 of 4 and the new one passed 3 of 3; it passed 18 of 19 on slow cores. In the nine traced runs the rail opened 3 to 9 s after the request and the request was never dropped. The one failure ran out of its 30 s in a run more than twice as slow as those; starvation is likely but not proven.
- *Launch card test* (`..._swaps_card_without_screen_recompose`): found in review. Its "Live work" check could never fail, because that row is always present. It now waits for the row to name the launch: it fails without the wait when the gap is forced, fails when the row is broken, and passed 10 of 10 on slow cores.
- *Broken features:* each of these nine tests fails when its feature is broken (button never enabled, press ignored, target forgotten or replaced by the latest, evidence lost or not superseded, restore disabled, rail not opened).
- *Slow cores (`taskpolicy -b`):* 10 or more passes each: both Schedules tests, Watchlists and the three Workflows tests 10, Artifacts 13, staged launch 15. The failures on the way were not the tests' waits: four hit Textual's 30 s start limit before it was raised, two ran out of disk space on a full machine, and two hit the app fault in TASK-49037 (one in a separate probe).
- *Whole file at normal speed:* 80 of 80 on dev 4588596edd. An earlier full run lost six tests to a full disk, and another found the Inspector rail race.

**App faults found, filed and not hidden**
- TASK-49036: leaving Settings ▸ Tools & MCP while it loads can stop the app. This is also why `test_tools_hub_embeds_mcp_workbench` fails; it is not changed here.
- TASK-49037: a database helper that starts too slowly can stop the app.

**Not covered.** `Tests/UI/test_destination_shells.py` is untouched while PR 4148 is open. On dev it has 62 tests that stop on `raw_source_selection_changed` (TASK-45973 owns them), and `test_tools_hub_labels_server_first_workbench_columns` reads the server list before it has loaded.

**Files.** `Tests/UI/test_console_live_work_handoffs.py`, `backlog/docs/lessons-testing-evidence.md`.
<!-- SECTION:NOTES:END -->
