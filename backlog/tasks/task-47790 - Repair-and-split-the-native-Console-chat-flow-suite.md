---
id: TASK-47790
title: Repair and split the native Console chat flow suite
status: Done
assignee: []
created_date: '2026-12-18 00:30'
labels:
  - console
  - tests
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Tests/UI/test_console_native_chat_flow.py had drifted to about 289 of its 370 nodes red on dev, because no PR lane ran it, and any PR that touched it ran the whole file in dev smoke. Even repaired, the file needs about 22 minutes in CI, which takes the 40-minute smoke job past its limit. The suite should be green again, find the Console regressions it was hiding, and be split so a change to one area runs only that area's tests.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The suite's tests that were red on dev pass, apart from intermittents recorded here as follow-ups.
- [x] #2 Console regressions the suite exposed are fixed in the product, each with a test that fails without the fix.
- [x] #3 A Stop pressed with no run or send warns "No active Console run to stop." even when it cancels an in-flight read, and a Stop during a send's preparation stops that send without the warning.
- [x] #4 The suite is split by area with every test node kept unchanged, and a PR that changes one area's tests runs only that file in dev smoke, an estimated 8 minutes or less in CI.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Group the dev reds by cause; for each, find the commit that changed the behaviour and decide stale test or product regression.
2. Fix product regressions at their root with the test as the red; update stale tests to the intended behaviour without loosening them.
3. Replace single pauses and iteration-count waits with waits on the painted result under one wall-clock budget.
4. Make the stale-Stop warning follow run state rather than whether Stop cancelled anything.
5. Split the file into four area files by plain moves; keep the shared harness at the old path for its importers.
6. Run the split files twice at -n 4, Tests/CI, ruff, preflight and the size ratchets; predict each split file's light-tier selection.
ADR required: no
Reason: Test repair, bug fixes inside existing decisions, and a test-file split.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The repair commits were written during PR #4115's burn-down and keep TASK-27017 in their subjects; this task tracks them.

Stale tests (product change intended): the no-mode double's keyword lane; compact rows matched by full title; displayed text after a session switch; Prompts modal steps; Inspector rows with the rail open; modals on the top screen; the More menu's Copy all row; the recovered-media lookup before image specs (b5251e9a6e, 077e5bfa09); saved rows for Continue/Regenerate (ADR-286, 7970fbcada); the priced Queue label; a provider-refused send keeps its draft (ADR-230 PR3050, TASK-34601.1 AC#3); the fingerprint's appended fields (2706e0bcca); the mock DB attached before the runtime store binds it (task-15860); the provider-selection test run inside an event loop (71ddbecdbb); three library-activity tests on the bootstrap profile.

Product fixes, each red without the fix: original-attempt previews, image view changes and fork-source transitions now advance the TASK-34958 transcript gate (c6d91555a4); the live-work card swap re-checks attachment after its removal awaits (MountError when the app exited mid-swap); a Stop warns "No active Console run to stop." unless the controller reports real work (`has_stoppable_work`: everything Stop acts on except session-attributed preparation reads, so an agent chat start before acceptance and a row still streaming on an idle run stay quiet), still cancels those reads and still refreshes after stopping (3e618d7119, 6554fae930); and an image row toggled during a recovered-media lookup returns, because the finishing lookup re-requests a sync once it has left the running set.

Waits: one 60 s wall-clock budget for the file's waits (a durable commit took 7-19 s at load ~115) and waits on the painted result where an awaited sync returns early while a pass is in flight.

Split: _send.py (71 tests), _messages.py (82), _workspace.py (61), _sessions.py (86), moved byte-for-byte; the old module keeps the shared harness that 180 other test files import (98 names). Its waits are now 60 s wall-clock and `_visible_text` skips text under hidden ancestors, which 29 external importers also see. Estimated CI time: about 4-8, 3-5.5, 2.5-5 and 3-6.6 minutes; a PR touching one file selects only that file, and a change to the harness also selects all four (tier_policy HARNESS_SUITES), about 34-37 minutes of projected smoke. No lane, census or schedule names the four files yet; census enrollment waits for the intermittents below.

Open intermittents at -n 4 under load, not fixed here: a Delete chosen again after moving the selection away and back once confirmed instead of re-arming; DuplicateIds on the transcript empty state during a delete re-plan; edit_resend's edit action not appearing; a workspace conversation row click not resuming. Each passes alone.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
