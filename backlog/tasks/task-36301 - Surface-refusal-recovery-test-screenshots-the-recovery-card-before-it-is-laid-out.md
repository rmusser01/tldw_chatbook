---
id: TASK-36301
title: >-
  Surface-refusal recovery test screenshots the recovery card before it is laid
  out
status: In Progress
assignee: []
created_date: '2026-10-22 19:07'
labels:
  - console
  - tests
  - flaky
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Tests/UI/test_console_surface_refusal_recovery.py::test_surface_refusal_recovers_the_existing_accepted_user waits only for the TraceCallRecoveryCallout's display flag, then exports a screenshot and asserts 'Trace capture blocked' is in it. Under host load the card can be display=True while it has not been laid out yet (region 0x0), so the frame lacks the card and a random parametrized case fails. Seen on dev 7700c63a68 itself (detached worktree, 2026-10-22): 2 of 7 file runs failed (retry+cancel in one, send-without in another), both while other pytest runs loaded the host; the same race failed one case in 4 of 9 file runs of the TASK-33621.20 branch under the same load. A probe that dumped the frame on failure showed card title 'Trace capture blocked', display=True, region=Region(0,0,0,0); passing frames show region 78x7 at y=6. Found while diagnosing PR #3066's merge-queue eviction.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The test waits until the recovery card is laid out and painted (non-empty region) before it exports the screenshot
- [ ] #2 Ten consecutive file runs on a loaded host pass, against a recorded failure rate on the pre-fix test
- [x] #3 The wait stays within the test's existing bound, so a card that never paints still fails
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Check the triage claim on origin/dev: probe the card's display, region and the app's paint hold at the moment the test exports its frame.
2. Replace the wait on the display flag with a wait, inside the same 4 s bound, for the card's laid-out region and an exported frame that shows its title; on timeout, name display, region and whether the title was painted.
3. Evidence: scratch paint-hold mutations (one that ends, one that never ends) and repeated runs of the old and new test, alone and beside a second pytest process.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The test now waits, inside its existing 4 s bound, until the recovery card has a non-empty region and an exported frame shows "Trace capture blocked", and reads that frame; a timeout names display, region and whether the title was painted. Test-only change: `Tests/UI/test_console_surface_refusal_recovery.py`.

Verified on origin/dev 647f3e6484 (Windows, private-profile runner, 2026-12-11; other sessions kept the host at 50-77 % CPU):

- **AC#2 is not met, and cannot be on dev as it stands.** The unchanged test failed in every run that reached its frame (9 of 9; the card was laid out each time). In the 7 inspected, the card read "Impact: It is not known whether the provider was contacted. Choose how to continue.", not "provider was not contacted". `card.recovery_state.provider_contact` was `TraceCallProviderContact(contacted='unknown')` and still was 76-82 s later. That copy came with TASK-33621.5 (dc39f4d524, 2026-10-29); this send takes the agent route (`agent_runtime_enabled` defaults on), whose dispatch checkpoint is persisted before the trace reservation fails, so `any_provider_started` is true. The test file was last changed 2026-10-16. Not checked on Linux. Whether the card or the test's expectation is right is an owner decision; not changed here.
- The triage's race reproduces here. With a scratch patch making `provider_contact_for_pause` record "no" (so the copy matches), a probe saw `display` turn True after 29.06 s, while `_console_sync_in_progress` was True, with `region` (0, 0, 0, 0) and the frame without the card.
- Mutations (all with that scratch patch): a 0.5 s paint hold when the card turns visible (`app._begin_batch()`, ended by `loop.call_later`) failed the old test at its frame (card missing) on the node that reached it, and the new test passed both nodes it ran. A hold that never ends failed the new test on both nodes inside 4 s: "the recovery card was not painted within 4 s: display=True region=Region(x=0, y=0, width=0, height=0) title painted=False" (AC#3).
- Repeats (same scratch patch), 12 runs of each version per condition, alternating old and new file runs. Alone: new 8 passed, 3 display not set within 4 s, 1 send went to review (IndexError at `tasks[0]`); old 9 passed, 2 display timeouts, 1 frame without the card. Beside a second pytest process: new 10 passed, 1 display not set within 4 s, 1 failed the later `'Retry capture' in action_frame` read (after `button.focus()` and a fixed `pilot.pause(0.3)`); old 9 passed, 1 display timeout, 2 frames without the card. Frames without the card: old 3 of 24, new 0 of 24.
- Whole file once on the real tree (no scratch patch, `-n 2`): 3 of 3 failed at the copy assertion, after the new wait had seen the card painted with its title; the same failure as the unchanged test.
- The other failure kinds are not this change's: the 4 s display bound (kept by AC#3; in the probe above the card appeared only after 29 s), the review-held send, and the fixed 0.3 s pause before the action frame.

Commands: `python -I -B run_private.py <worktree> <old copy> <new file> ... -k test_surface_refusal_recovers_the_existing_accepted_user --keep-duplicates -p no:randomly -rA`; ruff gate (0.16.6) passed.
<!-- SECTION:NOTES:END -->
