---
id: TASK-41771
title: "test_library_rail_mode_switch_does_not_rebuild_the_screen counts 81 mounts on the Notes switch under load, against a bound of 69"
status: Done
created_date: 2026-11-18 16:14
updated_date: 2026-11-29 10:24
assignee: ['@claude']
labels:
- follow-up
- architecture-review-2026-10-25
- library
- tests
- flaky
priority: low
references:
- Tests/UI/test_library_phase_c_switch_residency.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/UI/test_library_phase_c_switch_residency.py::test_library_rail_mode_switch_does_not_rebuild_the_screen` (`:263`) fails under load with "notes (switch): 81 widget mounts, expected <= 69" (`_MAX_SWITCH_MOUNTS`).
- **First seen** by TASK-36952.3.3 (2026-11-15, chain over dev ecad404bd4), on dev code.
- **Re-checked** on 2026-11-18 at dev 908e9840aa under the private-profile marker at `-n 3`: it passed at load 16 and failed at load 49 with the same message.

Locally it stops at `RecoveryRequired` without the marker, and no PR lane runs the file.

The recipe's teardown probe is a different instrument. It counted 80-81 mounts for the Notes switch on most runs, even at load under 5 (TASK-36952.3.8 AC #5 data). Load may therefore not be the whole cause.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The notes name the cause of the 81-mount Notes switch: a load-dependent extra mount pass, or a second real switch path
- [x] #2 A real second path is fixed, or the bound is re-derived with that evidence; a load effect no longer changes what the test measures
- [x] #3 The test passes 10 of 10 at -n 4 under load, under the private-profile marker if it still stops at RecoveryRequired locally, with the load recorded
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Add a profile marker to `Tests/UI/test_library_phase_c_switch_residency.py` (it stops at RecoveryRequired without one) and measure the Notes switch as dev has it: mounts by widget class and by which rebuild mounted them, over several runs, with the load recorded.
2. Name the cause of the 81: which canvas rebuild or which late work is counted, and whether it comes from the press or from something that started before it.
3. A real second switch path: fix it, red first. A load effect: make the test measure the switch only (wait for the state the switch depends on), or re-derive the bound from the evidence. Check whether PR #3743 changed the Notes switch.
4. Run the test 10 times at `-n 4`, one invocation at a time, with `uptime` beside each result.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Cause: a second rebuild of the Notes canvas on its first mount, and whether it happens is a race.** It is not a second switch path, and load is not needed: at load 10-14 dev gave 81 mounts in three of six probe runs and 55 in the other three. Both counts are the same switch. The canvas's first mount is 29 mounts; each rebuild of it is 26.

A first mount composed at width 0, because the Notes layout had never been resolved. Two things then told it its width: its own first resize (70 columns), and the resolved Items width (72) from `_sync_library_notes_reader_layout_from_shell`, scheduled after the refresh. Each re-packs the toolbar by rebuilding the canvas (807d6c9ce0, 2026-09-17, and 9c010c19a2, 2026-09-14, both after the 69 was set on 2026-09-08). When the resize came first, the second notice was judged against the rows the first rebuild was about to replace, so it asked again and got the same rows: 29 + 2 x 26 = 81. When the Items width came first, one rebuild did both: 55. A resident repaint never did this, because `_sync_library_canvas` resolves the layout before it repaints. Load only changes which notice arrives first.

**Fix (product).** `_adopt_library_browse_canvas` resolves the Notes layout before it builds a first-mount canvas, as the resident branch already does. The canvas composes once at its real width: **32 mounts, zero rebuilds, identical in every run**. That is the "zero canvas rebuilds" the phase-C design recorded, and it removes one or two 26-widget rebuilds from each first visit to Notes.

**Test.** The shared ceiling (69) could not tell 55 from 32 and sat between the two racing counts, so Notes has its own: 36 (32 plus about 11%, the file's formula; one rebuild is 26). The Media ceiling is unchanged (62 or 66 measured). Both tests now carry `@private_profile_test`: without it they stop at RecoveryRequired locally.

**Evidence.**
- Red without the fix, three runs of three: 57, 57 and 55 mounts against 36.
- Green with it: 10 of 10 at `-n 4`, one invocation at a time, under the private-profile marker. Load averages (1 min) beside the runs: 14.2, 14.3, 14.0, 13.5, 12.5, 11.6, 10.3, 10.3, 10.7, 11.7 on 18 CPUs. That is moderate, not the 49 of the filing; no load was created. The count no longer depends on it.
- 23 Library and Notes files under a scratch bootstrap plugin: 501 passed, 14 failed. The same ids without the fix: none fails only with it (13 with, 14 without, one flips).
- The Notes nodes of `test_library_shell.py`: 270 passed, 2 failed, both dev's flakes: they also fail without the fix when repeated alone (3 of 3, and 1 of 3).
- `test_library_phase_c_switch_storm.py`, which pins the restyle count of the same switch, passes under the same scratch bootstrap plugin. Run plainly, five of its six nodes stop at RecoveryRequired.

**Live check** (real app, scratch profile): Library, Media, then Notes: the Notes list opens with its toolbar in one row at 235 columns and finishes loading; no traceback in the log.

PR #3743 (Notes state across Folder/Files switches) is still open; this change is in `library_browse_route_swap.py` only.

**Files:** `tldw_chatbook/UI/Library_Modules/library_browse_route_swap.py`, `Tests/UI/test_library_phase_c_switch_residency.py`.
<!-- SECTION:NOTES:END -->
