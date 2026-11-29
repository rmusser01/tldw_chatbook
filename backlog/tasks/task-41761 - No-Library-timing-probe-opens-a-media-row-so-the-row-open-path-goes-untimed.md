---
id: TASK-41761
title: "No Library timing probe opens a media row, so the row-open path goes untimed"
status: Done
assignee:
- '@claude'
created_date: 2026-11-18 16:14
updated_date: 2026-11-29 10:47
labels:
- follow-up
- architecture-review-2026-10-25
- library
- performance
priority: low
references:
- Helper_Scripts/library_click_probe.py
- Helper_Scripts/library_switch_teardown_probe.py
- backlog/docs/library-decomposition-recipe.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The media series' timing criterion (TASK-36952.3.8 AC #5 and parent TASK-36952.3 AC #4) used the recipe's two instruments:
- `Helper_Scripts/library_click_probe.py` (recipe §9);
- `Helper_Scripts/library_switch_teardown_probe.py` (recipe §26).

Both switch rail modes, and neither presses a media row. The row-open path, `handle_library_media_row` -> `_refresh_library_media_detail` -> the viewer sync, was therefore never timed, although slices 3.3 and 3.6 moved it into the controller. The ruling that chose these probes named the cost: "a media-row click regression goes unmeasured". The 3.8 notes record the gap (2026-11-18). The owner waived AC #5 on the rail-switch data alone.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A Helper_Scripts probe opens a media row headless and reports the press-to-painted-detail time with its recompose, full-update and mount counts, in the click probe's report format
- [x] #2 The recipe says when a move must run it, alongside §9 and §26
- [x] #3 Two order-swapped runs of the probe on one dev commit are recorded in the notes as its baseline, with n and the load
<!-- AC:END -->

## Implementation Plan

1. Extend `Helper_Scripts/library_click_probe.py` (less code than a sibling: the harness, the counters, the sampler and the report are all there). After its rail clicks, open media row 0 and row 1 in turn, six times each, leaving the viewer between opens, and wait for the settled row before each press (the row race TASK-41766 records).
2. Two columns at the end of its table: `paint`, press to the first paint whose layout holds that item's text in the reader, and `wrcmp`, every `Widget.recompose` (the existing `recmp` sees only a screen's `refresh(recompose=True)`, recipe §26). The rail rows and the old columns keep their meaning.
3. Check each new instrument can move: a wrong expected text must report "never painted", and a rail switch must show a non-zero `wrcmp`.
4. Recipe §9 says when a move must run it; §26 points at it.
5. AC#3: two runs on one commit, row order swapped, with `uptime` beside each, recorded in the notes.

## Implementation Notes

**The probe (AC#1).** `Helper_Scripts/library_click_probe.py` opens media rows after its rail clicks: rows 0 and 1 in turn, six times each, through `_exit_library_media_viewer` (the seam Back and Escape share) between opens. It waits for the row and lets the list settle, and `_click` queries the row again at the press, so the row race TASK-41766 records (still open) cannot hand it a detached button. Two columns are new, after the old ones:
- `paint`: press to the first frame that holds the item's text in the reader. It is read in a `Compositor.render_update` wrapper, stamped before the check so the check's cost is not in it.
- `wrcmp`: every `Widget.recompose` that ran. `recmp` (a screen's `refresh(recompose=True)`) keeps its meaning and reads 0 here, as §26 warns it can. The rail rows read `wrcmp` 2-4, so the counter moves.

The first version asked only whether the item's text view was laid out. A control that looked at the composed lines at that moment found no text in them: the raw view is laid out some frames before its lines exist, and the first version read about 10 ms early. `paint` now reads the composed lines.

**Controls** (temporary edits, reverted): with a text no item has, every open reports `-` after the 3 s cap and the summary says "the detail was never painted". A bad argument exits with the usage line. The rail rows' old columns match a run of the base's probe, within the two-shape count noise §26 and TASK-36952.3.8 record.

**Recipe (AC#2).** §9 describes the rows and says when a move must run them; §26 points at them.

**Baseline (AC#3).** Dev ad5ed69a57 (this branch changes nothing under `tldw_chatbook/` or `Tests/UI/`), one machine (macOS, 18 CPUs), two runs back to back through `run.sh`, row order swapped, six opens a row, medians over n=5 (each row's first open left out).

| run | 1-min load before / after | row 0 `paint` | row 1 `paint` | first open of the run |
|---|---|---|---|---|
| row 0 first | 7.88 / 7.87 | 58 ms (49-77) | 67 ms (54-75) | row 0, 77 ms |
| row 1 first | 7.87 / 7.40 | 53 ms (49-55) | 57 ms (51-69) | row 1, 80 ms |

On all 24 opens: `recmp` 0, `full` 0 (a row open paints by partial update), `wrcmp` 1, `mnt` 19; `nodes` 180 on each run's first open and 155 after. `maxgap` 20-41 ms.

**Files.** `Helper_Scripts/library_click_probe.py`, `backlog/docs/library-decomposition-recipe.md`.
