---
id: TASK-41761
title: "No Library timing probe opens a media row, so the row-open path goes untimed"
status: Done
assignee:
- '@claude'
created_date: 2026-11-18 16:14
updated_date: 2026-11-29 12:01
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
6. Fix round 1 (review FG-rev1): the trigger names only what the rows time (I1); the probe isolates itself before any app import by the suite's own bootstrap and refuses a profile outside it (I2), shown with a decoy HOME; M8 to M10; new baseline.

## Implementation Notes

**The probe (AC#1).** `Helper_Scripts/library_click_probe.py` opens media rows after its rail clicks: rows 0 and 1 in turn, six times each, through `_exit_library_media_viewer` (the seam Back and Escape share) between opens. It waits for the row and lets the list settle, and `_click` queries the row again at the press, so the row race TASK-41766 records (still open) cannot hand it a detached button. Two columns are new, after the old ones:
- `paint`: press to the first frame that holds the item's text in the reader. It is read in a `Compositor.render_update` wrapper, stamped before that frame's check. The frames between the detail's layout and its text are checked too, inside the time, which is about 3 ms of each `paint` (2.7 to 3.5 ms on 12 opens, measured in the review).
- `wrcmp`: every `Widget.recompose` that ran. `recmp` (a screen's `refresh(recompose=True)`) keeps its meaning and reads 0 here, as §26 warns it can. The rail rows read `wrcmp` 2-4, so the counter moves.

The first version asked only whether the item's text view was laid out. A control that looked at the composed lines at that moment found no text in them: the raw view is laid out some frames before its lines exist, and the first version read about 10 ms early. `paint` now reads the composed lines.

**Controls** (temporary edits, reverted): with a text no item has, every open reports `-` after the 3 s cap and the summary says "the detail was never painted". Anything but no argument, `0` or `1` exits with the usage line. The rail rows' old columns match a run of the base's probe, within the two-shape count noise §26 and TASK-36952.3.8 record.

**Isolation (fix round 1).** The app's profile comes from `HOME` (`USERPROFILE` on Windows) and `TLDW_CONFIG_PATH`; `Backup_Recovery/profile_paths.py` ignores `XDG_DATA_HOME` on purpose. Before any app import the probe imports `Tests/conftest.py`, the suite's own bootstrap: it points `HOME`, `USERPROFILE`, `XDG_CONFIG_HOME`, `XDG_DATA_HOME` and `TLDW_CONFIG_PATH` at a fresh sandbox it removes at exit, selects the null keyring, denies network egress, and installs `real_profile_guard`, which refuses writes to the real profile. The probe first drops `TLDW_TEST_CONFIG_ROOT` (and its owner name and the xdist worker id), so the root is always fresh, and the two XDG names the bootstrap leaves. Then it refuses to start if the home, the effective or default config path, or the data root resolves outside the sandbox. The whole script runs behind this, the rail rows included.
- Shown with the documented command under a decoy `HOME` (a scratch tree with config, data, database and lock files; digest over path, type, mode, size, mtime and bytes of every entry): the base's probe took the tree from 13 entries to 29 (recovery bootstrap, admission registry, `evals.db` with its WAL, `collections_archives`); this one left it unchanged, and again with `TLDW_CONFIG_PATH`, all four XDG names, `TLDW_TEST_CONFIG_ROOT` and an xdist worker id all pointing into the decoy.
- Refusal: with `HOME` put back after the bootstrap (temporary edit), "refusing to run: ... is outside the probe's sandbox". With the decoy declared the real home and `TMPDIR` inside its profile, the guard keeps the sandbox out of it and the tree is unchanged.

**Recipe (AC#2).** §9 describes the rows and says when a move must run them; §26 points at them.

**Baseline (AC#3).** Dev ad5ed69a57 (this branch changes nothing under `tldw_chatbook/` or `Tests/UI/`), one machine (macOS, 18 CPUs), two runs back to back through `run.sh` with the isolated probe, row order swapped, six opens a row, medians over n=5 (each row's first open left out). They replace the pair recorded before the isolation, whose start-up was different.

| run | 1-min load before / after | row 0 `paint` | row 1 `paint` | first open of the run |
|---|---|---|---|---|
| row 0 first | 3.87 / 4.56 | 57 ms (54-68) | 59 ms (51-166) | row 0, 181 ms |
| row 1 first | 4.56 / 5.02 | 57 ms (55-68) | 56 ms (48-67) | row 1, 175 ms |

On all 24 opens: `recmp` 0, `full` 0 (a row open paints by partial update), `wrcmp` 1, `mnt` 19; `nodes` 180 on each run's first open and 155 after. `maxgap` is 20-32 ms, except 122-129 ms on the first open of each run and on three later opens of the first run, one of which holds its 166 ms `paint`; the median stays. (Before the isolation, at load 7.4 to 7.9: 58 and 67 ms, then 53 and 57 ms, no such gaps.)

**Follow-up, filed as TASK-43104.** The sibling probes that import `Tests.UI.app_factory` without this isolation have the hole this one had: run by hand, they open the caller's own profile. They are `library_switch_teardown_probe.py` and `library_restyle_attribution_probe.py`.

**Files.** `Helper_Scripts/library_click_probe.py`, `backlog/docs/library-decomposition-recipe.md`.
