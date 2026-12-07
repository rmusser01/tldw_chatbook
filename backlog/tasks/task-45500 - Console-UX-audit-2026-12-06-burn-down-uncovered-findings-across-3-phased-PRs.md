---
id: TASK-45500
title: 'Console UX audit 2026-12-06: burn down uncovered findings across 3 phased PRs'
status: Done
assignee: []
created_date: '2026-12-06 17:35'
labels:
  - console
  - ux-review-2026-12-06
  - umbrella
dependencies: []
references:
  - Docs/QA/console-full-ux-review-2026-12-06.md
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Why: An independent Senior HCI/UX consultant audit of the entire Console destination (`Docs/QA/console-full-ux-review-2026-12-06.md`) evaluated every Console shell region, rail, tab surface, transcript, rich card, approval/hook/authority surface, inspector, embedded terminal, picker, and modal cluster (52 modal classes across 48 files) via dual-track live headless probing (`80x24..220x50`, 5 theme/rendering modes, 51 WCAG cells, keyboard/focus/mouse stress) and deep code/CSS critique. Console scored 23/56 overall (18/40 Nielsen, 5/16 TUI axes) with 35 prioritized findings (`F-01`..`F-35`).

Deduplication against open PRs (verified 2026-12-06):
- PR #4010 / #4011 (`ADR-375` Command Deck & Composer) already own: stacked deck strips / `ConsoleDeckTray` (`F-01` deck slice), `ConsoleStatusChips` Library policy & 4-slot compaction (`F-03` Library slice, `F-26`), `ConsoleComposerMenuModal` replacement (`ConsoleCommandDrawer`), composer `"bright_black"` / `$ds-status-ready-readable` / `$tldw-focus-fill` (`F-08` composer slice), 5-region `CONSOLE_TAB_REGIONS` + `ConsoleSetupModal` `Space` (`F-12` deck slice), header voice toggles (`Dictate ▾`), and 80-col composer horizontal budget (`F-33` composer slice).
- PR #4023 (`TASK-45400`) already owns: `AppFooterStatus` `paper_light` `1.93:1` contrast fix in `css/components/_widgets.tcss` and `high_contrast_yellow_black` `tldw-focus-fill` (`F-08` footer slice).
- PR #3982 (`TASK-44917`) already owns: `F6` from the session tab strip continuing from transcript (`F-12` tab-strip F6 slice).
- PR #3739 (`TASK-33621.4`, `TASK-33620.1`) and draft PR #3969 (`TASK-38574/38575`) already own readiness copy and ADR-237/367 automatic compaction defaults (`F-15` readiness/compaction-default slices).
- PR #4017 (`ADR-373`) adds the Inspector Tools section (`right_rail.py`).

Phased delivery plan (strictly non-duplicative):
- PR 1 (`feat/console-ux-p0-fixes`): Parent epic + all 17 tracking subtasks + all 8 uncovered P0 workstreams (`TASK-45500.1`..`TASK-45500.8`).
- PR 2 (`feat/console-ux-p1-fixes`): Uncovered P1 workstreams (`TASK-45500.9`..`TASK-45500.13`).
- PR 3 (`feat/console-ux-p2-p3-fixes`): Uncovered P2/P3 workstreams (`TASK-45500.14`..`TASK-45500.17`).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 PR 1 completes and merges all 8 uncovered P0 subtasks (`TASK-45500.1`..`8`) with regression tests and green preflight.
- [x] #2 PR 2 completes and merges all 5 uncovered P1 subtasks (`TASK-45500.9`..`13`) with regression tests and green preflight.
- [x] #3 PR 3 completes and merges all 4 uncovered P2/P3 subtasks (`TASK-45500.14`..`17`) with regression tests and green preflight.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
All 17 deduplicated Console UX audit subtasks (`TASK-45500.1`..`TASK-45500.17`) implemented and verified across 3 stacked, non-duplicative PRs:
- PR 1 (`feat/console-ux-p0-fixes`, PR #4025): `TASK-45500.1`..`TASK-45500.8` (uncovered P0 findings).
- PR 2 (`feat/console-ux-p1-fixes`, PR #4030): `TASK-45500.9`..`TASK-45500.13` (uncovered P1 findings).
- PR 3 (`feat/console-ux-p2-p3-fixes`): `TASK-45500.14`..`TASK-45500.17` (uncovered P2/P3 findings).
<!-- SECTION:NOTES:END -->
