---
id: TASK-41769
title: "The phase-C media region census is red on dev: four media @on rows are unclassified"
status: Done
assignee: ['@claude']
created_date: 2026-11-18 16:14
updated_date: '2026-11-29 06:21'
labels:
- follow-up
- architecture-review-2026-10-25
- library
- tests
priority: low
references:
- Tests/UI/test_library_phase_c_region_ownership.py
- tldw_chatbook/UI/Screens/library_screen.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/UI/test_library_phase_c_region_ownership.py::test_the_census_covers_every_media_row_on_the_screen_exactly_once` fails serially at dev 908e9840aa (2026-11-18). The census has three sets: migrated, deferred canvas-origin and permanent screen. Four media `@on` rows on `LibraryScreen` are in none of them:
- `handle_library_media_take_note`, added in 47f5bbea32 (2026-10-09);
- `handle_library_media_link_undo`, added in e4680be1a9 (2026-10-19);
- `handle_library_media_edit_field_changed` and `handle_library_media_analysis_text_changed`, added in 05b078e1c2 (2026-10-20).

The census file was last edited on 2026-09-09, and no PR lane runs it. The TASK-36952.3.4 review found it red at that slice's base, 14bd55bcf3, and at its head. The four rows predate the series (2026-10-09 to 2026-10-20), so the test was red before the series too. While it is red, the census cannot catch the next unclassified row, and catching one is its only job.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each of the four rows is classified by where its message is posted, with the reason recorded beside it
- [x] #2 The census test passes on dev
- [x] #3 The census test runs on a PR lane, or the reason it does not is recorded
<!-- AC:END -->

## Implementation Plan

(Written with the notes, after the work; the rules ask for it before.)

1. Find where each of the four rows' controls is composed.
2. Add each to the set its origin puts it in, with the reason beside it, and move the pinned sizes.
3. Put the census test on the UI PR gate.

## Implementation Notes

**All four rows are posted by the Reader, so all four are permanent screen rows.** Each control is composed in `LibraryMediaViewer` (`Widgets/Library/library_media_viewer.py`), which is not inside the media canvas, so the canvas never sees the message:

| row | control | composed in |
|---|---|---|
| `handle_library_media_take_note` | `#library-media-take-note` | `_compose_primary_toolbar` |
| `handle_library_media_link_undo` | `#library-media-link-undo` | `_compose_primary_toolbar` |
| `handle_library_media_edit_field_changed` | `#library-media-edit-title`, `-author`, `-url`, `-keywords` | `_compose_edit_form` |
| `handle_library_media_analysis_text_changed` | `#library-media-analysis-edit-text` | `_compose_analysis_edit_form` |

The permanent set grows from 44 to 48 (Reader rows 26 to 30), with the reason as a comment beside each row. The migrated and deferred sets are unchanged.

**Lane (AC#3).** `test_the_census_covers_every_media_row_on_the_screen_exactly_once` is on the UI PR gate as one node. The rest of the file stays off it: three of its tests build an app and stop at `RecoveryRequired` without a marker, and they are outside this task and TASK-41772's 63.

The floor goes from 2895 to 2896.

**Evidence** (macOS, `run.sh`, serial, load 9-15): the base file is red on the four names; dropping `handle_library_media_take_note` from the new set is red on that name; as committed the census passes 3 of 3 (1.6 s each). The whole file gives 87 passed and 3 failed, the three being the `RecoveryRequired` tests above; all 48 `test_a_permanent_row_stays_on_the_screen` cases pass, the four new ones included.

Files: `Tests/UI/test_library_phase_c_region_ownership.py`, `scripts/ui_pr_gate_census.txt`, `scripts/check_ui_pr_gate_census.py`.
