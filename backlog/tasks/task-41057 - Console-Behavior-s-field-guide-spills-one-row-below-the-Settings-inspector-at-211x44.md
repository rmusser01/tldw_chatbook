---
id: TASK-41057
title: "Console Behavior's field guide spills one row below the Settings inspector at 211x44"
status: Done
assignee:
- '@claude'
created_date: 2026-11-15 02:03
updated_date: '2026-11-29 07:00'
labels:
- follow-up
- architecture-review-2026-10-25
- settings
- ui
- tests
priority: low
references:
- Tests/UI/test_settings_field_guide_in_view.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/UI/test_settings_field_guide_in_view.py::test_console_behavior_fallback_guide_stays_in_the_inspector_view` fails both of its params on dev ecad404bd4 (2026-11-15) (bootstrap profile). At 211x44, after a click on `settings-console-default-streaming`, or after resizing from 235x52 to 211x44 with `settings-console-default-temperature` focused, the guide's "Validation" row sits at rows 39-40, outside the inspector view (rows 17-39).

TASK-1378.2's report recorded both params red at its base on 2026-11-07. 211x44 is the owner's ThinkPad at full screen, so the last guide row is cut off on a real machine.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 At 211x44 and 235x52, every guide row of the focused Console Behavior field is inside the inspector view
- [x] #2 Both params pass on dev
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce both params and find which late change moves the last guide row out of view (the row's own re-wrap, or the fold row that shrinks the view).
2. Fix the scroll or fit computation in `settings_screen.py`, not the CSS.
3. Run the whole field-guide file and the other inspector tests, and check it live at 211x44 and 235x52.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Three causes. No CSS changed.** The first two are in the fit computation and date from 73a5015303 (2026-10-13, TASK-33007), which made the inspector scroll no further than the guide needs. The third is copy.

1. **A stale scroll offset (the click).** `_scroll` turned screen rows into content rows with `scroll_y`. When the next field's guide is a row shorter, the pane clamps `scroll_y` (10 to 9) before `region` is re-mapped, so every content row came out one too low: a probe read the headings as `[-1, 17, 23]`. The fit then thought the guide already showed. It now reads `virtual_region`, which is in content rows and needs no offset. The guide rows are direct children of the pane in all five guided categories.
2. **A fold row that was not laid out yet (the resize).** "▼ more" takes one row from the view. On a resize to 211x44 it is switched on in the same refresh as the scroll, so `_scroll` fitted the guide to 23 rows and the next layout left 22. `_scroll` now re-checks the fold row first and counts the row it is about to take or give back. The trailing `_update_inspector_overflow_hint` call moved into `_scroll`; the pane's `scroll_y` watch covers the scroll itself.
3. **A guide taller than the view.** Criterion 1 is about every Console Behavior field, and the existing test covers only the fallbacks. A probe over all 27 guided fields at both sizes found one more at 211x44: **Tool result display**, whose guide was 24 rows with its heading in a 22-row view (base too). Its Consequences and Applies copy is two rows shorter and says the same things.

A second `call_after_refresh` hop also turned the fallback test green. It was dropped, because `lessons-textual.md` (TASK-34000.25) records that such a hop does not wait for a layout.

**Stale in the task:** the click case fails on `settings-console-default-verbosity`, not `streaming` (TASK-33007.7 reordered the rows).

**Evidence** (`Tests/UI/test_settings_field_guide_in_view.py`, `-n 4`, private-profile children, base c1eb4691ab)
- Base: 2 failed, 10 passed; both params of `test_console_behavior_fallback_guide_stays_in_the_inspector_view`, `('Validation', 39, 40)` outside 17..39.
- `virtual_region` alone: the click passes, the resize still fails.
- New `test_other_console_behavior_guides_fit_the_inspector_view[211x44|235x52]` (the 13 guided fields beside the fallbacks): 211x44 red before the copy change, `('Applies', 36, 41)` outside 17..39.
- After: 14 passed.

**Seen once, not reproduced:** one probe run at `-n 2` under load clipped Max parallel runs by two rows because the layout had not caught up when `_scroll` ran (it clamped to the previous guide's `max_scroll_y`). Four more runs at `-n 4`, and 66 focus moves live with a trace, never showed it. The focus route has ordered itself with one `call_after_refresh` since 2026-07; this change neither adds nor removes that race.

**Covering runs.** The inspector, narrow-layout, save-reach, connect-row and fallback-row files: 188 passed, 10 stopped at the local RecoveryRequired trap. Under the bootstrap profile those two files give 9 passed and 1 failed (`test_inspector_does_not_wrap_mid_word[size0-overview…]`), the same as base. `test_settings_configuration_hub.py -k "inspector or guid or overflow or fold or scroll or scope"`: 46 passed (bootstrap profile).

**Live check** (vfa.sh, scratch HOME): at 211x44, landing on Verbosity and then Tab and Shift+Tab through Reasoning summary, Thinking, Thinking budget, Reasoning effort, Streaming, Max tokens and Temperature showed the whole guide, heading to Validation, every time. Temperature with the window resized from 235x52 to 211x44 and back three times kept Validation in view; the same resize on base dropped it all three times. Landing on Tool result display at 211x44 shows the heading to the last Applies row; on base the heading and Purpose were off the top.

`settings_screen.py` is unchanged in size (34,992 lines). `Docs/User_Guide/settings.md` already promises this ("no further than it takes to show that field's whole Focused field guide") and does not quote the trimmed copy, so it needed no change. The file's whole run is on no PR lane; two of its other nodes are in the census.

Files: `tldw_chatbook/UI/Screens/settings_screen.py`, `Tests/UI/test_settings_field_guide_in_view.py`.
<!-- SECTION:NOTES:END -->
