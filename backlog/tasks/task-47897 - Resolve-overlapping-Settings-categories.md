---
id: TASK-47897
title: Resolve overlapping Settings categories
status: Done
created_date: 2026-12-19 21:28
labels:
- settings
- ux
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). Settings lists both Appearance and Theme, and both Data & Privacy and Privacy & Security. Check intent before merging; Trace and record the cause (file:line) before changing behaviour.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each Settings category has a distinct purpose stated in its description, or overlapping ones are merged
- [x] #2 Deep links keep working
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Map the overlap: which categories and rail groups the walkthrough saw as duplicates, and what each owns.
2. Settle what needs no owner decision: give each overlapping category a description that says what it owns and where the other half lives, without moving settings or renaming ids (tests and doc anchors depend on them).
3. Record the structural options (merging Appearance into Theme, renaming the "Data & Privacy" group) with a recommendation in the notes; leave the AC that needs that decision open.
4. Update the category table in Docs/User_Guide/settings.md.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Each overlapping Settings row now states its own purpose and points at the other, with nothing merged or renamed: Appearance vs Theme, and the "Data & Privacy" rail group vs its "Privacy & Security" category. No category id, DOM id, group title or User Guide anchor changed, so deep links are unaffected.

Cause (base 64e6b4b137 + task files):
- Appearance and Theme are separate on purpose: Appearance is a draft pane (density, motion, layout, plus a read-only theme row linking to Theme) and Theme applies immediately (picker, preview, editor). Their descriptions (settings_screen.py:5796 and 5802) both led with "theme".
- "Data & Privacy" is a rail group heading, not a category (settings_screen.py:6752). It is rendered as a bare Static with no description (settings_screen.py:18883-18887), and it holds Storage, Workspaces, Tool Profiles, Tools & MCP, Privacy & Security, Network and My profile. The Privacy & Security description (settings_screen.py:5833) listed its contents without saying how it differs from the group around it.

Changes (settings_screen.py, still 1 line under its 35046 budget):
- Appearance: "Density, motion, and layout defaults; the theme is picked in Theme."
- Theme: "Pick, try, clone, or edit a theme with live preview; layout is in Appearance."
- Privacy & Security: "Secrets, encryption, redaction, raw CLI host access: what may leave this machine; where data lives is the rest of Data & Privacy."
- The Data & Privacy heading gets a tooltip from a new `GROUP_TOOLTIPS` map: "Where your data lives and what may reach it: storage, workspaces, tools, network, your profile. Secrets and redaction: Privacy & Security." Other headings keep no tooltip; Domain Defaults keeps its own.
- Docs/User_Guide/settings.md: the category map explains the group/category split, and the Appearance, Theme and Privacy & Security rows say where the other half lives.

Optional, not needed for AC#1: renaming the group (e.g. "Data, Tools & Access") would change its DOM id and every "Data & Privacy — …" anchor, so it would need its own change with an anchor sweep. Merging Appearance into Theme would mix a draft pane with an apply-now pane, which the save contract keeps apart.

Tests: new Tests/UI/test_settings_category_purposes.py. `test_appearance_and_theme_state_distinct_purposes` pins both descriptions as non-empty, distinct and pointing at each other. `test_data_privacy_group_and_privacy_security_state_distinct_purposes` does the same for the rendered group heading's tooltip and the Privacy & Security description; it failed before the change (no tooltip).

Run: test_settings_category_purposes, test_settings_category_sweep and test_settings_personal_context: 125 passed.
Review r1 (2026-12-20): the tooltip on the Data & Privacy heading was mouse-only (a Static cannot take focus). The purpose now rides on each focusable row of the group: `GROUP_PURPOSES["Data & Privacy"]` ("Data & Privacy: where your data lives and what may reach it; secrets and redaction are Privacy & Security.") is appended to those rows' tooltips. Settings mirrors the focused control's tooltip into its focus-help line (`_update_focus_help`, task-2835), so Tab reads it. The heading has no tooltip now. The test checks the Storage and Privacy & Security rows carry it and Appearance does not (red before).
Review r2 (2026-12-20): with the group purpose appended, the Privacy & Security row's tooltip was 236 characters and was clipped on the one-row focus-help line. That row already states the split in its own description, so it no longer gets the purpose (129 characters now). The rule is data, not a category arm: a row whose description already names its group skips the purpose. (A `SettingsCategoryId` check tripped `test_settings_screen_category_comparisons_do_not_rise`, 203 against a ceiling of 202.) `test_every_category_tooltip_fits_the_focus_help_line` mounts Settings at 211x44 (the ThinkPad full-screen size) and checks every category tooltip fits the line's content width (red before: privacy-security 236). The longest is now Tool Profiles at 182.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
