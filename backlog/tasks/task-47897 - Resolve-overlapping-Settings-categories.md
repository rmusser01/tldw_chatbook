---
id: TASK-47897
title: Resolve overlapping Settings categories
status: In Progress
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
- [ ] #1 Each Settings category has a distinct purpose stated in its description, or overlapping ones are merged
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
Appearance and Theme now each say what they own and where the other half lives. The "Data & Privacy" rail group against the "Privacy & Security" category is a naming decision left to the owner (AC#1 stays open for it).

Cause (base 64e6b4b137 + task files):
- Appearance and Theme are separate categories on purpose: Appearance is a draft pane (density, motion, layout, with a read-only theme row linking to Theme) and Theme applies immediately (picker, preview, editor); their save models differ. Their rail descriptions (settings_screen.py:5797 and 5803) both led with "theme", so the split was not visible.
- "Data & Privacy" is a rail group heading, not a category (settings_screen.py:6753). It holds Storage, Workspaces, Tool Profiles, Tools & MCP, Privacy & Security, Network and My profile, so its name repeats the one category it contains whose job is privacy. The group id derives from its title (settings_screen.py:10652, `settings-category-group-data-and-privacy`), and the User Guide headings "Data & Privacy — <category>" are anchors other pages link to.

Changes:
- Appearance: "Density, motion, and layout defaults; the theme is picked in Theme."
- Theme: "Pick, try, clone, or edit a theme with live preview; layout is in Appearance."
- Docs/User_Guide/settings.md category table: both rows say where the other half lives.
- No category id, route or group title changed, so deep links are unaffected (AC#2).

Owner decision (not implemented):
- A. Keep the group name (today).
- B. Rename the group, e.g. "Data, Tools & Access". Clearer, but the group's DOM id changes with its title (test_settings_configuration_hub.py and test_settings_personal_context.py reference it) and every "Data & Privacy — …" User Guide anchor needs a sweep.
- C. Merge Appearance into Theme: one stop for looks, but it mixes a draft pane with an apply-now pane, which the Settings save contract keeps apart.
Recommendation: B, done as its own change with the anchor sweep; not C.

Tests: the description copy has no pins, and no new test: nothing behavioural changed. Deep links: Tests/UI/test_settings_category_sweep.py (every category renders and is reachable) and Tests/UI/test_settings_theme_picker_screen.py: 133 passed, 1 failed; the failure (test_theme_names_with_markup_render_literally_everywhere, its toast list empty at load ~95) passed when re-run alone.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
