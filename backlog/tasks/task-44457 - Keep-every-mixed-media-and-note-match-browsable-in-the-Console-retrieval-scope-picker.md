---
id: TASK-44457
title: Keep every mixed media and note match browsable in the Console retrieval-scope
  picker
status: Done
created_date: 2026-12-02 18:05
priority: medium
references:
- tldw_chatbook/Widgets/Console/console_scope_picker_modal.py
- tldw_chatbook/UI/Console_Modules/workspace.py
- tldw_chatbook/UI/Screens/chat_screen.py
updated_date: 2026-12-02 19:43
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding CX-03 on b2ecb269f0b01355e40ff65c99afedf8fa561491.

Open the default All view with 11 media items and 11 notes and press Next on the default 20-item first page. No workspace universe or filter is needed. Two matching items cannot be browsed or selected individually from All. Navigation reports a second page but renders no matches.

Reached through The conversation and workspace scope actions mount the picker from chat_screen.py:10863 and UI/Console_Modules/workspace.py:5825.. Affected code is ConsoleScopePickerModal._run_refresh / _next_page.

Evidence (measured). A mounted real Textual picker with repository SourceLister fixtures, stock CSS, default page size and Pilot clicking Next reported 22 matches, 20 on page one and zero on page two. Control with 22 media returned 20 plus two. Every source receives the same global offset at line 431; the combined first page is truncated at line 462. The module documents a v1 limitation on large mixed/restricted libraries and calls small libraries exact; this fixture demonstrates the failure in a two-page unrestricted library.

Smallest improvement. Merge by a stable global key and maintain separate source cursors or provide a bounded per-source merge sufficient for the requested global offset. Keep stable tie breaks and current sort/filter/scope handling. Medium effort.

Related work. Searched active/completed tasks, archive, drafts and original audit for mixed scope-picker pagination, skipped results, per-type offset and ConsoleScopePickerModal. Done TASK-455 introduced the picker and explicitly tracked other v1 fetch-window edges; TASK-38726 addresses injected data services; TASK-36944.5 addresses an import cycle. No task found for the small unrestricted mixed page.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 With 11 media and 11 notes and default page size, two pages expose all 22 distinct items exactly once.
- [x] #2 Mixed rows remain individually selectable across pages under each offered sort; the displayed page count and Next state agree with the rendered results.
- [x] #3 Single-source and existing workspace-universe selection behavior remain covered.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no. ADR path: N/A. Preserve the existing source lister and picker state, page the stable globally sorted mixed rows, and exercise selection at the second page under each sort.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Global paging merges bounded per-source prefixes, including universe-filtered and title-within-type ordering. The real modal rendered all 22 distinct sources across two pages under every sort. It preserves existing selected details even outside the current workspace universe. The targeted picker and reader checks passed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
