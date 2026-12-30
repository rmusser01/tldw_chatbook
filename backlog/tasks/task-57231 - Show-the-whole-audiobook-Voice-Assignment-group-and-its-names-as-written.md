---
id: TASK-57231
title: Show the whole audiobook Voice Assignment group and its names as written
status: Done
assignee:
  - '@claude'
created_date: '2026-12-28 22:55'
updated_date: '2026-12-28 22:55'
labels:
  - tts
  - speech
  - ux
  - bug
dependencies:
  - TASK-55219
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
In Lab ▸ Speech ▸ AudioBook/Podcast, the Voice Assignment group cannot be used. TASK-55219 (PR 4574) gave the text box and the chapter editor beside it their rows and left this group out.

- Opened at 200 by 60, the group gets 8 rows. The character table shows one character, and everything below the voice list is cut off. The voice list and the speed and pitch boxes are also wider than their column.
- Saving a voice moves the highlight to the first character, while Remove still acts on the one chosen before. After Remove or Detect, the details name a character that is no longer the one the buttons act on, and other parts show old voices. Nobody could see this before the group had rows.
- Each time a character is chosen, its name is written into the sample text once more.
- The table, the details, the list of assignments and three toasts read names as markup: `[/b]` raises an error and `[draft]` disappears. Today's names hold no brackets (Detect finds single words, Add writes "Character 1"), so this makes the widget safe for later rather than repairing something users see.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 In a full-screen terminal (200 by 60), every control of the group can be scrolled into view whole, also with its folded parts open and 20 characters listed
- [x] #2 The character table shows at least 15 characters at a time
- [x] #3 The table, the details, the list of assignments and the three toasts show names, and the names of saved Kokoro mixes, with their brackets as written
- [x] #4 After Save, Remove, Reset All, Apply to All and Detect, the highlight, the details, the table and the list of assignments all show the character and voice that Save and Remove act on
- [x] #5 Choosing a character leaves the sample text as it was typed
- [x] #6 Each fault has a test that fails without its fix
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Measure each widget's region on the real Speech screen at 200 by 60.
2. Write tests that fail on the unfixed code: painted rows and columns on the real screen, bracketed names in every place that shows them, and what all parts show after each button.
3. Let the group be as tall as its parts, with a fixed height for the table.
4. Put names in the table as plain text, and turn markup off in the details, the list and the toasts.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The Voice Assignment group now shows all its parts, and all of them show the character and voice that the buttons act on.

- **Cause of the missing rows:** the widget had `height: 100%` inside a group that is as tall as its content, as the chapter editor had.
- **Heights:** the group is as tall as its parts, and the table has 20 rows. The chapter editor has a fixed height instead. Here two parts fold open and the list of assignments grows, so a fixed height would cut them off again.
- **Widths:** the voice list and the speed and pitch boxes were as wide as their row, label included. They now take what the label leaves.
- **One refresh for all parts:** Save, Remove, Reset All, Apply to All and Detect refresh the table, the details and the list together, and the table's highlight goes back to the selected character. Detect selects the first speaker and drops the voices of speakers it no longer finds.
- **Sample text:** choosing a character no longer writes its name into the text.
- **Names:** the table gets them through Rich's `escape`, and the details, the list and the toasts have `markup=False`. The names of saved Kokoro mixes arrive escaped, because the voice lists read markup, so `_get_voice_label` turns them back into plain text. The three rows of this file left the markup census.
- **Seen in the app** at 200 by 60 (scratch profile, no sound): four speakers detected in pasted text, a voice saved, a speaker removed, all voices reset, speakers detected again, and both folded parts open.

Seen and not changed:

- With OpenAI, Alloy reads for Ash, Ballad, Coral, Sage and Verse, which Detect gives out: the backend knows six voices and replaces any other. The guide says so.
- Saved as "Use Narrator Voice", a character is sent to the speech service with the voice id `narrator`, which OpenAI's backend also turns into Alloy. A character without a voice gets one of the generator's own voices, although the table says Narrator.
- After a change of provider, choosing a character whose voice the new provider lacks leaves the voice list as it was.
- "Preview Voice" and "Apply to Selected" only show a toast, and the speed, pitch and style are not used.
- `Select.BLANK` never matches an empty voice list, so "Apply to All" without a choice stores no usable voice (TASK-16503).
<!-- SECTION:NOTES:END -->
