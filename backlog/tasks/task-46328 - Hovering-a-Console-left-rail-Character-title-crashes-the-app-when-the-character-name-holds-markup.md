---
id: TASK-46328
title: Hovering a Console left-rail Character title crashes the app when the character name holds markup
status: To Do
assignee: []
created_date: '2026-12-12 11:03'
labels:
  - console
  - ui
  - crash
  - bug
  - follow-up
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
In a character chat, the Console left rail's Character section header shows "Character · <card name> · N chats" (`UI/Console_Modules/left_rail.py:601-609`). The header text is safe: a `Static(..., markup=False)` (`Widgets/destination_rail.py:197-202`). Its tooltips are not. A card name such as `Dungeon [/] Master` (an imported card can carry one) crashes the app when the user hovers the title or its collapse toggle.

On origin/dev 87e7233194, three tooltips carry that title unescaped:
- `left_rail.py:597`, `title.tooltip = header.title`, in the Character sync;
- `left_rail.py:2062`, `title.tooltip = base_title`, in `_present_header_title` (the allocation reconcile path, line 1555-1559);
- `Widgets/destination_rail.py:280-286`, `_toggle_tooltip` returns `f"Collapse {self.title}"` or `"Expand ..."`. `sync_open` refreshes it (`destination_rail.py:270`), and the reconcile path calls that at `left_rail.py:1559`.

On hover, Textual 8.2.8 calls `Tooltip.update(text)` (`Screen._handle_tooltip_timer`), and that parses markup. Probe, 2026-12-12, Textual 8.2.8: a `Static` whose tooltip is `Character · Dungeon [/] Master · 3 chats`, hovered in `run_test(tooltips=True)`, raised `MarkupError: auto closing tag ('[/]') has nothing to close` and the app exited with return code 1, 2 of 2 runs. `run_test` turns tooltips off by default, which is why existing tests never see this.

This has been on dev since 96f24f0efa ("add character conversation context"). None of the three sites is in `scripts/markup_interpolation_census.tsv`, because the name reaches them through `header.title` rather than an f-string at the site. The repo rule (CLAUDE.md, TASK-1513) is that tooltips wrap runtime values in `escape_markup(...)` from `Utils/input_validation.py`. The other context sections' titles are fixed strings, so they are unaffected.

Source: local review of PR #4131 (TASK-33792), pass 2, 2026-12-12.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 With a character named `Dungeon [/] Master`, hovering the Character title and its collapse toggle shows the name literally and the app keeps running
- [ ] #2 All three tooltip sites escape the title, and fixed-string section titles read exactly as before
- [ ] #3 A mounted test with tooltips turned on (or rendering each tooltip's text as markup) fails on dev and passes with the fix
<!-- AC:END -->
