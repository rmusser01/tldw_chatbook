---
id: TASK-46328
title: Hovering a Console left-rail Character title crashes the app when the character name holds markup
status: Done
assignee:
  - '@claude'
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
- [x] #1 With a character named `Dungeon [/] Master`, hovering the Character title and its collapse toggle shows the name literally and the app keeps running
- [x] #2 All three tooltip sites escape the title, and fixed-string section titles read exactly as before
- [x] #3 A mounted test with tooltips turned on (or rendering each tooltip's text as markup) fails on dev and passes with the fix
- [x] #4 (Added during implementation.) The Character body's identity line, whose tooltip carries the same name (`Widgets/Console/console_character_context.py`, `_sync_identity_line`), shows it literally on hover and the app keeps running
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Escape the runtime title with `escape_markup(...)` (`Utils/input_validation.py`, the TASK-1513 tooltip rule) at the three sites: the Character sync's `title.tooltip` and `_present_header_title`'s `title.tooltip` in `UI/Console_Modules/left_rail.py`, and `DestinationRailSectionHeader._toggle_tooltip` in `Widgets/destination_rail.py`. Escape only the interpolated title, so fixed titles (Home, Library, the other Console sections) give the same string as before.
2. Add a mounted test in a new `Tests/UI/` file: a minimal app hosting the real `ConsoleLeftRail`, a Character state whose current card is `Dungeon [/] Master`, `run_test(tooltips=True)`. Hover the title and the collapse toggle and read the shown tooltip; separately read each site's tooltip string right after the path that writes it and render it with `Content.from_markup`. Add a pure test of `_toggle_tooltip` for a markup title and for fixed titles.
3. Show the new tests failing with the product files swapped back to origin/dev, and passing with the fix.
4. Decide whether the new file joins `scripts/ui_pr_gate_census.txt`; run the markup census guard, ruff, and the backlog checks.
5. (Added during implementation.) The Character body's identity line ("<name> · Local · No open chat") sets its tooltip to the same raw name. Escape it the same way, in its own commit, and add it to the hover and per-site tests.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The card name now reaches the three Character tooltips through `escape_markup(...)` (`Utils/input_validation.py`, the TASK-1513 tooltip rule): `sync_character_context` and `_present_header_title` in `UI/Console_Modules/left_rail.py`, and `DestinationRailSectionHeader._toggle_tooltip` in `Widgets/destination_rail.py`. `_toggle_tooltip` escapes only `self.title`; `escape_markup` touches nothing but `[`, so the fixed titles Home, Library and the other Console sections pass give the same string as before. The painted title was already a `markup=False` Static and is unchanged. No `scripts/markup_interpolation_census.tsv` row: `check_markup_interpolation.py` passes, and an escaped site needs none.

New `Tests/UI/test_console_character_title_tooltip_markup.py`. It hosts the real `ConsoleLeftRail` under the app stylesheets with a real `ConsoleCharacterContextController` (only the navigation read is a stand-in: one current card, `Dungeon [/] Master`, one chat), wired as the Console wires it: each publication goes to `sync_character_context`. One test hovers the title and then the toggle with `run_test(tooltips=True)` and reads the text Textual's tooltip shows. One runs each writer alone on a cleared tooltip (the Character sync, the reconcile's `_present_header_title`, `sync_open(True)` and `sync_open(False)`) and renders the result with `Content.from_markup`, so an unescaped site is named. Pure tests pin the toggle copy: every fixed title passed today (the Console descriptors, "Model ⚠", "Details", "Diagnostics", "Browse", "Needs Attention (3)") gives exactly the old f-string, and a markup title renders literally.

Evidence (Windows, private-profile runner, `-n 2`). Red with dev's product code (this branch's base, 78ab4c8a90, differs from origin/dev 87e7233194 only under `backlog/`): 4 failed, 20 passed. The hover test failed with "the app stopped while showing console-rail-section-title-character's tooltip", and `run_test` then re-raised `MarkupError: auto closing tag ('[/]') has nothing to close`. The per-site test showed that MarkupError under all four keys, and both markup params of the pure test failed. With the fix: 24 passed. Neighbouring files (`test_destination_rail.py`, `test_console_rail_sections.py`, `test_console_character_context.py`, `test_home_triage_rail.py`, `test_library_crit9_rail.py`, `test_console_character_section_collapsed_render.py`, plus the new file): 186 passed, 10 failed. Eight of the 10 are `test_library_crit9_rail.py` with `RecoveryRequired: raw_source_selection_changed`, the known local full-app profile trap. The other two (`test_console_character_context.py::test_widget_query_validation_preserves_search_and_clear[needle-invalid1]` and `::test_character_mount_loads_groups_without_duplicate_cold_resume_worker`) passed when re-run serially with the fix (9 passed, both tests' params).

The new file joins `scripts/ui_pr_gate_census.txt` (floor 3216 to 3217), so later edits to the left rail or the shared header run it on their PR. No User Guide change: the only visible difference is that the tooltip shows the name instead of ending the app.
Added during implementation (second commit, AC #4): the Character body's identity line ("Dungeon [/] Master · Local · No open chat", `ConsoleCharacterContext._sync_identity_line` in `Widgets/Console/console_character_context.py`) is also a `markup=False` Static whose tooltip carried the raw name; hovering it ended the app the same way. It is escaped the same way, and the hover and per-site tests cover it. The hover helper hides the previous tooltip before each hover: in the full Console, the toggle's tooltip covered the identity line and the hover landed on the tooltip.

Final evidence, with all three product files swapped to origin/dev (`git show origin/dev:<path> > <path>`, then restored): 4 failed, 20 passed (the hover test, the per-site test, both markup params of the pure test). The per-site test showed `MarkupError: auto closing tag ('[/]') has nothing to close` for the Character sync, the reconcile, the open toggle and the identity line in one run, and for the closed toggle in the first red run. With the fix: 24 passed; with `test_console_character_context.py` alongside, 88 passed.

Checked once in the full Console screen with a throwaway probe (not committed): `ConsoleHarness` over a real file-backed ChaChaNotes database holding a card named `Dungeon [/] Master` and one chat, a character Chat now through the production handoff consumer, `run_test(tooltips=True)` at 160x45. With the fix, hovering the identity line, the title and the toggle each showed the name literally and the app kept running. With the product files at origin/dev, the first hover (the title in one run, the identity line in another) stopped the app with that MarkupError.
Checked and left unchanged: `Widgets/Home/home_rail.py:177` (`button.tooltip = row.title`, and the same title in the row's Button label). The titles are user-derived (note, conversation and media titles, watchlist names, Chatbook names, ingest file names), but every producer escapes them once before they reach HomeRail: `home_screen._home_content_recent_items`, `_watchlist_run_title` and the watchlist items, `_chatbook_title` (via `_safe_payload_text`) and `_ingest_job_title` in `Home/active_work_adapter.py`. The only other row, "Flashcards due: N", is fixed text. A throwaway probe built rows through those producers from `[/]` titles, mounted the real HomeRail with tooltips on, and hovered each row: every label and tooltip showed the title literally, and the app kept running. Escaping again in HomeRail would show a stray backslash (`Dungeon \[/] notes`). The producers' escape is right for HomeRail's two markup sinks (the label and the tooltip) but wrong for another consumer of the same `item.title`: the Home canvas title (`Home/dashboard_state.py:1459`), painted in a `markup=False` Static (`Widgets/Home/home_canvas.py:85-90`), so its heading reads `Dungeon \[/] notes`. That predates this task and is tracked as its own task. Every other `destination_rail.py` user passes fixed titles, labels and badges.
<!-- SECTION:NOTES:END -->
