---
id: TASK-38728
title: "Console environment state loads Textual through console_glyphs"
status: Done
assignee:
- '@claude'
created_date: 2026-11-04 02:52
updated_date: '2026-11-28 20:41'
labels:
- follow-up
- architecture-review-2026-10-25
- console
priority: low
references:
- tldw_chatbook/Chat/console_environment_state.py
- tldw_chatbook/Chat/console_glyphs.py
dependencies:
- TASK-36944.4
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-36944.4 moved the inspector section state into the Textual-free Chat/console_inspector_state.py. Chat/console_environment_state.py still imports Chat/console_glyphs, which imports Widgets.destination_rail, so importing environment state loads Textual and keeps a Chat-to-Widgets edge in layer_direction_allowlist.tsv.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Importing tldw_chatbook.Chat.console_environment_state in a fresh interpreter loads no textual module, asserted by a test
- [x] #2 The console_glyphs to Widgets.destination_rail allowlist row is deleted, or the task notes name what still needs it
- [x] #3 The Console environment and inspector tests show no new failures against dev
<!-- AC:END -->

## Implementation Plan

Owner ruling 2026-11-28: amend ADR-034 and move the two disclosure glyphs to a kernel-level module under `Utils/` that both `Widgets/destination_rail.py` and `Chat/console_glyphs.py` import.

1. Add a fresh-interpreter test to `Tests/Architecture/test_layer_direction.py` (beside `test_change_review_provider_imports_without_textual`) asserting that `import tldw_chatbook.Chat.console_environment_state` loads no `textual` module; show it red at base.
2. Define `GLYPH_EXPANDED`/`GLYPH_COLLAPSED` once in `Utils/Utils.py` (kernel, already loaded at boot, Textual-free), so no new module touches the boot-import ratchets. `destination_rail` and `console_glyphs` import them from there; every existing import path keeps resolving to the same object.
3. Delete the `Chat.console_glyphs -> Widgets.destination_rail` row from `layer_direction_allowlist.tsv`.
4. Keep the identity assertion in `Tests/UI/test_destination_rail.py`, now also pinned to the Utils definition.
5. Write a dated amendment section into ADR-034 quoting the ruling, and update its index row in `backlog/decisions/README.md`.
6. Probe through `run.sh`: count `textual` modules after importing environment state, before and after. Run the Console environment, inspector, glyph and destination-rail tests, the layer guard and both boot-import ratchets.

## Implementation Notes

Following the owner's 2026-11-28 ruling ("Amend ADR-034"), the two disclosure glyphs now live in a kernel module, so Console environment state no longer loads Textual.

- **The move.** `GLYPH_EXPANDED` and `GLYPH_COLLAPSED` are defined once, in `Utils/Utils.py`. That module is in the kernel layer, already loaded at boot and free of Textual, so the move adds no module to either boot-import ratchet. Importing `tldw_chatbook.app` now loads one module fewer, 686 against 687 at base, because `Widgets.destination_rail` is no longer pulled in. Neither boot constant moves: ADR-097 tightens only past a 30-module slack. `Widgets/destination_rail.py` imports the glyphs from there and still re-exports them, so `UI/Evals/library_rail.py`, `console_inspector_section.py` and the other importers resolve to the same objects. `Chat/console_glyphs.py` re-exports them from `Utils/Utils.py`. That breaks its import of `destination_rail` and, through it, of Textual. `console_rail_state`, which imports `console_glyphs`, loses Textual too.
- **AC#1.** The new test is `Tests/Architecture/test_layer_direction.py::test_console_environment_state_imports_without_textual`, a fresh interpreter run beside `test_change_review_provider_imports_without_textual`. Red at base: "135 textual modules were imported". Green after the change.
- **Probe through run.sh** (`import tldw_chatbook.Chat.console_environment_state`, then count `sys.modules`):
  - base cf788f548e: 135 textual modules, `Widgets.destination_rail` loaded, 30 tldw_chatbook modules;
  - head: 0 textual modules, `destination_rail` not loaded, 27 tldw_chatbook modules.
- **AC#2.** The row `Chat.console_glyphs -> Widgets.destination_rail (top)` is deleted from `layer_direction_allowlist.tsv`. `test_allowlist_has_no_stale_rows` and `test_no_new_upward_import` pass.
- **ADR-034 invariants.**
  - There is still one definition.
  - The identity assertion in `Tests/UI/test_destination_rail.py` now chains through the new home: `console_glyphs.X is destination_rail.X is Utils.X`.
  - `destination_rail` still has no Chat import.
- **ADR-034 itself.** I added a dated amendment section that quotes the ruling; the accepted text is unchanged. The index row in `backlog/decisions/README.md` now reads "Accepted; amended 2026-11-28". ADR-355 cites "`Chat/console_glyphs.py` glyph re-exports per ADR-034". That is still true, so I left it unedited.
- **AC#3, against dev cf788f548e (run.sh, `-n 4`).** I ran 29 files: the Console environment tests (`Tests/Chat/test_console_environment_state.py`, `Tests/UI/test_console_environment_*.py`), the inspector tests (`Tests/Chat/test_console_inspector_presentation.py`, `Tests/UI/test_console_inspector_*.py`, `test_chat_screen_console_inspector_loader.py`), the rail-state tests, `test_console_glyphs.py`, `test_console_rail_handle.py`, `test_console_rail_sections.py`, `test_destination_rail*.py`, `Tests/Utils/test_truncate.py` and the layer test. Result: 898 passed, 58 failed. The same 58 fail at base: 47 in `test_console_environment_wiring.py` and 11 in three inspector files, 56 of the 58 on `RecoveryRequired`.
  - Unmasked A/B: I put `@private_profile_test` on the failing tests in both worktrees, ran head then base, and reverted. Those 58 then gave 54 passed and 4 failed on each side, with the same ids and the same assertion lines.
- **Files:** `tldw_chatbook/Utils/Utils.py`, `tldw_chatbook/Widgets/destination_rail.py`, `tldw_chatbook/Chat/console_glyphs.py`, `Tests/Architecture/layer_direction_allowlist.tsv`, `Tests/Architecture/test_layer_direction.py`, `Tests/UI/test_destination_rail.py`, `backlog/decisions/034-shared-rail-disclosure-glyphs.md`, `backlog/decisions/README.md`.
