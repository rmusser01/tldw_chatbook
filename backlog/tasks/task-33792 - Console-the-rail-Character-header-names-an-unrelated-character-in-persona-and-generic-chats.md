---
id: TASK-33792
title: >-
  Console: the rail Character header names an unrelated character in persona and
  generic chats
status: In Progress
assignee: []
created_date: '2026-10-02 04:57'
labels:
  - console
  - ux-review-2026-10-01
  - bug
dependencies: []
references:
  - Docs/superpowers/qa/roleplay-library-layout-review-2026-10-01/report.md
  - Docs/superpowers/qa/roleplay-library-layout-review-2026-10-01/findings.json
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by the 2026-10-01 Roleplay NN/g + HCI review: finding RP-084 (P2, severity 2, effort S). Filed as a Console task because the defect is in the Console, which the Roleplay review depends on. Report: `Docs/superpowers/qa/roleplay-library-layout-review-2026-10-01/report.md` (section 5 and Appendix A), with the machine-readable entry in `findings.json` beside it. The review ran on origin/dev @ 84247cb843 (worktree `.worktrees/roleplay-library-ux`).

Line refs below were re-checked on origin/dev @ ab4df99959. Paths are under `tldw_chatbook/` (`personas_screen.py` is `UI/Screens/personas_screen.py`; the `personas_*` and `persona_*` widgets are in `Widgets/Persona_Widgets/`). Capture names refer to the review's capture set; those copied into the QA folder are marked `evidence/`.

**What happens.** When no character is current, the Console left rail's Character section header falls back to the first character group. Right after a persona Chat now from Roleplay it reads "Character · Dungeon Ma…" directly above "No current character", while the status strip says "Persona: Cozy Storyteller". Generic chats show the same fallback ("Character · Detective").

**Who it hurts.** Anyone who lands in Console from a persona Chat now, or uses a generic chat: the header claims a character is in play when none is. The body row and the status strip are correct, which limits the damage.

**Evidence:**
- `tldw_chatbook/UI/Console_Modules/left_rail.py:552-560`: `_character_context_title` falls back to the first group when no group is current; it is used at `:546` and `:2263`, and no test pins it. The fallback arrived with 96f24f0efa (feat(console): add character conversation context); no branch carries a fix.
- Captures: `review-rv-gap1-persona-cozy-after-160x45` rows 34-35; `review-rv-gap1-3-persona-send-with-leaked-source-160x45` row 34; `review-rv-gap1-3-inspector-draft-sent-160x45` row 33.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 With no current character, the Console rail's Character section header names no character (for example: Character · none).
- [ ] #2 In a persona-bound session, the header names no character: it names the persona, or the Character section is hidden.
- [x] #3 In a character-bound session, the header still names that character and its chat count, as today.
- [x] #4 A regression test opens a persona Chat-now session and a generic session and asserts the header contains no character label; it fails on the current code.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Confirm on origin/dev that `_character_context_title` still falls back to `state.groups[0]`, and check why it was added (96f24f0efa). The repository read always lists the current live card first with `is_current=True` when a character is current, so the fallback only ever fires with no current character.
2. Drop the fallback: with no current group, title the section "Character · none" when other groups are listed, and keep "Character · No chats" when nothing is listed.
3. Add a mounted regression test over a real file-backed ChaChaNotes database with one saved character chat: the generic session, a character Chat now (header still names the character and its count), and a persona Chat now, both through the production handoff consumer. Show it failing on origin/dev and passing with the fix.
4. Update the Console User Guide's Character section paragraph.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Dropped the `state.groups[0]` fallback in `ConsoleLeftRail._character_context_title` (`tldw_chatbook/UI/Console_Modules/left_rail.py`). It came in with 96f24f0efa and served no real case: `CharacterConversationNavigationService.recent_groups` always lists the current live card first with `is_current=True` whenever a character is current (even with zero chats), so the fallback only fired with no current character, where it named an unrelated card or the "Chats with unavailable characters" group. With no current group the header now reads "Character · none" while other groups are listed, and keeps "Character · No chats" when nothing is listed. Same line count; no ratchet row (the file has none).

AC #2 is not met as written: in a persona session the header now names no character, but it reads "Character · none" rather than naming the persona, and the section is not hidden. Either outcome needs the rail to learn the active session's assistant identity and re-title on session switches that do not change the Character scope (two persona sessions can share one), which is new plumbing and a UX choice for the owner, so it is left open here.

Test: `Tests/UI/test_console_character_header_title.py` mounts the real Console over a real file-backed ChaChaNotes database holding one saved character chat, and drives the production Chat-now handoff consumer (`_consume_pending_chat_handoff`; only the profile lookup is a stand-in). It reads the painted header for the generic session, after a character Chat now (still "Character · Dungeon Master · N chats", AC #3), and after a persona Chat now. It waits on the controller's publications, not `pilot.pause()` polls.

Verified on base origin/dev 647f3e6484, Windows private-profile runner:
- New test with dev's `left_rail.py`: fails ("generic chat header names 'Character · Dungeon Master · 1 chats'"); a copy without the generic assertions fails at the persona step the same way. With the fix: 6 of 6 runs pass (`-n 2`).
- `test_console_left_rail.py`, `test_console_projection_render_idempotence.py`, `test_console_context_rail_content.py`, `test_console_character_section_collapsed_render.py`, `test_console_character_context.py`, `test_console_rail_reconciliation.py` (`-n 2`): 162 passed, 19 failed, 1 error. 17 are `RecoveryRequired: raw_source_selection_changed` (the local profile trap) and `test_opening_after_a_collapsed_refresh_shows_its_chats_without_refreshing` fails too; all 18 fail the same with dev's `left_rail.py`. The other two (`test_widget_query_validation_preserves_search_and_clear[needle-invalid1]`, `test_canonical_writer_persists_first_use_close_reopen_and_legacy`) pass alone with the fix (9 passed).
- `Tests/Architecture/test_module_size_ratchet.py`: 215 passed. `Tests/lint/ruff_gate.py` (ruff 0.16.6): passed. `scripts/preflight.sh`: all checks pass except the known local "Canvas Mermaid generated assets" (Python 3.12.10 vs 3.12.11).

User Guide: `Docs/User_Guide/console/sessions-tabs-workspaces.md` (Character section) now says what the header shows.
<!-- SECTION:NOTES:END -->
