---
id: TASK-43118
title: Leaving Settings drops some edits without asking
status: Done
assignee: ['@claude']
created_date: '2026-11-30 03:10'
updated_date: '2026-12-06 19:30'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - settings
  - ux
dependencies:
  - TASK-41049
priority: low
references:
  - tldw_chatbook/UI/Settings_Modules/unsaved_state.py
  - tldw_chatbook/UI/Settings_Modules/settings_quit_guard.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Quitting or switching category drops edits that no draft holds without asking: the Dreams model field, an agent definition, the workspace forms, Exchange capture, and a colour the Theme editor refuses. Since TASK-41049 the backup check counts them as unsaved. Whether quit and category switches should ask about them too is a product decision for the owner.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The owner's decision is recorded: which of these edits ask on quit, on a category switch, or neither
- [x] #2 The app does what was decided, shown red first
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Measure at base, in the real app, whether each of the five edits (Dreams form, agent definition, workspace forms and picks, Exchange capture, a colour the Theme editor refuses) survives a category switch and back, and Settings -> Home -> Settings. Ask on a screen switch only for those it drops.
2. Red tests in a new `Tests/UI/test_settings_leave_asks.py` (lane entry needed): each edit x quit, category switch and screen switch where it drops; never asked when pristine, saved, reverted, typed back or only a filter changed; a dialog already open, quit pressed twice, Ctrl+Q while a save is in flight, Escape (Stay) and a vanished prompt end in a defined state.
3. `UI/Settings_Modules/settings_quit_guard.py`: one function names what the showing pane holds that no draft keeps, read through TASK-41049's pane check in `unsaved_state.py`, so the guard and the backup check agree; an unknown answer is asked about as unsaved. The quit prompt names it beside the drafts. A category switch and a screen switch ask through one leave question: `ConfirmationDialog` (Stay, the default, and Discard) for four of them, and Theme's existing `ThemeLeaveModal` for the editor, without Save while a colour is refused (its Save cannot keep that colour). A Dreams save in flight is waited for first, as the snapshot save is.
4. `UI/Screens/settings_screen.py`: the Theme leave path (`_select_category`, its worker, `confirm_navigation`) serves all five; its flags become `_category_leave_*`. Raise the size row by the change's own lines with a dated comment.
5. User Guide Settings page; covering tests, serial `Tests/Architecture`, preflight, ruff gates, markup check; live check through `vfa.sh` for each edit, by category switch and by quit.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Leaving Settings now asks before it drops the five edits the owner named (below). Other fields held only by their pane are still dropped without asking; they are listed under Proposed follow-ups for an owner decision.

**The owner's decision (AC#1).** Asked "should quitting or leaving a Settings category ask before dropping these edits? They are the Dreams model, an agent definition, workspace forms, Exchange capture, and a colour the Theme editor refuses", the owner answered "2 yes" (2 is that question's number), on 2026-11-30. So both quitting and a category switch ask, for exactly those edits.

**Measured at base (the head of arch/fu-unsaved)** (throwaway test: the real app at 211x51 for four edits, and the private-profile harness for Agents, where `save_state`/`restore_state` into a fresh Settings screen stands in for a screen switch, since neither has a runs store). A category switch and a screen switch both drop the Dreams model text, the agent definition, the workspace rename field, an Exchange capture choice and a refused colour. A persona or Tool Profile picked for a workspace is kept by a category switch (it lives on the screen and shows again when the workspace is reselected) and dropped by a screen switch. So a screen switch asks for all five, and quitting and a screen switch also ask about the pick; a category switch does not.

**How it asks.**
- `UI/Settings_Modules/settings_quit_guard.py` holds the questions; `SettingsScreen.confirm_navigation`, `confirm_quit` and `_select_category` call them. `DROPPED_ON_LEAVE` names the five categories and what each loses.
- The guard asks the backup check's own pane check, `unsaved_state.pane_dirty` (renamed from `_pane_dirty`), for the showing pane, so the two cannot disagree. Untouched, typed back, saved and search or filter boxes read clean, so nothing is asked.
- An unknown answer is never a silent drop. A message on its way to the screen reads unknown for a turn, and so does the leave's own worker, whose state messages queue on the screen. So the leave waits up to 1 s (20 turns of 50 ms) for a settled answer, and asks if it stays unknown. Before this wait, a clean pane was asked about.
- One prompt per leave:
  - A category switch or screen switch uses the existing `ConfirmationDialog` ("Leave Dreams and discard unsaved changes?" / "Leave Settings ..."), naming the category and what is lost, with Stay (focused; Escape) and Discard.
  - A quit uses the existing quit prompt, which names the drafts and the losses together ("Console Behavior (staged changes, and Exchange capture choices not applied)"). Its Discard and quit also undoes the theme editor's Try.
  - A theme edit alone keeps `ThemeLeaveModal` (Stay, Discard, Save). With a refused colour it names the colour and offers no Save, because Save cannot keep that colour (`SettingsThemeEditor.refused_colours`). No other edit has a one-press save that cannot fail silently: Dreams saves each field on its own Enter, Agents has three Saves, Workspaces one button per form, and capture's Apply can open a confirmation.
- Before asking, a quit or leave waits for a Dreams write in flight (as for the snapshot save; `saves_settled`, was `snapshot_save_settled`), and for a theme Save (review M-4, unchanged).
- Never trapped: one latch (`_category_leave_in_progress`, was `_theme_leave_in_progress`) gives one prompt at a time; a second switch, a navigation and a quit end at once. Every prompt is awaited through `await_quit_prompt`, so one that vanishes answers Stay and clears the latch. Escape is Stay. The quit flow's own rules (TASK-33628.1, TASK-33622.10) are unchanged and their tests pass.

**Deviation: one more drop fixed.** Workspaces rebuilt its pane on every resume (`_maybe_refresh_workspaces_pane_on_show`), so closing any dialog over it dropped the typed fields, and Stay on the new prompt lost the edit. It now skips the rebuild while the pane's fields differ from their build (`pane_dirty(..., delivered=False)`). Registry changes made meanwhile show at the next rebuild.

**Change of the quit order.** With drafts and a theme edit, a quit used to ask twice: drafts first, then the theme. It now asks once, naming both. Theme alone still gets its own prompt.

**Red evidence.** At base, 22 of the 36 new nodes were red on assertions: every leave case "left without asking", the quit prompt named "Console Behavior" alone, and the Dreams save-in-flight quit ended at once. The 14 green ones were 13 never-ask nodes and the filter node. The 22nd red, `[agents-saved]`, was red on its precondition under `-n 4` load (the agent Save took over the 10 s bound) and passes at base serially; its precondition now has a named 30 s bound. Negative controls on the fix: showing Save for a refused colour turned the three theme nodes red, and not waiting for the Dreams model write opened a prompt. The settle wait and the Workspaces resume fix each came from a red node on the first green run.

**Tests.** `Tests/UI/test_settings_leave_asks.py` (new, laned by node in `scripts/ui_pr_gate_census.txt`):
- each edit x quit, category switch and screen switch, Stay by Escape keeping the edit and Discard by click leaving;
- each edit untouched, typed back and saved (but the colour, which has no save) never asked;
- a filter or search box never asked;
- one prompt naming a draft and a dropped edit;
- the keyboard reaching both buttons;
- one prompt at a time;
- a vanished prompt meaning Stay;
- Ctrl+Q waiting for a Dreams write;
- the workspace pick.

Category leaves press the real rail button, so the screen's handler and its queue are exercised.

**Changed test.** `test_settings_capture_journeys.py::test_full_view_save_failure_or_stale_consent_is_retriable`: after a failed Full-viewer apply the choice is still unapplied, so leaving Console Behavior now asks, and the journey answers Discard. This is the decided behaviour.

**Ratchets.** `settings_screen.py` lowered 35,041 -> 34,947: the theme leave and navigation prompts moved to the quit guard (-99), and the Workspaces resume fix added 5. The Settings category comparisons ceiling is lowered 202 -> 200, dropping the Theme arm's two. The quit choke-point scan now also requires `_ask_theme_leave_or_quit`.

**Verified** on branch arch/fu-quit-ask, 2026-11-30, against the head of arch/fu-unsaved:
- New file and capture journeys: 50/50.
- Covering run, 58 files (Theme, Dreams, Agents, Workspaces, Console Behavior, quit flow, navigation, sweep, unsaved check): 1,864 passed and 12 failed. Eight of the 12 fail the same way at base: configuration hub x2, theme switch cost, workspace exclusions x2 (the RecoveryRequired local trap), folder journeys, project index card x2. Three were the capture journey above; one paint node passed on rerun.
- Serial `Tests/Architecture`: 1,535 passed and 2 failed, both the size pins above. After re-pinning, their two files pass (220).
- Preflight (3.12), `ruff_gate.py`, `ruff --select F` and both boot-import ratchets pass.
- Live check (`vfa.sh`, own tmux server, 211x51, scratch home): each of the five asked on a category switch, on Ctrl+Q and on F3. Stay kept the edit each time. Workspaces' typed rename survived every Stay, and the refused colour's prompt had no Save. Discard and quit quit the app. No chat sent, no provider contacted.

**Files:** `UI/Settings_Modules/settings_quit_guard.py`, `UI/Settings_Modules/unsaved_state.py`, `UI/Screens/settings_screen.py`, `Widgets/settings_theme_editor.py`, `Tests/UI/test_settings_leave_asks.py` (new), `Tests/UI/test_settings_capture_journeys.py`, renamed flags and worker group in `Tests/UI/test_app_quit_under_modal.py`, `Tests/Backup_Recovery/test_unsaved_editors.py` and `Tests/UI/test_settings_state_line_unsaved_count.py`, `Tests/Architecture/test_quit_flow_prompt_choke_point.py`, `Tests/Architecture/test_module_size_ratchet.py`, `Docs/User_Guide/settings.md`, and lessons in `backlog/docs/lessons-textual.md` (a worker's own messages make a delivery check read unknown) and `backlog/docs/lessons-live-verification.md` (Textual draws on stderr under tmux).
**Review r1 fixes** (0 Critical, 2 Important, 8 Minor; each behaviour finding red first with the reviewer's own case).
- **I-1. Back asks about a refused colour.**
  - Before: Back went to the picker past a refused colour, which stayed in the hidden editor. Every later leave then asked about a colour the user could not see. With the name also edited, Back's prompt offered a Save that dropped the colour.
  - Now Back asks on a refused colour too (`ThemeLeaveModal` without Save), and a prompt closed with no answer keeps the edits.
  - Closing the editor after asking shows the palette again (`SettingsThemeEditor.drop_refused_colours`, from `ThemePane.show_picker`; all three ways there ask first or have no refused colour).
  - The editor's own Save returns to the picker only once no colour is refused, so the backup check and the guard agree afterwards.
  - Red at head: `test_back_asks_about_a_refused_colour_and_leaves_nothing_behind`, both cases. `[colour]` failed "left without asking"; `[colour-and-name]` failed on Back's prompt offering Save.
- **I-2. Tests for the two unknown rules.**
  - `test_an_answer_that_never_settles_is_asked_about` (category switch, quit, screen switch): red when unknown is treated as clean (3 red).
  - `test_an_answer_unknown_for_a_moment_asks_nothing`: red without the settle wait (a prompt opened).
- **M-1.** Every wait on a quit or navigation worker is bounded. Where nothing should be asked, the failure names the prompt (`_ends_without_asking`).
- **M-2.** One prompt at a time goes through the real navigation. Red on its assertion with the navigation's latch check removed; before, it failed on `NoActiveWorker`.
- **M-3.** Census-safe ids:
  - `typed-back` replaces `typed back`.
  - The never-asked cases are a literal list, kept covering every edit by a pure test; the census's static resolver refuses a comprehension.
  - All 45 node ids of the file (49 with the four capture-journey nodes; 46 and 50 after review r2's node) resolve with the census checker's `resolve_node`. All 50 are appended to the UI lane census, and its floor rises from 3107 to 3157.
- **M-4.** The red evidence above is corrected. The saved-case precondition has a named 30 s bound.
- **M-5.** The guide names which dropped edits ask, and that others still do not. The first line of these notes is narrowed.
- **M-6.** Two refused colours are named in the plural, in the theme prompt and the quit prompt (`refused_colours_text`). Red on the reviewer's wording.
- **M-7.** A category with two losses (typed workspace fields and a pick) is named once; red on the reviewer's case. The functions made public here, and the new private ones, have Google docstrings.
- **M-8.** The laned `test_quit_asks_about_staged_changes_before_the_theme` is renamed in place, census line included, to `test_quit_asks_once_about_staged_changes_and_the_theme`. It now asserts that the one prompt names Providers & Models and "Theme (theme edits not saved)", that Keep editing changes nothing, and that Discard and quit undoes the Try once. Red with the quit's Try undo removed.

**Review r1 ratchet:** settings_screen.py 34,950 (+3: Back asks about a refused colour, and its prompt closed with no answer keeps the edits).

**Proposed follow-ups (owner decision).**
- More edits are held only by their pane and are still dropped without asking (TASK-41049's table): Overview's adoption name; Providers & Models' manual id, quit-summary duration and custom-endpoint forms; Tools & MCP's root and Advanced payload; Splash Screen's two Enter fields; My Profile's authorities.
- A saved theme whose file leaves a colour out: text in that colour's field is not counted as refused (TASK-41049's comparison has no baseline for it), so leaving drops it without asking.
**Review r2 fixes** (2 Minor):
- **N-1.** While a colour is refused, the editor's Save and Save as refuse and write nothing. Before, they wrote the theme without the colour and said "Theme 'mine' saved". The warning names the colours, plural as in the prompts and with `markup=False`: "Theme not saved: the primary colour is not a #RRGGBB value. Correct it first." Save as refuses before it asks for a name. Red on the reviewer's case ("Theme 'mine' saved"). `test_save_and_save_as_refuse_while_a_colour_is_refused` also checks that Save saves once the colour is valid. The guide says so.
- **N-2.** The node-id count above is corrected.
**After the rebase onto dev d28094d420 (2026-12-06).** Twenty of 21 commits replayed cleanly; the lane commit met TASK-41773's seven census entries at the same tail, so both blocks are kept and the floor is the measured 3,164. The 164 changed and covering test files: 831 failed and 26 errored in 38 files the PR does not change, and dev alone fails the same ids (833 failed); of the 4 that failed only on the PR, two fail 3/3 on dev too and one passes 3/3 on both. The fourth, `test_settings_ssh_bindings.py::test_add_runs_off_the_ui_thread_and_blocks_double_submit`, failed 3/10 here and 1/10 on dev with the same assertion: the add's landing re-enables Add and then rebuilds the Workspaces pane, and the test read the screen as soon as Add re-enabled, sometimes mid-rebuild. It now waits up to 5 s for the report line: 0/20.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
