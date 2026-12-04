---
id: TASK-41049
title: "The remaining screens report their own unsaved-editor state"
status: Done
assignee: ['@claude']
created_date: 2026-11-15 02:03
updated_date: 2026-11-30 02:32
labels:
- follow-up
- architecture-review-2026-10-25
- architecture
- backup-recovery
- ui
priority: low
references:
- tldw_chatbook/Backup_Recovery/unsaved_editors.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-36948.3 gave ChatScreen a public `has_unsaved_editor_state()`, so the backup unsaved-work probe (`Backup_Recovery/unsaved_editors.py`) no longer reads ChatScreen's private fields.

The probe still reads private fields or DOM ids of:
- LibraryScreen and LibraryFileNotesWorkspace;
- SettingsScreen and PersonasScreen;
- STTSWindow, SpeechPlaygroundPane and the stts_screen module;
- ScreenStateStore;
- the app-hosted Console attachment stash.

TASK-36948.3's notes list each line. If any of these owners renames a field, the probe guesses or refuses.

On Settings the probe already answers "unknown-editor-state" for every category except Overview and Storage, because `_clean_settings_form` raises TypeError("unqualified settings form"). TASK-1378.1's review found this, and it predates that task.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each listed screen or widget reports its unsaved state through a public method
- [x] #2 unsaved_editors reads no private field of those owners, pinned by a guard like TASK-36948.3's
- [x] #3 Settings gives a real answer for every category instead of unknown-editor-state
- [x] #4 The probe's existing tests pass
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
One commit per owner, each leaving `Tests/Backup_Recovery/test_unsaved_editors.py` green. Each owner gets a public `has_unsaved_editor_state()` (ChatScreen's name, return type and thread rule): True dirty, False clean, and a raised `TypeError` naming the reason when the state cannot be proved, which the probe maps to "unknown-editor-state". The probe still gates on the exact type first and still checks the answer is a bool.

1. **Settings.** Today, in this order: drafts (shape-checked), the Speech snapshot, the staged panel states, then, only when all are clean, the form: pane swap pending is unknown, a cached Speech draft without its snapshot is unknown, Overview (card present) is clean, Storage compares each live Input with its loaded value, every other category is unknown.
   - `SettingsScreen.has_unsaved_editor_state()` delegates to `UI/Settings_Modules/unsaved_state.py`, loaded lazily. The drafts, Speech and panel-state steps move there unchanged and keep their order.
   - AC#3: a table names every `SettingsCategoryId` and how each editable control in its pane is held: staged into the draft by its Changed handler (clean once that message was delivered; an undelivered one is unknown), an inline form (compared with the value it was composed with), instant apply (a save in flight or failed is not clean), or view state (filters and pickers, which the probe's retained check already calls view state). A control no row names, a category no row names, and a dialog open over Settings are unknown.
   - The categories that are not showing are asked too (`_category_has_unsaved_changes` for each, plus the saves and staged picks kept on the screen).
   - Panels that own their edits answer for themselves: Hooks, Web Search, raw TOML, Theme, Splash, Agents, Speech.
   - Tests: one per category (pristine is clean; every enabled control, edited, is not clean), a category added without a row fails a test and answers unknown, Save and Revert, the pane swap, drafts kept for another category, a save in flight.
2. **Library** (`LibraryScreen`): note session snapshot, then the prompts mutation flag (unknown, label "Library prompts"). Two answers, so a typed result. **LibraryFileNotesWorkspace**: save_state membership, then the live editor text against the opened body. The retained receipt check gets a public name.
3. **Personas**: dirty or unknown, never clean.
4. **Speech**: STTSWindow (transition, adopted preset, active pane), SpeechPlaygroundPane, the stts_screen axes helper's public name.
5. **ScreenStateStore**: a public read of the kept snapshots that keeps the owner-thread assertion.
6. **Console attachment stash**: the app-level accessor next to its writer.
7. **Guard** (AC#2) in `Tests/Architecture/test_participants_public_names.py`: per owner, no attribute read, getattr string or query_one DOM id of that owner's private names; shown red per owner. An owner that raises, or lacks the method, is unknown, tested per owner.
8. Covering tests, ratchets re-pinned to the measured value, preflight, serial Tests/Architecture, live check, User Guide.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Every owner in the description answers the backup's unsaved-work check through a public method, and the probe reads no private attribute or private name at all. Settings answers for all 33 categories.

**The method.** `has_unsaved_editor_state()`, as on ChatScreen: True dirty, False clean, and a raise (`TypeError` with its reason) when the state cannot be proved. The probe still gates on the exact type and still checks the answer is a bool. `LibraryScreen` and `PersonasScreen` return `bool | None`: None keeps the old label ("Library prompts" while a prompt mutation is in flight; "Personas", which never proves itself clean). `STTSWindow` adds `editor_pane()`, `ScreenStateStore` `snapshots()` (owner-thread rule kept), `ConsoleRuntime` `has_unsaved_attachment_stash()`. `restore_library_continue_receipt` and `bounded_playground_axes` lost their underscore. The probe's three catches are now `except Exception`: before, a `RuntimeError`, `ValueError` or `OSError` from an owner escaped the check.

**Same truth table.** For Library, File Notes, Personas, Speech, the store and the stash the answers, labels and reasons are unchanged; their 40 truth-table and existing nodes pass at base 3b7af8cd64 and at head. A mounted Speech screen gave the same nine answers at base and at head (settling, clean, typed, and each view moving and landed).

**AC#3, Settings** (`UI/Settings_Modules/unsaved_state.py`, loaded lazily). The drafts, Speech snapshot and panel states are asked first, unchanged and in their old order; then the kept edits of every category, then anything unsettled, then the showing pane. `PANES` names every category and how each editable control is held. A category without a row, a control no row names, an undelivered edit (Textual's queues from the control to the screen), a save in flight, a pane swap and a dialog with fields over Settings are unknown.

| Category | What holds its unsaved state | Clean needs |
|---|---|---|
| Overview | the adoption name field (form) | the card, and the field as built |
| Providers & Models | draft; snapshot preferences pair; models ticked and not in the saved list, shown or not; a Custom ID ahead of the adapter; a manual id no provider answers to, quit-summary duration and custom-endpoint forms; catalog form a save refused | none of them, nothing in flight |
| Web Search | its draft and the fields ahead of it (panel) | panel says clean |
| Speech & TTS | snapshot and the panel's visible values, compared field by field (a number held as Input text is no edit); a given plaintext consent no save has kept; audio.cpp cleanup is unknown | no field differs |
| Appearance, Image Gen, Video Gen, Library/RAG, Privacy & Security | draft, staged by each control's handler | no draft, every edit delivered |
| Theme | the editor's flag, plus a colour it refused | editor says clean; a save in flight is unknown |
| Splash Screen | the two fields that apply on Enter | shown = saved; a save in flight is unknown |
| Storage | as before: each live field against its loaded value | all equal |
| Workspaces | every card form, the index choices, a persona or profile picked and not applied | as built or applied |
| Tools & MCP | the tool root field and an Advanced payload edited past its action's template; an open server, secret or test form is unknown | root saved, payload as its template, no form open |
| Network | panel state, compared by value (as before) | no difference |
| My Profile | a scope's authority the profile does not hold; an open record editor is unknown | authorities as held, no editor open |
| Console Behavior | draft; Exchange capture's four controls until Apply; a permission summary save that failed | none of them |
| Hooks | draft and the row editor ahead of it (panel) | panel says clean |
| Dreams | provider (a save that failed), model, region and topic fields until Enter or Add | as built or saved |
| Advanced Config | the raw text, delivered or not | text = baseline, not busy |
| Internal Prompts | its editor is a dialog (unknown while open) | no dialog |
| Agents | the definition, routing and review-team forms | as loaded or saved |
| Tool Profiles, Artifacts, Personas, Skills, Schedules, Watchlists, Guardian, Workflows, ACP, Diagnostics, About | no editable control in the pane | none appears |

Forms that nothing stages are compared with what they showed when built: `SettingsRegion` keeps that on mount and on each rebuild, and a save that does not rebuild the pane notes its value. Search and filter boxes are view state (coordinator's ruling, below). Network's value compare looks for the CA file on disk, so it runs only for a staged Network edit, as before.

**Wrong answers this removes.** At base, Overview and Storage read clean over an edited raw TOML text or snapshot preference in a category that was not showing (shown at base: the check returned `()` with both dirty). Every other category always refused.

**Deviation from "only the three checks move".** An unmounted Settings screen (no running message pump) answers only for Overview and Storage, as before; any other category is unknown there.

**Guard (AC#2).** `Tests/Architecture/test_participants_public_names.py` derives each owner's private names and DOM ids from its source and checks attributes and strings (getattr, query_one); one more test allows no private attribute, private-name string or DOM query in the module but the two editors that are no owner yet (`LibraryNotesCanvas`, `TTSProfileEditorModal`). At base it is red for SettingsScreen, LibraryScreen, LibraryFileNotesWorkspace, PersonasScreen, STTSWindow, SpeechPlaygroundPane, stts_screen and ScreenStateStore, and for the stash through the whole-module test. Computed names stay invisible (`ponytail:` comment).

**Red evidence.** Guard: 9 red at base. Mounted Settings tests at base: 6 of 6 red on an assertion. 32 source mutations (round 1 adds its own), each red on its own node (delivery ignored, kept edits ignored, unsettled ignored, forms ignored, unclassified control or category accepted, a row removed, owners not asked, capture not compared, a save group dropped, each panel method, each owner method, the catches narrowed). One mutation survived: the exact-type check in `STTSWindow.editor_pane`, which the probe's own gate repeats, so the check was removed.

**Ratchets** (each raised by this change's own lines, dated comment): settings_screen.py 35,026 (+34), LibraryScreen 32,866 / 1,290, library_file_notes_workspace.py 9,885, personas_screen.py 17,078, console_runtime.py 7,142. Lowered: two `layer_direction_allowlist.tsv` rows gone, `app_lookup_census.tsv` Backup_Recovery 41 -> 40, `app_private_attrs.txt` minus the stash name, `_exact` pair floor 33 -> 30.

**Live check** (`vfa.sh`, scratch profile, 2026-11-29, branch arch/fu-unsaved, 211x51). Console Behavior staged: backup "Failed: capturing". Reverted, Console Behavior still showing (a category that always refused): "Archive verified". Console Behavior and Appearance staged, About showing: the quit prompt names both, and the backup fails with Storage showing. Console saved, Appearance still staged: fails. Appearance reverted: verified. Providers & Models showing, nothing staged: verified. Dreams model typed, not entered: fails and the text stays. Library showing, nothing open: verified.

**Tests.** `test_settings_state_line_unsaved_count.py` (lane) has the table, worker-group, unclassified, drafts/Save/Revert and in-flight tests; `test_settings_category_sweep.py` (lane) now also asserts each untouched category is clean; the rest is in `Tests/Backup_Recovery/test_unsaved_editors.py`, including one that edits every enabled control of every pane.

**Files:** `tldw_chatbook/UI/Settings_Modules/unsaved_state.py` (new), `Backup_Recovery/unsaved_editors.py`, `UI/Screens/settings_screen.py`, `settings_hooks.py`, `library_screen.py`, `personas_screen.py`, `stts_screen.py`, `UI/STTS_Window.py`, `UI/Speech/speech_playground_pane.py`, `UI/Navigation/screen_state_store.py`, `UI/MCP_Modules/mcp_tools_mode.py`, `Chat/console_runtime.py`, `Widgets/settings_{agents_panel,theme_editor,splash_screen_viewer,web_search_panel,advanced_config_panel,internal_prompts_panel}.py`, `Widgets/Settings_Widgets/project_index_binding_card.py`, `Widgets/Library/library_file_notes_workspace.py`, the tests and pins above, `Docs/User_Guide/settings.md`, `Docs/Backup-and-Recovery.md`.
**Coordinator rulings (review r1), disclosed in the PR.**
- A plain search or filter box (category search, provider filter, Theme's filter, the Internal Prompts search, Tools & MCP's filters, the model picker while it only searches) is view state and never counts as unsaved. This follows the probe's existing precedent (`category_search_query`, `mcp_hub_view_state` in `SETTINGS_SNAPSHOT_KEYS`). A box that becomes an editor (the picker's Custom ID) does count.
- `UI/Settings_Modules/unsaved_state.py` stays. It is the Settings screen's own module (the `category_panels.py` and `settings_quit_guard.py` precedent), the screen's public method is what the probe calls, and a rename fails safe (unknown) and red. This departs from the brief's wording ("do not move the private reads into a helper that reads them from outside").

**Review r1 fixes.** Wrong answers removed, each red first with the reviewer's case:
- ticked models read clean once Providers & Models was left, and unsaved after a successful Add;
- picking an Advanced section or action read unsaved (the inspector now compares the payload with its own template);
- a Dreams provider, a built-in MCP flag and an agent authority whose save failed read clean. The last two were found from the code and reproduced. A failed MCP flag now shows what is saved, as `_save_tool_gate` already did;
- panel writers in flight read clean: 15 worker groups added. The splash write runs on the screen, because leaving Splash cancels the viewer's workers (but not the write), so a group alone still read clean. The completeness test reads every module a Settings pane is built from, and fails when one group per module is removed;
- a Custom ID typed in the model picker read clean;
- a saved Dreams region whose stored text differs from the typed one, and a whole-number splash value after Enter, read unsaved;
- a pick still queued on a Select's list or an OptionList, and a dialog with fields over a dialog without any, read clean;
- a control whose id nobody listed read clean where a glob matched it. Rows now list ids; a pattern stands only where ids are made from data (search backend fields, model catalog boxes per provider, speech provider fields, folder bindings, profile scopes, image and video backends). A panel's own controls are listed too. The category sweep mounts a made-up control in every pane and every panel and expects unknown.

Tests fixed: the unclassified-control test passed on the mount's own messages; `_pending_message` and the ticked-models clause had no test; the control sweep now asserts that each instant or self-saved control ends clean. The guard also sees imported private names, `attrgetter`, class patterns and `get_*_by_id`. The stash's name has one home, two functions in `Chat/console_runtime.py` that ChatScreen, the H3 image controller and the check use, so four rows leave `app_nonliteral_lookups.tsv` and nothing respells a lookup.

**Not covered, on purpose.** When a pane is left, Textual cancels its widgets' workers while their write goes on in its thread; only the splash write was moved. From the code: a config write runs inside a backup participant's operation, and the pause refuses to capture until that has drained. A payload edited and run in Tools & MCP ▸ Advanced still reads unsaved until its action is picked again or Advanced is hidden, because nothing keeps it.

**Review r1 ratchets:** settings_screen.py 35,041 (+15 this round), mcp_inspector.py 4,182 (+8), console_runtime.py 7,158 (+16); ChatScreen lowered to 24,652 (-3).
**Review r2 fixes.** One wrong answer was left, at base too: Speech & TTS read unsaved, untouched, with 6 of its 8 providers as default or viewed, because the kept snapshot's numbers (`500`) were compared raw with their Input text (`"500"`). Nothing could clear it.
- One comparison now decides it everywhere: `count_global_speech_tts_unsaved_fields` (validated where it validates, as shown where it does not), behind the count line, the kept visit, the panel's own answer (so the rail, the leave prompt, Save and the quit guard) and the check. The panel's separate copy is gone; it compared raw text when the saved default could not be saved (pocket-tts with MP3), the same false unsaved. The snapshot's other draft/original pairs are still compared raw, so a pair added later counts.
- Tested on all 8 providers, as default and as viewed: untouched, edited (also before the edit is handled), reverted, saved, and left; the check, the panel, the count line, the rail and the quit guard agree each time.
- A saved plaintext consent that no endpoint needs still reads unsaved: the app marks the category, the count line and the quit guard the same way, and Save drops it.
- Dreams' provider, model and region saves have a worker group each; sharing one, a save cancelled the report of the one before it, which then read unsaved. The line that keeps newer Dreams text has a test.
- A ticked shipped sample id, which Add never lists, is nothing to add.
- The guard's query check has a control for each lookup, `get_widget_by_id` and `get_child_by_id` among them.

**Review r2 ratchet:** speech_tts_settings_panel.py lowered to 6,078 (-32).

**Review r3, tests only** (`test_settings_state_line_unsaved_count.py`, a lane file): every field of `GlobalSpeechTTSState` is compared or listed as no edit, and every default is compared, so a field added to either fails; a draft pair added to the snapshot is compared; a saved number typed another way is clean; a saved consent is clean. Each is red on the reviewer's mutation.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
