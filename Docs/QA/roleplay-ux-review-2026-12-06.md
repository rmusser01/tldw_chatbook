# Independent UI & UX Audit — Roleplay Destination (`PersonasScreen`)

**Audit Date:** 2026-12-06  
**Auditor Role:** Independent Principal HCI & TUI UX Consultant  
**Application:** `tldw_chatbook` (Python 3.12.11 · Textual 8.2.8)  
**Scope:** `PersonasScreen` and all subscreens, modes (`Characters`, `Personas`, `Dictionaries`, `Lore`), editors, authoring studios (Visual Identity, Living Portrait Performance/Regions/Composition Review, Character Voice/TTS), Companion Buddy & Petdex flows, Import/Export & Actor Pack workflows, and Roleplay ↔ Console/Library handoffs.  
**Audit Mode:** Strictly read-only on production code, CSS, configs, and git state. All live/headless empirical runs mounted the real `TldwCli` in Textual's `run_test()` against isolated temporary `HOME`/`XDG_*` profiles (`PYTHON_KEYRING_BACKEND=keyring.backends.null.Keyring`, `HF_HUB_OFFLINE=1`).  
**Anti-Anchoring Discipline:** All 35 independent findings (`RP-01`–`RP-35`) were locked before inspecting prior reports (`Docs/Development/Reviews/2026-09-08-chatbook-buddy-persona-ux.md`, `Docs/QA/2026-10-17-character-active-first-send.md`, `Docs/QA/buddy-uat-2026-09-05/`), then cross-checked strictly for prior-art tagging (`NEW`, `STILL_OPEN`, `REGRESSION`, `BY_DESIGN_CHALLENGE`).

---

## 1. Executive Diagnosis

### What Roleplay Already Does Genuinely Well

Before tearing into defects, credit is due where the engineering and UX discipline genuinely shine:

1. **Race-free `Ctrl+F` → query → `Enter` → `Enter` search activation (`roleplay_list_window_state.py`, `persona_search_completion.py`):** Verified live under rapid typing before the 200ms debounce settles—first `Enter` moves focus cleanly without opening a stale row; second `Enter` defers via `defer_first_activation()` and opens the exact matching row once published.
2. **Literal Rich-markup-safe rendering across every surface:** Hostile character and conversation names like `[Bold] Aria [red]of[/red] Sector-7` render verbatim in the header, library list, card, preview transcript, inspector, and conversations list with zero markup injection.
3. **Graceful width-adaptive Marks bar & zero-height empty avatar collapse:** `#personas-library-marks` degrades cleanly across all 6 tested widths (`✓ 2  Delete` at `80×24` → `✓ 2 marked · Export… · Delete… · Clear esc` at `220×50`) with zero clipping; characters without artwork collapse `#personas-inspector-avatar-thumb` to `24×0` so no blank box is wasted.
4. **Legible Disabled button contrast & safe bulk deletion:** Disabled primary buttons (`#personas-start-chat`) clear DESIGN.md's 3.0:1 Legible Disabled Rule across all four tested themes (`3.67:1` on `paper_light` to `7.25:1` on `textual-dark`), and bulk delete names every marked item, defaults focus to `Cancel`, and cleanly restores focus to `RoleplayItemList` after deletion.
5. **Actionable Lore near-miss diagnostics & bounded Import sniffing:** Lore Try-It clearly explains *why* a candidate entry failed to fire (`"Vespera — disabled (key 'Vespera' matched)"`, `"beacon — secondary key not found"`), and `roleplay_import_sniff.py` safely rejects oversized (>10 MiB), corrupt, or non-Roleplay files without opening archives or decoding bombs.
6. **Honest ADR-294 TTS availability modeling:** `PersonasCharacterTTSWidget` accurately differentiates `Available`, `Unavailable`, refreshable `Unverified` (audio.cpp), and permanent `No catalog check` states while surfacing shared profile usage (`Used by N characters`).

### Four Systemic Root Causes Behind Most Observed Friction

Despite strong pockets of engineering craft, the Roleplay destination currently fails human creators and keyboard operators at the seams. Nearly all 35 findings trace back to **four structural root causes**:

1. **An Unresolved Conceptual Split ("Roleplay" vs. Assistant/Agent/Policy Profiles):**
   ADR-037 explicitly ended the SillyTavern "Persona = human user" model and made Personas *assistant-side* profiles carrying tool `policy_rules` (ADR-325) and Console assistant identity (ADR-346). Yet the live Roleplay header literally teaches **`"Personas — who you play in the chat."`** (`roleplay_frame_state.py:153`), the destination is still titled `"Roleplay"` (hiding coding/agentic Workspace Personas from non-roleplay operators), and a single Persona editor jams together *four* unrelated concepts (assistant prompt, tool policy rules, dialogue reaction sprites, and Buddy operational animations) without explaining how Characters, Personas, Buddies, Lorebooks, and Dictionaries divide labor.
2. **Half-Migrated Layout & Demand-Mount Architecture (ADR-342 Slots + Legacy 3-Pane + Inert ADR-212 B7):**
   Roleplay is trapped mid-migration. ADR-342 wrapped the demand-mounted Character and Persona editors inside `height: auto` `Vertical` slots inside `VerticalScroll#personas-detail-stack`—**crushing the live editor body to 1 visible row (`┌──────┐`) at `80×24` through `120×40`**. Simultaneously, compact pane `min-width` floors (`16+34+22=72`) exceed the 70-col inner width at `72×24` while single-pane collapse waits until `<= 60` cols, causing a **+280-column horizontal blowup** where Center and Inspector vanish completely off-screen. Meanwhile, slices B1/B2a/B2b stack 4 consecutive rows of redundant header/purpose/mode chrome above the legacy 3-pane workbench while `.roleplay-shell` sits inert waiting for B7.
3. **Broken Persistence Boundaries & Silent Runtime Dishonesty:**
   Across Roleplay, **five incompatible save models** coexist (form Save/Cancel, instant SQLite writes inside forms, half-staged/half-immediate `Import set…`, independent `Save regions`, and unguarded `Apply performance`), with **three buttons literally labeled `"Save"`** inside one Persona editor. The aggregate draft guard breaks completely on Dictionary settings (`"Failed: character form"` infinite recovery loop) and leaves Lore settings, Dictionary/Lore entries (with cross-book bleed!), Policy rules, and paid 3-request Living Portrait drafts completely unguarded. Worse, **live Console silently contradicts Roleplay**: it hardcodes Dictionary `max_tokens=500` and `strategy="sorted_evenly"`, ignores `Move up`/`Move down` order, passes `char_data=None` (dropping Character-attached Dictionaries and World Books!), and silently honors `[character_chat] enable_world_info=False` with zero warning in Roleplay or Try-It.
4. **Engineering-First Authoring Studios & Keyboard Second-Citizenship:**
   Advanced features (Living Portrait Regions/Composition Review, Policy Rules, Petdex Import, Actor Pack Review, Preview) were built around internal data models rather than human workflows: raw DOM IDs (`personas-char-editor-name: required`), raw JSON atlas textareas, mouse-only coordinate selection with destructive mid-typing wipes, off-screen modal footers (`y=66..69` even at `120×40`), `Select` dropdowns that leak single-letter mode keys (`c/p/d/l`), an `F6` loop that never returns to the items list, and mouse-only recovery chips (`can_focus=False`).

### Top 3 Highest-Leverage Design Shifts

1. **Fix the Broken Core Loop First (Geometry + Guard + Runtime Honesty):**
   Eliminate the ADR-342 `height: auto` slot collapse (`RP-01`), close the `61..73`-col horizontal blowup (`RP-02`), make `PersonasPreviewPane` scrollable and horizontally responsive (`RP-07`), fix `.personas-column-title` light-theme contrast (`RP-08`), repair `roleplay_draft_guard` across all 4 modes + paid Portrait drafts (`RP-05`), and align Console's Dictionary/Lore execution with what Roleplay and Try-It promise (`RP-04`). *Impact: removes every P0 crash/clip/data-loss/false-promise failure.*
2. **Establish One Honest Mental Model & De-Clutter the Character/Persona Editors:**
   Retire `"Personas — who you play in the chat."` immediately (`RP-03`), clearly separate **Characters** (story/persona cards with greetings, dialogue examples, lore, voice, expressions) from **Assistant Personas** (workspace agent profiles, system instructions, tool policies, memory) and **Companion Buddy** (global floating pet—decoupled from the item Inspector and Persona Editor). Partition the 87 KB Character Editor into 4 focused sub-tabs (**Basics**, **Prompt & Lore**, **Voice**, **Visuals & Living Portrait**) and unify every sub-editor onto honest, clearly labeled persistence contracts (`RP-06`, `RP-15`, `RP-21`).
3. **Make Keyboard-First & Compact (`80×24`) Operation First-Class:**
   Finish B7's adaptive pane shell (`RP-28`), fix `Select` mode-key capture (`RP-11`), restore `RoleplayItemList` to `F6` and auto-highlight row 0 on mode switch (`RP-12`), make the Header blocked chip and Avatar viewer focusable, dock footers on `PortraitRegionEditor`/`PortraitCompositionReview` (`RP-16`), and bring all disabled actions and footer hints into full ADR-299/F-037 compliance (`RP-22`).

---

## 2. Heuristic Scorecard (0–4 Scale)

*Scoring rubric: `0` = Broken / Severe blocker · `1` = Poor / Major systemic friction · `2` = Mediocre / Works with significant workarounds · `3` = Good / Minor gaps only · `4` = Exemplary.*

| # | Heuristic / TUI Axis | Score | Evidence-Grounded Rationale |
|---|---|---:|---|
| **H1** | **Visibility of System Status** | **1.5 / 4** | Header chips (`Unsaved changes`, `No chat provider`, `Local`) and Lore Try-It diagnostics are strong, **but** live Console silently overrides Dictionary budgets/strategies, drops Character-attached Lore/Dictionaries, and hides `enable_world_info=False` (`RP-04`); Policy Rules falsely claims `"persona save persists it"` while writing immediately (`RP-06`); `Validation: OK` shows on Dictionaries with active regex errors (`RP-04`/`RP-18`); keyword search overwrites `"Conversations (N)"` with an ISO timestamp (`RP-14`). |
| **H2** | **Match Between System & Real World** | **1.0 / 4** | Live header teaches `"Personas — who you play in the chat."` while the editor shows assistant tool policies and workspace agents (`RP-03`); `{{persona}}` silently expands to the AI character's name (`RP-10`); raw DOM IDs (`personas-char-editor-name`), snake_case enums (`session_scoped`, `character_lore_first`, `before_char`, `blink_rest`), `mcp_tool` governing local `fs_*`, and raw JSON atlas editing in Petdex (`RP-09`, `RP-20`, `RP-34`). |
| **H3** | **User Control & Freedom** | **1.5 / 4** | Bulk delete with `Cancel` default and `Esc` search/marks clearing are solid, **but** Dictionary Settings `Save and continue` traps users in a recovery loop (`RP-05`); Lore/Entry/Policy/Portrait drafts drop silently with cross-book bleed (`RP-05`); `ConversationAttachPicker` and `DictionaryAttachPicker` lack `Escape` (`RP-23`); `Select` focus leaks `c/p/d/l` and yanks users out of editors (`RP-11`); Policy Rules cannot be undone via `Cancel` (`RP-06`). |
| **H4** | **Consistency & Standards** | **1.5 / 4** | Five incompatible persistence models across sibling surfaces (`RP-05`, `RP-06`, `RP-16`, `RP-21`); `Enabled` switch commits instantly in Lore Settings but defers in Dictionary Settings (`RP-18`); Personas lack Duplicate/Conversations parity (`RP-27`); 6 competing modal border styles and 32/35 `Persona_Widgets` ignoring `$ds-*` tokens (`RP-33`); `.tldw-persona-vpack` does opposite things depending on entry point (`RP-17`). |
| **H5** | **Error Prevention** | **1.5 / 4** | Optimistic locking in `update_character` is silently defeated (`RP-09`); Policy Rules defaults `Allowed=True` onto a hidden deny-by-default cliff (`RP-06`); `PortraitRegionEditor` wipes rectangles on every keystroke (`RP-16`); empty Lore Add/Update silently no-ops (`RP-18`); arrowing in Dictionary/Lore entries or alternate greetings silently overwrites uncommitted edits (`RP-05`, `RP-15`); Persona JSON export cannot be re-imported (`RP-17`). |
| **H6** | **Recognition Rather Than Recall** | **1.5 / 4** | Pre-filled numeric defaults (`100`, `1`, `0`, `3`, `500`) erase placeholders on unlabeled inputs (`RP-18`); Switches in Dictionary entries have tooltip-only labels (`RP-18`); invisible 1-cell gutter mark column with `m` absent from footer (`RP-22`, `RP-24`); free-text expression key input in Living Portrait (`RP-16`); `message_example` invisible despite being injected into prompts (`RP-10`); TTS portability dialogs hide profile names & diffs (`RP-23`). |
| **H7** | **Flexibility & Efficiency of Use** | **2.0 / 4** | `Ctrl+F`→`Enter`→`Enter`, `[`/`]`, `s`, `Space`, and `m` are fast once learned, **but** 47-stop Tab cycle (29 Tabs Name→Save), `F6` skipping the list, mode switch leaving `highlighted=None`, 1px-per-press pan in `PortraitCompositionReview`, and 3-layer Buddy/Petdex modal stacks slow down power users (`RP-12`, `RP-16`, `RP-20`). |
| **H8** | **Aesthetic & Minimalist Design** | **1.5 / 4** | Header/Purpose/Mode-Strip/Library-border repeat the active mode 4 times in 4 stacked rows (`RP-28`); Character Editor burns 40 blank rows on empty thumbnail boxes (`RP-15`); 4 permanent independent Buddy buttons clutter Inspector across all modes (`RP-14`); 11-button kitchen-sink grid in `PersonasPersonaVisualPackWidget` (`RP-21`). |
| **H9** | **Help Users Recognize, Diagnose & Recover** | **1.5 / 4** | Provider-unready Inspector/Preview copy and Lore near-misses are strong, **but** `RoleplayDraftRecoveryDialog` blames `"character form"` for Dictionary failures (`RP-05`), `Character save failed.` hides DB conflicts (`RP-09`), import rejection discards `sniffed.reason` (`RP-29`), `PortraitRegionEditor` returns one generic blob for all failures (`RP-16`), and dozens of disabled buttons omit reasons (`RP-22`). |
| **H10** | **Help & Documentation** | **1.5 / 4** | Zero in-editor macro guide or `{{persona}}` warning (`RP-10`); zero explanation of narrowing-only policy semantics (`RP-06`), `session_scoped` vs `persona_memory_mode` (`RP-03`/`RP-21`), Visual Identity vs Persona Visual vs Living Portrait (`RP-16`/`RP-21`), or what travels in JSON vs PNG vs Actor Pack (`RP-29`); footer hints clip or lie (`RP-22`). |
| **T1** | **Spatial / Cell Economy** | **1.0 / 4** | Catastrophic live failures: `72×24` +280-col blowup (`RP-02`); Character/Persona Editor collapsing to 1 row at `80×24`–`120×40` (`RP-01`); Preview clipping input/buttons vertically at `80×24`/`100×30` and `Configure` horizontally at `120×40` (`RP-07`); Dictionary/Lore rows erased to `… · on` at `80×24` (`RP-13`); Inspector CTAs below fold at `120×40` (`RP-14`); `PortraitRegionEditor` Save/Cancel at `y=66..69` (`RP-16`). |
| **T2** | **Keyboard & Focus Ergonomics** | **1.5 / 4** | Clean TextArea `tab_behavior="focus"` and `Ctrl+F` double-Enter, **but** `Select` leaks `c/p/d/l` (`RP-11`), Buddy shadows `c`/`l` (`RP-11`), `F6` misses list (`RP-12`), mode switch clears highlight (`RP-12`), Header blocked chip & Avatar viewer are mouse-only (`RP-12`), Console-return resets focus to `⌃1 Home` (`RP-12`), `PortraitRegionEditor` has no keyboard reticle (`RP-16`), and 2 pickers lack `Escape` (`RP-23`). |
| **T3** | **Terminal Visual, Mosaic & Theme Resilience** | **2.0 / 4** | Body text (`10.63–15.32:1`), disabled buttons (`3.67–7.25:1`), header chips (`4.62–16.32:1`), and no-avatar collapse pass well, **but** `.personas-column-title` fails catastrophically at `1.24:1` (`paper_light`) / `1.38:1` (`textual-light`) (`RP-08`); 2-line scents fail AA on 3/4 themes (`RP-19`); focused `TextArea` border fails on `textual-dark` (`2.25:1`, `RP-19`); `NO_COLOR=1` makes active & focused mode chips identical (`RP-32`); `80×24` right-clips avatars 7 cols (`RP-14`). |
| **T4** | **Conceptual & Cross-Mode Coherence** | **1.0 / 4** | Contradictory `"Personas — who you play"` descriptor (`RP-03`), split Character vs Persona vs Buddy ownership (`RP-03`, `RP-21`), Lore vs World Book vs `character_lore_first` in Dictionaries (`RP-04`, `RP-34`), asymmetric Draft Guards/Sort/Tags/Duplicate/Export across the 4 modes (`RP-05`, `RP-17`, `RP-27`). |

**Totals:** Nielsen 10 Heuristics: **15.0 / 40** (`37.5%`) · TUI Axes (`T1–T4`): **5.5 / 16** (`34.4%`) · **Overall Combined Score: 20.5 / 56 (`36.6%`)** — *Strong underlying domain primitives undermined by severe mid-migration layout regressions, persistence-guard breaks, and unresolved mental-model fractures.*

---

## 3. Persona & End-to-End Journey Walkthroughs

### Journey 1: First-Time Roleplay Creator
*Profile: Cold start (no API key yet), `120×40` standard terminal, `textual-dark`. Goal: import a PNG character card, inspect & tweak its greeting and avatar, run a test chat in Preview, and launch into Console.*

1. **Arrival (Cold Start):** Opens `Ctrl+4 Roleplay`. Sees 3 starter characters (`Default Assistant`, `pixel-migu`, `Samira "Sammy" Vadem`). Header displays `No chat provider · Settings ›` in readable rose (`4.62:1`)—good—but pressing `Tab` can never reach it (`can_focus=False`, `RP-12`). Below the header, `"Modes: Characters Personas Dictionaries Lore"` and `"Characters — who the AI plays · 3"` repeat `"Characters"` 4 times (`RP-28`).
2. **Importing a PNG Character Card:** Clicks `Import…` in Library. If the user accidentally selects a malformed or renamed file (e.g., `.actorpack` instead of `.tldw-actor-pack`), they get `"is not a Roleplay file; nothing was imported."` with `sniffed.reason` stripped (`RP-29`). Selecting a valid V2 PNG succeeds cleanly (`"Character imported."`) and selects the card.
3. **Inspecting & Tweaking Greeting/Avatar:** Clicks `Edit` on the card. **Showstopper (`RP-01`):** Inside `120×40`, `PersonasCharacterEditorWidget` collapses to **6 rows total** (and **4 rows / 1-line body `┌──────┐`** if Preview is open!), hiding fields while 11 empty rows sit below `▸ World Books`. Even if expanded, the author must scroll past an LLM generation toolbar above `Name`, 40 blank rows of empty expression thumbnails (`RP-15`), and can neither see nor edit the card's imported `message_example` (`RP-10`). If they clear `Name` to test validation, they see raw DOM IDs: `personas-char-editor-name: required` in plain neutral text (`RP-09`). Uploading a new avatar still shows `"Avatar: embedded"` with no `"(unsaved)"` distinction (`RP-09`).
4. **Testing in Preview:** Clicks `▸ Try a test chat (nothing saved)`. The preview expands—and **clips its own `Configure` button 11 cols past the right edge of the center pane (`right=97 > 86`) even at `120×40`** (`RP-07`). On a character with alternate greetings, the height-3 greeting `Select` is vertically crushed inside the height-1 `.ds-toolbar` (`RP-07`), and pressing `p` while that `Select` is focused yanks the user straight into Personas mode (`RP-11`). Pressing `Test Reply` honestly explains the missing OpenAI key (though the header strangely blames OpenAI after first naming Anthropic/Claude Haiku as default).
5. **Launching into Console:** In Inspector, the character's `24×10` avatar + Conversations push `Chat now` and `Send to Console draft` **below row 40 (`bottom=44 > 40`)**, forcing vertical scrolling just to find the primary CTA (`RP-14`). Clicking `Send to Console draft` (or Preview's button whose tooltip misleadingly promises *"Move this preview conversation into a Console session"*, `RP-25`) lands on Console—where the cold-start `"Get started"` setup modal immediately covers the staged draft (`RP-31`). Once configured, `Chat now` launches cleanly with the character active and greeting rendered, though its toast says internal jargon `"Chat staged in Console."` (`RP-31`), and returning to Roleplay resets keyboard focus to `⌃1 Home` (`RP-12`).

---

### Journey 2: Deep Worldbuilder / Power Author
*Profile: Seeded workspace, `160×45` wide terminal. Goal: attach a Lorebook + Chat Dictionary to a character, verify triggers in Try-It, assign TTS voice, configure Living Portrait regions & composition review, and configure a Workspace Persona's tool policy rules & Buddy.*

1. **Building & Testing a Chat Dictionary (`d`):** Creates a dictionary and adds entries. The entry row jams **8 controls into 1 horizontal line**—3 pre-filled numbers (`100`, `1`, `0`) hide their placeholders and all 3 switches (`Regex`, `Enabled`, `Case-sensitive`) have **zero visible labels** (`RP-18`). In Settings, raw dropdown items read `sorted_evenly`, `character_lore_first`, `global_lore_first`—putting `"lore"` inside Dictionaries (`RP-34`). Author sets `Token budget = 900`, reorders entries with `Move up`, and validates in **Try-It**—which succeeds using `900` tokens. **Silent Betrayal (`RP-04`):** Live Console hardcodes `max_tokens=500, strategy="sorted_evenly"`, re-sorts alphabetically (voiding `Move up`), and ignores Character-attached dictionaries (`char_data=None`). Worse, if the author leaves Roleplay with unsaved Dictionary settings and clicks **"Save and continue"**, the guard mislabels it `"Affected: character form"`, no-ops, and traps them in `RoleplayDraftRecoveryDialog("Failed: character form")` (`RP-05`).
2. **Building & Testing a Lore / World Book (`l`):** Switches to Lore. Flipping `Enabled` in Settings writes **immediately to SQLite** while sibling `Recursive scanning` and `Token budget` wait for `Save settings` (`RP-18`). Editing Settings and clicking another book **silently drops** the edits (`RP-05`); editing an entry and clicking another book **bleeds the unsaved entry text onto the newly selected book** (`RP-05`). Lore Try-It shines on disabled-entry near-misses (`"Vespera — disabled (key 'Vespera' matched)"`), **but** if the entire book is disabled it prints `"0 fired"` with zero clue the book is off (`RP-26`), and if `[character_chat] enable_world_info=False` in config, Try-It still fires while live Console drops everything (`RP-04`).
3. **Attaching Lore & Dictionaries + TTS Voice:** Back on the Character, `Dictionaries` and `World Books` are buried beneath the Character Editor's nested scroll (`RP-15`). `PersonasCharacterTTSWidget` sits mid-form writing immediately to SQLite (unrelated to Character `Save`/`Cancel`), and selecting an unavailable profile silently snaps the dropdown back with zero explanation (`RP-30`).
4. **Expressions & Living Portrait Studios:** Opens `Living portrait` collapsible inside the editor. Faces 5 overlapping visual concepts and a free-text expression key `Input` (`RP-16`). `Generate components (3)…` sits *below* `Apply performance` (inverted workflow, `RP-16`). Opens `Edit regions…` (`PortraitRegionEditor`): clicking the 13-line mosaic quantizes coordinates coarsely; clearing a numeric input to type a new X coordinate **immediately deletes the rectangle mid-keystroke** and triggers an un-debounced PIL render; `Save regions` and `Cancel` sit at `y=66` (21 rows off-screen even at `160×45`? Wait: measured `y=66` at `120×40`—still off-screen at `160×45` since `66 > 45`!, `RP-16`). Opens `Review pairs…` (`PortraitCompositionReview`): arrow keys pan 1 pixel at a time with unclamped upper bounds (`RP-16`). If the user accidentally clicks another character or hits `Cancel` before pressing `Apply performance`, **their paid 3-request generated portrait frames are silently wiped without any draft guard** (`RP-05`).
5. **Persona Policy Rules & Companion Buddy (`p`):** Switches to Personas. Header claims `"Personas — who you play in the chat."` (`RP-03`). Inside `PersonaProfileEditorWidget`, confronts **4 separate Save/Cancel boundaries** (3 buttons labeled `"Save"`, `RP-21`) and **2 unexplained visual packs** (`Visual Identity` + 11-button `Persona Visual`, `RP-21`). Adds one Policy Rule to cap `fs_write` at 3 calls/turn: must guess that local `fs_write` belongs to free-text kind `mcp_tool`; leaves `Allowed` checked (default); clicks `Save`—which prints `"Saved rule 'fs_write' — persona save persists it"` while actually **persisting immediately** AND **silently flipping every other tool in Chatbook to deny-by-default** (`RP-06`). Clicking `Cancel` on the Persona does not undo it. Opening Petdex import inside Buddy Management stacks 3 modals deep and asks the author to hand-edit a 10-line raw JSON state array (`RP-20`).

---

### Journey 3: Keyboard-Only / Narrow-Terminal (`80×24` & `72×24`) / Low-Vision Operator
*Profile: `80×24` tmux split (plus `72×24` narrow check), testing `textual-light`, `paper_light`, `high_contrast_yellow_black`, and `NO_COLOR=1`, using ZERO mouse.*

1. **Narrow Split (`72×24`) Immediate Collapse:** At `72×24`, the Library pane expands to `70×15` (`100%` of viewport) while Center (`x=71..281`) and Inspector (`x=281..351`) blow **280 columns off-screen** (`RP-02`). The operator cannot see a single character card, editor, or action button.
2. **Standard Narrow (`80×24`) Readability & Contrast:** Widens to `80×24` in `paper_light` and `textual-light`. Pane column titles `"Library"` and `"Inspector"` virtually vanish at **`1.24:1`** (`paper_light`) and **`1.38:1`** (`textual-light`) (`RP-08`). Under `NO_COLOR=1`, tabbing onto the `Personas` mode chip makes both `Characters` (active) and `Personas` (focused) render identically as `bold underline` (`RP-32`). Switching to Dictionaries (`d`) or Lore (`l`) collapses the 16-col Library rail so **every item title is erased to `█▸  … · on` / `█    · off`** (`RP-13`).
3. **Mode Switching & List Navigation:** Presses `p`, `d`, `l`, `c`. After every single mode switch, `RoleplayItemList.highlighted` is **`None`**, so pressing `Enter` does nothing until an extra `Down` keypress (`RP-12`). Pressing `Ctrl+F` → query → `Enter` → `Enter` works cleanly! Presses `m` to mark 2 rows (`m` is completely absent from the footer, `RP-22`). Marks bar shows `✓ 2  Delete`—hiding `Clear esc` even up to `120×40` (`RP-24`). Presses `Delete` → `ConfirmationDialog` safely focuses `Cancel`, confirms cleanly, and restores focus to the list.
4. **Pane Cycling & Modal Traps:** Presses `F6` to visit Center (`#personas-preview-toggle`), `F6` to Inspector (`#personas-conversations-list`), `F6` back to Library—**lands in `#personas-library-search` instead of `RoleplayItemList`**, trapping `F6` users out of the list (`RP-12`). In `80×24`, footer truncates to `ctrl+n new | ctrl+f search | F1 · F6 · Ctrl+P · Ctrl+Q` (dropping `c/p/d/l`, `space toggle`, and even `esc back` while editing!, `RP-22`). Opening `ConversationAttachPicker` or `DictionaryAttachPicker` via keyboard **cannot be dismissed with `Escape`** (`RP-23`). Opening `PortraitCompositionReview` pushes `Close` off-screen (`y=26 > 24`, `RP-16`). If the floating Buddy overlay ever receives focus, `c` folds Buddy and `l` nudges Buddy 1 cell right while `p` and `d` still switch Roleplay modes (`RP-11`).

---

## 4. Subscreen & Studio Coverage Matrix

| Surface / Subscreen / Studio | UX Maturity | Top Friction Point | Worst Viewport / Theme | Finding IDs |
|---|---|---|---|---|
| **Workbench Frame, Header & Mode Bar** (`personas_screen.py`, `roleplay_frame_state.py`) | **Fragile** | `72×24` +280-col blowup; `"Personas — who you play"` lie; `1.24:1` column titles; mouse-only blocked chip | `72×24` · `paper_light` / `NO_COLOR=1` | `RP-02`, `RP-03`, `RP-08`, `RP-12`, `RP-28`, `RP-32` |
| **Items List & Marks Bar** (`personas_library_pane.py`, `roleplay_item_list.py`, `tag_filter_picker.py`) | **Developing** | Dict/Lore titles erased to `… · on` at `80×24`; `highlighted=None` on mode switch; 1-cell mark target; 2-line scent contrast `<4.5:1` | `80×24` · `paper_light` / `high_contrast` | `RP-12`, `RP-13`, `RP-19`, `RP-22`, `RP-23`, `RP-24`, `RP-27` |
| **Inspector & Conversations** (`personas_inspector_pane.py`, `personas_conversations_controller.py`, `personas_conversation_transcript_widget.py`, `conversation_attach_picker.py`) | **Developing** | Primary CTAs below fold at `120×40`; 7-col avatar clip at `80×24`; keyword search erases `"Conversations (N)"`; `ConversationAttachPicker` lacks `Esc`; always-on Buddy stack | `80×24` & `120×40` · `paper_light` | `RP-12`, `RP-14`, `RP-22`, `RP-23`, `RP-27`, `RP-31`, `RP-33` |
| **Ephemeral Preview Pane** (`personas_preview_pane.py`, `personas_preview_controller.py`) | **Broken** | Non-scrollable `Vertical` clips input/buttons (`80×24`/`100×30`); `Configure` clips horizontally at `120×40`; height-3 Greeting `Select` crushed in height-1 toolbar; misleading promotion tooltip | `80×24`–`120×40` · All themes | `RP-07`, `RP-11`, `RP-25`, `RP-31`, `RP-32` |
| **Draft Guards & Source Authority** (`roleplay_draft_guard.py`, `personas_screen.py`) | **Broken** | Dict Settings `Save and continue` fails with `"Failed: character form"`; Lore/Entry/Policy/Portrait unguarded + cross-book bleed; Server `+ New`/`Tag` silent disable | All viewports · All themes | `RP-05`, `RP-22`, `RP-23` |
| **Character Card & Editor** (`personas_character_card_widget.py`, `personas_character_editor_widget.py`, `character_avatar_helpers.py`) | **Broken** | 1-row editor collapse (`body_h=1`) at `80×24`–`120×40`; raw DOM IDs in validation; defeated optimistic locking; missing `message_example`; 40-line empty thumb void; 29-Tab save path | `80×24`–`120×40` · `textual-dark` (`TextArea` border `2.25:1`) | `RP-01`, `RP-09`, `RP-10`, `RP-12`, `RP-15`, `RP-19`, `RP-33`, `RP-35` |
| **Character Attachments** (`personas_character_world_books.py`, `personas_character_dictionaries.py`, `world_book_picker.py`, `dictionary_picker.py`, `dictionary_attach_picker.py`) | **Fragile** | Silently dropped by Console (`char_data=None`); trapped below Character Editor nested scroll; `DictionaryAttachPicker` misnamed & lacks `Esc`; no `Enter` select or empty state | `80×24`–`120×40` · All themes | `RP-04`, `RP-15`, `RP-22`, `RP-23` |
| **Character Voice / TTS** (`personas_character_tts_widget.py`, `character_tts_portability_dialogs.py`, `character_voice_widget.py`) | **Developing** | Silent snap-back on unavailable pick; blind portability collision/assignment dialogs; mid-form immediate SQLite write; audiobook `CharacterVoiceWidget` stubbed & corrupts sample text | `<70` cols · All themes | `RP-15`, `RP-22`, `RP-23`, `RP-30`, `RP-33` |
| **Visual Identity & Living Portrait Studios** (`personas_visual_identity_pack_widget.py`, `portrait_performance_editor.py`, `portrait_region_editor.py`, `portrait_composition_review.py`) | **Fragile** | Paid generated drafts unguarded; `PortraitRegionEditor` Save/Cancel at `y=66..69`; mouse-only coords + mid-keystroke wipe; inverted flow; 1px unclamped pan; 5 visual models | `72×24`–`120×40` · All themes | `RP-05`, `RP-16`, `RP-22`, `RP-33`, `RP-34` |
| **Persona Card, Editor & Visual Pack** (`persona_profile_card_widget.py`, `persona_profile_editor_widget.py`, `personas_persona_visual_pack_widget.py`) | **Broken** | Editor collapses to `h=7` at `120×40`; `"who you play"` contradiction; 4 nested Save boundaries (3 `"Save"` buttons); 2 competing visual packs; raw DOM IDs & `session_scoped`; no Duplicate/Conversations | `80×24`–`120×40` · All themes | `RP-01`, `RP-03`, `RP-09`, `RP-11`, `RP-21`, `RP-22`, `RP-27`, `RP-33`, `RP-34` |
| **Policy Rules & Workspace Defaults** (`personas_policy_rules_editor.py`, `workspace_persona_default.py`) | **Broken** | Save-model lie (`"persona save persists it"` writes immediately); `Allowed=True` default triggers silent deny-by-default cliff; free-text `mcp_tool`; fragmented across 4 surfaces | All viewports · All themes | `RP-05`, `RP-06`, `RP-21`, `RP-22`, `RP-33` |
| **Companion Buddy & Petdex Flows** (`persona_buddy_widget.py`, `buddy_*_modal.py`, `buddy_speech_controls.py`, `buddy_character_review.py`, `petdex_import_review.py`) | **Developing** | `c`/`l` keybinding shadow; raw 10-line JSON atlas editing in Petdex; 3-layer modal stacks; scroll-trapped `#petdex-status`; plain-text `Assistant:` transcript w/ no Send key; always-shown warnings checkbox | `72×24`–`100×30` · All themes | `RP-11`, `RP-14`, `RP-20`, `RP-22`, `RP-33`, `RP-34` |
| **Dictionaries Mode & Try-It** (`personas_dictionary_detail.py`, `personas_dictionary_tryit.py`, `personas_dictionary_validation.py`) | **Broken** | Console ignores `max_tokens`/`strategy`/`Move up`; `Save and continue` recovery loop; 8-control unlabeled row; entry cross-book bleed; `… · on` collapse at `80×24`; `character_lore_first` jargon | `80×24` · All themes | `RP-04`, `RP-05`, `RP-11`, `RP-13`, `RP-18`, `RP-22`, `RP-26`, `RP-27`, `RP-34` |
| **Lore / World Books Mode & Try-It** (`personas_lore_detail.py`, `personas_lore_tryit.py`) | **Fragile** | Invisible `enable_world_info=False`; zero dirty guard + entry bleed; instant `Enabled` switch vs deferred siblings; silent empty Add/Update; disabled-book Try-It says `0 fired`; `"Include recent turns (soon)"` stub | `80×24` · All themes | `RP-04`, `RP-05`, `RP-11`, `RP-13`, `RP-18`, `RP-22`, `RP-26`, `RP-27`, `RP-34` |
| **Import / Export, Actor Packs & Handoffs** (`roleplay_import_sniff.py`, `roleplay_choice_modal.py`, `actor_pack_import_review.py`, `personas_screen.py`) | **Developing** | Persona JSON export cannot re-import; `.tldw-persona-vpack` split personality; raw UUIDs/`json.dumps` in Actor Pack review; `.md` hidden by default filter; cold-start modal hides Console draft; `"Back to Console"` hidden until transcript opens | `80×24`–`120×40` · All themes | `RP-12`, `RP-17`, `RP-23`, `RP-29`, `RP-31`, `RP-34` |

---

## 5. Prioritized Findings (`P0` Critical · `P1` High · `P2` Medium · `P3` Polish)

### Findings Summary Table

| ID | Title | Severity | Subscreen(s) | Heuristic / Axis | Evidence Type | Prior-Art Status |
|---|---|---|---|---|---|---|
| **RP-01** | Character & Persona Editors collapse to 1–3 visible lines at `80×24`–`120×40` (ADR-342 slot bug) | **P0** | Character Editor, Persona Editor | `T1`, `H8` | `Verified live/headless` + `Verified in code` | `REGRESSION` |
| **RP-02** | Sub-80 (`61..73` cols, measured `72×24`) horizontal blowup pushes Center & Inspector 280 cols off-screen | **P0** | Workbench Frame | `T1` | `Verified live/headless` + `Verified in code` | `REGRESSION` |
| **RP-03** | Live header teaches `"Personas — who you play in the chat."`, contradicting ADR-037/325/346 assistant/agent Personas | **P0** | Frame, Mode Bar, Personas, Workspace Defaults | `H2`, `T4` | `Verified live/headless` + `Verified in code` + `HCI heuristic` | `BY_DESIGN_CHALLENGE` |
| **RP-04** | Console silently overrides Dictionary budget/strategy/order, drops Character-attached Dicts/Lore (`char_data=None`), and hides `enable_world_info=False` | **P0** | Dictionaries, Lore, Character Attachments, Console | `H1`, `H4`, `T4` | `Verified in code` + `Verified live/headless` | `NEW` |
| **RP-05** | Broken & incomplete Draft Guards: Dict `Save and continue` traps in `"Failed: character form"` loop; Lore/Entries (with cross-book bleed)/Policy/paid Portrait drafts unguarded | **P0** | Draft Guards, Dicts, Lore, Policy, Living Portrait | `H3`, `H5`, `H9` | `Verified live/headless` + `Verified in code` | `NEW` |
| **RP-06** | Policy Rules lies (`"persona save persists it"` writes immediately) and defaults `Allowed=True` onto a silent deny-by-default cliff | **P0** | Personas → Policy Rules | `H1`, `H5`, `H2` | `Verified in code` + `HCI heuristic` | `NEW` |
| **RP-07** | Expanded Preview clips input & buttons vertically (`80×24`/`100×30`), clips `Configure` horizontally at `120×40`, and crushes height-3 Greeting `Select` inside height-1 toolbar | **P0** | Preview Pane | `T1`, `H7` | `Verified live/headless` + `Verified in code` | `NEW` |
| **RP-08** | Pane column titles (`.personas-column-title`: `"Library"`, `"Inspector"`) fail WCAG at `1.24:1` (`paper_light`) & `1.38:1` (`textual-light`) | **P0** | Workbench Frame (9 destinations) | `T3` | `Verified live/headless` + `Verified in code` | `BY_DESIGN_CHALLENGE` |
| **RP-09** | Optimistic locking silently defeated in `update_character`, DB errors collapse to `"Character save failed."`, and raw DOM IDs leak into validation errors | **P0** | Character Editor, Persona Editor | `H2`, `H5`, `H9` | `Verified in code` + `Verified live/headless` | `NEW` |
| **RP-10** | `message_example` is injected into LLM prompts yet invisible/uneditable in Card & Editor; zero macro preview or warning that `{{persona}}` = AI Character | **P0** | Character Card & Editor | `H2`, `H6`, `H10` | `Verified in code` + `HCI heuristic` | `NEW` |
| **RP-11** | `Select` dropdowns leak single-letter mode keys (`c/p/d/l`), and focused `PersonaBuddyWidget` asymmetrically shadows `c`/`l` while leaking `p`/`d`/`]` | **P1** | All Editors, Preview, Buddy Overlay | `T2`, `H3`, `H5` | `Verified live/headless` + `Verified in code` | `BY_DESIGN_CHALLENGE` |
| **RP-12** | Keyboard & focus defects: `F6` never returns to list, mode switch leaves `highlighted=None`, mouse-only Header blocked chip & Avatar viewer, 47-stop Tab cycle (29 Name→Save), Console-return resets to `⌃1 Home` | **P1** | Frame, List, Editor, Inspector, Handoffs | `T2`, `H7` | `Verified live/headless` + `Verified in code` | `NEW` |
| **RP-13** | Dictionary & Lore list titles erased to `… · on` / `· off` at `80×24`, Entries `DataTable` collapses to `h=0`, and non-scrollable Try-It clips diff output | **P1** | Dictionaries, Lore, Library List | `T1`, `H1` | `Verified live/headless` | `NEW` |
| **RP-14** | Inspector primary CTAs pushed below fold at `120×40`, `80×24` right-clips 24-col avatar to 17 cols, persistent Buddy actions pollute all modes, and keyword search overwrites `"Conversations (N)"` | **P1** | Inspector, Conversations | `T1`, `H1`, `H8` | `Verified live/headless` + `Verified in code` | `BY_DESIGN_CHALLENGE` |
| **RP-15** | Character Editor stacks 7 subsystems in nested `VerticalScroll`s with 40 blank lines of empty thumbnail boxes, trapping Dictionaries & World Books below the fold | **P1** | Character Editor & Attachments | `T1`, `H8`, `H7` | `Verified in code` + `Verified live/headless` | `NEW` |
| **RP-16** | Living Portrait studios: off-screen modal footers (`y=66..69` even at `120×40`), inverted task flow, mouse-only coords + mid-keystroke wipe, 1px unclamped pan, 5 visual persistence models | **P1** | Living Portrait Performance, Regions, Composition Review | `T1`, `T2`, `H5`, `H4` | `Verified live/headless` + `Verified in code` | `NEW` |
| **RP-17** | Persona JSON Export cannot be re-imported (no `"persona"` sniff kind) and `.tldw-persona-vpack` performs opposite actions by entry point | **P1** | Import/Export, Personas, Buddy | `H4`, `H5`, `T4` | `Verified in code` + `Verified live/headless` | `NEW` |
| **RP-18** | Unlabeled 8-control Dictionary entry row & pre-filled numeric inputs hiding placeholders, split-commit `Enabled` switch paradox, and silent no-op on empty Lore Add/Update | **P1** | Dictionaries, Lore | `H4`, `H5`, `H6` | `Verified in code` | `NEW` |
| **RP-19** | 2-line list metadata scents fail WCAG AA on 3/4 themes (`3.92:1` rest; `3.07–4.14:1` focused cursor), and focused `TextArea` border fails 3.0:1 on `textual-dark` (`2.25:1`) | **P1** | Library List, Editors | `T3` | `Verified live/headless` | `NEW` |
| **RP-20** | Buddy & Petdex sprawl: raw 10-line JSON atlas editing in Petdex, 3-layer modal stacks, scroll-trapped `#petdex-status`, plain-text `Assistant:` transcript w/ no Send shortcut, always-shown warnings checkbox | **P1** | Buddy & Petdex Modals | `H2`, `H7`, `H8` | `Verified in code` + `Verified live/headless` | `STILL_OPEN` |
| **RP-21** | 4 nested Save/Cancel boundaries (3 `"Save"` buttons) & 2 competing Visual Pack widgets inside `PersonaProfileEditorWidget`, plus Workspace Defaults fragmented across 4 surfaces | **P1** | Personas Editor, Visual Packs, Workspace Defaults | `H4`, `H8`, `T4` | `Verified in code` | `NEW` |
| **RP-22** | Systemic F-037 & ADR-299 non-compliance: widespread disabled buttons missing reasons, Server Characters silently disabling `+ New`/`Tag`, and inaccurate/truncated footer hints | **P1** | All Modes, Inspector, Studios, Footer | `H1`, `H9`, `T2` | `Verified live/headless` + `Verified in code` | `STILL_OPEN` |
| **RP-23** | Modal safety & picker gaps: `ConversationAttachPicker` & misnamed `DictionaryAttachPicker` lack `Escape`/`SafeModalDismissMixin`; 5 other modals omit safe dismiss; TTS portability dialogs hide profile names/diffs | **P1** | Pickers, Draft Modals, TTS Portability | `H3`, `H6`, `T2` | `Verified in code` | `NEW` |
| **RP-24** | Items List Fitts's Law & discoverability hazards: invisible 1-cell mark column (`x=1`), hidden `Clear esc` at `120×40`, abrupt 40-item density cliff, unindicated active Tag filter, disappearing unfocused highlight | **P2** | Library List & Toolbar | `H6`, `T2`, `T1` | `Verified live/headless` + `Verified in code` | `BY_DESIGN_CHALLENGE` |
| **RP-25** | Preview `"Send to Console draft"` tooltip falsely promises moving conversation into a Console session (stages 6k-char text), ignores live Persona edits, and hardcodes `user_name="User"` | **P2** | Preview Pane | `H1`, `H2` | `Verified in code` + `Verified live/headless` | `NEW` |
| **RP-26** | Try-It tests saved DB state only without warning, Lore Try-It hides disabled-book status, Lore `Position` labels misrepresent message-relative wrapping, and Try-It lacks section headers & click-to-jump | **P2** | Dictionary Try-It, Lore Try-It | `H1`, `H2`, `H7` | `Verified in code` + `Verified live/headless` | `NEW` |
| **RP-27** | Cross-mode parity gaps & blank center voids: Personas lack Duplicate/Conversations/card metadata; 3/4 modes show blank center on switch; Lore/Dicts lack Sort & Tag filter | **P2** | All 4 Modes | `H4`, `T4` | `Verified live/headless` + `Verified in code` | `NEW` |
| **RP-28** | 4× stacked mode repetition, narrow→wide resize permanently stripping rail-handle widths (`w-11`/`w-13`), inert B7 `.roleplay-shell`, and ADR-212 5-cell vertical-letter grip tension | **P2** | Workbench Frame | `T1`, `H8` | `Verified in code` + `Verified live/headless` | `BY_DESIGN_CHALLENGE` |
| **RP-29** | Actor Pack Review exposes raw UUIDs/`json.dumps` field keys; default Import filter hides `.md` dictionaries; rejection toast drops `sniffed.reason`; 4 overlapping Character export formats unexplained | **P2** | Import/Export, Actor Pack Review | `H2`, `H9`, `H10` | `Verified in code` + `Verified live/headless` | `NEW` |
| **RP-30** | `PersonasCharacterTTSWidget` silently snaps back unassignable profiles & hides controls during suggestions; legacy `CharacterVoiceWidget` has stubbed preview/multi-select & recursive quote bug | **P2** | Character TTS, Audiobook Voice | `H1`, `H5`, `H9` | `Verified in code` | `NEW` |
| **RP-31** | Roleplay ↔ Console handoff friction: cold-start `"Get started"` modal hides staged drafts, `"Back to Console"` hidden until transcript opens, `"Chat now"` toasts `"Chat staged in Console."` | **P2** | Roleplay ↔ Console Handoffs | `H1`, `H3` | `Verified live/headless` + `Verified in code` | `NEW` |
| **RP-32** | `NO_COLOR=1` makes active & focused mode chips visually identical (`bold underline`), and `ascii_glyphs=True` leaks Unicode (`—`, `·`, `▸`, `⌃`, `▾`) | **P2** | Mode Bar, Purpose, Preview, Nav | `T3` | `Verified live/headless` | `NEW` |
| **RP-33** | Design-system & CSS governance debt: hardcoded `border: round red`, `$error` for readable text, `$text-disabled` checkbox, 32/35 `Persona_Widgets` un-tokenized, 6 competing modal borders | **P2** | Cross-Cutting CSS | `H4`, `T3` | `Verified in code` | `NEW` |
| **RP-34** | Systemic internal-jargon & raw-enum leakage (`session_scoped`, `character_lore_first`, `[case_flag_on_regex]`, `Type: character`, `blink_rest`, `"later Lore cycle"`, raw `character_id`) | **P3** | Cross-Cutting Copy | `H2`, `H10` | `Verified in code` + `Verified live/headless` | `NEW` |
| **RP-35** | Dead mode constants (`prompts`, `import_export`), duplicate `_update_purpose_line()` call, and microcopy/punctuation drift (`✨ Generate` vs `Generate`, lowercase table headers, `-` vs `—`) | **P3** | Frame State, Editors, Try-It | `H4`, `H8` | `Verified in code` | `NEW` |

---

### P0 — Critical Findings

#### `RP-01` — Character & Persona Editors Collapse to 1–3 Visible Lines at `80×24`–`120×40`
- **Severity:** `P0` · **Prior-Art Status:** `REGRESSION` (ADR-342 / TASK-31215) · **Evidence:** `Verified live/headless` + `Verified in code`
- **Evidence:**
  - Live `run_test()` at `80×24`: opening `PersonasCharacterEditorWidget` yields `editor_h = 3`, `body_h = 1`—literally one empty border row (`┌───────────────────────────────┐`), **zero visible inputs, zero Save/Cancel buttons**, while 7 blank rows sit unused beneath `▸ World Books (1)`.
  - Live `run_test()` at `120×40`: `editor_h = 6` (collapsed Preview) and `editor_h = 4, body_h = 1` (expanded Preview), with 11 blank rows beneath `▸ World Books (1)`. `PersonaProfileEditorWidget` similarly collapses to `54×7` at `120×40`.
  - Code root cause: `tldw_chatbook/UI/Screens/personas_screen.py:1292-1299` wraps demand-mounted editors inside `Vertical#personas-character-editor-slot` (`classes="w-full"`, implicit `height: auto`) inside `VerticalScroll#personas-detail-stack` (`height: 1fr`), while `PersonasCharacterEditorWidget` (`personas_character_editor_widget.py:88-94`) declares `height: 100%` and `#personas-char-editor-body { height: 1fr; }`.
- **User Impact:** On standard `80×24`, `100×30`, and `120×40` terminals, clicking **Edit** or **+ New Character / Persona** presents an unusable 1-line sliver where users cannot read fields or locate `Save`/`Cancel`.
- **Root Cause:** Textual's `height: 1fr` inside `height: 100%` inside an `height: auto` `Vertical` inside a `VerticalScroll` resolves `auto` to minimum content height (`1` row), starving the scrollable editor body even while the outer `VerticalScroll` has 10+ empty rows.
- **Concrete Recommendation:** Give `#personas-character-editor-slot`, `#personas-persona-editor-slot`, `#personas-dictionary-detail-slot`, and `#personas-lore-detail-slot` explicit `height: $ds-height-fill` (`1fr`) when active (and hide `#personas-character-attachments` or fold Dictionaries/World Books into a tab of the editor—see `RP-15`—so the editor owns the full center viewport rather than competing inside an outer `VerticalScroll`). Add a regression test asserting `editor_body.region.height >= 8` at `80×24` and `>= 16` at `120×40`.

---

#### `RP-02` — Sub-80 (`61..73` cols, measured `72×24`) Horizontal Layout Blowup (+280 Columns Off-Screen)
- **Severity:** `P0` · **Prior-Art Status:** `REGRESSION` · **Evidence:** `Verified live/headless` + `Verified in code`
- **Evidence:**
  - Live `run_test()` at `72×24` across all 4 modes (both cold-start and seeded): `PersonasLibraryPane` expands to `70×15` (`x=1..71`), pushing `#personas-work-area` (`210×15`, `x=71..281`) and `#personas-inspector-pane` (`70×15`, `x=281..351`) **280 columns past the right edge of the terminal**. Center card/editor and Inspector are 100% invisible.
  - Code root cause: `tldw_chatbook/css/components/_agentic_terminal.tcss:746-762` sets compact pane `min-width`s to `16` + `34` + `22` = **`72` cols** with fractional widths `$ds-width-fill` (`1fr`), `$ds-fr-3` (`3fr`), `$ds-width-fill` (`1fr`). At a `72`-col terminal, `#personas-workbench` inner width is `70` cols (`< 72`), triggering Textual's horizontal overflow where `1fr` expands to full container width (`70`) and `3fr` expands to `210`. Meanwhile, `PersonasScreen._sync_personas_rails()` (`personas_screen.py:2131`) only activates single-pane mode at `self.size.width <= 60`, leaving a **13-column dead zone (`61..73` cols)**.
- **User Impact:** Any user running Chatbook in a half-screen terminal split or side-by-side tmux pane between 61 and 73 columns loses the entire Center work area and Inspector with no horizontal scrollbar or toggle cue.
- **Root Cause:** Threshold mismatch between CSS `min-width` sum (`72` + 2 border cols = `74`) and Python's single-pane fallback (`<= 60`).
- **Concrete Recommendation:** Raise the single-pane / auto-collapsed-rail breakpoint in `_sync_personas_rails()` to match the real CSS floor (`<= 76` cols, or automatically collapse Inspector first at `<= 96` cols and Library at `<= 74` cols via ADR-212's `AdaptivePaneShell` resolver in `Utils/adaptive_reader_state.py`), and never allow `sum(visible_pane.min_width) > workbench.content_size.width`.

---

#### `RP-03` — Live UI Directly Contradicts ADR-037/325/346: Teaches `"Personas — who you play in the chat."` for an Assistant/Agent Profile
- **Severity:** `P0` · **Prior-Art Status:** `BY_DESIGN_CHALLENGE` · **Evidence:** `Verified live/headless` + `Verified in code` + `HCI heuristic`
- **Evidence:**
  - `tldw_chatbook/UI/Persona_Modules/roleplay_frame_state.py:148-157` (rendered live in `#personas-purpose` and the `Personas` chip tooltip):
    `"personas": "Personas — who you play in the chat."`
  - **Direct contradiction of 3 canonical ADRs and live behavior:**
    - ADR-037 (`backlog/decisions/037-roleplay-assistant-identity-and-persona-user-profile-separation.md:14-18`): *"A User Profile represents the human user… A Persona represents an assistant-side character profile."*
    - ADR-325 (`325-workspace-assistant-defaults.md:41-46`): Workspace defaults auto-create `"{name} Agent"` Personas carrying tool `policy_rules`.
    - ADR-346 (`346-console-persona-session-identity.md:10-25`): `"Chat now"` on a Persona sets the **AI assistant's** speaker label and system prompt.
    - Even `Docs/Architecture/character-chat.md:44` still repeats the outdated *"user-profile side of the identity split"* narrative, proving the confusion spans docs and UI alike.
  - Top-level destination name `"Roleplay"` (`shell_destinations.py:85`, `Constants.py:131`, `roleplay_frame_state.py:106`) further conceals Workspace Assistant Personas (tool policies, memory modes) from coding/research operators.
- **User Impact:** First-time and experienced users write a human bio (*"I am Sarah, a 32-year-old archaeologist"*) into a Persona's `System prompt` believing it describes *themselves*, then hit `"Chat now"` and watch the AI speak *as* Sarah—or never find where Workspace Agent tool policies live because they never click `"Roleplay"`.
- **Root Cause:** Copy written from SillyTavern muscle memory landed in `roleplay_frame_state.py` without reconciling ADR-037, ADR-325, and ADR-346.
- **Concrete Recommendation:**
  1. Immediately replace `MODE_DESCRIPTORS["personas"]` with honest assistant-side copy: e.g., `"Personas — assistant profiles, workspace defaults, and tool rules."` and update `Docs/Architecture/character-chat.md:44` to match ADR-037.
  2. Add a crisp 1-line distinction on the empty/card views explaining **Characters** (story/dialogue cards with greetings, voice, lore, expressions; plain chat, no tools) vs. **Personas** (reusable assistant profiles with system instructions, memory mode, and tool policy rules; eligible for Workspace defaults).
  3. **ADR Challenge:** Re-evaluate naming the `Ctrl+4` shell destination `"Roleplay"` (consider `"Characters & Personas"` or `"Personas & Roleplay"`, keeping `"Roleplay"` as a command-palette alias) so non-roleplay operators can discover Workspace Assistant Personas and Chat Dictionaries.

---

#### `RP-04` — Console Silently Overrides Dictionary Settings & Order, Drops Character-Attached Dicts/Lore (`char_data=None`), and Hides `enable_world_info=False`
- **Severity:** `P0` · **Prior-Art Status:** `NEW` · **Evidence:** `Verified in code` + `Verified live/headless`
- **Evidence:**
  - **Hardcoded Dictionary cap & strategy:** `PersonasDictionaryDetailWidget` (`personas_dictionary_detail.py:275-285`) exposes editable `strategy` and `max_tokens` (default `1000`), and Dictionary Try-It (`personas_screen.py:6613-6620`, `local_chat_dictionary_service.py:648-662`) honors both. Yet live Console (`Chat/console_runtime.py:649-669`, `_apply_chat_dictionaries_for_app`) **hardcodes `max_tokens=500, strategy="sorted_evenly"`** on both frozen-input and direct-DB paths.
  - **`Move up` / `Move down` is a placebo:** `Chat_Dictionary_Lib.py:654-662, 1169-1179` unconditionally re-sorts matches alphabetically by `raw_key` inside `apply_strategy()` then by `-priority`, discarding list order completely despite `personas_dictionary_detail.py:398` claiming `"in application order"`.
  - **Character-attached snapshots silently dropped in Console:** `Chat/console_configuration_capture.py:145, 155-156`, `Chat/console_runtime.py:665, 725`, and `UI/Console_Modules/retrieval.py:564` all pass **`char_data=None`** to `collect_active_chatdict_entries` / `_collect_active_world_books` / `summarize_active_world_books`. Authors attach Dictionaries and World Books to Characters in Roleplay believing they will fire in chats with that Character, and Console never loads them.
  - **Invisible global Lore kill-switch:** `console_runtime.py:719` and `console_configuration_capture.py:160` skip all Lore when `[character_chat] enable_world_info` is `False`, yet **zero UI widgets** (`PersonasLoreDetailWidget`, `PersonasLoreTryItWidget`, `PersonasInspectorPane`, Console inspector) check or display that flag—and Try-It still injects entries when `enable_world_info=False`.
- **User Impact:** Worldbuilders invest hours tuning token budgets, entry ordering, and Character-attached World Books/Dictionaries, verify them green in Try-It, and then watch them silently fail or truncate in live Console with zero diagnostic clue.
- **Root Cause:** Drift between the Roleplay authoring/Try-It pipeline and Console's prompt-transform capture layer (`console_configuration_capture.py` / `console_runtime.py`).
- **Concrete Recommendation:**
  1. Wire active character `char_data` into `capture_prompt_transform_inputs`, `_apply_chat_dictionaries_for_app`, `_apply_world_info_for_app`, and `retrieval.py` (or if intentionally export-only, explicitly relabel the Character panels `"Export snapshots (attach to a conversation in Console to run)"`).
  2. Honor per-dictionary `max_tokens`/`strategy` in Console (or replace those controls in Settings with an honest read-only note `"Console enforces a 500-token combined budget"` and make Try-It simulate the real Console cap), and either honor stored order as the tie-breaker in `apply_strategy` or remove `Move up`/`Move down` in favor of explicit `Priority`.
  3. Render a `$ds-status-warning-readable` callout in Lore mode and Lore Try-It whenever `[character_chat] enable_world_info` is `False`, with a direct recovery link to Settings.

---

#### `RP-05` — Broken & Incomplete Draft Guards: Dictionary `Save and continue` Loops on `"Failed: character form"`, While Lore/Entries/Policy/Paid Portrait Drafts Drop Silently (With Cross-Book Bleed)
- **Severity:** `P0` · **Prior-Art Status:** `NEW` · **Evidence:** `Verified live/headless` + `Verified in code`
- **Evidence:**
  - **Verified live Dictionary `Save and continue` infinite failure:** Editing `#personas-dict-name` sets `has_unsaved_changes = True`. Leaving Roleplay pops `RoleplayDraftNavigationDialog` showing **`"Affected: character form"`** (`roleplay_draft_guard.py:235` only maps `personas`, defaulting all other modes to `"character form"`). Clicking **`Save and continue`** (the default-focused button!) calls `action_personas_save()`, which immediately no-ops because `_edit_mode == "view"` (`personas_screen.py:16582`), spins 20 `sleep(0)` cycles, and traps the user in `RoleplayDraftRecoveryDialog("Some Roleplay drafts could not be saved" / "Failed: character form" / [Retry])`.
  - **Attachments-only save bug (`roleplay_draft_guard.py:150-201`):** `_aggregate_roleplay_draft_snapshot()` tracks `attachments_dirty`, yet `_save_aggregate_roleplay_drafts()` has no branch for it—guaranteeing `"Failed: attachments"`.
  - **Verified live silent data-loss holes & cross-book bleed:** Zero dirty tracking in **Lore Settings** (plus `_lore_settings_save_worker_handle` omitted from `inflight_save_domains`), **Dictionary Entry**, **Lore Entry**, **Persona Policy Rules mini-form**, and **Character Portrait Performance** (wiping paid 3-request generated image components on switch/Cancel/leave, `personas_screen.py:16392-16470`). Worse, typing into Dictionary Entry or Lore Entry and clicking another row leaves `UNSAVED_PATTERN` / `unsaved_lore_key` **bleeding straight into the newly selected empty book**!
  - **Stale in-screen guard:** `_run_guarded` (`personas_screen.py:16458-16527`) uses a 2-choice legacy tab-era `UnsavedChangesDialog` (`"The tab \"...\" has unsaved changes. Are you sure you want to close it?"`, `Keep Open` / `Close Without Saving`), hardcodes fallback `"New character"` even for Personas, and never calls `discard_unsaved_form()`.
- **User Impact:** Authors lose paid AI-generated portrait components, Lorebooks, and entry edits silently; Dictionary authors trying to save before leaving are stuck in an impossible error loop blaming a `"character form"` they aren't even editing.
- **Root Cause:** `roleplay_draft_guard.py` was built for Character/Persona forms, partially bolted onto Dictionary settings without wiring `action_personas_save()` or domain naming, and never unified with `_run_guarded`, Lore, Entries, Policy Rules, or `PortraitPerformanceController.draft`.
- **Concrete Recommendation:**
  1. Unify in-screen and leave/quit protection onto one `confirm_roleplay_drafts` pipeline (retiring tab-era `UnsavedChangesDialog` copy in favor of `"Unsaved changes in <exact domain>"` with `Save and continue` / `Discard` / `Stay`, focusing `Stay` by default).
  2. Extend `RoleplayDraftSnapshot`, `_aggregate_roleplay_dirty_domains`, `_save_aggregate_roleplay_drafts`, `discard_unsaved_form`, and `action_personas_save()` to handle: `"dictionary settings"`, `"lore settings"` (plus awaiting `_lore_settings_save_worker_handle`), `"entry edits"` (clearing entry inputs on book switch after guard!), `"attachments"`, and `"living portrait draft"`.

---

#### `RP-06` — Policy Rules Lies About Save Timing AND Defaults `Allowed=True` Onto a Silent Deny-by-Default Cliff
- **Severity:** `P0` · **Prior-Art Status:** `NEW` · **Evidence:** `Verified in code` + `HCI heuristic`
- **Evidence:**
  - **Save-model lie:** Clicking `Save` in `PersonasPolicyRulesEditor` (`personas_policy_rules_editor.py:241-244`) prints **`"Saved rule '<name>' — persona save persists it."`**, yet `PersonasScreen._handle_policy_rules_changed` (`personas_screen.py:16014-16063`) **persists immediately to disk** via `await service.update_persona_profile(...)`. Clicking `Cancel` on the outer Persona editor does *not* revert added or deleted rules.
  - **Silent deny-by-default cliff:** `#personas-policy-allowed` defaults to **`Checkbox(value=True)`** (`personas_policy_rules_editor.py:86`). Per ADR-325 §2 (`325-workspace-assistant-defaults.md:77-78`), saving even *one* `allowed=True` rule flips that entire kind to **deny-by-default**, un-advertising every other tool in the app (`fs_*`, builtins, `spawn_subagent`, MCP). Yet `DENY_BY_DEFAULT_WARNING` (`lines 33-37, 153-160`) stays **hidden until AFTER** the first Allow rule is already saved!
  - **Misleading free-text `Kind`:** `Kind` (`lines 74-77`) is a plain `Input(placeholder="mcp_tool or skill")` where `mcp_tool` secretly governs *all* builtin, local `fs_*`/git/web, library, and MCP tools (`325-workspace-assistant-defaults.md:70-72`), with no tool picker and no inline `compose_posture_preview()`.
- **User Impact:** An operator who wants to add a `Require confirmation` ask-floor or `Max calls/turn` cap to `fs_write` leaves `Allowed` checked, clicks `Save`, and unwittingly breaks *every other tool* for that workspace—then clicks `Cancel` thinking it will undo the mistake, only to find the broken rule already committed.
- **Root Cause:** Policy rules were grafted onto `PersonaProfileEditorWidget` with an immediate-commit handler behind deferred-commit copy and raw schema fields.
- **Concrete Recommendation:**
  1. Either buffer Policy Rules inside the Persona draft (commit on main `Save`, revert on `Cancel`) OR replace the misleading copy with `"Rule saved immediately."` and move Policy Rules out of the deferred form into its own sub-tab/panel with clear immediate-commit framing.
  2. Replace `Allowed` checkbox + hidden post-hoc warning with an explicit 3-option rule mode `Select`: **`Constrain (ask floor / call cap — keeps other tools enabled)`**, **`Deny this tool`**, **`Allowlist only (hides all other tools of this kind!)`** with a pre-save warning banner and live inline `compose_posture_preview()` (reusing `Workspaces/assistant_defaults.py:79-150`).
  3. Replace free-text `Kind` with a labeled `Select` (`"Tools (built-in, local & MCP)"` → `"mcp_tool"`, `"Skills"` → `"skill"`) and offer tool-catalog autocomplete/picker for `Name`.

---

#### `RP-07` — Expanded Preview Pane Clips Input & Buttons Vertically (`80×24`/`100×30`), Clips `Configure` Horizontally at `120×40`, and Crushes Height-3 Greeting `Select` in Height-1 Toolbar
- **Severity:** `P0` · **Prior-Art Status:** `NEW` · **Evidence:** `Verified live/headless` + `Verified in code`
- **Evidence:**
  - **Vertical clipping (`Verified live/headless`):** `PersonasPreviewPane` (`personas_preview_pane.py:46-80`) uses a non-scrollable `Vertical` with `max-height: 60%`. At `80×24` (`work_h=13`), expanded `preview_h=7` while `body_h=12`, clipping the `#personas-preview-input` box and all 4 action buttons (`Test Reply`, `Reset`, `Send to Console draft`, `Configure`) completely off-screen. At `100×30` (`work_h=17`, `preview_h=10`, `body_h=12`), all 4 action buttons clip off the bottom.
  - **Horizontal clipping even at `120×40` (`Verified live/headless`):**
    - `80×24` (`parent_right=55`): `Send to Console draft` ends at `70` (-15 cols), `Configure` ends at `84` (-29 cols).
    - `100×30` (`parent_right=66`): `Send to Console draft` ends at `79` (-13 cols), `Configure` ends at `93` (-27 cols).
    - `120×40` (`parent_right=86`): **`Configure` ends at `97` (-11 cols, completely clipped off-screen!)**.
  - **Greeting `Select` CSS bug (`Verified in code`):** `#personas-preview-greeting-row` (`personas_preview_pane.py:82-85, 130-142`) carries `classes="ds-toolbar"` (`height: 1; min-height: 1;`), while its child `Select(..., classes="form-select")` inherits `height: $ds-control-height` (`3`) and `width: 100%` (`_forms.tcss:302-306`), clipping the dropdown border/focus indicator on multi-greeting characters.
- **User Impact:** The signature `"Try a test chat (nothing saved)"` workflow is physically unreachable at `80×24` and `100×30`, hides its `Configure` recovery button at `120×40`, and mangles alternate-greeting selection.
- **Root Cause:** Non-scrollable `Vertical` body under `max-height: 60%`, 4 long-labeled buttons in a non-wrapping `Horizontal` toolbar, and a height-3 `form-select` placed inside a height-1 `.ds-toolbar`.
- **Concrete Recommendation:**
  1. Convert `#personas-preview-body` to `VerticalScroll` (with `#personas-preview-transcript` flexing cleanly and keeping `#personas-preview-input` + action row docked at the bottom of the preview pane).
  2. Shorten/wrap the preview action bar (`Test`, `Reset`, `To Console`, `Settings`) or split into two compact rows below 65 cols so zero buttons clip at `80×24`–`120×40`.
  3. Give `#personas-preview-greeting-row` `height: auto` and style `#personas-preview-greeting-select` with `.settings-compact-select` (height 1) so borders never clip.

---

#### `RP-08` — Pane Column Titles (`.personas-column-title`: `"Library"`, `"Inspector"`) Fail WCAG Catastrophically on Light Themes (`1.24:1` / `1.38:1`)
- **Severity:** `P0` · **Prior-Art Status:** `BY_DESIGN_CHALLENGE` (`DESIGN.md:331` task-1625) · **Evidence:** `Verified live/headless` + `Verified in code`
- **Evidence:**
  - Live compositor RGB sampling at `120×40`:
    - `paper_light`: `#aaccff` on `#e0e0e0` = **`1.24:1`** (WCAG AA requires `≥ 4.5:1`—virtually invisible!)
    - `textual-light`: `#fea62b` on `#d8d8d8` = **`1.38:1`** (fails by >3×!)
    - `textual-dark`: `#fea62b` on `#1e1e1e` = `8.50:1` (passes only on dark).
  - Code root cause: `tldw_chatbook/css/components/_agentic_terminal.tcss:821-840` sets `color: $accent; background: $ds-surface-raised;` citing `DESIGN.md:331` (`task-1625: the pane titles are the screen's one visual-voice carrier -- Focus Phosphor per DESIGN.md`). This single selector affects **9 destinations** (`.artifacts-column-title`, `.personas-column-title`, `.watchlists-column-title`, `.schedules-column-title`, `.workflows-column-title`, `.acp-column-title`, `.skills-column-title`, `.ccp-column-title`, `.settings-column-title`).
- **User Impact:** Light-theme and low-vision users cannot read the `"Library"` and `"Inspector"` pane headings on Roleplay (or 8 sibling destinations).
- **Root Cause:** Raw `$accent` is unguarded against `$ds-surface-raised` on light themes; `DESIGN.md`'s task-1625 rule pre-dated the `themes.py` readable-accent tokens (`$ds-active-fg` / `$ds-focus-fg`).
- **Concrete Recommendation:** **Amend `DESIGN.md` task-1625** and change `_agentic_terminal.tcss:838` from `color: $accent;` to `color: $ds-active-fg;` (which `ensure_readable_text_hues` guarantees on `$surface`/`$panel` across all 89 themes—measured `9.90:1` on both `textual-light` and `paper_light` in our live matrix!). Add `.personas-column-title` to `Tests/UI/test_theme_contrast.py`.

---

#### `RP-09` — Optimistic Locking Silently Defeated in `update_character`, Opaque Save Failures, and Raw DOM IDs Leaked into Validation Errors
- **Severity:** `P0` · **Prior-Art Status:** `NEW` · **Evidence:** `Verified in code` + `Verified live/headless`
- **Evidence:**
  - **Defeated optimistic concurrency (`tldw_chatbook/UI/CCP_Modules/ccp_character_handler.py:110-123`):** `update_character()` ignores `data.get("version")`, re-fetches `current = db.get_character_card_by_id(local_id)` (line 113), and passes `expected_version = int(current.get("version") or 1)` (line 116)—silently clobbering concurrent edits from another session/process. Meanwhile `_save_character_worker` (`personas_screen.py:15791-15800`) collapses any real DB `ConflictError` into `"Character save failed."`.
  - **Raw DOM IDs leaked to humans:**
    - `personas_character_editor_widget.py:1523, 1544`: prints `"Validation errors:\npersonas-char-editor-name: required"`, `"personas-char-editor-avatar-status: image exceeds 5 MB"`, and labels a `level="warning"` (`personas-char-editor-greetings-table: greeting 1 is blank`) under `"Validation errors:"`.
    - `persona_profile_editor_widget.py:562-578, 611`: prints `"personas-editor-name: required"` and `"personas-editor-character-portrait: portrait Character required"`.
    - Live theme probe confirmed `#personas-char-editor-validation` renders in plain neutral body ink (`#e2e3e5`, `10.63:1`) rather than `$ds-status-error-readable`, removing visual error salience.
  - **Avatar remove/staged gaps:** Uploading an avatar displays `"Avatar: embedded"` (indistinguishable from saved); `_handle_character_image_remove` (`personas_screen.py:12742`) pops only `"image"` leaving legacy `"avatar"` intact; `Remove` stays enabled when no avatar exists; `Import set…` (`personas_screen.py:12770-12819`) stages `idle` while writing `thinking`/`speaking`/`error` immediately to SQLite.
- **User Impact:** Concurrent edits silently overwrite each other; users triggering validation see scary internal widget IDs instead of field names; clicking `Remove` fails to clear legacy avatars.
- **Root Cause:** `ccp_character_handler.update_character` re-queries version instead of honoring the editor's loaded version, and both editors serialize `(widget_id, msg)` tuples directly into user-facing prose.
- **Concrete Recommendation:** Pass the editor's loaded `expected_version` into `update_character`, catch `ConflictError` with a structured Reload / Overwrite / Keep Editing modal, map validation field IDs to human labels (`Name`, `Avatar`, `Portrait character`, `Alternate greeting #N`) styled with `$ds-status-error-readable` (separating Errors vs Warnings), show `"Avatar: staged (unsaved)"`, and pop both `"image"` and `"avatar"` on Remove.

---

#### `RP-10` — `message_example` Actively Injected Into Prompts Yet Invisible/Uneditable, With Zero Macro Preview or `{{persona}}` Identity Warning
- **Severity:** `P0` · **Prior-Art Status:** `NEW` · **Evidence:** `Verified in code` + `HCI heuristic`
- **Evidence:**
  - `Character_Chat/Character_Chat_Lib.py:592-657` (`compose_character_card_template`) injects `Example dialogue:\n{message_example}` directly into the LLM system prompt, yet **neither `PersonasCharacterCardWidget` nor `PersonasCharacterEditorWidget` renders or edits `message_example` / `mes_example`**.
  - Editor field order (`Name` → `First message` → `Description` → `Personality` → `System prompt` → Advanced `Scenario` / `Post-history` / `Creator notes`) bears no resemblance to actual composed prompt order (`system_prompt` → `Personality:` → `Description:` → `Scenario:` → `Example dialogue:` → `post_history_instructions`), and never notes that `Creator notes` is private (unsent) or `First message` is the opening turn.
  - `replace_placeholders` (`Character_Chat_Lib.py:553-584`) resolves **`{{persona}}` to the AI Character's name** (same as `{{char}}`), never the user or active Persona—a lethal naming collision on a screen whose sibling tab is literally **Personas**, with zero warning or expanded preview in the UI.
- **User Impact:** Imported V2/V3 cards invisibly inject hundreds of tokens of uneditable example dialogue into every turn; creators writing `{{persona}}` expecting it to reference the human or user persona accidentally make the character address itself by name.
- **Root Cause:** Authoring UI omitted `message_example` and never surfaced `compose_character_card_template` / `replace_placeholders` as an author-facing preview.
- **Concrete Recommendation:** Add `Example dialogue` (`message_example`) to both Character Card and Editor, add concise 1-line role captions under prompt fields (`Sent first verbatim`, `Private — not sent to model`), add a collapsible **"Composed Prompt & Macro Preview"** drawer showing exact prompt order with live `{{char}}`/`{{user}}` expansion, and display an inline `$ds-status-warning-readable` notice whenever `{{persona}}` appears in any field.

---

### P1 — High Findings

#### `RP-11` — `Select` Dropdowns Leak Single-Letter Mode Keys (`c/p/d/l`), and Focused `PersonaBuddyWidget` Asymmetrically Shadows `c`/`l`
- **Severity:** `P1` · **Prior-Art Status:** `BY_DESIGN_CHALLENGE` (ADR-152 & documented Buddy shadow) · **Evidence:** `Verified live/headless` + `Verified in code`
- **Evidence:**
  - Live `run_test()` verified:
    - Focused on Persona Editor `#personas-editor-mode` (`Select`), pressing `d` escapes `Select` and fires `action_personas_mode("dictionaries")`, popping `UnsavedChangesDialog`!
    - Focused on Dictionary Settings `#personas-dict-strategy` (`Select`) or Lore Entry `#personas-lore-entry-position` (`Select`), pressing `c` **immediately switches mode to Characters**!
    - Focused on Preview Greeting `#personas-preview-greeting-select` (`Select`), pressing `p` **immediately switches mode to Personas**!
  - Live `run_test()` on `PersonaBuddyWidget#persona-buddy-widget` (in Personas mode): pressing `c` fires Buddy's `toggle_collapse` (mode stays `personas`), pressing `l` fires Buddy's `move_right` (`buddy_x: 80 → 81`), pressing `m` opens `BuddyManagementModal`, **while `p`, `d`, and `]` bubble through and switch Roleplay modes**! All 13 Buddy bindings (`h/j/k/l/H/J/K/L/0/c/x/m/enter`, `persona_buddy_widget.py:114-128`) have `show=False`, and dragging Buddy calls `self.focus()` (`line 986`), trapping focus silently.
- **User Impact:** Keyboard users navigating forms with `Tab` and typing a letter to pick a `Select` option (or accidentally tapping a key while focused on a dropdown or freshly dragged Buddy) are violently yanked out of their mode or trigger unexpected Buddy collapses/moves.
- **Root Cause:** `PersonasScreen`'s text-entry guard for ADR-152 single-letter keys (`c/p/d/l`) exempts `Input` and `TextArea`, but forgets `Select` / `SelectCurrent` / `SelectOverlay` (and `OptionList` inside pickers); meanwhile, `PersonaBuddyWidget` binds bare lowercase `c`/`l`/`m` on an overlay mounted atop every `BaseAppScreen`.
- **Concrete Recommendation:**
  1. Extend the single-letter mode-key guard in `PersonasScreen` so `c/p/d/l` (and `[`/`]` when an overlay is open) do **not** fire while focus sits on `Select`, `SelectCurrent`, `SelectOverlay`, or inside active form editors—only on navigation/list/card surfaces.
  2. **ADR-152 / Buddy Amendment:** Scope `PersonaBuddyWidget`'s keys cleanly (either require a modifier or expose an explicit `Esc` to blur Buddy + show a 1-line compact key hint when focused, and stop `p`/`d` from leaking through when Buddy holds focus so its key handling is consistent).

---

#### `RP-12` — Keyboard Reachability & Focus Architecture Failures (`F6` Skips List, Mode Switch Clears Highlight, Mouse-Only Chips/Avatar, 47-Stop Tab Cycle, Console-Return Resets to `⌃1 Home`)
- **Severity:** `P1` · **Prior-Art Status:** `NEW` · **Evidence:** `Verified live/headless` + `Verified in code`
- **Evidence:**
  - **`F6` pane loop misses `RoleplayItemList` and all editor/card controls (`personas_screen.py:755-788`):** Live trace: `RoleplayItemList` → `F6` → `#personas-preview-toggle` → `F6` → `#personas-conversations-list` → `F6` → **`#personas-library-search`** (never returns to `#personas-library-rows`!). In Dictionaries/Lore modes where Preview is hidden, all 3 center targets are hidden.
  - **Mode switch leaves `highlighted = None`:** Live trace across all 6 keys (`c/p/d/l/[ ]`): `RoleplayItemList` keeps focus, `option_count > 0`, yet `highlighted` resets to `None`—so `Enter` does nothing until an extra `Down` keypress.
  - **Mouse-only controls (`can_focus=False`):** `#personas-header-blocked` (`"No chat provider · Settings ›"`, `personas_screen.py:1206`, `_roleplay.tcss:97`) and `#personas-inspector-avatar-thumb` (opens `ConsoleImageViewerModal`) cannot be reached or activated via keyboard, violating `design-language.md` §3 Rule 1.
  - **Tab-stop bloat (`Verified live/headless` at `120×40`):** Full Card-view cycle = **47 stops** (14 Tabs from list to `Send to Console draft`, traversing 2 redundant focusable `VerticalScroll` containers and 16 top-nav buttons); Character Editor `Name` → `Save` = **29 Tabs** (every text field has an inline `Generate` button plus 9 expression buttons before `Save`).
  - **Console-return focus loss:** Returning from `ChatScreen` via `NavigateToScreen("personas")` preserves mode & selection, **but resets focus to `NavigationButton#nav-home` (`⌃1 Home`)** instead of restoring to `RoleplayItemList` or the active pane.
- **User Impact:** Keyboard-only operators cannot open Settings from the blocked header chip, cannot inspect full-size character portraits, lose their place after every mode switch or Console round-trip, and spend 29–47 Tab presses traversing routine flows.
- **Root Cause:** `_WORKBENCH_FOCUS_TARGETS` prioritized search/preview over primary content; `FittedText` was used instead of a focusable button for the clickable blocked chip; `VerticalScroll` containers remain in the Tab order; focus restoration isn't persisted across screen transitions.
- **Concrete Recommendation:**
  1. Put `"personas-library-rows"` first in Library's `F6` targets, and target the active detail primary control (card `Edit` / editor `Name` / dictionary or lore entries table) first in Center's `F6` targets.
  2. Auto-highlight row `0` (without loading) on mode switch when `option_count > 0`.
  3. Convert `#personas-header-blocked` to a compact focusable `Button` (or add a Settings keyboard shortcut) and make `#personas-inspector-avatar-thumb` focusable (`can_focus=True`, `Enter`/`Space` opens `ConsoleImageViewerModal`, `$ds-active-fg` focus ring).
  4. Set `can_focus=False` on decorative/wrapper `VerticalScroll` panes (`#personas-detail-stack`, `#personas-character-card-body`), move per-field LLM `Generate` actions behind a single `"AI Draft…"` menu (cutting Name→Save from 29 Tabs to ~8), and restore last-focused Roleplay widget on screen resume.

---

#### `RP-13` — Dictionary & Lore List Titles Erased to `… · on` / `· off` at `80×24`, Entries `DataTable` Collapses to `h=0`, and Non-Scrollable Try-It Clips Output
- **Severity:** `P1` · **Prior-Art Status:** `NEW` · **Evidence:** `Verified live/headless`
- **Evidence:**
  - Live `run_test()` at `80×24` in Dictionaries and Lore modes:
    - Library pane shrinks to `16` cols (`12` content cols); reserving gutter + `· on`/`· off` suffix leaves 0–1 chars for the item name—literally rendering `█▸  … · on`, `█   … · on`, `█    · off` (completely unreadable!).
    - Center `#personas-detail-stack` shrinks to `36×6` above `#personas-dict-tryit` (`36×7`, `virtual_h=22`, **15 rows clipped with no scroll container**) and `#personas-lore-tryit` (`36×7`, `virtual_h=14`, **7 rows clipped**). Inside `36×6`, the Dictionaries `Entries` `DataTable` collapses to **`h=0`** (invisible!).
    - Even at `100×30`, `#personas-detail-stack` is squeezed to `38×7` above Try-It.
- **User Impact:** Dictionaries and Lore modes are practically unusable at `80×24`—users cannot tell which book/dictionary is in the list, cannot see any entries in the table, and cannot see Try-It diff results below the fold.
- **Root Cause:** The `· on`/`· off` status suffix claims fixed right-hand width even at 12-col inner width; Try-It is permanently stacked below `#personas-detail-stack` (instead of collapsible like Preview or mounted as a 4th tab `"Try it"` inside the detail `TabbedContent`) and lacks a `VerticalScroll`.
- **Concrete Recommendation:**
  1. At narrow widths (`< 22` inner cols), replace the 5–6-col `· on`/`· off` text suffix with a 1-cell leading status glyph (`●`/`○` or `+`/`-` in ASCII, keeping full status in tooltip/Inspector) so names retain 8–10 readable characters.
  2. Move `#personas-dict-tryit` and `#personas-lore-tryit` into a **`Try it` tab** inside `PersonasDictionaryDetailWidget` / `PersonasLoreDetailWidget` (or make them collapsible + `VerticalScroll`, collapsed by default below 32 terminal rows), giving the Entries table the full vertical work area!

---

#### `RP-14` — Inspector Primary CTAs Below Fold at `120×40`, `80×24` Right-Clips Avatar 7 Cols, Persistent Buddy Stack Pollutes All Modes, and Keyword Search Overwrites `"Conversations (N)"`
- **Severity:** `P1` · **Prior-Art Status:** `BY_DESIGN_CHALLENGE` (side-effect of CB-3's fix) · **Evidence:** `Verified live/headless` + `Verified in code`
- **Evidence:**
  - **CTAs below fold even at `120×40` (`Verified live/headless`):** When a character has an embedded avatar (`24×10`) + 2–4 conversations, `#personas-inspector-actions` (`Chat now`, `Send to Console draft`, `Export`, `Duplicate`, `Delete`) renders at `y=36..44` (`bottom=44 > vh=40` at `120×40`; `bottom=44 > 30` at `100×30`; `bottom=48 > 24` at `80×24`), with no fold indicator (`DESIGN.md:317`, `"▼ more — scroll…"`).
  - **`80×24` avatar right-clip & button truncation (`Verified live/headless`):** Inspector inner width is `17` cols, slicing **7 columns off the right side** of the baked 24-col avatar mosaic (`17×10`) and truncating `Send to Console draft` (`21→15`) and `Export Actor Pack` (`17→15`).
  - **Always-visible Buddy stack (`personas_inspector_pane.py:347-371, 1149-1161`):** `#personas-independent-buddy-actions` (`Manage Buddy`, `Show Buddy`, `Close Buddy`, `Disable Buddy`) stays mounted at the bottom of the Inspector in **all 4 modes** (even pre-selection and on Dictionaries/Lore!)—a structural over-correction from prior `CB-3`.
  - **Keyword search overwrites `"Conversations (N)"` (`personas_conversations_controller.py:760-766`, `personas_inspector_pane.py:1258-1281`):** `set_conversation_snapshot(completed_at)` writes `"Keyword snapshot: 2026-10-03T12:34:56Z"` into the exact same `#personas-conversations-header` `Static` as `set_conversation_total(total)`, erasing both the section title and match count!
  - **Transcript action bar height bloat (`personas_screen.py:903-920`):** `#personas-conversation-actions` hardcodes `height: 9` (37% of a 24-row screen) for 4 buttons, and transcript preview hardcodes `"You:"` vs `"User:"` ignoring ADR-046 `[chat_defaults].user_display_name`.
- **User Impact:** The single most important button in Roleplay (`Chat now`) is hidden off-screen on a standard `120×40` terminal; avatars are chopped on narrow screens; unrelated Buddy buttons clutter Lore/Dictionary inspectors; searching conversations wipes out the hit count.
- **Root Cause:** Inspector stacks low-frequency content (10-line avatar + 10-line conversation list) *above* the primary CTA (`Chat now`); avatar mosaic renders at fixed 24 cols instead of fitting `min(24, pane_inner_width)`; Buddy global controls were parked inside the item-scoped Inspector.
- **Concrete Recommendation:**
  1. **Invert Inspector priority:** Place **Title/Type + Readiness + Primary CTAs (`Chat now`, `Send to Console`)** at the top of Inspector immediately below the header (or compact avatar beside title at `12×5` when `pane_width < 26`), followed by collapsible/scrollable **Conversations** and **Export / Manage** actions, plus DESIGN.md's pinned bottom fold indicator (`"▼ more — scroll…"`).
  2. Fit avatar mosaic width dynamically to `min(24, inspector_inner_width)` so it never clips horizontally at `80×24`.
  3. Move the 4 global independent Buddy buttons out of the item-scoped Inspector into a single compact header/command-palette/Personas-mode `"Buddy ▾"` entry (reclaiming 4–5 rows on every mode).
  4. Render search metadata in a dedicated muted sub-line beneath `"Conversations (N)"` formatted as human relative time (`"Filtered · 3 matches"`), never overwriting the header.

---

#### `RP-15` — Character Editor Stacks 7 Subsystems in Nested `VerticalScroll`s With 40 Blank Lines of Empty Thumbnail Boxes, Trapping Attachments Below the Fold
- **Severity:** `P1` · **Prior-Art Status:** `NEW` · **Evidence:** `Verified in code` + `Verified live/headless`
- **Evidence:**
  - `PersonasCharacterEditorWidget` (`personas_character_editor_widget.py`, 2,025 lines, 87 KB) stacks 7 subsystems vertically inside `#personas-char-editor-body`: (1) LLM generation toolbar *above* `Name`, (2) Core fields with inline `Generate` beside every field, (3) `PersonasCharacterTTSWidget` (immediate DB write mid-form!), (4) `Advanced ▸`, (5) Avatar + `#personas-char-editor-avatar-thumb`, (6) always-expanded legacy Expressions (`thinking`/`speaking`/`error`), and (7) `Living portrait` collapsible.
  - `#personas-char-editor-avatar-thumb` and all 3 `.personas-char-editor-expr-thumb` containers (`lines 218-222, 312-316`) hardcode `height: 10; max-height: 10;` even when empty—creating **40 blank vertical rows** inside the scroll body for every character without custom art!
  - `PersonasCharacterEditorWidget` (`height: 100%`) sits inside `VerticalScroll#personas-detail-stack` *above* `#personas-character-attachments` (Dictionaries + World Books, `personas_screen.py:1292-1302`), trapping attachments below the fold behind nested scrollbars.
  - Alternate greetings (`lines 563-594, 1857-1918`): `#personas-char-editor-greeting-edit` is excluded from dirty checks, so arrowing across rows silently overwrites uncommitted edits, and `Update`/`Delete`/`Move up`/`Move down` stay enabled with no selection and silently no-op.
- **User Impact:** Editing a basic character feels like scrolling through a sprawling cockpit; empty art boxes create mysterious voids; attached Lorebooks and Dictionaries vanish below the nested scroll.
- **Root Cause:** Successive features (LLM generation, TTS, Expressions, Visual Identity, Living Portrait) were appended vertically to one monolithic `VerticalScroll` without progressive disclosure tabs.
- **Concrete Recommendation:** Refactor `PersonasCharacterEditorWidget` into a `TabbedContent` with 4 clean tabs (preserving pinned `Save` / `Cancel` at bottom):
  - **Basics:** Name, First message, Description, Avatar (collapse empty thumb containers to `display: none` / `height: auto`), and one compact `AI Draft…` action.
  - **Prompt & Lore:** System prompt, Personality, Scenario, Example dialogue (`RP-10`), Post-history instructions, Alternate greetings, Creator notes, **Composed Prompt & Macro Preview**, plus inline **World Books** and **Dictionaries** (eliminating the outer nested scroll!).
  - **Voice:** `PersonasCharacterTTSWidget` (clearly labeled `"Voice changes apply immediately"`).
  - **Visuals & Portrait:** Visual Identity / Reactions + Living Portrait Performance.

---

#### `RP-16` — Living Portrait Studios: Off-Screen Modal Footers (`y=66..69`), Inverted Flow, Mouse-Only Coords With Mid-Keystroke Wipe, 1px Unclamped Pan, and 5 Visual Persistence Models
- **Severity:** `P1` · **Prior-Art Status:** `NEW` · **Evidence:** `Verified live/headless` + `Verified in code`
- **Evidence:**
  - **Off-screen modal footers (`Verified live/headless`):**
    - `PortraitRegionEditor`: `Save regions` and `Cancel` sit inside the scroll body at `y=69` (`72×24`), `y=67` (`80×24`, `100×30`), and **`y=66` even at `120×40`** (completely off-screen at every tested viewport!).
    - `PortraitCompositionReview`: `Close` sits off-screen at `72×24` (`y=26`), `80×24` (`y=26`), and `100×30` (`y=33`).
  - **Inverted workflow & free-text key in `PortraitPerformanceEditor` (`portrait_performance_editor.py:73-186`):** Forces typing raw expression keys (`"idle"`, `"custom:happy"`) into an `Input` instead of a `Select` of saved expressions; places `Generate components (3)…`, `Retry component (1)…`, and `Play speech sample…` **below** the final `Apply performance` publication button; exposes raw DB `character_id` (`portrait_composition_generation.py:196`) and raw error tokens (`portrait_performance.py:549-551`); leaves all 9 gated buttons without disabled-reason tooltips.
  - **Hostile `PortraitRegionEditor` interaction (`portrait_region_editor.py:190-370`):** Two-corner click selection is **mouse-only** (no keyboard reticle or arrow-key nudge on the 13-line mosaic); clearing a numeric input to type a new coordinate fires `_coordinates_changed` with **zero debounce**, catches `ValueError`, and calls `self._rectangles.pop(role, None)` (`line 339`)—instantly wiping the box and spawning a PIL render per keystroke; wraps each of the 4 numeric inputs in its own `VerticalScroll(classes="region-field")` inside an outer `VerticalScroll`; shows one generic validation blob (`lines 280-292`) without naming which region failed; inherits `SafeModalDismissMixin` without declaring `SAFE_MODAL_CONTENT`.
  - **`PortraitCompositionReview` bugs (`portrait_composition_review.py:151-157, 223-240, 337-342`):** Copy claims `"Arrow keys or h/j/k/l pan while the image is focused"`, but screen-level bindings never check `self.focused is canvas`; pan moves **1 source pixel per keypress** with **unclamped upper bounds** (overshooting right makes subsequent left presses visibly dead); `Pan X`/`Pan Y` stay enabled in `overview` mode.
  - **Five overlapping visual concepts & verb mismatch:** Card Avatar (form Save) vs. Legacy Expressions (immediate DB write, except `Import set…` half-staged) vs. Visual Identity Pack (`Save`, miscalled `"Apply reaction artwork"` in `portrait_performance.py:102`) vs. Living Portrait (`Apply performance`, unguarded) vs. Portrait Regions (`Save regions`).
- **User Impact:** Even power authors on `120×40` cannot see `Save regions`/`Cancel` without deep scrolling; keyboard-only authors cannot practically define face regions; typing coordinates erases boxes live; panning across a 180px eye crop takes 180 keypresses.
- **Root Cause:** Complex visual-authoring studios were assembled with linear forms inside single scroll containers without docked modal footers, debounced editing, or keyboard spatial controls.
- **Concrete Recommendation:**
  1. Dock modal action rows (`Save regions`/`Cancel`, `Close`) outside the `VerticalScroll` using canonical `.dialog-buttons` so they stay pinned at every viewport (`72×24`–`220×50`).
  2. In `PortraitPerformanceEditor`: switch expression key to a `Select` of saved expressions; reorder steps linearly (**1. Expression & Regions → 2. Generate / Import → 3. Preview & Speech Sample → 4. Review & Apply**); align verb copy (`Save` vs `Apply`); add tooltips to all 9 gated buttons; replace `character_id` with character name.
  3. In `PortraitRegionEditor`: debounce coordinate inputs (`200ms`) and retain last valid box during partial edits; replace per-field `VerticalScroll` with `Vertical`; show per-region status pills (`L ✓ · R ✓ · M missing`) and specific error messages; add keyboard nudge keys (`arrows` = ±1px, `Shift+arrows` = ±10px, `Tab` cycles corner/box).
  4. In `PortraitCompositionReview`: guard `action_pan` on `self.focused is canvas`, add 10px fast-pan (`Shift+arrows`/`H/J/K/L`), clamp `self._pan` to actual `max_x`/`max_y`, disable `Pan X`/`Pan Y` in `overview` mode, and humanize `"blink_rest"` → `"Blink rest"`.

---

#### `RP-17` — Persona JSON Export Is a One-Way Dead End & `.tldw-persona-vpack` Has Opposite Meanings by Entry Point
- **Severity:** `P1` · **Prior-Art Status:** `NEW` · **Evidence:** `Verified in code` + `Verified live/headless`
- **Evidence:**
  - **Broken Persona JSON round-trip:** Inspector (`Export JSON`) and Marks bar (`Export…`) export Personas to `.json` (`personas_screen.py:14866-14874, 15008-15016`), **yet `roleplay_import_sniff.py:64, 79` only defines `TEXT_KINDS = ("character", "lore", "dictionary")`**. Re-importing a Persona's own exported `.json` via `Import…` opens `"Import as:"` offering only `Character card`, `Lore book`, or `Chat dictionary`!
  - **Split-personality `.tldw-persona-vpack`:**
    - Top-level `Import…` (`roleplay_import_sniff.py:73`, `personas_screen.py:14062-14073`) sniffs `.tldw-persona-vpack` as `"buddy"` and launches **`review_buddy_character` (converting it into a Character card)**—and rejects it in Server mode with `"Server characters are read-only here."`
    - Inside Persona Editor (`personas_screen.py:10607-10626`), importing the exact same `.tldw-persona-vpack` installs it as a **Persona Visual Pack** on the Persona.
- **User Impact:** Users who back up a Persona via `Export JSON` discover they cannot re-import it as a Persona; users importing a `.tldw-persona-vpack` through the prominent `Import…` button unexpectedly get a Buddy-to-Character conversion wizard instead of a Persona visual pack.
- **Root Cause:** `roleplay_import_sniff.py` omitted `"persona"` from text-import classification and hardcoded `.tldw-persona-vpack` exclusively to Buddy→Character conversion.
- **Concrete Recommendation:** Add `"persona"` detection and import support to `roleplay_import_sniff.py` and `RoleplayChoiceModal` (round-tripping exported Persona JSON cleanly). When top-level `Import…` receives a `.tldw-persona-vpack`, present a 2-choice `RoleplayChoiceModal`: **Install as Persona / Buddy Visual Pack** vs. **Convert to Character Card**.

---

#### `RP-18` — Unlabeled 8-Control Dictionary Entry Row, Split-Commit `Enabled` Switch Paradox, and Silent Empty Lore Add/Update
- **Severity:** `P1` · **Prior-Art Status:** `NEW` · **Evidence:** `Verified in code`
- **Evidence:**
  - **8 unlabeled controls in 1 row (`personas_dictionary_detail.py:209-244`):** Packs `Pattern` Input, `Regex` Switch, `Probability %` (`value="100"`), `Group` Input, `Max repl.` (`value="1"`), `Enabled` Switch, `Case-sensitive` Switch, and `Priority` (`value="0"`) into one `Horizontal`. Pre-filled default values hide the placeholders on 3 inputs (rendering bare `100`, `1`, `0`), all 3 `Switch`es have **zero visible labels** (hover-tooltip only!), and `#personas-dict-entry-replacement` / `#personas-dict-description` `TextArea`s have neither labels nor placeholders.
  - **Lore form gaps (`personas_lore_detail.py:142-216, 451-458, 605, 623`):** `#personas-lore-entry-enabled` lacks a visible label (unlike its sibling switches); pre-filled `Priority` (`0`, silently clamped to `0..100` with no warning), `Scan depth` (`3`), and `Token budget` (`500`) hide their placeholders; clicking `Add` or `Update` with empty keys or content **silently does nothing** (zero inline error); `Selective=ON` with empty `Secondary keys` silently behaves as non-selective; invalid numeric settings silently reset to defaults on Save without telling the user.
  - **Split-commit `Enabled` switch paradox:** In Dictionary Settings (`personas_dictionary_detail.py:287-288`), flipping `Enabled` is a deferred draft requiring `Save settings`. In Lore Settings (`personas_lore_detail.py:219-220, 690-698`), flipping `Enabled` **commits immediately to SQLite**, right next to `Recursive scanning` and `Token budget` which require `Save settings`!
  - **Zero confirmation on entry Delete & no Cancel/Discard** in either Settings tab; `Save settings` uses `console-action-secondary` instead of primary, and entry `Delete` uses `console-action-secondary` instead of `personas-destructive`; Dictionary settings Save lacks an in-flight lock and `is_current()` stale-selection check (`persona_save_completion.py:127-161`).
- **User Impact:** Keyboard users literally cannot tell what three adjacent unlabeled switches or three bare numbers (`100`, `1`, `0`) do; Lore authors assume `Add` is broken when it silently ignores missing fields; authors get burned by opposite commit timing on identical `Enabled` switches.
- **Root Cause:** Compact inline forms relied on placeholders and mouse tooltips instead of visible labels, and Dictionary/Lore detail widgets evolved independently with divergent commit semantics.
- **Concrete Recommendation:**
  1. Split the 8-control Dictionary entry row into 3 cleanly labeled rows (`Pattern` + `Replacement`; `Enabled / Regex / Case-sensitive` labeled switches; `Priority / Probability % / Max replacements / Group` with units and bounds), and add visible labels to every Lore input, switch, and `TextArea`.
  2. Unify commit timing: either make `Enabled` a top-bar instant toggle in *both* modes (matching list `Space`) or deferred inside Settings in *both* modes; promote `Save settings` to `console-action-primary`, add `Discard`, add `personas-destructive` + undo/confirm to entry Delete, and surface inline errors on empty Lore Add/Update or invalid numeric bounds.
  3. Port Lore's guarded worker + `is_current()` + `move_cursor=False` pattern to Dictionary Settings Save.

---

#### `RP-19` — 2-Line List Metadata Scents Fail WCAG AA on 3/4 Themes & Focused `TextArea` Border Fails 3.0:1 on `textual-dark`
- **Severity:** `P1` · **Prior-Art Status:** `NEW` · **Evidence:** `Verified live/headless`
- **Evidence:**
  - Live compositor RGB sampling at `220×50` (where 2-line scents activate) and `120×40`:
    - **List 2-line muted scent (unfocused):** `paper_light` `#6d6d6d/#e0e0e0` = **`3.92:1`** (`< 4.5:1` AA FAIL).
    - **List 2-line muted scent (cursor focused):**
      - `textual-light`: `#3f494f/#97acbb` = **`3.92:1`** (`FAIL`)
      - `paper_light`: `#4d4b49/#b8b2ad` = **`4.14:1`** (`FAIL`)
      - `high_contrast_yellow_black`: `#bcbcbc/#656565` = **`3.07:1`** (`FAIL` — fails even in High Contrast mode!)
    - **Focused `TextArea` border:** `textual-dark` `#0178d4/#194466` = **`2.25:1`** (`< 3.0:1` UI boundary FAIL).
- **User Impact:** Secondary metadata (tags, descriptions, timestamps) becomes hard to read on light themes and—ironically—drops to `3.07:1` right when the user moves the cursor onto the row in `high_contrast_yellow_black`; focused `TextArea` edges lose boundary clarity on the default dark theme.
- **Root Cause:** Textual applies `dim` blending to the secondary line over `$ds-focus-bg` (where muted ink falls under 4.5:1), and `TextArea:focus` still uses raw `$primary` (`#0178d4`) instead of `$ds-active-fg` (tracked debt from `DESIGN.md:284-287`).
- **Concrete Recommendation:** Inside `.roleplay-items-list:focus > .option-list--option-highlighted`, render the scent line at full `$ds-focus-fg` (differentiating it by `italic` or non-bold weight rather than `dim`, which survives `$ds-focus-bg` at ≥ 4.85:1 on all 4 themes including `high_contrast_yellow_black`), darken muted text slightly on `paper_light` `$surface`, and switch `TextArea:focus` border to `$ds-active-fg` (`6.26:1` on `textual-dark`).

---

#### `RP-20` — Buddy & Petdex Modal Sprawl: Raw 10-Line JSON Atlas Editing, 3-Layer Modal Stacks, Scroll-Trapped Status, Plain-Text `Assistant:` Transcript & Unconditional Warnings Checkbox
- **Severity:** `P1` · **Prior-Art Status:** `STILL_OPEN` (residual `CB-6` speech-off chrome + `NEW` Petdex/Buddy defects) · **Evidence:** `Verified in code` + `Verified live/headless`
- **Evidence:**
  - **`PetdexImportReviewDialog` (`petdex_import_review.py:82-141, 197-202`):** Exposes a raw 10-line JSON `TextArea` (`"Source states — editable JSON array"`, `'Each row needs {"name":"idle","row":0,"frames":4,"duration_ms":1000,"loop":true}...'`); `Apply state list` overflows off-screen at `72×24`/`80×24` (`y=27`) and collides with the footer at `100×30` (`y=25`); `#petdex-status` sits *inside* `#petdex-scroll` so top/bottom errors scroll out of view; `Choose package…` never populates `#petdex-source`; editing silently disables `Use draft` with no guidance.
  - **3-layer modal stacks:** `PersonasScreen` → `BuddyManagementModal` → `PetdexImportReviewDialog` → `EnhancedFileOpen` (3 modals deep), plus `BuddyWorkspaceModal` → `BuddyConversationModal` (2 deep).
  - **`BuddyManagementModal` (`buddy_management_modal.py:96, 305-314, 377-389, 533-535`):** No file picker for native pack import (must type raw path); touching `#buddy-artwork` silently wipes staged Petdex review; writes normal progress (`"Applying settings… Keep this dialog open."`) to red `#buddy-form-error` (`color: $error`); swallows review exception details; omits tooltips on disabled `Create character` and pager buttons.
  - **`BuddyConversationModal` & `BuddySpeechControls` (`buddy_conversation_modal.py:30-58, 243-262`, `buddy_speech_controls.py:60-102`):** Renders transcript as plain `Static` (`"Assistant: ..."` stripping Markdown and the Persona/Character's name—contradicting ADR-346—and silently truncating at 60 messages/64k chars); **no `Ctrl+Enter` Send binding** (must Tab past `BuddySpeechControls` & `Dictate`); renders errors in muted `#buddy-reply-notice`; `BuddySpeechControls` permanently prints `"Buddy speech is off"` even when speech is disabled (**`STILL_OPEN` residual from `CB-6`**), and `"Confirm speech"` never explains what is being consented to.
  - **`BuddyCharacterReviewDialog` (`buddy_character_review.py:93, 157, 170-173, 222-234, 424`):** Always shows `"I reviewed the conversion warnings above"` even when `warnings` is empty; displays raw 64-char SHA-256 and unlabeled mapping inputs; editing silently disables `Create character` without prompting `"Click Prepare preview again"`; leaks `"Private-file cleanup is pending."`.
- **User Impact:** Importing a Petdex pet forces non-developers to hand-edit JSON spritesheet metadata while status messages scroll out of sight; chatting with a Buddy loses speaker identity and keyboard Send speed.
- **Root Cause:** Power-user debugging controls (raw JSON state arrays, SHA-256 hashes) were placed directly on the primary modal path instead of behind advanced disclosures, and 5 modals evolved separate conventions.
- **Concrete Recommendation:** Collapse raw JSON state editing in `PetdexImportReviewDialog` into a `"Custom spritesheet layout (Advanced)"` collapsible (or structured table), pin `#petdex-status` and `Apply state list` outside `#petdex-scroll`, add a file picker to `BuddyManagementModal`, add `Ctrl+Enter` Send + Markdown/speaker-name rendering to `BuddyConversationModal`, hide `"Buddy speech is off"` when speech is off, and hide the warnings checkbox in `BuddyCharacterReviewDialog` when `warnings` is empty.

---

#### `RP-21` — Four Nested Save/Cancel Boundaries (Three `"Save"` Buttons) & Two Competing Visual Packs Inside `PersonaProfileEditorWidget`, Plus Workspace Defaults Fragmented Across 4 Surfaces
- **Severity:** `P1` · **Prior-Art Status:** `NEW` · **Evidence:** `Verified in code`
- **Evidence:**
  - Inside one scrolling `PersonaProfileEditorWidget` (`persona_profile_editor_widget.py:133-170`), users hit **4 independent Save/Cancel boundaries**—including **three buttons literally labeled `"Save"`**:
    1. Main Persona form (`#personas-editor-save` `"Save"` / `"Cancel"`).
    2. `PersonasVisualIdentityPackWidget` (`#personas-visual-identity-save` `"Save"` / `"Cancel"` — with `Generate`/`Generate All` permanently disabled for Personas with zero tooltip!).
    3. `PersonasPersonaVisualPackWidget` (`#personas-persona-visual-save` `"Save Pack"` / `"Cancel Draft"` — blocks main Save if dirty; packs an **11-button 3×4 grid** mixing state asset editing, `Manage Buddy…`, `Petdex…`, and unrelated `"From Buddy archive…"` character creation; shows `"Ready — N assets • incomplete"` without naming which required states are missing!).
    4. `PersonasPolicyRulesEditor` (`#personas-policy-save` `"Save"` — actually commits immediately, `RP-06`, has zero CSS styling, unbounded `ListView`, and borrows Settings-only `.settings-input-label`).
  - **Workspace Defaults fragmented across 4 inconsistent UIs:** `WorkspaceCreateModal` (Persona + memory, no permission profile), `WorkspacePersonaDefaultModal` (silently preserves hidden `tool_policy_profile_id`, re-forces `confirm_read_write` validation error on already-`read_write` workspaces at `workspace_persona_default.py:238-241, 280-284`, mixes `"Create a workspace Agent"` with `"Default Persona"`), `SettingsScreen` (`settings_screen.py:22015-22185` — raw `"read_write"` / `"persona_deleted"`), and `BuddyManagementModal` (changes default Persona with zero visibility into memory mode or policy profile).
- **User Impact:** Persona authors cannot tell which `"Save"` button saves what, why two consecutive visual-pack editors exist, or why Workspace Defaults look completely different in 4 places.
- **Root Cause:** Each ADR (`074`, `139`, `146`, `325`) mounted its controls inside `PersonaProfileEditorWidget` and its own nearest modal without consolidating around one Persona & Workspace IA.
- **Concrete Recommendation:** Split `PersonaProfileEditorWidget` into focused sub-tabs (**Profile**, **Tool Policy**, **Visuals**—clearly labeling `"Chat Reactions"` vs `"Buddy Animations"` and moving `"From Buddy archive…"` + Buddy management out of individual Persona editing), remove dead `Generate` buttons in Persona mode, name missing required states on `"incomplete"` packs, fix `WorkspacePersonaDefaultModal` to pre-check `confirm_read_write` for existing `read_write` workspaces and expose `tool_policy_profile_id` consistently.

---

#### `RP-22` — Systemic F-037 Disabled-Reason & ADR-299 Footer-Hint Non-Compliance
- **Severity:** `P1` · **Prior-Art Status:** `STILL_OPEN` (residual `CB-3` generic Buddy tooltips + `NEW` Server/Studio/Footer violations) · **Evidence:** `Verified live/headless` + `Verified in code`
- **Evidence:**
  - **Server Characters silently disabling toolbar (`Verified live/headless`, `personas_screen.py:3200-3204, 7670-7694`):** In Server Characters mode, `#personas-library-new` (`+ New`) and `#personas-library-tag` (`Tag`) are disabled while keeping their *enabled* tooltips (`"Create something new..."`, `"Filter characters by tag."`), and `Ctrl+N` silently no-ops—stranding `new_chooser_options()` (`roleplay_list_window_state.py:917-986`), which was explicitly written to let users create Personas/Lore/Dictionaries in Server mode! Meanwhile `#personas-export-actor-pack` for a Server Character says `"Save a local copy first"` (`personas_screen.py:4845-4854`) even though Server Characters have no `"Save Local Copy"` button.
  - **Widespread F-037 disabled-reason omissions (`Verified in code`):**
    - `PortraitPerformanceEditor`: all **9** gated buttons have zero disabled tooltips.
    - `PersonasInspectorPane`: `Show/Close/Disable Buddy` reuse `"Controls the current independent Buddy."` even when disabled (`lines 1153-1161`).
    - `PersonaProfileCardWidget` (`Edit`), `PersonasVisualIdentityPackWidget` (`Generate`/`Generate All` on Persona), `PersonasPersonaVisualPackWidget` (9/11 buttons), `PersonasCharacterTTSWidget` (4 buttons), `WorkspacePersonaPicker` (`Persona memory`), `PersonasLoreDetailWidget` (`Secondary keys`), `PersonasDictionaryTryItWidget` & `PersonasLoreTryItWidget` (`Run preview` disabled with enabled tooltip), and all 5 Buddy/Petdex modals.
  - **ADR-299 Footer-Hint violations (`Verified live/headless`, `personas_screen.py:16800-16853`):**
    - `m mark` is bound on `RoleplayItemList` (`roleplay_item_list.py:70`) but **never advertised** anywhere in the footer.
    - `ctrl+s save` is broken in Dictionary & Lore modes (violates 2026-10-03 ADR-299 ruling).
    - `s sort` and `space toggle` are advertised screen-wide even when focus is outside `RoleplayItemList` where neither works; `c/p/d/l` and `[ ]` are both advertised simultaneously and stay registered while editing.
    - At `80×24`, footer truncates to `ctrl+n new | ctrl+f search | F1 · F6 · Ctrl+P · Ctrl+Q` (dropping `c/p/d/l`, `space toggle`, and even **`esc back` while editing**!).
- **User Impact:** Disabled buttons look mysteriously broken (especially in Server mode and Living Portrait), and keyboard users cannot rely on the footer to discover working shortcuts (`m`, `esc back`, `space`).
- **Root Cause:** Disabled tooltips and footer context flags were maintained ad-hoc per widget rather than enforced from state predicates.
- **Concrete Recommendation:** Re-enable `+ New` / `Ctrl+N` in Server Characters mode so `new_chooser_options()` works as designed (with disabled Character items showing `SERVER_CHARACTERS_READ_ONLY`); add explicit disabled-reason tooltips across every gated button listed above; scope footer hints strictly to focus context (advertise `m mark`, `s sort`, `space toggle` when `RoleplayItemList` is focused; shorten `ctrl+enter Send to Console draft` → `ctrl+enter to Console`; prioritize `ctrl+s save | esc back` ahead of `ctrl+n`/`ctrl+f` at `80×24` while editing).

---

#### `RP-23` — Modal Safety & Picker Defects: Missing `Escape` / `SafeModalDismissMixin` and Blind TTS Portability Dialogs
- **Severity:** `P1` · **Prior-Art Status:** `NEW` · **Evidence:** `Verified in code`
- **Evidence:**
  - **Keyboard-trapping pickers (no `Escape` binding AND no `SafeModalDismissMixin`):**
    - `ConversationAttachPicker` (`conversation_attach_picker.py:24-121`)
    - `DictionaryAttachPicker` (`dictionary_attach_picker.py:25-39` — also misnamed: it picks a *conversation* to attach a dictionary to, duplicating `ConversationAttachPicker`!)
    - `PersonaVisualCustomStateDialog` (`personas_persona_visual_pack_widget.py:94-162` — no `Escape`, no `SafeModalDismissMixin`, no inline validation error, raw `"Live variant"` / `"MCP runtime"` / `"Pack private"` dropdown labels).
  - **Shared picker ergonomics (`world_book_picker.py`, `dictionary_picker.py`, `dictionary_attach_picker.py`, `conversation_attach_picker.py`):** Stack `Attach` and `Cancel` vertically (both `console-action-secondary`), ignore `ListView.Selected` (`Enter` does not attach!), keep `Attach` enabled when `index is None` (silently returning `None`), and show an empty box with no empty-state text when 0 items are eligible.
  - **Other `SafeModalDismissMixin` omissions:** `TagFilterPicker`, `RoleplayDraftNavigationDialog`, `RoleplayDraftRecoveryDialog`, `CharacterTTSProfileCollisionDialog`, `CharacterTTSExistingAssignmentDialog`.
  - **Blind TTS Portability Dialogs (`character_tts_portability_dialogs.py:68-173`):** Neither dialog displays the profile's name, provider, model, voice, or diff between existing and imported profiles—forcing a blind `"Reuse"` vs `"Create copy"` or `"Apply voice"` vs `"Keep current"` decision; hardcoded `width: 70` (clips on `<70` cols); `CharacterTTSExistingAssignmentDialog`'s `escape` dismisses `None` instead of `bool` (`False`).
- **User Impact:** Pressing `Esc` does nothing inside conversation/dictionary attach pickers; pressing `Enter` on a picked item fails to attach; TTS import dialogs ask users to resolve collisions without showing what is colliding.
- **Root Cause:** Older picker and portability dialogs predate or bypassed the canonical `SafeModalDismissMixin` + `Horizontal.dialog-buttons` contract (`component-patterns.md:355-407`).
- **Concrete Recommendation:** Consolidate `DictionaryAttachPicker` into `ConversationAttachPicker`, add `SafeModalDismissMixin` + `escape` binding to all 8 modals above, give all attach pickers a `Horizontal.dialog-buttons` bar (`Attach [primary]` / `Cancel`), `ListView.Selected` Enter-to-attach, disabled `Attach` when unselected, and empty-state guidance. Enrich both TTS portability dialogs with a 3-line summary (`Name · Provider / Model / Voice` for Current vs. Imported) and `max-width: 90%`.

---

### P2 — Medium Findings

#### `RP-24` — Items List Discoverability & Fitts's Law Hazards
- **Severity:** `P2` · **Prior-Art Status:** `BY_DESIGN_CHALLENGE` · **Evidence:** `Verified live/headless` + `Verified in code`
- **Evidence:**
  - Unloaded, unmarked rows render a blank 3-space gutter (`roleplay_list_window_state.py:543-562`) with zero `☐` affordance. Mouse marking requires hitting **exact column `x=1`** (`gutter_mark_columns() == [1]`)—1 cell left (`x=0`) or right (`x>=2`) loads the row immediately (`Verified live/headless`). Hovering an already-marked row still says `"Click to mark"` (`roleplay_item_list.py:584`).
  - At `120×40`, `#personas-library-marks-clear` (`"Clear esc"`) has `display=False` (`Verified live/headless`), leaving zero visible hint of how to clear marks.
  - 2-line density requires `inner_width >= 40 and kind_total <= 40` (`roleplay_list_window_state.py:429-431`)—adding a 41st character abruptly collapses all rows to 1-line with no toggle or notice.
  - When `RoleplayItemList` loses focus, `.option-list--option-highlighted` turns `background: transparent` (`_roleplay.tcss:178-182`), erasing visual cursor position; active Tag filter does not visually highlight the `Tag` button; `Space` silently no-ops on Characters/Personas.
- **User Impact:** Marking rows is undiscoverable by keyboard (`m` unadvertised) and error-prone by mouse (1-cell target); power users crossing 40 characters suddenly lose all list scents.
- **Root Cause:** Strict anti-clutter gutter minimalism and fixed density thresholds traded away signifiers and Fitts's Law margin.
- **Concrete Recommendation:** Show a subtle dim `☐`/`[ ]` gutter mark on hover (or when ≥1 row is marked) with a 3-cell hit zone (`x=0..2`), flip hover tooltip to `"Click to unmark"` on marked rows, keep a compact `×` / `Clear` button visible in the Marks bar at `100–120` cols, add a subtle active state class on `Tag` when filtered, and expose a `Density: Auto / Compact / 2-line` toggle (or raise the auto threshold with user override).

---

#### `RP-25` — Preview `"Send to Console draft"` Misleading Tooltip, Stale Persona Drafts, and Hardcoded `"User"`
- **Severity:** `P2` · **Prior-Art Status:** `NEW` · **Evidence:** `Verified in code` + `Verified live/headless`
- **Evidence:**
  - `#personas-preview-open-console` (`personas_preview_pane.py:161-165`) is labeled `"Send to Console draft"` while its tooltip claims **`"Move this preview conversation into a Console session."`** In reality (`personas_preview_controller.py:551-565`), it copies a **6,000-char truncated plain-text block** (`title="Personas preview conversation"`, even for Characters!) into Console's composer draft without moving the preview, preserving unsaved card edits, or disclosing the 6,000-char cap.
  - `system_prompt()` (`personas_preview_controller.py:476-504`) reads live unsaved editor text for Characters, **but ignores live Persona editor edits** (reading only the saved DB record and falling back to `"Stay in character."` for new Personas).
  - Hardcodes `user_name="User"` (`lines 97, 181`) ignoring ADR-046 `[chat_defaults].user_display_name`, leaks raw config keys (`fallback_provider`) in status (`lines 770, 866`), uses lowercase `"character"` vs `"User"` (`lines 39-40`), and its italic regex `_ACTION_SPAN` (`line 386`) mangles `**bold**` Markdown.
- **User Impact:** Users expecting `"Open in Console"` to promote their test chat into a live Character session get a truncated plain-text snippet; Persona authors testing edits in Preview silently test stale saved prompts.
- **Root Cause:** Preview promotion was implemented via generic composer-draft staging rather than session creation, and Persona live-draft wiring was omitted.
- **Concrete Recommendation:** Align tooltip & label honestly (`"Copy preview to Console draft (up to 6,000 chars; keeps preview open)"` — or add a real `"Promote to live Character chat"` action), read live unsaved `PersonaProfileEditorWidget` values in `system_prompt()`, honor `[chat_defaults].user_display_name`, and map `fallback_provider` through `_provider_label()`.

---

#### `RP-26` — Try-It Tests Saved State Only Without Warning, Lore Hides Disabled-Book Status, `Position` Labels Contradict Runtime, and Output Lacks Headers / Jump
- **Severity:** `P2` · **Prior-Art Status:** `NEW` · **Evidence:** `Verified in code` + `Verified live/headless`
- **Evidence:**
  - Both Dictionary Try-It (`personas_screen.py:6609-6622`) and Lore Try-It (`personas_screen.py:7040`) evaluate **saved DB state only** without warning when Settings or Entry fields are dirty.
  - Running Lore Try-It on a disabled book (`world_info_processor.py:167-168`) outputs `"No entries fired - nothing was injected."` / `"0 fired · 0 near-miss · 0/0 tokens"`—giving **zero clue** that the book itself is disabled!
  - Lore `POSITIONS` (`personas_lore_detail.py:26-31`) labels `"Before character"` / `"After character"` imply placement around the character system prompt, whereas `world_info_resolver.py:255-265` and `console_runtime.py:704-711` wrap **only the current user message** (`at_start → before_char → message_text → after_char → at_end`).
  - Try-It outputs (`personas_dictionary_tryit.py:116-121`, `personas_lore_tryit.py:95-97`) lack `"Before:"` / `"After:"` and `"Fired"` / `"Near-misses"` headers, lack click-to-jump to the entry row (despite carrying `entry_id`), and Lore Try-It includes a permanently disabled `"Include recent turns (soon)"` roadmap stub (`personas_lore_tryit.py:75-84`).
- **User Impact:** Authors tweak a setting or entry, run Try-It, see no change, and assume their regex/trigger is broken—or debug a disabled Lore book for minutes wondering why zero entries fire.
- **Root Cause:** Try-It reads persisted snapshots directly and never propagates book-enabled state or dirty badges into preview copy.
- **Concrete Recommendation:** Show an inline badge when Settings/Entry edits are unsaved (`"Previewing last saved state — Save to include edits"` or evaluate the live draft); in Lore Try-It, explicitly display `"Book is currently disabled (showing entries as if enabled)"` or warn `"This lore book is disabled — enable it to inject"`; rename `Position` labels to match actual runtime placement (or route `before_char`/`after_char` into the system prompt); add section headers and click-to-jump on matched/near-miss entries; remove the `"Include recent turns (soon)"` stub.

---

#### `RP-27` — Cross-Mode Parity Gaps & Blank Center Voids
- **Severity:** `P2` · **Prior-Art Status:** `NEW` · **Evidence:** `Verified live/headless` + `Verified in code`
- **Evidence:**
  - **Blank center void on mode switch (`personas_screen.py:4609-4621, 16329-16337`):** Only `characters` shows `#personas-characters-empty` (`"Pick a character from the list to see it here."`). Switching to `personas`, `dictionaries`, or `lore` leaves the entire center pane blank!
  - **Persona Inspector & Card parity gaps:** `PersonaProfileCardWidget` (`lines 57-61`) renders only `Name`, `Description`, `System prompt`—hiding `Personality traits`, `Mode`, `Enabled` (`is_active`), and visual pack status (plus no empty state). Inspector hides `Duplicate` (`personas_inspector_pane.py:57`) and `Conversations` (`line 999`) for Personas even though ADR-346 enables Persona sessions via `"Chat now"`.
  - **Dictionary & Lore list/inspector gaps:** No `Sort` and no `Tag` filter (`TOOLBAR_CONTROLS`, `roleplay_frame_state.py:449-454`); Inspector shows `"Readiness / Console chat is for characters and personas."` (`personas_inspector_pane.py:1018-1019`) and false `"Validation: OK"` (`line 986`) even on Dictionaries with active regex errors, while hiding whether the book/dictionary is attached to any conversation (`"Attachments"` tab is last).
- **User Impact:** Switching between the 4 modes feels like visiting 4 different apps bolted into one frame; Persona authors cannot duplicate a persona or inspect its past chats; Dictionary/Lore authors cannot tell from the Inspector if a rule set is valid or active.
- **Root Cause:** Incremental feature slices delivered features for Characters first without bringing Personas, Dictionaries, and Lore to baseline parity.
- **Concrete Recommendation:** Add concise mode-specific empty-state cards for Personas, Dictionaries, and Lore; display `Mode`, `Enabled`, `Personality`, and `Policy summary` on `PersonaProfileCardWidget`; add `Duplicate` and `Conversations` parity for Personas; show real attachment count (`Attached to N chats`) and real validation count (replacing inapplicable `"Console chat is for characters and personas"` and false `"Validation: OK"`) in Dictionary/Lore Inspector; add `Sort` (`Name` / `Modified`) to Dictionaries and Lore.

---

#### `RP-28` — 4× Stacked Mode Repetition, Narrow→Wide Handle Resize Bug, Inert B7 `.roleplay-shell`, and ADR-212 5-Cell Grip Tension
- **Severity:** `P2` · **Prior-Art Status:** `BY_DESIGN_CHALLENGE` (ADR-212) · **Evidence:** `Verified in code` + `Verified live/headless`
- **Evidence:**
  - **4× repeated mode identity:** Header (`Roleplay  Characters › Alice`), `#personas-purpose` (`Characters — who the AI plays · 12`), `#personas-mode-strip` (`Modes: [Characters] ...`), and Library border (`╭─ Characters 12 ─╮`) repeat the active mode **4 times across 4 consecutive vertical rows**, consuming 5+ rows of chrome above a 24-row workspace.
  - **Handle resize bug (`personas_screen.py:2114-2122`):** `handle.remove_class("w-11", "w-13")` runs unconditionally on resize and sets `min_width = max_width = None` when leaving `narrow`, permanently stripping wide handle geometry after the first resize.
  - **Half-migrated B7:** `.roleplay-shell` in `_roleplay.tcss:108-151` sits inert while `PersonasScreen` still runs the legacy 3-pane `Horizontal#personas-workbench`.
  - **ADR-212 Grip Challenge:** ADR-212 mandates two 5-cell full-height vertical-letter grips (`C\nh\na\nr\na\nc\nt\ne\nr\ns`, `adaptive_pane_shell.py:249-292`). Stacked vertical single letters have high reading friction and consume **10 permanent columns (12.5% of an 80-col screen)** even when collapsed!
- **User Impact:** Vertical cell budget on `80×24` and `100×30` terminals is heavily taxed by redundant header/purpose/mode bars; resizing narrow→wide corrupts collapsed rail handles.
- **Root Cause:** B1/B2a/B2b landed inside the legacy 3-pane frame before B7 retired `#personas-purpose` and legacy rail handles.
- **Concrete Recommendation:** Complete B7 to remove `#personas-purpose` (folding the count into the mode chip, e.g. `Characters (9)`, and keeping 1-line mode help in empty state/tooltip) and fix the `handle.set_class(not narrow, ...)` resize restoration. **Amend ADR-212** so collapsed grips drop from 5-cell vertical-letter strips to 3-cell compact icon+count grips (or top-bar toggle chips) below `100` columns instead of waiting for `< 64` cols.

---

#### `RP-29` — Actor Pack Import Review, One-Picker Import Friction & 4 Unexplained Character Export Formats
- **Severity:** `P2` · **Prior-Art Status:** `NEW` · **Evidence:** `Verified in code` + `Verified live/headless`
- **Evidence:**
  - **`ActorPackImportReviewDialog` (`actor_pack_import_review.py:100-313`):** Displays `"No local UUID match"`, `"Portable UUID: …"`, raw `json.dumps()` field dumps with internal keys (`first_mes`, `mes_example`, `system_prompt` at line 269), `"Visual effects"` for expressions (`line 131`), empty `"Warnings"`/`"Changes"` sections pushing buttons down, `"Review update"` inside a dialog already titled `"Review Actor Pack"` (opening a second `ConfirmationDialog`), and post-import toast `"Actor Pack activated."` without switching to or selecting the imported actor (`personas_screen.py:5137, 5166-5169`).
  - **One-Picker `Import…` gaps (`personas_screen.py:575-616, 13902-14118`):** 91-char title overflows narrow file pickers; default `"Roleplay files"` filter excludes `.md`/`.markdown` (hiding Markdown dictionaries!); `"not_roleplay"` toast (`lines 14027-14029`) **discards `sniffed.reason`** instead of telling the user why the file was rejected.
  - **4 overlapping Character export formats:** Inspector shows `[ ] Include assigned voice profile`, `Export JSON`, `Export PNG`, `Export Actor Pack` (plus Editor's separate `Export Expression Set`) with zero guidance on what travels in each (voice checkbox applies only to JSON/PNG, not Actor Pack; expressions travel only in Actor Pack or Expression Set). Persona Actor Pack failure without portrait says generic `"Actor or portrait is unavailable. Refresh and try again."` (`personas_screen.py:4890`).
- **User Impact:** Importing an Actor Pack feels like reading a JSON diff tool; Markdown dictionary users think their `.md` files are unsupported; users export the wrong format and lose expressions or voice profiles.
- **Root Cause:** Internal schema diffs and format capabilities were exposed directly instead of summarized around creator intent.
- **Concrete Recommendation:** Replace raw `json.dumps`/UUIDs in `ActorPackImportReviewDialog` with human field labels (`Opening greeting`, `System prompt`) + collapse empty Warnings/Changes + auto-land on the imported actor like `_land_import()`. Include `.md`/`.markdown` in `_ROLEPLAY_IMPORT_SUFFIXES`, append `sniffed.reason` to rejection toasts, and collapse the 3 Inspector export buttons into one **`Export…`** `RoleplayChoiceModal` with 1-line format summaries (*"PNG card — portrait + text (+ optional voice)"*, *"JSON — text only"*, *"Actor Pack — card + expressions + portrait"*).

---

#### `RP-30` — `PersonasCharacterTTSWidget` Silent Snap-Back & Legacy `CharacterVoiceWidget` Rot
- **Severity:** `P2` · **Prior-Art Status:** `NEW` · **Evidence:** `Verified in code`
- **Evidence:**
  - `PersonasCharacterTTSWidget` (`personas_character_tts_widget.py:141, 365-402, 455-457, 560`): Selecting an unavailable or dependency-blocked profile silently calls `_restore_selected_value()` with **no explanation**; active `suggested_profile_id` hides `Preview`/`Create`/`Edit`/`Remove`/recovery buttons; status says `"Choose it from Voice Profile"` mismatching its `"Voice & Speech"` heading; default disabled text `"Save/reopen before assigning."` falsely implies reopening is needed.
  - `Widgets/TTS/character_voice_widget.py` (audiobook voice mapper): `"Preview"` (`line 532`) is a fake toast playing no audio; `"Apply to Selected"` (`line 623`) toasts `"Multi-select not yet implemented"`; clicking rows repeatedly corrupts `sample_text.text` (`lines 413-416`, recursively nesting `"{name} speaking: \"{name} speaking: ...\""`!); `"➕ Add Character"` (`line 464`) has no rename input; hardcoded 3 providers (`openai`, `elevenlabs`, `kokoro`); emoji-heavy non-token UI.
- **User Impact:** Authors choosing an unavailable voice profile watch the dropdown mysteriously jump back; audiobook voice-mapping users hit dead stubs and corrupted sample text.
- **Root Cause:** Rejection handling in `_profile_changed` skipped user feedback, and legacy `CharacterVoiceWidget` was left behind when ADR-294 built `PersonasCharacterTTSWidget`.
- **Concrete Recommendation:** Surface an inline status/toast whenever `_profile_changed` rejects an unassignable profile (`"Cannot assign '<name>': <reason>. Repair in Speech Lab."`), unify `"Voice profile"` copy, update disabled text to `"Save this character before assigning a voice."`, and either repair `CharacterVoiceWidget` (remove stubs, fix quote mutation) or migrate STTS onto ADR-294 profiles.

---

#### `RP-31` — Roleplay ↔ Console Handoff Friction
- **Severity:** `P2` · **Prior-Art Status:** `NEW` · **Evidence:** `Verified live/headless` + `Verified in code`
- **Evidence:**
  - Live `run_test()` on cold start: clicking `Send to Console draft` (from Inspector or Preview) populates `#console-command-input`, **but Console's `"Get started"` setup modal immediately covers the screen and steals focus**, hiding the draft the user just sent.
  - Clicking **`Chat now`** toasts internal staging jargon **`"Chat staged in Console."`** (`personas_screen.py:7477`).
  - `_apply_pending_character_conversation_link` (`personas_screen.py:1829-1835, 16384`) mounts `"Back to Console"` (`#personas-conversation-back-source`) ONLY inside `#personas-conversation-navigation-actions`, which stays hidden until a specific transcript is opened—so deep-linking from Console Context to browse a character's conversations shows **no `"Back to Console"` button**!
  - `_console_action_allowed()` (`personas_screen.py:7256`) checks only `not self.state.has_unsaved_changes`, ignoring dirty visual authoring or staged attachments.
- **User Impact:** Round-tripping between Roleplay and Console feels jarring: staged drafts disappear behind setup modals, deep-linked return buttons go missing, and `"Chat now"` uses confusing `"staged"` copy.
- **Root Cause:** Console's cold-start modal fires unconditionally over handoff intents, and `"Back to Console"` was scoped to the transcript view rather than the screen header/banner.
- **Concrete Recommendation:** Suppress or defer Console's cold-start modal when arriving via an explicit Roleplay draft handoff (showing an inline provider banner instead), change `"Chat now"` toast to `"Started chat with <Name>."`, mount `"← Back to Console"` in the Roleplay header/banner whenever `return_focus` is active (not only inside transcript view), and gate `Chat now` on `roleplay_has_unsaved_work()`.

---

#### `RP-32` — `NO_COLOR=1` Mode-Chip Focus/Active Ambiguity & `ascii_glyphs=True` Unicode Leaks
- **Severity:** `P2` · **Prior-Art Status:** `NEW` · **Evidence:** `Verified live/headless`
- **Evidence:**
  - Live `run_test()` with `NO_COLOR=1`: both `.personas-mode-chip.is-active` and any focused inactive `.personas-mode-chip:focus` apply identical `bold underline` styling—when focused on `Personas` while `Characters` is active, both chips look identical! `#personas-header-blocked` grayscale contrast also dips marginally below AA (`#919191/#2d2d2d` = `4.46:1`).
  - Live `run_test()` with `appearance.ascii_glyphs = true`: Header (`>`/`-`) and Library rows (`>`/`...`) degrade cleanly, **but** `#personas-purpose` still emits `—` (`U+2014`) and `·` (`U+00B7`), `#personas-preview-toggle` and card collapsibles still emit `▸` (`U+25B8`), and `MainNavigationBar` still emits `⌃`/`▾`.
- **User Impact:** Monochrome/colorblind terminal users cannot tell which Roleplay mode is currently active when tabbing across the mode strip; ASCII-only terminal users get mojibake/box glyphs in purpose and toggle rows.
- **Root Cause:** Mode chips rely solely on color to distinguish active vs focused (`bold underline` shared by both), and several Roleplay strings hardcode Unicode punctuation instead of routing through the glyph helper.
- **Concrete Recommendation:** Mark the active mode chip structurally (e.g., `[Characters]` or `• Characters` / `* Characters` in ASCII) so active and focused states never collide in `NO_COLOR=1`, bump `#personas-header-blocked` lightness slightly to clear `4.5:1` in grayscale, and route `#personas-purpose` and `#personas-preview-toggle` through the `ascii_glyphs` helper (`--`, `|`, `>`).

---

#### `RP-33` — Design-System & CSS Governance Debt Across `Persona_Widgets`
- **Severity:** `P2` · **Prior-Art Status:** `NEW` · **Evidence:** `Verified in code`
- **Evidence:**
  - **Hardcoded raw CSS named color (violates ADR-150 §2.1):** `border: round red;` in `personas_character_editor_widget.py:347` and `persona_profile_editor_widget.py:69` (mirrored in `widget_defaults_self.tcss:2213`).
  - **Readable error text using `$error` instead of `$ds-status-error-readable` (violates ADR-150 §2.1 / TASK-2230):** `workspace_persona_default.py:261`, `buddy_management_modal.py:96`, `buddy_workspace_modal.py:37`.
  - **Disabled contrast token violation (violates ADR-150 §2.5/§2.7):** `personas_inspector_pane.py:155` sets `#personas-export-include-tts:disabled { color: $text-disabled; }` (fails AA across themes), and `_agentic_terminal.tcss:905-907` retains `.is-disabled { opacity: 0.55; }`.
  - **Bespoke focus overrides deviating from §2.7:** `persona_buddy_widget.py:166-171` (`background: $accent; color: $text;` instead of auto-ink `$ds-focus-fg`), `buddy_management_modal.py:98` (`#buddy-preview-button:focus { text-style: bold reverse; }`), `personas_visual_identity_pack_widget.py:109` & `personas_persona_visual_pack_widget.py:234` (`outline: heavy $accent;`).
  - **Un-tokenized `BUNDLED_CSS` & 6 competing modal borders:** 32 of 35 `Persona_Widgets` CSS blocks + `PersonasScreen.BUNDLED_CSS` (`lines 793-943`) use **0 `$ds-*` tokens** (379 raw dimension literals, with outdated comments claiming `BUNDLED_CSS` cannot use `$ds-*` despite TASK-32816); Roleplay modals mix 6 incompatible borders (`tall $accent`, `round $accent`, `round $panel`, `round $ds-surface-panel`, `thick $accent`, `tall $ds-control-edge`); Dictionary/Lore detail forms have zero `$ds-space-*` rhythm tokens.
- **User Impact:** Visual cohesion drifts across subscreens and modals, and dark/light theme regressions sneak in wherever raw `$error`, `red`, `$text-disabled`, or `$accent` bypass `themes.py` contrast guards.
- **Root Cause:** Legacy `BUNDLED_CSS` blocks were never migrated after TASK-32816 unlocked `$ds-*` tokens in widget sheets.
- **Concrete Recommendation:** Immediately replace `border: round red`, `$error` readable text, `#personas-export-include-tts:disabled`, and `.persona-buddy-control:focus` with `$ds-status-error-readable`, `$ds-text-disabled-readable`, and `$ds-focus-fg`; standardize all Roleplay modals onto one canonical border token (`round $ds-grid-line` / `round $ds-action-focus`) and progressively migrate `Persona_Widgets` onto `$ds-*` spacing and `.form-*`/`.dialog-*` classes.

---

### P3 — Polish Findings

#### `RP-34` — Systemic Internal-Jargon & Raw-Enum Leakage
- **Severity:** `P3` · **Prior-Art Status:** `NEW` · **Evidence:** `Verified in code` + `Verified live/headless`
- **Evidence:** Complete catalog of internal identifiers leaked into user-facing copy:
  - `session_scoped` / `persistent_scoped` (`persona_profile_editor_widget.py:27, 145`) and `read_only` / `read_write` / `persona_deleted` (`settings_screen.py:22027-22124`).
  - `sorted_evenly` / `character_lore_first` / `global_lore_first` (`personas_dictionary_detail.py:29, 276`) — leaks `"lore"` into Dictionaries!
  - `before_char` / `after_char` / `at_start` / `at_end` in Lore entries table (`personas_lore_detail.py:335`).
  - `[invalid_regex]`, `[case_flag_on_regex]`, `[duplicate_pattern]`, `[probability_zero]`, `[malformed_probability]` (`personas_dictionary_detail.py:558`).
  - `Type: character` / `Type: dictionary` / `Type: lore` (`personas_inspector_pane.py:408`) and `"Tool policy: no rules (default posture)"` / `"{rule_kind}: {rule_name}"` (`lines 558-571`).
  - `blink_rest | blink_small | blink_open`, raw Python tuple crop repr `(x0, y0, x1, y1)`, `"review raster"` (`portrait_composition_review.py:210, 290`), and numeric DB `character_id` (`portrait_composition_generation.py:196`).
  - `"Include recent turns (soon)"` / `"later Lore cycle"` (`personas_lore_tryit.py:82, 84`), `"attach arrives in a later update"` (`personas_screen.py:7283`), `"Private-file cleanup is pending."` (`buddy_character_review.py:424`), `"Reading bounded Petdex source…"`, `"Static — encoded frame zero"`, `"From a portrait (Actor Pack)"` (`roleplay_list_window_state.py:949`).
- **User Impact:** Creates constant low-grade cognitive friction and signals unfinished engineering internals instead of Chatbook's *"mature, carefully made professional software"* brand commitment (`PRODUCT.md:23`).
- **Root Cause:** Domain enum strings and developer status messages were interpolated directly into UI widgets without a presentation-copy map.
- **Concrete Recommendation:** Introduce clean display-label dictionaries for every enum above, remove all roadmap/stub strings (`"later Lore cycle"`, `"later update"`), and standardize Lore naming to **`Lore book`** everywhere (retiring `"Untitled world book"` / `"Export World Book"` / `"World Books"` drift, keeping `"World book"` only as an import format alias).

---

#### `RP-35` — Dead Mode Constants, Duplicate Handler Calls & Microcopy/Punctuation Drift
- **Severity:** `P3` · **Prior-Art Status:** `NEW` · **Evidence:** `Verified in code`
- **Evidence:**
  - `personas_state.py:50-72` and `roleplay_frame_state.py:154` still retain retired `"prompts"` (`"Prompts — moving to the Library."`) and `"import_export"` mode entries.
  - `persona_save_completion.py:58-59` invokes `screen._update_purpose_line()` twice back-to-back.
  - `personas_character_editor_widget.py:616, 653, 690` uses emoji `✨ Generate` while text fields (`line 65`) and `PersonasVisualIdentityPackWidget` (`line 157`) use plain `Generate`; Dictionary/Lore DataTable headers use all-lowercase (`pattern`, `prob %`, `pri`, `rev`) against Title-Case tabs; Try-It empty messages use ASCII hyphen (`"No differences - ..."`) beside em-dash headers (`"Try it — ..."`).
- **User Impact:** Minor visual polish inconsistency and dead code clutter.
- **Root Cause:** Incremental slices left behind small copy and state artifacts.
- **Concrete Recommendation:** Prune retired `prompts`/`import_export` mode strings once route tests confirm unused, drop the duplicate `_update_purpose_line()` call, drop `✨` from `Generate` (matching `DESIGN.md`'s flat non-ornamental terminal aesthetic), and normalize table header casing and em-dash punctuation.

---

### Prior-Art Cross-Check Verification Summary

After locking `RP-01`–`RP-35`, the three prior UX/UAT reports were cross-checked:

- **`Docs/Development/Reviews/2026-09-08-chatbook-buddy-persona-ux.md` (`CB-1`–`CB-8`):**
  - **Verified Fixed (`6/8`):** `CB-1` (`BuddyManagementModal` Preview clipping — all buttons verified inside bounds from `72×24` to `120×40`), `CB-2` (`BuddyConversationModal` opens at latest + `Latest` button present), `CB-4` (missing ZIP retains staged dialog values), `CB-5` (current Persona/default assignment named literally including brackets), `CB-7` (workspace inbox freshness gate), and `CB-8` (optional import/geometry ordered after Follow/Persona).
  - **Partially Fixed / `STILL_OPEN` (`1/8`):** `CB-6` — empty transcript now shows status, **but** `BuddySpeechControls` still permanently renders `"Buddy speech is off"` in both Buddy modals (`RP-20`).
  - **Fixed Ownership, Created `BY_DESIGN_CHALLENGE` Side-Effect (`1/8`):** `CB-3` — decoupled independent Buddy actions from Persona ownership, **but** left a permanent 4-button Buddy stack at the bottom of `PersonasInspectorPane` across *all* modes with generic tooltips (`RP-14`, `RP-22`).
- **`Docs/QA/buddy-uat-2026-09-05/README.md`:** Focused on native macOS Buddy drag coordinates, Kokoro playback lease, and Console dictation chip width; none of `RP-01`–`RP-35` overlapped.
- **`Docs/QA/2026-10-17-character-active-first-send.md`:** Measured Character active first-send latency (`1427→1048.5ms` post-save, `2.71→2.12s` Enter-to-HTTP; 1s goal open); complementary performance benchmark, no overlap with Roleplay UI defects.

---

## 6. Strategic Improvements & Simplification Opportunities

### High-Value Authoring & Workflow Upgrades (Beyond Bug Fixes)

1. **Live Composed Prompt & Macro Inspector (`Characters` & `Personas`):**
   Creators currently author blind across 6+ disconnected fields (`system_prompt`, `personality`, `description`, `scenario`, `message_example`, `post_history_instructions`, attached Lore/Dictionaries). A collapsible **"Prompt Preview (what the model sees)"** showing exact assembled sections, estimated token count, and live `{{char}}` / `{{user}}` expansion—plus an automatic warning on `{{persona}}`—would transform authoring confidence overnight.
2. **Real "Promote to Live Chat" From Ephemeral Preview:**
   Instead of copying a truncated 6,000-char plain-text block into Console's composer (`RP-25`), offer two clear actions when the user likes their Preview test: **`Start fresh chat`** (launches native Character session) or **`Continue this test in Console`** (persists the test turns as the opening history of a real Character session, carrying chosen greeting provenance).
3. **Interactive Keyboard Crosshair & Auto-Detect Assist for Portrait Regions:**
   Typing raw pixel rectangles (`X=312, Y=240, W=96, H=48`) on a 13-line terminal mosaic is punishing even after fixing modal overflow. Adding arrow-key cursor movement (`±1px` / `Shift ±10px`) directly over the mosaic—plus a `"Starter boxes"` preset button (placing sensible default upper-left/upper-right/lower-center face regions that the author merely nudges into place)—cuts region authoring time by ~80%.
4. **Unified Rule Simulator (Character + Lore + Dictionary Combined Preview):**
   Right now, Preview tests the Character's prompt, Lore Try-It tests one Lore book in isolation, and Dictionary Try-It tests one Dictionary in isolation—never together! Adding a `"Test with attached Lore & Dictionaries"` toggle inside Preview lets worldbuilders verify the exact end-to-end transformation that Console will send.

### What to Simplify, Merge, or De-Clutter

| Current Clutter / Fragmentation | Concrete Simplification |
|---|---|
| **4 stacked rows repeating active mode** (Header + `#personas-purpose` + `#personas-mode-strip` + Library border) | Finish B7; delete `#personas-purpose` row; show item counts directly inside mode chips (`Characters (9)`). Reclaims 1–2 permanent rows at `80×24`. |
| **87 KB monolithic Character Editor** (7 subsystems + 40 blank thumbnail rows + nested scroll) | Split into 4 tabs (**Basics**, **Prompt & Lore**, **Voice**, **Visuals & Portrait**); fold Dictionaries & World Books into **Prompt & Lore**; collapse empty thumbnail boxes to `height: 0`. |
| **4 permanent Buddy buttons in `PersonasInspectorPane`** across all 4 modes | Move to a single global `"Buddy ▾"` entry in header/command palette + Personas mode. Reclaims 4–5 rows in every Inspector! |
| **11-button 3×4 grid in `PersonasPersonaVisualPackWidget`** | Keep only state-pack authoring (`Replace…`, `Clear`, `Add Custom State`, `Import`, `Export`, `Save Pack`, `Cancel`) in Persona Visuals; move `Manage Buddy…`, `Petdex…`, and standalone `"From Buddy archive…"` to the Buddy hub / global `Import…`. |
| **3 Inspector Export buttons + Voice checkbox** (`Export JSON`, `Export PNG`, `Export Actor Pack`) | Replace with one **`Export…`** button opening `RoleplayChoiceModal` with 1-line explanations of what each format includes. |
| **2 duplicate Conversation-attach pickers** (`ConversationAttachPicker` & misnamed `DictionaryAttachPicker`) | Delete `DictionaryAttachPicker` and reuse one `SafeModalDismissMixin`-compliant `ConversationAttachPicker`. |
| **4 inconsistent Workspace Default UIs** (`WorkspaceCreateModal`, `WorkspacePersonaDefaultModal`, `Settings`, `BuddyManagementModal`) | Extract one reusable `WorkspaceAssistantDefaultsPanel` (Persona + Memory Mode + Permission Profile + `compose_posture_preview`) shared across all entry points. |
| **Non-functional or dead UI stubs** (`"Include recent turns (soon)"`, `prompts`/`import_export` dead mode constants, `CharacterVoiceWidget` stub buttons) | Remove stubs completely; never ship permanently disabled future-roadmap switches in production panels. |

---

### Phased Remediation Roadmap

#### Phase 1 — Immediate P0 Hotfixes & High-Leverage Quick Wins (1–2 Sprints)
*Goal: Eliminate every crash, blank/clipped editor, data-loss trap, WCAG catastrophe, and silent lie.*
- Fix `RP-01` (give `#personas-*-slot` `height: $ds-height-fill` so Character/Persona editors stop collapsing to 1 row).
- Fix `RP-02` (align `_sync_personas_rails()` breakpoint with CSS `min-width` floor `<= 76` cols; fix `w-11`/`w-13` resize strip bug in `RP-28`).
- Fix `RP-08` (change `.personas-column-title` from `color: $accent` to `color: $ds-active-fg`, fixing 9 workbenches from `1.24:1` → `9.90:1`; amend `DESIGN.md` task-1625).
- Fix `RP-03` (replace `"Personas — who you play in the chat."` in `roleplay_frame_state.py:153` and `Docs/Architecture/character-chat.md:44`).
- Fix `RP-05` (wire `action_personas_save()` and `roleplay_draft_guard.py` for Dictionary settings, Lore settings, Entries, `attachments_dirty`, and `PortraitPerformanceController.draft`; clear Entry inputs on book switch; update stale `UnsavedChangesDialog` copy).
- Fix `RP-06` (align Policy Rules save copy/commit model; replace `Allowed=True` cliff with explicit Constrain/Deny/Allowlist mode + pre-save warning + `Kind` `Select`).
- Fix `RP-07` (make `#personas-preview-body` `VerticalScroll`, wrap/shorten preview toolbar, fix `#personas-preview-greeting-row` height).
- Fix `RP-09` & `RP-10` (pass `expected_version` in `update_character`, map validation DOM IDs to human labels in `$ds-status-error-readable`, add `message_example` field + `{{persona}}` warning).
- Fix `RP-04` (wire `char_data` into Console or label snapshots honestly; align Dictionary `max_tokens`/`strategy`/order between Console & Try-It; surface `enable_world_info=False` warning).

#### Phase 2 — Structural Unifications: Keyboard, Contrast, Compact `80×24` & Modals (2–3 Sprints)
*Goal: Make Roleplay genuinely keyboard-first, WCAG-clean across all themes, and coherent across all 4 modes.*
- Keyboard & Focus (`RP-11`, `RP-12`, `RP-22`, `RP-23`): Stop `Select` from leaking `c/p/d/l`; fix `F6` targets + mode-switch row-0 highlight + Console-return focus restoration; make `#personas-header-blocked` and `#personas-inspector-avatar-thumb` focusable; add `SafeModalDismissMixin` + `Esc` + `Enter`-select to all attach pickers; bring all disabled buttons and footer hints into F-037/ADR-299 compliance.
- Compact `80×24` & Inspector (`RP-13`, `RP-14`, `RP-18`, `RP-19`, `RP-32`): Compact `●`/`○` status glyph at narrow widths; move Dict/Lore Try-It into a `Try it` tab; invert Inspector priority (CTAs above avatar/conversations) + dynamic avatar width; label all Dict/Lore inputs & switches and unify `Enabled` commit semantics; fix 2-line scent & `TextArea:focus` border contrast; distinguish active vs focused mode chips in `NO_COLOR=1`.
- Import/Export & Modals (`RP-17`, `RP-20`, `RP-29`): Support `"persona"` JSON import and disambiguate `.tldw-persona-vpack`; dock footers on `PortraitRegionEditor` & `PortraitCompositionReview`; collapse raw JSON in `PetdexImportReviewDialog` and anchor `#petdex-status`; enrich TTS portability dialogs (`RP-23`, `RP-30`); replace raw `border: round red`/`$error`/`$text-disabled` (`RP-33`).

#### Phase 3 — Deeper IA, Authoring Studio & Adaptive Shell Upgrades (3–4 Sprints)
*Goal: Elevate Roleplay into a flagship terminal authoring workbench.*
- Finish B7 `AdaptivePaneShell` migration (retiring redundant chrome and amending ADR-212 for 3-cell compact grips below 100 cols, `RP-28`).
- Refactor `PersonasCharacterEditorWidget` (`RP-15`) and `PersonaProfileEditorWidget` (`RP-21`) into clean 3–4 tab studios with one unified Save model and a live **Composed Prompt & Macro Preview**.
- Upgrade Living Portrait studios (`RP-16`) with keyboard reticle/nudge + starter face regions + debounced inputs + clamped 10px fast-pan in Composition Review.
- Complete cross-mode parity (`RP-27`), Buddy hub decoupling (`RP-14`, `RP-21`), unified `WorkspaceAssistantDefaultsPanel`, and real Preview → Console session promotion (`RP-25`).

---

## 7. Empirical Measurement Appendix

### A. Viewport Geometry Summary (Seeded Realistic Profile, Real `TldwCli` `run_test()`)

| Viewport | Mode | LibPane | WorkArea | InspPane | DetailStack | Avatar | List / Toolbar | Critical Clipping / Overflow |
|---|---|---|---|---|---|---|---|---|
| **72×24** | all 4 | **70×15** | **210×15 (off)** | **70×15 (off)** | off-screen | off-screen | 1–2L / 66×1 | **+280 col blowup (`x=71..351` invisible)** |
| **80×24** | chars | 16×15 | 40×15 | 22×15 | 36×12 | **17×10 (clip -7)** | 1L / 12×4 | Char Editor `h=3/body=1`; Preview clips input+btns; Insp CTAs `y=48>24` |
| **80×24** | dict/lore | 16×15 | 40×15 | 22×15 | **36×6** | 17×0 | 1L / 12×2 | **Rows erased to `… · on`/`· off`**; Dict table `h=0`; Try-It clips 7–15 rows |
| **100×30** | chars | 24×19 | 42×19 | 30×19 | 38×16 | 24×10 | 1L / 20×2 | Preview clips btns vertically & horizontally (`right=93>66`); Insp CTAs `y=44>30` |
| **100×30** | dict/lore | 24×19 | 42×19 | 30×19 | **38×7** | 24×0 | 1L / 20×2 | Detail squeezed to 7 rows above Try-It |
| **120×40** | chars/pers | 28×29 | 58×29 | 30×29 | 54×26 | 24×10 | 1L / 24×2 | **Char Editor `h=6` (`h=4/body=1` w/ preview)**; Preview clips `Configure` (`97>86`); Insp CTAs `y=44>40` |
| **160×45** | all 4 | 39×34 | 78×34 | 39×34 | 74×31 (c/p) | 24×10 | 1L / 35×1 | Clean single-row toolbar & visible CTAs |
| **220×50** | all 4 | 54×39 | 108×39 | 54×39 | 104×36 (c/p) | 24×10 | **2L** / 50×1 | Clean fit; 2-line scents activate |

### B. Modal Overflow Matrix (`72×24`–`120×40`)

- **Pass across all 4 sizes:** `RoleplayChoiceModal`, `TagFilterPicker`, `WorldBookPicker`, `DictionaryPicker`, `DictionaryAttachPicker`, `ConversationAttachPicker`, `BuddyManagementModal`, `BuddyConversationModal` (5 active buttons), `BuddyWorkspaceModal`, `ActorPackImportReviewDialog`.
- **Fail (off-screen buttons):**
  - `PortraitRegionEditor`: `Save regions` & `Cancel` at `y=69` (`72×24`), `y=67` (`80×24`, `100×30`), **`y=66` (`120×40`)**.
  - `PortraitCompositionReview`: `Close` off-screen at `72×24` (`y=26`), `80×24` (`y=26`), `100×30` (`y=33`); passes at `120×40` (`y=37`).
  - `PetdexImportReviewDialog`: `Apply state list` off-screen at `72×24`/`80×24` (`y=27`), collides with footer at `100×30` (`y=25`); passes at `120×40`.

### C. Key Measured WCAG 2.1 Contrast Ratios (Actual Compositor RGB Strips)

| Element | `textual-dark` | `textual-light` | `paper_light` | `high_contrast_yellow_black` | Verdict |
|---|---|---|---|---|---|
| Body text (`#personas-character-card-description`) | `10.63:1` | `11.17:1` | `15.32:1` | `13.31:1` | PASS (≥4.5) |
| **Pane Column Titles (`.personas-column-title`)** | `8.50:1` | **`1.38:1` FAIL** | **`1.24:1` FAIL** | `12.63:1` | **P0 FAIL** |
| Header `Unsaved changes` / `No chat provider` | `8.71:1` / `4.62:1` | `4.86:1` / `6.24:1` | `6.02:1` / `7.29:1` | `16.32:1` / `6.35:1` | PASS (`4.46:1` in `NO_COLOR`) |
| **2-Line Muted Scent (unfocused)** | `6.22:1` | `4.62:1` | **`3.92:1` FAIL** | `6.01:1` | **P1 FAIL** |
| **2-Line Muted Scent (cursor focused)** | `5.09:1` | **`3.92:1` FAIL** | **`4.14:1` FAIL** | **`3.07:1` FAIL** | **P1 FAIL** |
| Disabled Button (`#personas-start-chat`) | `7.25:1` | `4.72:1` | `3.67:1` | `6.53:1` | PASS (≥3.0) |
| List Focus Left Edge (`thick $ds-active-fg`) | `6.26:1` | `9.90:1` | `9.90:1` | `12.63:1` | PASS (≥3.0) |
| **Focused `TextArea` Border** | **`2.25:1` FAIL** | `3.93:1` | `5.04:1` | `7.57:1` | **P1 FAIL** |
| Dictionary Try-It Diff (`strike dim` / `bold underline`) | `5.51:1` / `10.63:1` | `4.61:1` / `11.17:1` | `5.17:1` / `15.32:1` | `6.42:1` / `13.31:1` | PASS (≥4.5) |

### D. Dirty-State Guard Coverage Matrix (Live-Verified)

| Surface | Dirty Signal | Row Switch | Mode Switch | `New` | Leave Screen | `Ctrl+S` |
|---|---|---|---|---|---|---|
| **Character Core & Staged Avatar** | Yes (`Unsaved changes`) | Guarded | Guarded | Guarded | Guarded (`Save & continue` PASS) | Saves |
| **Persona Core** | Yes (`Unsaved changes`) | Guarded | Guarded | Guarded | Guarded (`Save & continue` PASS) | Saves |
| **Dictionary Settings** | Yes (misnamed `"character form"`) | Guarded | Guarded | Guarded | **BROKEN (`Save & continue` → Recovery Loop!)** | **No-op** |
| **Dictionary Entry** | **None** | **No guard + Cross-book bleed** | **Silent drop** | **Bleeds onto new** | **Silent drop** | No-op |
| **Lore Settings** | **None** | **Silent drop** | **Silent drop** | **Silent drop** | **Silent drop** | No-op |
| **Lore Entry** | **None** | **No guard + Cross-book bleed** | **Silent drop** | **Bleeds onto new** | **Silent drop** | No-op |
| **Persona Policy Rules mini-form** | **None** | **Silent drop** | **Silent drop** | **Silent drop** | **Silent drop** | Drops inputs |
| **Character Portrait Performance** | **None** | **Silent drop (wipes paid frames)** | **Silent drop** | **Silent drop** | **Silent drop** | No-op |
