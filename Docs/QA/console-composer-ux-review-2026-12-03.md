# Console Composer ("Control Deck") — Independent UI & UX Audit

- **Consultant Role:** Independent Principal / Senior HCI & UX Designer
- **Audit Date:** 2026-12-03
- **Audited Target:** `tldw_chatbook` Console Composer & Control Deck (`HEAD` `5e3c8b2bd4`, 2026-11-16)
- **Methodology:** Parallel dual-track evaluation — (1) live/headless empirical census of real `TldwCli` mounted in Textual `run_test()` across isolated temp profiles (`HOME`/`XDG_*`), 5 viewports (`80×24`, `100×30`, `120×40`, `160×45`, `220×50`), 5 theme/rendering modes (`textual-dark`, `textual-light`, `paper_light`, `high_contrast_yellow_black`, `NO_COLOR=1` + `ascii_glyphs=True`), compositor strip RGB/WCAG sampling, SVG cross-checks, and 10 interactive stress scenarios; plus (2) line-by-line IA, state-machine, focus/keybinding, and stylesheet audit. Prior review (`Docs/QA/console-ux-review-2026-09-29/`) was consulted **only after** independent findings were locked.
- **Governing Contracts Evaluated Against:** `PRODUCT.md`, `DESIGN.md`, `backlog/docs/design-language.md`, `backlog/docs/component-patterns.md`, `Docs/Architecture/console.md`, and ADRs `071`, `098`, `150`, `210`, `299`, `350`.

---

## 1. Executive Diagnosis

The Console composer has genuine engineering discipline underneath its surface: its zero-jitter fixed button anchors, `ComposerControlButton` focus-stewardship guards, type-to-compose routing, `Esc` return ladder, `Ctrl+G` stop chord, and passing Legible Disabled menu contrast (`3.67:1`–`7.25:1`) prove the team understands terminal-native reliability. **The core structural bottleneck is incremental patch accretion across an unbudgeted horizontal row and an unbounded vertical stack**: defensive controls, advisory strips, and companion recovery surfaces have been layered onto `#console-native-composer` and `#console-shell` without one unified spatial budget, one focus ring, or one readiness/dispatch gate. The result on current `HEAD` is severe failure at real operator edges — armed Raw CLI crushes the draft to **0 visible text columns** at `80×24` (blind host-shell execution), stacked companion strips push the entire composer **off-screen** while collapsing the transcript to **0 rows** at `80×24`, three interactive deck strips (including send-blocking Dispatch Recovery) are **100% keyboard-unreachable**, `ConsoleComposerMenuModal` clips 2–5 items off-screen without scrolling (even at `120×40`), and raw decorative status tokens drop to **1.08:1–1.51:1** on light themes. **The single highest-leverage design shift** is to finish ADR-210's Composer/Deck unification with a hard spatial-and-focus contract: retire the 12-cell `Composer ▾` toggle, 6–16 cells of dead right-cluster air, and idle `"Send disabled"` nag; route every deck strip through a single bounded, keyboard-reachable Control Deck slot inside `CONSOLE_TAB_REGIONS` and `ConsoleCommandPopup`; and make `Enter` obey the same single-source readiness predicate as `#console-send-message`.

---

## 2. Scorecard (Nielsen's 10 Heuristics + 3 TUI-Specific Axes)

Scale: `0` = Broken / blocking · `1` = Poor · `2` = Mixed / significant friction · `3` = Solid with minor gaps · `4` = Exemplary.

| # | Axis / Heuristic | Score | Evidence-Grounded Rationale (`HEAD` `5e3c8b2bd4`) |
|---|---|---:|---|
| **H1** | **Visibility of System Status** | **2 / 4** | Optimistic `Sending…`, `Ctrl+G` footer promotion, and `Esc to type` work well, but Library policy vanished from persistent chrome (`F-11`), voice/blocker strips hide at `80×24` (`F-07`), and `Enter` flashes false `Sending…` on blocked states (`F-08`). |
| **H2** | **Match Between System & Real World** | **2 / 4** | Plain operator language (`Send`, `Queue`, `Dictate`, `Redirect`, `RAW CLI · HOST ACCESS`), but custom editor breaks terminal/editor reflexes (`Ctrl+C` wipes draft, `Ctrl+U` kills past caret, `Home`/`End` ignore lines, `Ctrl+E` hijacks EOL; `F-09`, `F-13`). |
| **H3** | **User Control & Freedom** | **1 / 4** | `Ctrl+G` stop and `Ctrl+Z`/`Ctrl+Y` undo are strong, yet keyboard users cannot reach Staged Evidence `Clear`, Dispatch Recovery `Retry`/`Discard`, or Queue `Manage`/`Pause` (`F-03`), `Menu` clips actions with no scroll (`F-04`), and `✕` bulk-wipes all attachments without undo (`F-14`). |
| **H4** | **Consistency & Standards** | **2 / 4** | Button focus/disabled states and `SafeModalDismissMixin` are consistent, but `Tab` teleports bottom composer ↔ top header (`F-12`), `Up`/`Down` work in popup/draft yet fail in `Menu` (`F-04`), popup ignores mouse clicks (`F-05`), and `Send` tooltip says `"send"` while button reads `"Queue"` (`F-19`). |
| **H5** | **Error Prevention** | **1 / 4** | Typed-prefix provenance for `! ` and `ComposerControlButton` focus return prevent real mistakes, yet armed `! ` at `80×24` leaves 0 visible command chars (`F-01`), unselected `Ctrl+C` silently erases drafts (`F-09`), and active-run `Queue \| $` or Raw CLI `Locked` render enabled primary CTAs that fail on submit (`F-08`). |
| **H6** | **Recognition Rather Than Recall** | **1 / 4** | Slash popup and `Esc to type` aid recognition, but `Shift+Enter`/`Ctrl+J`, `/`, `! `, `Ctrl+Z`, `Ctrl+Shift+V`, and history/ghost-text acceptance have no composer/footer cues, `Enter` sits at footer slot 12/13 (clipped at `80–120` cols), and `\| $` pricing is hover-only (`F-10`, `F-16`). |
| **H7** | **Flexibility & Efficiency of Use** | **2 / 4** | Type-to-compose, `PageUp`/`PageDown` transcript paging, ghost text, collapsed paste tokens, and `/stop`/`/redirect` speed up operators, but missing partial selection, word-jump nav, `Redirect` hidden below `150` cols, and dead arrow keys in `Menu` cap throughput (`F-04`, `F-07`, `F-13`). |
| **H8** | **Aesthetic & Minimalist Design** | **2 / 4** | Calm, flat dense-form left-edge grammar avoids chatbot fluff, yet `Composer ▾`, `"Send disabled: type a message"`, `147–163`-col status strip with 4–5 zero/default values, 6–16c dead right air, and 2 blank composer margins inflate chrome (`F-07`, `F-15`, `F-17`, `F-20`). |
| **H9** | **Help Users Recognize, Diagnose & Recover** | **2 / 4** | `ConsoleDispatchRecoveryRegion`, `#console-attachment-block`, and disabled menu reasons name clear recovery paths, yet Dispatch Recovery is keyboard-unreachable (`F-03`), `ConsoleCommandPopup` occludes both recovery strips (`F-05`), and light themes turn recovery copy to `1.19:1–1.47:1` (`F-06`). |
| **H10** | **Help & Documentation** | **2 / 4** | F1 groups Console keys and slash descriptions teach syntax, but `Menu` omits all accelerator hints (`F-16`), `ConsoleSetupModal` swallows `Space` on focused setup actions (`F-12`), and footer hints fail to reflect active composer/popup state (`F-16`). |
| **T1** | **Spatial / Cell Economy *(TUI)*** | **1 / 4** | Draft falls below its `32`-cell floor at `80×24` (`25` outer / `23` inner) and collapses to `0` text cols under Raw CLI or long attachments (`F-01`, `F-07`); worst-case stack pushes composer completely off-screen at `80×24` and drops transcript to `0` rows (`F-02`). |
| **T2** | **Keyboard & Focus Ergonomics *(TUI)*** | **1 / 4** | Strong `Esc` ladder and zero focus traps in composer buttons, severely undermined by 3 keyboard-unreachable deck strips (`F-03`), non-reading-order `CONSOLE_TAB_REGIONS` (`F-12`), dead `Up`/`Down` in `Menu` (`F-04`), and `Space` broken in setup modal (`F-12`). |
| **T3** | **Terminal Visual / Theme Resilience *(TUI)*** | **1 / 4** | Dark theme and disabled menu rows (`3.67:1–7.25:1`) are solid, but raw decorative tokens collapse to `1.08:1–1.51:1` on light themes, `bright_black` fails at `1.94:1–3.39:1` across all 5 themes, HC focused secondary buttons drop to `3.55:1`, and Unicode leaks in ASCII mode (`F-06`, `F-18`). |
| | **Total Score** | **20 / 52 (38%)** | **Below Workbench Standard.** Strong micro-guard foundations (`ComposerControlButton`, `Ctrl+G`, type-to-compose) undermined by P0 spatial collapse, keyboard dead ends, modal clipping, and light/HC contrast failures. |

---

## 3. Persona & Journey Walkthroughs

### Persona 1 — Solo Builder / Operator (Power User, `120×40` & `80×24` tmux panes)
*Goal: Rapid multi-turn coding, pasting stack traces, steering/queueing mid-run, running `! git status` via Raw CLI.*

1. **Drafting & editing a multi-line prompt (`120×40`):** Types 3 lines using `Ctrl+J`, presses `Home` expecting to jump to start of line 3 — caret jumps to line 1 col 0 (`F-13`). Tries `Alt+Left`/`Ctrl+Left` to hop words — ignored (`F-13`). Presses `Up` at row 0 to inspect above — entire 3-line draft is replaced by last sent prompt; pressing `Down` restores the draft but teleports caret to end of line 3 (`F-13`). Reflexively presses `Ctrl+C` to copy a line — **the entire draft vanishes silently** (`F-09`).
2. **Pasting a multi-line log starting with `\n`:** Bracketed paste collapses to a 2-row composer with a mysterious blank row 0 (`F-13`). Hits `Ctrl+E` (Readline EOL reflex) and unexpectedly explodes the 861-char paste to 8 rows (`F-09`). Scrolls to line 1 of a 12-line draft — no bottom overflow cue indicates lines 9–12 exist below (`F-13`).
3. **Mid-run steering & queueing (`120×40`):** Sees assistant going down the wrong path and looks for `Redirect` beside `Stop` — **`Redirect` is hidden because `120` cols is below the `150`-col `_redirect_fits()` threshold** (`F-07`). Stages an image or Library source while the turn runs — composer displays an enabled primary `Queue | $`, so operator presses `Enter`, only to be refused with `"Remove attachments or staged evidence before queueing."` (`F-08`). Wants to pause or reorder the 3-item prompt queue from the keyboard — **`#console-prompt-queue` is unreachable via `Tab`/`F6`** (`F-03`).
4. **Raw CLI in an `80×24` tmux split:** Arms Raw CLI and types `! git status --short`. The 23-cell `RAW CLI · HOST ACCESS` strip crushes `#console-command-visible-text` to **`width=2` (`0` visible text cols)** (`F-01`). The operator stares at an enabled primary `Run` button able to execute arbitrary host shell commands while seeing **zero characters** of their own command.

### Persona 2 — First-Time User (`120×40`, default dark or light theme)
*Goal: Complete setup, send first prompt, discover slash commands, multiline, attachments, and recover from a blocked send.*

1. **Cold start with no provider (`ConsoleSetupModal`):** Focus lands cleanly on `Set up provider`. User presses `Space` (standard button activation reflex) — **swallowed by `ConsoleSetupModal.on_key`**, showing `"Typing is locked until setup finishes..."` instead of activating the button (`F-12`).
2. **First idle composer (`120×40`):** Empty box reads `Ask, command, or paste task...` at low `2.56:1` contrast (`F-06`) alongside `"Send disabled: type a message"` (`31` cells) — scolding the user before they have typed anything (`F-07`). Typing the first character abruptly snaps the draft box width from `33` to `65` cells (`+32` cols; `F-07`). Footer leads with `Ctrl+Shift+F focus | F6 next pane | F1 help...` and clips `Enter send / queue` completely off the right edge; neither `Shift+Enter`/`Ctrl+J` nor `/` appears anywhere (`F-16`).
3. **Opening `Menu` to attach a file or check Library access:** Modal opens to an ungrouped flat list of 8–11 tall (`height: 3`) buttons with zero shortcut hints; at `120×40` with a draft or temporary chat, `Impersonate` and `Buddy…` clip off the bottom with **no scrollbar** (`F-04`). Pressing `Down` arrow does nothing (`F-04`). Meanwhile, active Library policy (`Auto off / Agent blocked`) is invisible everywhere until the user opens `Menu` → `Library access…` (`F-11`).
4. **Exploring `/` commands with a mouse:** User types `/`, sees the 8-row popup, and clicks `/model` — **clicking only highlights the row and never inserts or runs it** (`F-05`). If the user stages an image on a non-vision model (`claude-2.1`) and types `/` to switch models, the popup **directly covers `#console-attachment-block`** (`F-05`), and on a light theme the warning text `claude-2.1 can't accept images` renders at **`1.27:1`–`1.47:1`** (`F-06`).

### Persona 3 — Keyboard-Only / Narrow-Terminal (`80×24`) / Low-Vision User (Light & High-Contrast Themes)
*Goal: Navigate every control by keyboard, read every state clearly, operate reliably in `80×24`.*

1. **Keyboard navigation & focus order:** Pressing `Tab` from the composer visits `Composer ▾` → `Menu` → `Dictate` → then **teleports 20+ rows up to the top header** (`Speak replies`, `Hands-free`, `New tab`, `Settings`, `Hooks`...) (`F-12`). Reaching the visually adjacent status strip requires `F6`×2 (to Transcript) → `Tab` (`F-12`). When a turn is interrupted and `#console-dispatch-recovery` blocks all sending, **neither `Tab`, `Shift+Tab`, `F6`, nor `Ctrl+P` can ever focus `Retry response` or `Discard`** — the keyboard-only user is permanently deadlocked (`F-03`).
2. **Cost & dictation accessibility:** Sees `Send | $` on the button, tabs onto `Send`, and waits — **no price ever appears** because pricing is hover-only (`F-10`). At `80×24`, starts dictation via `Ctrl+Shift+V` — `#console-voice-status` (`cap = 0`) is completely hidden (`F-07`).
3. **Low-vision contrast in Light & High-Contrast themes:** On `textual-light` / `paper_light`, `Draft improved` renders at **`1.08:1` / `1.10:1`** (effectively invisible), blocked send reason at **`1.38:1` / `1.19:1`**, image-block notice at **`1.27:1` / `1.47:1`**, and has-draft left border at **`1.51:1` / `1.50:1`** (`F-06`). On `high_contrast_yellow_black`, placeholder and ghost text render at **`1.94:1`**, **every focused secondary composer button** drops to **`3.55:1`** (`#EEEEEE` on `#7D7D7D`), and disabled focused `Dictate` drops to **`2.26:1`** (`F-06`).
4. **Worst-case stacked deck (`80×24`):** With staged evidence + dispatch recovery + prompt queue + attachment block + status chips + 8-row improved draft active, the transcript collapses to **`0` visible rows** and `#console-native-composer` (`y=23..32`) is **pushed 100% off-screen** behind the footer (`F-02`).

---

## 4. Prioritized Findings (`P0` Critical · `P1` High · `P2` Medium · `P3` Polish)

### What Improved Since the 2026-09-29 Review (Verified Fixed on `HEAD`)

Before detailing active defects, these prior P0/P1 composer issues are **verified resolved** on `HEAD` `5e3c8b2bd4`:
- **Stop reachability (`G1-01` / TASK-33625.1):** `Stop` is now budgeted in `BASE_ACTIONS_WIDTH`, `Ctrl+G` stops this tab's run and prepends `Ctrl+G stop run` to the footer, `/stop` and palette work, and `Redirect` yields cleanly instead of clipping `Stop` to 0 cells.
- **Composer button key ownership (`G1-07` / TASK-33622.2):** `ComposerControlButton` + `route_composer_control_key` let `Enter`/`Space` activate focused buttons while returning focus to the draft on click/disable/hide and routing other printables to the draft.
- **`Enter` on collapsed paste tokens (`G1-06` / TASK-33622.1 / TASK-37870):** `Enter` now submits immediately whether caret is on or beside a collapsed token; `Ctrl+E` expands.
- **Type-to-compose & transcript `Esc` (`G4-12`, `G4-13` / TASK-33622.3–.4):** `Esc` reliably returns focus to `#console-native-composer` from transcript, status strip, rails, and header; printable keys outside transcript/inputs type directly into the draft.
- **Legible Disabled menu rows (`DESIGN.md`):** Disabled rows in `ConsoleComposerMenuModal` now measure `3.67:1`–`7.25:1` across all 5 tested themes and render readable `.console-composer-menu-reason` lines (`4.86:1`–`16.32:1`).
- **Button dimensional stability (`TASK-25826`):** `0`-cell horizontal jitter across typing, hover, focus, and `Send` ↔ `Send | $` toggles.

---

### Findings Summary Table

| ID | Title | Sev | Lens / Heuristic | Evidence | Prior-Art Status |
|---|---|---|---|---|---|
| **F-01** | Armed Raw CLI & long attachment strips crush draft to `0` visible text cols at `80×24` | **P0** | Spatial Economics / H5 | `Verified live/headless` + `Code` | `NEW` |
| **F-02** | Worst-case vertical deck pushes composer 100% off-screen & transcript to `0` rows at `80×24` | **P0** | Spatial Economics / H8 | `Verified live/headless` + `Code` | `NEW` *(extends `G4-36`)* |
| **F-03** | Staged Evidence, Dispatch Recovery, and Prompt Queue strips are 100% keyboard-unreachable | **P0** | Focus Stewardship / H3 | `Verified live/headless` + `Code` | `NEW` *(extends `G4-42`)* |
| **F-04** | `ConsoleComposerMenuModal` clips 2–5 items off-screen (no scroll) & ignores `Up`/`Down` arrows | **P0** | Discoverability & Focus / H7 | `Verified live/headless` + `Code` | `NEW` *(extends `G1-35`)* |
| **F-05** | `ConsoleCommandPopup` ignores mouse clicks & occludes attachment-block and dispatch-recovery strips | **P0** | Multimodal Feedback / H4, H9 | `Verified live/headless` + `Code` | `NEW` |
| **F-06** | Severe WCAG contrast collapses (`1.08:1–1.51:1` light, `1.94:1–2.56:1` placeholder/ghost, `2.26:1–3.78:1` buttons/voice) + dead `rgb(245,245,245)` rule | **P1** | Visual Craft & A11y / H4 | `Verified live/headless` + `Code` | `STILL_OPEN` + `REGRESSION` *(`GAP3-01`, `GAP3-13`, `G4-41`)* |
| **F-07** | Horizontal budget violates `32`-cell draft floor at `80×24` (`25`/`23`), wastes `14–26` cols, snaps `+32c`, hides `Redirect` `<150` cols | **P1** | Spatial Economics / H8 | `Verified live/headless` + `Code` | `STILL_OPEN` + `BY_DESIGN_CHALLENGE` *(`G1-34`, `G1-23`, `G1-47`)* |
| **F-08** | State-machine contradictions: `Enter` flashes false `Sending…` on blocked `Send`; enabled `Queue \| $` refuses attachments/evidence; `Locked` & empty `! ` render enabled primary CTAs | **P1** | State Clarity / H1, H5 | `Verified in code` + `Live/Headless` | `NEW` *(extends `GAP4-06`)* |
| **F-09** | `Ctrl+C` silently destroys unselected drafts (ADR-299 violation); `Ctrl+U`/`Ctrl+A`/`Ctrl+E` conflict with terminal muscle memory | **P1** | Input Ergonomics / H5, H4 | `Verified live/headless` + `Code` | `NEW` + `BY_DESIGN_CHALLENGE` |
| **F-10** | Hover-only next-send pricing (`Send \| $` / `Queue \| $`) excludes keyboard-only users | **P1** | State Clarity & Equity / H6 | `Verified in code` + `HCI` | `STILL_OPEN` + `BY_DESIGN_CHALLENGE` *(`G1-20`, `G4-51`)* |
| **F-11** | Library access policy vanished from persistent Console chrome & `Ctrl+P` palette (ADR-079 / ADR-210 regression) | **P1** | Info Architecture / H1 | `Verified in code` + `Live/Headless` | `REGRESSION` |
| **F-12** | Disjoint `CONSOLE_TAB_REGIONS` reading order & `ConsoleSetupModal` swallowing `Space` on focused setup buttons | **P1** | Focus Stewardship / H4, H3 | `Verified live/headless` + `Code` | `STILL_OPEN` (`G4-42`) + `NEW` |
| **F-13** | Custom `Static` draft editor lacks partial selection, word nav, per-line `Home`/`End`, goal-col memory, bottom overflow cue; `Up`-at-row-0 clobbers draft & leading-`\n` paste adds blank row | **P2** | Input Ergonomics / H2, H7 | `Verified live/headless` + `Code` | `NEW` + `BY_DESIGN_CHALLENGE` |
| **F-14** | Bulk-wipe `✕` attachment control sits 33+ cells from `📎` indicator and deletes up to 5 files with no undo or per-file remove | **P2** | High-Stakes Affordances / H5, H3 | `Verified in code` + `HCI` | `STILL_OPEN` *(`G1-38`)* |
| **F-15** | `ConsoleStatusChips` displays 4–5 zero/default values and clips mid-word at `80`, `100`, `120`, and `160` cols | **P2** | Spatial Economy / H8 | `Verified live/headless` + `Code` | `STILL_OPEN` *(`G1-05`)* |
| **F-16** | Discoverability gap: flat ungrouped `Menu` without shortcuts or grounding/voice items; footer led by `Ctrl+Shift+F` clipping `Enter` and omitting `Ctrl+J`/`/`/`Ctrl+Z` | **P2** | Discoverability / H6, H10 | `Verified live/headless` + `Code` | `STILL_OPEN` *(`G1-35`, `G1-18`, `G1-46`, `G3-42`, `G1-48`)* |
| **F-17** | Unmigrated ADR-210 duplication across Header, Control Bar, Status Strip, Composer & Menu (split voice, `Composer ▾`, idle nag, duplicate model) | **P2** | Info Architecture / H8 | `Verified in code` + `Live/Headless` | `STILL_OPEN` *(`G4-55`, `G1-23`, `G1-47`, `G3-41`)* |
| **F-18** | Incomplete `appearance.ascii_glyphs=True` fallbacks (`Expand ▴`, `·`/`◀`/`▶`, `Arm…`, `Prompts · 0 mix-ins…`) | **P3** | Terminal Resilience / H4 | `Verified live/headless` + `Code` | `STILL_OPEN` *(`GAP3-06`)* |
| **F-19** | Polish & race bugs: `Shift+Tab` orphans slash popup, `Tab` popup freshness race, active-run empty-draft tooltip says `"send"` | **P3** | Consistency / H4 | `Verified in code` + `Live/Headless` | `NEW` *(tail of `G1-47`)* |
| **F-20** | Non-compact composer `margin: 1 0` spends 2 blank rows at `120×40`–`220×50`, depressing idle transcript share (`62.5%` vs `75%` target) | **P3** | Spatial Economics / H8 | `Verified live/headless` + `Code` | `BY_DESIGN_CHALLENGE` *(`TASK-17657/17659`)* |

---

### Detailed Finding Cards

#### F-01 · Armed Raw CLI & Long Attachment Strips Crush Draft to `0` Visible Text Columns at `80×24`
- **Severity:** `P0` Critical | **Lens / Heuristic:** Spatial Economics / Error Prevention (H5) | **Evidence:** `Verified live/headless` + `Verified in code` | **Prior-Art Status:** `NEW`
- **Location:** `tldw_chatbook/Widgets/Console/console_composer_bar.py:1244-1254` (`_sync_raw_cli_state`), `:6738-6755` (`set_pending_attachment`), `:455-472` (`_RAW_CLI_PRESENTATION`), `#console-raw-cli-status`, `#console-attachment-indicator`, `#console-command-visible-text`
- **Observed Behavior:** Unlike `#console-send-disabled-reason` and `#console-voice-status`, neither `#console-raw-cli-status` (`w-auto`, no `max-width`) nor `#console-attachment-indicator` (fixed `max-width: 28` + `+4` `✕` action width) consults `_send_reason_width_cap()` or protects `DRAFT_MIN_RENDER_WIDTH` (`32`). Measured live at `80×24` (`row_width = 77`):
  - Typing `! ls` in **armed** Raw CLI mounts `RAW CLI · HOST ACCESS` (`23` cells) beside `18`c left cluster + `33`c actions = `74`c, crushing `#console-command-visible-text` to **`width=2` (`0` inner text cols — renders `'  '`)** while `#console-send-message` displays enabled primary `Run`.
  - Unarmed (`RAW CLI · NOT ARMED`, `21`c) shrinks draft to `width=4` (`' !  '`); locked (`18`c) shrinks draft to `width=7` (`' ! ls  '`).
  - Staging a 24+ char attachment (`18` left + `37` actions + `28` indicator = `83 > 77`) collapses `#console-command-visible-text` to `0` cols; even `"📎 2 files"` leaves only `7` inner text cols.
- **Why It Matters:** Raw CLI runs arbitrary unsandboxed host-user shell commands (`Docs/Architecture/console.md:333-334`). Rendering an active `Run` button while hiding 100% of the command text creates an unacceptable high-stakes execution hazard (e.g., typo in `rm -rf`).
- **Concrete Recommendation:** Enforce one unified horizontal priority budget across **all** inline composer chips (`#console-raw-cli-status`, `#console-attachment-indicator`, `#console-voice-status`, `#console-send-disabled-reason`) guaranteeing `#console-command-visible-text` ≥ `max(55% of row, 32 cells)` per ADR-210 (`210:464`). When `row_width < 110`, never render Raw CLI or attachment badges inline on the draft row: promote Raw CLI danger authority (`HOST SHELL · ARMED`) and named attachment chips (`diagram.png [✕]`) into the 1-row companion deck slot directly above `#console-native-composer` using `$ds-status-error-readable` + `$ds-text-strong`, or compact `#console-raw-cli-status` into the primary action (`Run (Host)`) plus the left focus edge (`border-left: thick $ds-status-error-readable`).

#### F-02 · Worst-Case Vertical Deck Stack Pushes Composer 100% Off-Screen & Collapses Transcript to `0` Rows at `80×24`
- **Severity:** `P0` Critical | **Lens / Heuristic:** Spatial Economics / Aesthetic & Minimalist Design (H8) | **Evidence:** `Verified live/headless` + `Verified in code` | **Prior-Art Status:** `NEW` *(extends `G4-36`)*
- **Location:** `tldw_chatbook/UI/Screens/chat_screen.py:15052-15155` (`compose_content`), `tldw_chatbook/Widgets/Console/console_composer_bar.py:674` (`MAX_DRAFT_ROWS = 8`), `tldw_chatbook/css/features/_console.tcss:957-968`, `tldw_chatbook/css/features/_console_panels.tcss:1751-1760`, `tldw_chatbook/UI/Console_Modules/dispatch_recovery.py:73-104`, `#console-native-composer`, `#console-staged-evidence-strip`, `#console-dispatch-recovery`, `#console-prompt-queue`, `#console-attachment-block`, `#console-status-chips`, `#console-prompt-improvement-recovery`
- **Observed Behavior:** Seven independent deck widgets stack unconditionally in `#console-shell` without a combined height ceiling, and `ConsoleComposerBar.MAX_DRAFT_ROWS = 8` never lowers below `35` viewport rows (violating ADR-210's 3-row compact cap at `<35` rows, `210:495`). Live at `80×24` with all 7 visible: Nav `3` + Header `1` + ControlBar `1` + WorkspaceGrid borders `2` + Staged Evidence `4` + Dispatch Recovery `8+1` + Queue `1` + Attachment Block `1` + Status Chips `1` = `23` rows. `#console-native-composer` (`y=23..32`, `h=9`) and `#console-prompt-improvement-recovery` (`y=31..32`) are pushed **100% off-screen below the footer (`y=23`)**, and `#console-transcript-surface` has **`0` visible rows (`0.0%`)**. At `120×40`, 5 of 7 strips cut transcript from `25` rows (`62.5%`) to `12` (`30.0%`), and all 7 leave only `2–3` rows (`5.0–7.5%`).
- **Why It Matters:** Exactly during multi-failure recovery (interrupted turn + staged sources + queued follow-ups + image mismatch), the operator loses both the transcript they are diagnosing and the composer they need to act.
- **Concrete Recommendation:**
  1. Enforce a compact-viewport draft ceiling in `ConsoleComposerBar`: when `screen.size.height < 35` (`-console-compact`), clamp `MAX_DRAFT_ROWS` to `$ds-size-3` (`3` rows, scrolling internally per ADR-210:495); when `screen.size.height >= 35`, cap at `$ds-size-6` (or `<= 20%` of viewport) when any deck strip is open.
  2. Cap `ConsoleDispatchRecoveryRegion` (`dispatch_recovery.py:77`) to `max-height: $ds-size-3` (1 line copy+warning, 1 compact `$ds-control-height-compact` action row, 1 border/padding row — eliminate `height: 3` buttons and blank margin rows inside the recovery box) and `ConsoleStagedEvidenceStrip` to `max-height: $ds-size-2` at `<35` rows (`1` summary row + `Clear` button).
  3. Introduce a single **Deck Vertical Budget** (`max-height` ≤ `40%` of viewport minus shell chrome): when `>= 2` transient strips are active simultaneously below `35` rows, collapse lower-priority strips into one 1-row priority-ordered summary strip (`! Interrupted turn [Retry] · +2 staged · 3 queued [More ▾]`) so the transcript never drops below `6` rows at `80×24` (`18` rows at `120×40`) and `#console-native-composer` is never pushed off-screen.

#### F-03 · Three Interactive Control-Deck Strips Are 100% Unreachable by Keyboard
- **Severity:** `P0` Critical | **Lens / Heuristic:** Input Ergonomics & Focus Stewardship / User Control & Freedom (H3) | **Evidence:** `Verified live/headless` + `Verified in code` | **Prior-Art Status:** `NEW` *(extends `G4-42`)*
- **Location:** `tldw_chatbook/UI/Screens/chat_screen.py:860-867` (`CONSOLE_FOCUS_REGISTRY`), `:926-949` (`CONSOLE_TAB_REGIONS`, `CONSOLE_FOCUS_PANE_FOR_WIDGET`), `:1925-1946` (`action_focus_next`/`previous`), `#console-staged-evidence-strip` (`#console-staged-evidence-unstage`), `#console-dispatch-recovery` (`#console-dispatch-recovery-*`), `#console-prompt-queue` (`#console-prompt-queue-manage`, `#console-prompt-queue-pause`)
- **Observed Behavior:** `action_focus_next` / `action_focus_previous` restrict `Tab`/`Shift+Tab` strictly to the ancestor tuple in `CONSOLE_TAB_REGIONS`, and `F6`/`Shift+F6` cycle only `CONSOLE_FOCUS_REGISTRY`. Neither tuple includes `#console-staged-evidence-strip`, `#console-dispatch-recovery`, or `#console-prompt-queue`. Verified live via full `Tab`, `Shift+Tab`, `F6`, and `Shift+F6` sweeps: zero keyboard paths reach `Clear` (sole un-stage control), `Retry response` / `Discard` (sole recovery controls when dispatch recovery blocks all sends), or `Manage` / `Pause` / `Resume` (sole queue controls), and none have command-palette or slash-command equivalents.
- **Why It Matters:** Directly violates `PRODUCT.md` Accessibility ("Design for keyboard-first use... recovery actions should remain visible and reachable") and ADR-098 (`Every queued prompt remains... pausable`). When `#console-dispatch-recovery` appears, a keyboard-only user is **permanently deadlocked** — sending is blocked until they click a button they can never focus.
- **Concrete Recommendation:** Add `"console-staged-evidence-strip"`, `"console-dispatch-recovery"`, `"console-prompt-queue"`, `"console-attachment-block"`, and `"console-status-chips"` into a unified **Composer Deck** region in `CONSOLE_TAB_REGIONS` and `CONSOLE_FOCUS_PANE_FOR_WIDGET` (ordered top-to-bottom matching visual reading order, separated from the top header/control bar per ADR-210 rule 9). Additionally register palette twins (`Console: Clear staged evidence`, `Console: Manage prompt queue`, `Console: Retry / Discard interrupted turn`) so no deck action is ever mouse-only.

#### F-04 · `ConsoleComposerMenuModal` Clips 2–5 Actions Off-Screen Without Scrolling (`80×24` & `120×40`) and Ignores `Up`/`Down` Arrows
- **Severity:** `P0` Critical | **Lens / Heuristic:** Discoverability & Keyboard Ergonomics / Flexibility & Efficiency (H7) | **Evidence:** `Verified live/headless` + `Verified in code` | **Prior-Art Status:** `NEW` *(extends `G1-35`)*
- **Location:** `tldw_chatbook/Widgets/Console/console_composer_menu_modal.py:258-293` (`DEFAULT_CSS`), `:342-370` (`compose`), `#console-composer-menu`, `.console-composer-menu-item`
- **Observed Behavior:** `#console-composer-menu` is a plain `Vertical` (`width: 56; height: auto`, **no `max-height`, no `VerticalScroll`, `max_scroll_y = 0`**) filled with `height: 3` buttons plus `2`-row `.console-composer-menu-reason` lines. Measured live:
  - Empty draft (8 items): `h = 35` → clips 2 items at `80×24`.
  - Non-empty draft (10 items): `h = 41` → clips 4 items at `80×24` AND clips `Buddy…` at `120×40`!
  - Staged image (10 items): `h = 39` → clips 4 items at `80×24`.
  - Temporary chat + draft (11 items): `h = 48` → clips **5 of 11 items** at `80×24` (`Save as Chatbook`, `Generate Image`, `Generate Caption`, `Impersonate`, `Buddy…`) AND clips `Impersonate` & `Buddy…` at `120×40`!
  - Furthermore, `ConsoleComposerMenuModal` binds only `escape` (`:296`): pressing `Up` or `Down` arrows inside the menu does **nothing** (`focus` stays pinned on item 0; only `Tab`/`Shift+Tab` navigates).
- **Why It Matters:** Essential actions (`Attach file`, `Library access…`, `Save as Chatbook`, `Generate Image`, `Impersonate`, `Buddy…`) vanish below the bottom viewport edge on standard terminals, and vertical menus where `Up`/`Down` fail violate basic TUI muscle memory (cf. `ConsoleCommandPopup`, `OptionList`, `Ctrl+K`).
- **Concrete Recommendation:**
  1. Switch `.console-composer-menu-item` from `height: $ds-control-height` (`3`) to `height: $ds-control-height-compact` (`1` row per dense-form convention, cutting menu height by ~60% from `35–48` rows to `15–22` rows).
  2. Wrap the action rows inside a `VerticalScroll` container capped at `max-height: 80vh` (matching `Switch model` `$ds-percent-80` in `_variables.tcss:198`) with a pinned title and bottom `Esc` hint.
  3. Bind `up`/`down`/`j`/`k`/`home`/`end` on `ConsoleComposerMenuModal` to cycle enabled buttons cleanly (and show `▼ more` fold indicator per `DESIGN.md:317-320` whenever `max_scroll_y > 0`).

#### F-05 · `ConsoleCommandPopup` Ignores Mouse Clicks & Occludes `#console-attachment-block` and `#console-dispatch-recovery`
- **Severity:** `P0` Critical | **Lens / Heuristic:** Multimodal Feedback & Spatial Economics / Consistency (H4) & Error Recovery (H9) | **Evidence:** `Verified live/headless` + `Verified in code` | **Prior-Art Status:** `NEW`
- **Location:** `tldw_chatbook/Widgets/Console/console_command_popup.py:69-72` (`OptionList(id="console-command-popup-options")`), `:172-183` (`reposition()`), `tldw_chatbook/UI/Screens/chat_screen.py` (no `@on(OptionList.OptionSelected, "#console-command-popup-options")` handler)
- **Observed Behavior:**
  1. **Dead mouse selection:** `#console-command-popup-options` emits `OptionList.OptionSelected` when clicked, but neither `ConsoleCommandPopup` nor `ChatScreen` handles it anywhere in the repository (`rg` verified zero handlers). Clicking a slash suggestion highlights it and does nothing.
  2. **Recovery strip occlusion:** `ConsoleCommandPopup.reposition()` (`:173-177`) checks only `("#console-status-chips", "#console-staged-evidence-strip", "#console-prompt-queue")`. Verified live: when `#console-attachment-block` is visible without staged evidence above it, the popup directly covers `#console-attachment-block` (`y=20..21` at `80×24`, `y=34..35` at `120×40`); when `#console-dispatch-recovery` is visible at `120×40`, the popup (`y=27..35`) **completely covers `#console-dispatch-recovery` (`y=26..34`)**.
- **Why It Matters:** Pointer/hybrid users hitting `/` and clicking a command experience a silently broken popup, and operators typing `/model` to resolve a non-vision image block or `/help` during dispatch recovery lose sight of the very blocker they are trying to fix.
- **Concrete Recommendation:**
  1. Handle `@on(OptionList.OptionSelected, "#console-command-popup-options")` inside `ConsoleCommandPopup` (posting a typed `SuggestionSelected(suggestion)` message consumed by `ChatScreen._accept_console_command_popup()`, then restoring focus to `#console-native-composer`).
  2. Expand `reposition()`'s strip list to every deck sibling (`#console-status-chips`, `#console-staged-evidence-strip`, `#console-dispatch-recovery`, `#console-prompt-queue`, `#console-attachment-block`), and clamp `height = min(len(suggestions), MAX_VISIBLE_ROWS, max(3, bottom_y - 3))` so the popup never clips past the nav bar on short screens.

#### F-06 · Severe WCAG Contrast Collapses (`1.08:1–1.51:1` Light Themes, `1.94:1–2.56:1` Placeholder/Ghost, `2.26:1–3.78:1` Buttons/Voice) + Dead `rgb(245,245,245)` Landmine
- **Severity:** `P1` High | **Lens / Heuristic:** Visual Craft, Contrast & Accessibility / Consistency & Standards (H4) | **Evidence:** `Verified live/headless` + `Verified in code` | **Prior-Art Status:** `STILL_OPEN` + `REGRESSION` *(`GAP3-01`, `GAP3-13`, `G4-41`; `#console-attachment-block-copy` regressed in TASK-33620.2)*
- **Location:** `tldw_chatbook/css/features/_console.tcss:976` (has-draft border), `:1094` (`.console-send-disabled-reason`), `:1113, 1120` (`.console-voice-status`), `:2599-2603` (`.console-composer-menu-item:disabled`), `tldw_chatbook/css/features/_console_panels.tcss:1272` (`#console-prompt-improvement-status`), `:1833` (`#console-attachment-block-copy`), `tldw_chatbook/Widgets/Console/console_composer_bar.py:720, 3589, 3591, 4179` (`bright_black`), `tldw_chatbook/css/components/_buttons.tcss:31-46`
- **Observed Behavior (all measured live from Textual compositor RGB strips):**
  - **Light-theme raw decorative status tokens (`1.08:1`–`1.51:1` — effectively invisible!):**
    - `#console-prompt-improvement-status` (`Draft improved`, uses `$ds-status-ready` = `$success`): **`1.08:1`** `textual-light`, **`1.10:1`** `paper_light`, **`4.38:1`** `textual-dark`, **`4.20:1`** `NO_COLOR`.
    - `.console-send-disabled-reason` blocked warning (`$ds-status-warning` = `$warning`): **`1.38:1`** `textual-light`, **`1.19:1`** `paper_light`.
    - `#console-attachment-block-copy` (`$ds-status-warning`): **`1.27:1`** `textual-light`, **`1.47:1`** `paper_light`.
    - `#console-native-composer.console-composer-has-draft` `border-left` (`$ds-status-ready`): **`1.51:1`** `textual-light`, **`1.50:1`** `paper_light` (fails WCAG 1.4.11 `3.0:1`).
  - **Hardcoded Rich `"bright_black"` placeholder & ghost text:** Paints fixed `#625E4C` (dark/HC) / `#777777` (light) regardless of theme — **`1.94:1`** `high_contrast_yellow_black`, **`2.56:1`** `textual-dark`, **`2.57:1`** `NO_COLOR`, **`3.14:1`** `textual-light`, **`3.39:1`** `paper_light` (fails AA `4.5:1` across all 5 tested modes, fails `3.0:1` on all dark/HC themes).
  - **Voice strip & button focus/rest failures:**
    - `.console-voice-status` (`$ds-status-running` / `$ds-status-error`): **`3.68:1`** listening / **`3.06:1`** error on `textual-dark`; **`3.82:1`** / **`3.11:1`** / **`3.14:1`** error on light/HC; **`2.86:1`** / **`2.38:1`** on `NO_COLOR`.
    - Primary `Send`: **`3.44:1`** rest (`textual-light`), **`3.78:1`** focus (`textual-dark`, `#DDEDF9` on `#0178D4`).
    - `high_contrast_yellow_black`: ALL focused secondary buttons (`Composer ▾`, `Menu`, `Dictate`, `Redirect`, `Stop`, `✕`, `Undo`, `Review changes`) drop to **`3.55:1`** (`#EEEEEE` on `#7D7D7D`), `Stop` rest is **`4.02:1`**, and disabled focused `Dictate` drops to **`2.26:1`** (**`2.85:1`** on `textual-light`).
  - **Dead ADR-150 landmine:** `_console.tcss:2599-2603` still contains raw `color: rgb(245,245,245);` (violating ADR-150; currently masked only because `_buttons.tcss:52-60` `Button.-style-default:disabled` has higher specificity `(0,2,1) > (0,2,0)`).
- **Why It Matters:** Light-theme and low-vision users literally cannot read blocked-send reasons, image-mismatch explanations, or `Draft improved` status, and high-contrast users get *lower* contrast on placeholders (`1.94:1`) and focused buttons (`3.55:1`) than dark-theme users.
- **Concrete Recommendation:**
  1. Replace raw decorative status foregrounds on text with readable tokens per `design-language.md §3.4`:
     - `.console-send-disabled-reason` & `#console-attachment-block-copy` → `$ds-status-warning-readable` (`$text-warning`, already proven `4.86:1`–`16.32:1` on `.console-composer-menu-reason`).
     - `.console-voice-status-error` → `$ds-status-error-readable` (`$text-error`); `.console-voice-status` listening → `$ds-active-fg` (`$text-primary`).
     - Add `$ds-status-ready-readable: $text-success;` to `_variables.tcss` and apply it to `#console-prompt-improvement-status` and `.console-composer-has-draft` `border-left` (ensuring `>= 3:1` in `themes.py::ensure_readable_text_hues`).
  2. Replace hardcoded `"bright_black"` in `console_composer_bar.py:720, 3589, 3591, 4179` with theme-resolved `$ds-text-placeholder` (`$text-muted`, which already clears `4.55:1–6.77:1` across all 5 themes — differentiate ghost text from live text via `italic` + `$ds-text-placeholder` rather than unreadable dark grey).
  3. Delete the dead `rgb(245,245,245)` rule at `_console.tcss:2599-2603` and extend `test_design_token_governance.py` to reject `rgb(...)` literals alongside `#hex`.
  4. Audit `$tldw-focus-fill` on `high_contrast_yellow_black` and `Button.-primary:focus` on `textual-dark` / rest on `textual-light` in `themes.py::ensure_readable_text_hues` to enforce `>= 4.5:1` label contrast.

#### F-07 · Horizontal Cell Budget Violates `32`-Cell Draft Floor at `80×24`, Wastes `14–26` Cells, Snaps `+32c`, and Hides `Redirect` Below `150` Cols
- **Severity:** `P1` High | **Lens / Heuristic:** Spatial Economics / Aesthetic & Minimalist Design (H8) | **Evidence:** `Verified live/headless` + `Verified in code` | **Prior-Art Status:** `STILL_OPEN` + `BY_DESIGN_CHALLENGE` *(`G1-34`, `G1-23`, `G1-47`; `Redirect` threshold `NEW` from TASK-33625.1)*
- **Location:** `tldw_chatbook/Widgets/Console/console_composer_bar.py:401-483` (`BASE_ACTIONS_WIDTH`, `send_button_width_for`), `:694-701` (`DRAFT_MIN_RENDER_WIDTH`, `LEFT_CLUSTER_WIDTH`), `:1014-1068` (`_actions_row_width`, `_redirect_fits`), `:2301-2344` (`_send_reason_width_cap`), `#console-composer-collapse`, `#console-composer-actions`, `#console-send-disabled-reason`
- **Observed Behavior:**
  - `send_button_width_for()` (`:475-483`) pins `#console-send-message` permanently to **`14` cells** (`"Preparing..."` + 2) even for 4-char `"Send"`, and `_actions_row_width()` reserves `6` cells for hidden `Stop` at idle → **`33` cells total (`14` cells of dead air/padding at rest)**. At `160×45`/`220×50`, `_redirect_fits()` reserves another `10` cells for hidden `Redirect` → **`43` cells (`16` cells of dead right air at rest)**.
  - Meanwhile, `#console-composer-collapse` (`Composer ▾`, retired by ADR-210) consumes `12` permanent left-cluster cells (`LEFT_CLUSTER_WIDTH = 18`).
  - **At `80×24` (`row_width = 77`):** `77 - 18 - 33 - 1 = 25` outer / **`23` inner text cells** — permanently below the composer's own `32`-cell floor (`DRAFT_MIN_RENDER_WIDTH`) in every state, AND `_send_reason_width_cap()` returns `0`, silently hiding **all** inline blocker and dictation status (`Recording…`, `Transcribing…`, voice errors) at `80×24`.
  - **At `100×30` empty:** `#console-send-disabled-reason` shrinks to `12` cells and paints meaningless `"Send disa…"`.
  - **At `120×40`:** Typing character 1 hides `"Send disabled: type a message"` (`31`c), abruptly snapping the draft container from `33` to `65` cells (`+32`c reflow). And `_redirect_fits()` requires `18 + 43 + 2 + 32 + 52 = 147` inner cells (~**`150` terminal columns**, `154` with attachment), keeping `Redirect` invisible on `80`, `100`, AND `120` cols!
- **Why It Matters:** Zero-jitter button stability (`TASK-25826`) was purchased by starving the primary work area (the draft) on every terminal `<= 120` cols and banning `Redirect` from the most common desktop width (`120×40`).
- **Concrete Recommendation:**
  1. Execute ADR-210 Step 1: retire `#console-composer-collapse` (`+12` cols immediately; `Ctrl+Shift+F` Focus mode owns transcript expansion), delete the idle `"Send disabled: type a message"` nag (eliminates the `+32c` first-keystroke snap and `"Send disa…"` garbage), and move `Preparing…` / `Queue full` / `| $` out of `#console-send-message`'s label into the status/consequence slot.
  2. Morph the primary action slot cleanly (`Send` ↔ `■ Stop ▾` while running, `Queue` beside it when a draft exists; `Dictate ▾` folds into `Menu ▾` below `100` cols unless capturing) so `Send` shrinks from `14`c to `6`c (`8`c for `■ Stop ▾`), reclaiming **`26`–`30` cells** at `80×24` (raising draft width from `23` inner cols to **`49–53` cols — `65%` of the terminal!**) and enabling inline `Redirect` at `120×40`.

#### F-08 · State-Machine Contradictions Between Visual Controls and Actual `Enter`/Click Dispatch
- **Severity:** `P1` High | **Lens / Heuristic:** State Clarity & Multimodal Feedback / Visibility of System Status (H1) & Error Prevention (H5) | **Evidence:** `Verified in code` + `Verified live/headless` | **Prior-Art Status:** `NEW` *(partially extends `GAP4-06`; false ack from TASK-33620.5)*
- **Location:** `tldw_chatbook/UI/Screens/chat_screen.py:21924-21955` (`on_key` Enter branch), `tldw_chatbook/UI/Console_Modules/send_acknowledgement.py:460-488` (`_acknowledged_text`), `tldw_chatbook/UI/Console_Modules/prompt_queue.py:266-269` (`derive_prompt_queue_presentation`), `tldw_chatbook/Chat/console_prompt_queue_coordinator.py:1480-1486` (`admit`), `tldw_chatbook/Widgets/Console/console_composer_bar.py:2669-2722` (`sync_action_state`)
- **Observed Behavior:** Four distinct places where the UI advertises one state while dispatch does the opposite:
  1. **False `Sending…` flash on disabled `Send`:** `ChatScreen.on_key` (`:21937`) checks `if not send_button.display:` — intentionally ignoring `send_button.disabled` — and `_acknowledged_text()` (`send_acknowledgement.py:479-486`) checks only `accepted_live_turn`, `occupies_slot`, `queued_count`, `is_stop_allowed`, and `blocked_turn_reason(controller)`. It **omits provider-setup blockers, vision-attachment blockers, and emergency-stop hold**. Pressing `Enter` when `Send` is disabled due to any of those flashes `"Sending…"` + a synthetic pending user turn before rolling it back and appending a System error row.
  2. **Enabled primary `Queue | $` when attachments or staged evidence are active:** During an active run, `derive_prompt_queue_presentation` sets `send_label = "Queue", send_enabled = True`, and `sync_action_state` paints an enabled primary `Queue | $` button — even when pending attachments or staged Library evidence exist — while `ConsolePromptQueueCoordinator.admit()` (`:1480-1486`) unconditionally rejects (`"Remove attachments or staged evidence before queueing."`).
  3. **Enabled primary `Locked` CTA in Raw CLI:** When typing `! ls` with Raw CLI `locked` (default posture), `console_composer_bar.py:2672-2673, 2722` sets `send_ready = True`, painting `#console-send-message` as an **enabled primary button labeled `Locked`** (`disabled=False, variant="primary"`) that always refuses on Click or `Enter`.
  4. **Enabled primary `Run` on empty `! `:** Typing only `"! "` yields `has_draft = True` (`"!".strip()` is truthy), painting enabled primary `Run` that fails with `_EMPTY_REFUSAL`.
- **Why It Matters:** Every primary-styled button that fails on click erodes user trust in visual affordances, and a fake `Sending…` flash on a blocked/emergency-stopped session makes operators panic that a request leaked to a provider or bypassed emergency stop.
- **Concrete Recommendation:**
  1. Route `_acknowledged_text()` and `sync_action_state()` through **one shared `derive_composer_dispatch_gate()` predicate** that checks setup blocker, attachment vision blocker, emergency-stop hold, queue-with-rider block (`has_staged_rider`), Raw CLI authority (`locked`), and empty Raw CLI payload (`not draft[2:].strip()`).
  2. Disable `#console-send-message` (default variant, never `primary`) for `Locked`, empty `! `, and active-run-with-attachment/staged-evidence (with explicit inline/consequence copy `"Attachments can't be queued — wait or remove"`).
  3. On `Enter` while disabled, skip `ack.begin()` entirely (zero fake `Sending…` flash) and surface the exact single-source blocker notice or focus the recovery action.

#### F-09 · `Ctrl+C` Silently Destroys Unselected Drafts (ADR-299 Rule 2 Violation) & Readline Key Collisions
- **Severity:** `P1` High | **Lens / Heuristic:** Input Ergonomics & Mental Model / Error Prevention (H5) & Consistency (H4) | **Evidence:** `Verified live/headless` + `Verified in code` | **Prior-Art Status:** `NEW` + `BY_DESIGN_CHALLENGE`
- **Location:** `tldw_chatbook/Widgets/Console/console_composer_bar.py:432` (`EXPAND_TOKEN_KEY = "ctrl+e"`), `:5088-5096` (`ctrl+e`, `ctrl+a`), `:5167-5172` (`ctrl+w`), `:5182-5199` (`ctrl+u`, `ctrl+c`), `tldw_chatbook/UI/Screens/chat_screen.py:1706` (`ctrl+k`), `:21914-21923`
- **Observed Behavior:**
  - Verified live: pressing `Ctrl+C` on a focused, unselected draft (`"do not lose this text"`) **silently erases the entire draft to `""`** with zero toast or confirmation (`console_composer_bar.py:5190-5199`). Only if the user first pressed `Ctrl+A` does `Ctrl+C` copy.
  - `Ctrl+U` (`:5182-5189`) calls `clear_draft(record_history=True)`, wiping text **after** the caret as well as before it (Readline `Ctrl+U` kills caret-to-BOL only).
  - `Ctrl+A` (`:5092-5096`) selects all instead of Readline BOL; `Ctrl+E` (`:5088-5091`) expands collapsed paste tokens instead of Readline EOL (and is a silent no-op at EOL with no paste token); `Ctrl+K` (`chat_screen.py:1706`) opens the session switcher instead of Readline kill-to-EOL.
- **Why It Matters:** ADR-299 Rule 2 explicitly forbids binding `ctrl+c`, `ctrl+a`, `ctrl+w` for app-invented semantics because terminal/editor users hit `Ctrl+C` by reflex to copy or abort a run (never expecting it to delete a multi-paragraph prompt!), and Readline users hit `Ctrl+A`/`Ctrl+E`/`Ctrl+U` hundreds of times per day. Because `Ctrl+Z` is unadvertised in the footer, users who lose a draft to `Ctrl+C` assume their work is gone forever.
- **Concrete Recommendation:**
  1. **Immediately stop `Ctrl+C` from clearing the draft:** when unselected and focused, either copy the whole draft (with toast `"Copied draft"` — harmless!) or no-op with a 1-line hint (`"Press Ctrl+G to stop a run, or Ctrl+U to clear line"`). Reserve explicit full-draft clear for `Ctrl+Shift+Backspace` (or `Ctrl+A` then `Backspace`), and make `Ctrl+U` kill from caret to start of current line (standard Readline), with undo toast `"Draft cleared — Ctrl+Z to undo"` whenever `> 20` chars are cleared at once.
  2. Revisit `BY_DESIGN_CHALLENGE` on `Ctrl+E`: move collapsed-token expand to `Alt+E` (or `Ctrl+O`? No, `Ctrl+O` is settings — use `Ctrl+Space` or `Alt+E`, or `Ctrl+E` ONLY when caret is directly adjacent to a collapsed token, falling back to end-of-line everywhere else!).

#### F-10 · Hover-Only Next-Send Pricing (`Send | $` / `Queue | $`) Excludes Keyboard-Only Users
- **Severity:** `P1` High | **Lens / Heuristic:** State Clarity & Equity / Recognition Rather Than Recall (H6) | **Evidence:** `Verified in code` + `HCI judgment` | **Prior-Art Status:** `STILL_OPEN` + `BY_DESIGN_CHALLENGE` *(`G1-20`, `G4-51`; retired by accepted ADR-210 Step 1)*
- **Location:** `tldw_chatbook/Widgets/Console/console_composer_bar.py:2447-2547` (`_refresh_send_price_for_pointer`, `on_enter`/`on_leave`), `:2698-2700`, `tldw_chatbook/UI/Console_Modules/send_price.py:151-240`
- **Observed Behavior:** Every priced draft appends `| $` to `#console-send-message` (`Send | $` / `Queue | $`), visually promising a cost estimate — but `_derive_send_price_tooltip()` is wired exclusively to mouse pointer hover (`_pointer_is_on_send` + Textual's 0.5s hover delay). Focusing `Send` via `Tab` never reveals the price, and no hint connects `| $` to `Ctrl+Shift+P` / `/context`.
- **Why It Matters:** Violates `PRODUCT.md` ("Design for keyboard-first use") and ADR-071's mobile/keyboard parity notes. Keyboard-only operators see a cryptic `| $` icon they can never inspect, while it adds visual noise to the primary action label.
- **Concrete Recommendation:** Ship ADR-210 Step 1 & Step 5: strip `| $` from `#console-send-message` (`Send` / `Queue` only) and surface `next ~$0.04` directly in the persistent status strip's `Context` slot (`ctx 7% · $0.38 · next ~$0.04`, activatable via keyboard to open `Chat details ▸ Usage & cost`). Until Step 5 ships, trigger a debounced cost readout in the status strip or a focus-triggered tooltip/announcement when `#console-send-message` receives keyboard focus.

#### F-11 · Library Access Policy Vanished From Persistent Console Chrome & Palette (ADR-079 / ADR-210 Regression)
- **Severity:** `P1` High | **Lens / Heuristic:** Information Architecture / Visibility of System Status (H1) | **Evidence:** `Verified in code` + `Verified live/headless` | **Prior-Art Status:** `REGRESSION`
- **Location:** `tldw_chatbook/Widgets/Console/console_status_chips.py:3-5` (removal comment), `tldw_chatbook/Widgets/Console/console_composer_menu_modal.py:165-169` (`ACTION_LIBRARY_ACCESS`), `tldw_chatbook/Widgets/Console/console_control_bar.py:142-157, 373` (hidden compat `#console-rag-label`), `tldw_chatbook/UI/Console_Modules/console_command_provider.py` (no palette entry)
- **Observed Behavior:** `TASK-35160` deleted the Library policy segment (`Library · Auto {off|on} · Agent {blocked|allowed}`) from `ConsoleStatusChips` and moved it behind `Menu` → `Library access…` (`console_composer_menu_modal.py:165-169`), **before** ADR-210 Step 2's header Library chip shipped. On current `HEAD`, Library auto-search and agent-access policy are **invisible anywhere on the default Console screen** (hidden inside a modal menu with no `Ctrl+P` palette twin and no visible current-state summary on the `Menu` row itself).
- **Why It Matters:** Directly violates ADR-079's always-visible authority guarantee, ADR-210 Rule 7 ("No removal before relocation"), and `PRODUCT.md` Principle 2 ("make source authority visible"). Operators cannot tell before pressing `Enter` whether Auto-RAG will silently query their Library or whether the agent is permitted to call Library search tools.
- **Concrete Recommendation:** Restore the compact `Library · Auto {off|on} · Agent {blocked|allowed}` authority readout to the Console header (`#console-workbench-header`, and into the status strip in Focus mode per ADR-210 Step 2 & ADR-079), add a `Console: Library access…` palette entry, and until relocated, append the live state to the Menu row (`Library access · Auto off / Agent blocked…`) so opening `Menu` immediately shows current policy.

#### F-12 · Disjoint `CONSOLE_TAB_REGIONS` Reading Order & `ConsoleSetupModal` Swallowing `Space`
- **Severity:** `P1` High | **Lens / Heuristic:** Focus Stewardship / Consistency & Standards (H4) & User Control (H3) | **Evidence:** `Verified live/headless` + `Verified in code` | **Prior-Art Status:** `STILL_OPEN` (`G4-42` Tab order) + `NEW` (`ConsoleSetupModal` Space bug)
- **Location:** `tldw_chatbook/UI/Screens/chat_screen.py:926-949` (`CONSOLE_TAB_REGIONS`, `CONSOLE_FOCUS_PANE_FOR_WIDGET`), `tldw_chatbook/Widgets/Console/console_setup_modal.py:398-421` (`on_key`)
- **Observed Behavior:**
  1. `CONSOLE_TAB_REGIONS[0]` bundles bottom `#console-native-composer` (`y=37`) with top `#console-workbench-header` (`y=3`) and `#console-control-bar` (`y=4`), while visually adjacent `#console-status-chips` (`y=35`) is exiled to Transcript's Tab region (`CONSOLE_TAB_REGIONS[2]`). Verified live: pressing `Tab` past `Dictate` teleports focus 33 rows upward to `Speak replies`, and reaching `#console-status-text` from the composer requires `F6` → `F6` → `Tab`.
  2. `ConsoleSetupModal.on_key` (`:410-414`) consumes every `character.isprintable()` without excluding `"space"` or modified chords (`alt+m`, etc.). Because plain Textual `Button` does not bind `space`, pressing `Space` on the focused `Set up provider` button bubbles to `ConsoleSetupModal.on_key`, firing `"Typing is locked until setup finishes — press Enter to use the highlighted action."` instead of activating the button.
- **Why It Matters:** Breaks `DESIGN.md:131` ("Focus order follows the visual reading order"), ADR-210 Rule 9 (five-region F6 ring: Top → Chats → Transcript → Inspect → Composer region), and standard ARIA/TUI `Space`-activates-button ergonomics (which `ComposerControlButton` explicitly honors at `console_composer_bar.py:510`).
- **Concrete Recommendation:**
  1. Split `CONSOLE_TAB_REGIONS` and `CONSOLE_FOCUS_REGISTRY` into ADR-210's 5 reading-order regions: `(1) Top` (`#console-workbench-header`, `#console-control-bar`, `#console-native-tab-strip`), `(2) Left Rail`, `(3) Transcript`, `(4) Inspector Rail`, `(5) Control Deck` (`#console-staged-evidence-strip`, `#console-dispatch-recovery`, `#console-prompt-queue`, `#console-attachment-block`, `#console-status-chips`, `#console-native-composer`).
  2. In `ConsoleSetupModal`, bind `Binding("space", "press", ...)` on its action buttons (or reuse `ComposerControlButton` / exclude `event.key == "space"` and `_is_modified_chord(event.key)` in `on_key:410`).

#### F-13 · Custom `Static` Draft Editor Lacks Multiline Editing Essentials, Clobbers 3-Line Drafts on `Up`-at-Row-0, Omits Bottom Overflow Cue, and Renders Blank Row 0 on Leading-`\n` Pastes
- **Severity:** `P2` Medium | **Lens / Heuristic:** Input Ergonomics / Match Real World (H2) & Flexibility (H7) | **Evidence:** `Verified live/headless` + `Verified in code` | **Prior-Art Status:** `NEW` + `BY_DESIGN_CHALLENGE`
- **Location:** `tldw_chatbook/Widgets/Console/console_composer_bar.py:944` (dead `_draft_selection_range`), `:5097-5142` (`handle_console_key` nav), `:5769-5860` (`_move_cursor_vertical`), `:5971-5988` (`move_cursor_home`/`end`), `:3540-3583` (`_draft_renderable` windowing)
- **Observed Behavior:**
  - **Missing editor staples:** No partial text selection (`_draft_selection_range` is never assigned anywhere; Shift+Arrow/mouse drag absent), no `Ctrl+X` cut / partial copy, no word navigation (`Ctrl+Left`/`Right`, `Alt+B`/`F`), no forward word-delete (`Alt+D`/`Ctrl+Delete`), no per-line `Home`/`End` (jumps to index `0`/`len`), and no vertical goal-column memory (caret drifts left across shorter/CJK rows).
  - **Surprising history clobber:** Verified live on a 3-line draft (`"line one\nline two\nline three"`): pressing `Up` from row 2 → 1 → 0, then one extra `Up` at row 0 **replaces the entire 3-line draft with prompt history**; `Down` restores the draft but jumps caret to index `28` (end of line 3) instead of row 0 (`8`).
  - **Asymmetric multiline scroll cue:** Verified live on a 12-line draft capped at 8 rows: scrolled to bottom shows top cue `... L5`, but scrolled to top (`L1..L8`) shows **zero bottom overflow indicator** that `L9..L12` exist below.
  - **Leading-`\n` paste defect:** Verified live pasting `"\nlead_nl..."` (861 chars): renders `'\nPasted text | 861 characters | Ctrl+E expand'` at `h=2` with a completely empty Row 0.
- **Why It Matters:** Solo builders write multi-paragraph prompts and paste multi-line diffs/logs constantly (`PRODUCT.md`). Every missing editing reflex (`Ctrl+Left`, per-line `Home`, Shift+Arrow) slows composition and makes a 7,213-line bespoke `Static` editor feel rougher than standard terminal inputs.
- **Concrete Recommendation:**
  1. *Quick ergonomic wins on current widget:* add `Ctrl+Left`/`Ctrl+Right` (`Alt+B`/`Alt+F`) word navigation, per-line `Home`/`End` (with `Ctrl+Home`/`Ctrl+End` for whole draft), goal-column retention on `Up`/`Down`, symmetric bottom overflow cue (`... +4 lines` or `↓ 4 more` on row 8 when lines exist below), strip leading `\n` inside collapsed paste chip display labels (preserving canonical `\n` in payload), and guard history recall so `Up` at row 0 of a **multi-line** unsent draft does NOT clobber the draft unless empty or single-line (use `Alt+Up`/`Alt+Down` or `Ctrl+R` for explicit history recall during multiline drafts, and restore exact prior caret index on `Down`).
  2. *Strategic `BY_DESIGN_CHALLENGE`:* evaluate extracting the `7,213`-line `ConsoleComposerBar` text engine onto a thin subclass of Textual's native `TextArea` (or a dedicated `ConsoleDraftModel` + selection range) to regain partial selection, copy/cut, and native word/line movement without reinventing a text editor in `Static`.

#### F-14 · Destructive Bulk-Wipe `✕` Attachment Control Is Spatially Divorced From `📎` Indicator and Has No Undo or Per-File Remove
- **Severity:** `P2` Medium | **Lens / Heuristic:** High-Stakes Affordances / Error Prevention (H5) & User Control (H3) | **Evidence:** `Verified in code` + `HCI judgment` | **Prior-Art Status:** `STILL_OPEN` *(`G1-38`; addressed in ADR-210 Step 2)*
- **Location:** `tldw_chatbook/Widgets/Console/console_composer_bar.py:6738-6761` (`set_pending_attachment`), `:7114-7124` (`#console-clear-attachment`), `tldw_chatbook/UI/Screens/chat_screen.py:19735-19754`
- **Observed Behavior:** `#console-attachment-indicator` (`📎 3 files`) renders left of `Send`, while `#console-clear-attachment` (`✕`, `w-4`) sits 33+ cells away at the far right edge beside `Stop`/`Dictate`. Clicking `✕` immediately calls `store.clear_pending_attachment()`, wiping all up to 5 staged files with no individual removal and no undo.
- **Why It Matters:** Violates Gestalt proximity (the `✕` sits next to `Stop`/`Dictate`, not the attachment label) and `DESIGN.md` Error Prevention (one misclick next to `Stop` destroys 5 carefully staged attachments with zero recovery).
- **Concrete Recommendation:** Ship ADR-210 Step 2's named attachment chips (`diagram.png [✕]  notes.md [✕]`) in the 1-row companion deck strip directly above the composer (each chip focusable with its own `✕`, plus an undo toast `"Removed diagram.png — Undo"`). Remove `#console-clear-attachment` from `#console-composer-actions` (also freeing `4` action-row cells).

#### F-15 · `ConsoleStatusChips` Displays 4–5 Zero/Default Values and Clips Mid-Word at `80`, `100`, `120`, and `160` Cols
- **Severity:** `P2` Medium | **Lens / Heuristic:** Spatial Economics & Signal-to-Noise / Aesthetic & Minimalist Design (H8) | **Evidence:** `Verified live/headless` + `Verified in code` | **Prior-Art Status:** `STILL_OPEN` *(`G1-05`; `TASK-35160` added arrows without shortening the 147–163c line)*
- **Location:** `tldw_chatbook/Widgets/Console/console_status_chips.py:659-729` (`_build_segments`), `:821-869` (`compose`), `#console-status-chips`, `#console-status-text`
- **Observed Behavior:** At rest on a default chat, `ConsoleStatusText` renders `147–163` columns (`Provider: OpenAI · Model: gpt-5.6-terra · System Prompt: off · Assistant: General · Sources: 0 · Approvals: 0 pending · Current $0.00 · On next send —`), filling over half the line with zero/default noise. Verified live: it overflows with mid-word clipping at **`80×24`** (`Assistant: ◀ ▶`, `max_scroll_x=73`), **`100×30`** (`Sources: 0◀ ▶`, `53`), **`120×40`** (`Approvals: 0 pend◀ ▶`, `49`), and **`160×45`** (`On ne◀ ▶`, `9`), fitting whole **only at `220×50`**.
- **Why It Matters:** High-value dynamic segments (`Approvals`, `Scope`, `Cost`) sit off the right edge behind horizontal scroll arrows on every standard laptop/split terminal (`80–160` cols), directly contravening ADR-210 Rule 4 ("Static/default facts earn no persistent cell") and never-clip degradation.
- **Concrete Recommendation:** Ship ADR-210 Step 5's four fixed slots (`Run` · `provider/model` · `ctx % · $spent · next ~$est` · non-default `Flags` only) with whole-slot compaction and a focusable `+N ▾` overflow instead of mid-word horizontal scrolling. Hide `System Prompt: off`, `Assistant: General`, `Sources: 0`, and `Approvals: 0 pending` at default/zero values immediately — that single cleanup drops the idle strip from `163` cols to **~`58` cols** (fits `80×24` with zero scrolling!).

#### F-16 · Discoverability & IA Breakdown: Flat Ungrouped `Menu` and `Ctrl+Shift+F`-Led Footer Clipping `Enter`
- **Severity:** `P2` Medium | **Lens / Heuristic:** Discoverability & Cognitive Load / Recognition Rather Than Recall (H6) & Help (H10) | **Evidence:** `Verified live/headless` + `Verified in code` | **Prior-Art Status:** `STILL_OPEN` *(`G1-35`, `G1-18`, `G1-46`, `G3-42`, `G1-48`)*
- **Location:** `tldw_chatbook/Widgets/Console/console_composer_menu_modal.py:66-219` (`build_composer_menu_entries`), `tldw_chatbook/UI/Screens/chat_screen.py:1025-1061` (`CONSOLE_WORKBENCH_SHORTCUTS`), `:4937-4996` (`_register_console_footer_shortcuts`), `tldw_chatbook/Widgets/Console/console_composer_bar.py:664` (`DRAFT_PLACEHOLDER`)
- **Observed Behavior:**
  - `ConsoleComposerMenuModal` dumps 8–11 mixed-scope entries (`Prompts`, `Attach file`, `Library access…`, `Save as Chatbook`, `Generate Image`, `Generate Caption`, `Impersonate`, `Buddy…`) in a flat ungrouped list with zero section headers, zero shortcut badges, inconsistent hide-vs-disable rules (`Improve current draft…` & `Save draft to shelf…` vanish when empty, whereas `Save as Chatbook` & `Generate Caption` stay disabled with reasons), and omits `Search Library…`, `Paste image` (`Alt+V`), `Generate Video` (`/generate-video`), and folded `Voice` controls.
  - `_register_console_footer_shortcuts()` (`chat_screen.py:4987`) prepends `("Ctrl+Shift+F", "focus")` ahead of all 12 static hints, pushing `("Enter", "send / queue")` to **slot 12 of 13** — verified live clipped completely off the footer at `80×24`, `100×30`, and `120×40`! Essential composer keys (`Ctrl+J` newline, `/` commands, `Ctrl+Z` undo, `Ctrl+Shift+V` dictate, `! ` raw CLI) never appear in the footer or placeholder (`"Ask, command, or paste task..."`).
- **Why It Matters:** First-time users cannot discover multiline entry, slash commands, undo, or dictation without hunting through `F1`, while `Ctrl+Shift+F` (an occasional zen toggle) displaces the single most frequent key in the app (`Enter`).
- **Concrete Recommendation:**
  1. Regroup `ConsoleComposerMenuModal` per ADR-210 Step 7 (`Add`: Attach file, Paste image `Alt+V`, Search Library… `/library` · `Draft`: Improve…, Prompts & Draft Shelf… `/prompt`, Save draft to shelf · `Create`: Image `/generate-image`, Caption, Video `/generate-video` · `Roleplay`: Impersonate, Buddy… · `Chat`: Save chat, Save as Chatbook · `Voice` when `Dictate ▾` folds), right-aligning real shortcuts in `$ds-text-muted`.
  2. Re-rank footer hints by ADR-210 (`210:465-474`): (1) state-critical (`Ctrl+G stop`, `Alt+A approval`), (2) composer active keys (`Enter send/queue`, `Ctrl+J newline`, `/ commands`), (3) navigation (`Alt+M model`, `Ctrl+K chats`, `F6 pane`), (4) `Ctrl+P palette`, (5) `Ctrl+Shift+F focus` (promoted to slot #1 **only** when `focus_mode == True`, where `"exit focus"` is the sole escape!), keeping `F1 keys` pinned last. Update empty placeholder to `"Ask, / commands, or Ctrl+J newline…"`.

#### F-17 · Extensive Unmigrated ADR-210 Duplication Across Header, Control Bar, Status Strip, Composer & Menu
- **Severity:** `P2` Medium | **Lens / Heuristic:** Information Architecture / Aesthetic & Minimalist Design (H8) | **Evidence:** `Verified in code` + `Verified live/headless` | **Prior-Art Status:** `STILL_OPEN` *(`G4-55`, `G1-23`, `G1-47`, `G3-41`; ADR-210 Steps 1–8 unshipped)*
- **Location:** `tldw_chatbook/UI/Screens/chat_screen.py:14643-14740`, `tldw_chatbook/Widgets/Console/console_control_bar.py:306-410`, `tldw_chatbook/Widgets/Console/console_composer_bar.py:6868-6876, 7050-7155`, `tldw_chatbook/Widgets/Console/console_status_chips.py:659-729`
- **Observed Behavior:** Despite ADR-210 being accepted on 2026-10-01, `HEAD` still runs the pre-ADR-210 multi-copy layout: voice controls are split across `#console-workbench-header` (`Speak replies`, `Hands-free`) and `#console-native-composer` (`Dictate`); `#console-control-bar` occupies a full row duplicating `New tab`, `Settings`, `Context rail`, `Search Library`, and `Help`; `#console-composer-collapse` (`Composer ▾` / `Expand ▴`) stays mounted alongside Focus mode; idle `"Send disabled: type a message"` stays mounted; and Provider/Model split into two segments while repeating in Inspect. At `80×24`, fixed chrome still takes `12` of `24` rows (`50.0%` transcript share vs ADR-210's `>= 18` rows / `75%` target).
- **Why It Matters:** Every duplicated control steals terminal cells directly from the composer draft (`F-07`) and transcript (`F-02`), and splits user attention across regions that should each own one job.
- **Concrete Recommendation:** Prioritize ADR-210 Migration Steps 1, 2, and 5 sequentially — Step 1 alone (retiring `Composer ▾`, `"Send disabled"`, `| $`, unifying `Dictate ▾`, and regrouping `Menu ▾`) pays back 12–43 horizontal cells inside `#console-native-composer` without waiting for the rail overhaul.

#### F-18 · Incomplete `appearance.ascii_glyphs=True` Fallback Coverage Across Composer Cluster
- **Severity:** `P3` Polish | **Lens / Heuristic:** Terminal Visual Resilience / Consistency & Standards (H4) | **Evidence:** `Verified live/headless` + `Verified in code` | **Prior-Art Status:** `STILL_OPEN` *(`GAP3-06`)*
- **Location:** `tldw_chatbook/Widgets/Console/console_composer_bar.py:456-469, 7133` (`"Expand ▴"`, `RAW CLI · ...`, `Arm…`), `tldw_chatbook/Widgets/Console/console_status_chips.py:283, 827-829` (`" · "`, `"◀"`, `"▶"`), `tldw_chatbook/Widgets/Console/console_composer_menu_modal.py:151` (`Prompts · 0 mix-ins…`), `tldw_chatbook/Widgets/glyph_fallback.py`
- **Observed Behavior:** Verified live with `appearance.ascii_glyphs=True` + `NO_COLOR=1`: while `Composer ▾` → `Composer v`, `▌` → `|`, `📎` → `[+]`, `✕` → `x`, and `◉` → `(rec)` convert properly, Unicode leaks remain in `Expand ▴` (not passed through `resolve_glyph_text`, and `▴` missing from fallback map), status strip `·` / `◀` / `▶`, Raw CLI `·` / `Arm…`, and Menu `·` / `…`.
- **Why It Matters:** On strict ASCII / legacy SSH / screen-reader terminals, mixed Unicode glyphs render as mojibake or replacement boxes (`?`) right on interactive buttons (`◀ ▶`, `Expand ▴`).
- **Concrete Recommendation:** Route every composer/status/menu glyph through `resolve_glyph_text()` and add `"▴": "^"`, `"◀": "<"`, `"▶": ">"`, `"·": "|"`, `"…": "..."` to `ASCII_GLYPH_FALLBACKS` in `Widgets/glyph_fallback.py` (with an automated ASCII-mode composer render test asserting `all(ord(ch) < 128 ...)`).

#### F-19 · Minor Interaction & Copy Polish Defects (`Shift+Tab` Orphans Popup, `Tab` Freshness Race, Active-Run Tooltip Says `"send"`)
- **Severity:** `P3` Polish | **Lens / Heuristic:** Consistency & Predictability (H4) | **Evidence:** `Verified in code` + `Verified live/headless` | **Prior-Art Status:** `NEW` *(tooltip tail of `G1-47`)*
- **Location:** `tldw_chatbook/UI/Screens/chat_screen.py:1917, 1931-1946` (`action_focus_next`/`previous`), `tldw_chatbook/Widgets/Console/console_composer_bar.py:2754`
- **Observed Behavior:**
  1. `action_focus_previous` (`Shift+Tab`) moves focus out of the composer without closing an open `ConsoleCommandPopup`, leaving the popup floating orphaned on screen while focus sits elsewhere.
  2. `action_focus_next` (`Tab`) calls `self._accept_console_command_popup()` without first calling `self._ensure_console_command_popup_current()`, risking stale completion on fast `/`+`Tab` keystrokes.
  3. During an active run with an empty draft, `#console-send-disabled-reason` correctly says `"Type to queue"`, while `#console-send-message.tooltip` (`:2754`) still says `"Type a message to send."`.
- **Why It Matters:** Small rough edges undermine the "Precision Workbench" finish (`DESIGN.md:109`).
- **Concrete Recommendation:** Dismiss the popup inside `action_focus_previous` (and on composer blur), call `_ensure_console_command_popup_current()` before `_accept_console_command_popup()` in `action_focus_next`, and parameterize line `2754` (`"Type a message to queue."` when `normalized_send_label == "Queue"`).

#### F-20 · Non-Compact Composer Vertical Margins (`margin: 1 0`) Spend 2 Blank Rows at `120×40`–`220×50`
- **Severity:** `P3` Polish | **Lens / Heuristic:** Spatial Economics / Aesthetic & Minimalist Design (H8) | **Evidence:** `Verified live/headless` + `Verified in code` | **Prior-Art Status:** `BY_DESIGN_CHALLENGE` *(`TASK-17657/17659` owner call)*
- **Location:** `tldw_chatbook/css/features/_console.tcss:963-967` (`margin: $ds-space-1 $ds-space-0;`)
- **Observed Behavior:** At `120×40`, `160×45`, and `220×50`, `#console-native-composer` paints a full blank row above (`y=36`) and below (`y=38`) the 1-row bar, spending 4 rows on a 2-row deck and holding `120×40` idle transcript share at `25/40` (`62.5%`) versus ADR-210's `>= 30/40` (`75%`) target.
- **Why It Matters:** Challenges `TASK-17657/17659` (`BY_DESIGN_CHALLENGE`): `#console-native-composer` already separates visually from the status strip and footer via `$ds-surface-panel` / `$ds-input-focus-bg` tonal shifts and its thick `$ds-active-fg` left edge (`DESIGN.md:218`). Spending 2 full rows of blank terminal canvas around a 1-row bar mirrors web padding rather than terminal cell discipline (`PRODUCT.md:31`).
- **Concrete Recommendation:** Drop bottom margin (`margin: $ds-space-0` below; at most `margin-top: $ds-space-0` when status strip sits above and `margin-bottom: $ds-space-0` against the tonal footer), reclaiming `2` permanent transcript rows at `120×40`–`220×50` (`25 → 27` rows before ADR-210 header/nav savings).

---

### Quantitative Evidence Appendices

#### Appendix A — Measured Viewport Geometry & Cell Budget (`Verified live/headless`)

| Viewport | Idle Transcript (`h`, %) | Left (`Composer ▾`+`Menu`) | Draft (`w`, inner) | Idle Reason Strip | Actions (`w`, dead right air) | `Redirect` Visible? | `StatusChips` `max_scroll_x` (clip) |
|---|---|---|---|---|---|---|---|
| **`80×24`** | `12` (`50.0%`) | `18` | **`25` (`23`) — `<32` FAIL** | `0` *(all blockers/voice hidden!)* | `33` (`6c` dead air) | No (`-70c`) | **`73`** (`Assistant: ◀ ▶`) |
| **`100×30`** | `18` (`60.0%`) | `18` | `32` empty / `45` draft | `12` (`"Send disa…"`) | `33` (`6c` dead air) | No (`-50c`) | **`53`** (`Sources: 0◀ ▶`) |
| **`120×40`** | `25` (`62.5%`) | `18` | `33` empty / `65` draft | `31` (`"Send disabled: type a message"`) | `33` (`6c` dead air) | **No (`-30c`)** | **`49`** (`Approvals: 0 pend◀ ▶`) |
| **`160×45`** | `30` (`66.7%`) | `18` | `63` empty / `95` draft | `31` | `43` (`16c` dead air) | Yes | **`9`** (`On ne◀ ▶`) |
| **`220×50`** | `35` (`70.0%`) | `18` | `123` empty / `155` draft | `31` | `43` (`16c` dead air) | Yes | `0` (fits) |

#### Appendix B — Measured Theme & Rendering WCAG 2.1 Contrast Matrix (`Verified live/headless`)

| Element / State | `textual-dark` | `textual-light` | `paper_light` | `high_contrast_yellow_black` | `NO_COLOR=1` + ASCII |
|---|---|---|---|---|---|
| Typed draft text | `12.75:1` | `11.96:1` | `12.77:1` | `9.94:1` | `12.75:1` |
| Placeholder & history ghost (`bright_black`) | **`2.56:1` FAIL** | **`3.14:1` FAIL** | **`3.39:1` FAIL** | **`1.94:1` FAIL** | **`2.57:1` FAIL** |
| `Esc to type` cue (unfocused) | `6.77:1` | `5.15:1` | `4.55:1` | `5.63:1` | `6.77:1` |
| `border-left` rest / focused | `3.05:1` / `3.83:1` | `3.12:1` / `5.61:1` | `3.76:1` / `7.42:1` | `4.35:1` / `7.57:1` | `3.08:1` / `3.81:1` |
| `border-left` has-draft unfocused | `5.86:1` | **`1.51:1` FAIL** | **`1.50:1` FAIL** | `12.68:1` | `5.33:1` |
| Primary `Send` rest / focus | `6.24:1` / **`3.78:1` FAIL** | **`3.44:1` FAIL** / `7.83:1` | `6.42:1` / `7.15:1` | `5.79:1` / `16.10:1` | `7.05:1` / `4.85:1` |
| Secondary buttons rest / focus | `12.63:1` / `6.51:1` | `11.56:1` / `5.11:1` | `9.57:1` / `6.93:1` | `11.77:1` / **`3.55:1` FAIL** | `12.63:1` / `7.28:1` |
| `Dictate` disabled (unfocused / focused) | `5.36:1` / `3.39:1` | `3.85:1` / **`2.85:1` FAIL** | `3.34:1` / `3.29:1` | `5.27:1` / **`2.26:1` FAIL** | `—` / `3.74:1` |
| Menu disabled rows *(Legible Disabled >= 3:1)* | `7.25:1` PASS | `4.72:1` PASS | `3.67:1` PASS | `6.53:1` PASS | `7.25:1` PASS |
| Menu `.console-composer-menu-reason` | `8.71:1` | `4.86:1` | `6.02:1` | `16.32:1` | `8.49:1` |
| `send_disabled_reason` blocked warning | `8.50:1` | **`1.38:1` FAIL** | **`1.19:1` FAIL** | `11.74:1` | `7.69:1` |
| `#console-attachment-block-copy` | `6.96:1` | **`1.27:1` FAIL** | **`1.47:1` FAIL** | `16.18:1` | *(n/a)* |
| `voice_status` listening / error | **`3.68:1` / `3.06:1` FAIL** | `6.94:1` / **`3.82:1` FAIL** | `6.73:1` / **`3.11:1` FAIL** | `12.63:1` / **`3.14:1` FAIL** | **`2.86:1` / `2.38:1` FAIL** |
| `raw_cli_status` (danger) | `5.64:1` | `6.75:1` | `5.88:1` | `4.61:1` | `5.29:1` |
| `#console-prompt-improvement-status` (`Draft improved`) | **`4.38:1` FAIL** | **`1.08:1` FAIL** | **`1.10:1` FAIL** | `5.52:1` | **`4.20:1` FAIL** |

---

## 5. Redesign Concepts (Exact-Width Before & After ASCII Wireframes)

Every wireframe row below is verified to exact terminal cell width (`80` cells or `120` cells via Rich `cell_len`).

### 5.1 Current `HEAD` (Before — Captured Baseline)

#### `80×24` — Before (Idle · Active Run · Worst-Case Stack)
```text
--- 80x24 Idle (draft = 23 inner cols, 6c dead right air, status clips mid-word) ---
────────────────────────────────────────────────────────────────────────────────
 Provider: OpenAI · Model: gpt-5.6-terra · System Prompt: off · Assistant: ◀ ▶  
█  Composer ▾  Menu  Hello world▌                Send | $       Dictate         
  Ctrl+Shift+F focus | Alt+I inspect | F1 · F6 · Ctrl+P · Ctrl+Q                

--- 80x24 Active Run (Redirect hidden; Raw CLI armed crushes draft to 0 cols!) ---
────────────────────────────────────────────────────────────────────────────────
 Provider: OpenAI · Model: gpt-5.6-terra · System Prompt: off · Assistant: ◀ ▶  
█  Composer ▾  Menu  Follow up question         Queue | $       Dictate   Stop  
█                    while running▌                                             
[Raw CLI armed at 80x24 — ZERO chars of "! ls" visible while Run is enabled:]
█  Composer ▾  Menu     RAW CLI · HOST ACCESS      Run          Dictate         

--- 80x24 Worst-Case Stack (Transcript = 0 rows; Composer y=23..32 OFF-SCREEN!) ---
05| ────────────────────────────────────────────────────────────────────────────
06| ────────────────────────────────────────────────────────────────────────────
07|  Staged evidence (2)                                                  Clear 
08|  Architecture Doc — notes                                                   
09|  Design Spec — media                                                        
10|  +1 more                                                                    
11| ╭──────────────────────────────────────────────────────────────────────────╮
12| │  Response interrupted before completion — choose recovery action.        │
13| │  Draft was preserved; sending is blocked until resolved.                 │
14| │   Retry response      Discard                                            │
15| ╰──────────────────────────────────────────────────────────────────────────╯
20| Queue 3/10 · 3 queued                                  Manage      Resume   
21|  claude-2.1 can't accept images              Remove images   Switch model   
22|  Provider: OpenAI · Model: gpt-5.6-terra · System Prompt: off · Assist ◀ ▶  
23|   Ctrl+Shift+F focus | Alt+I inspect | F1 · F6 · Ctrl+P · Ctrl+Q            
[Rows 23..32: #console-native-composer (8r draft + Draft improved) CLIPPED OFF!]
```

#### `120×40` — Before (Idle · Active Run)
```text
--- 120x40 Idle (2 blank margin rows; status clips Approvals; Enter clipped from footer) ---
────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
 Provider: OpenAI · Model: gpt-5.6-terra · System Prompt: off · Assistant: General · Sources: 0 · Approvals: 0 pend◀ ▶  
                                                                                                                        
█  Composer ▾  Menu  Hello world▌                                                        Send | $       Dictate         
                                                                                                                        
  Ctrl+Shift+F focus | F6 next pane | F1 help | Alt+M switch model | Ctrl+O chat settings | Ctrl+P · Ctrl+Q             

--- 120x40 Active Run (Redirect STILL hidden below 150 cols!) ---
────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
 Provider: OpenAI · Model: gpt-5.6-terra · System Prompt: off · Assistant: General · Sources: 0 · Approvals: 0 pend◀ ▶  
                                                                                                                        
█  Composer ▾  Menu  Follow up question while running▌                                  Queue | $       Dictate   Stop  
                                                                                                                        
  Ctrl+G stop run | Ctrl+Shift+F focus | F6 next pane | F1 help | Alt+M switch model | Ctrl+O chat settings | Ctrl+P    
```

---

### 5.2 Option A — Pragmatic Polish & Unification (ADR-210 Aligned Dense One-Row)

*Preserves the existing dense one-row composer and sibling deck architecture while closing every P0/P1 defect and delivering ADR-210 Steps 1, 5, 7, and 8:*
- Retires `Composer ▾` (`+12c`), idle `"Send disabled"` nag, `| $` on `Send`, and non-compact blank margins (`+2` rows).
- Compacts Status Strip to 4 zero-noise slots (`Run` · `model` · `ctx/cost/next ~$est` · `Library` / non-default flags) — fits `80×24` without scrolling.
- Morphs primary action (`Send` ↔ `■ Stop ▾` with `Redirect` inside `▾` below `110` cols and inline at `120` cols!).
- Caps compact-height draft to `3` rows (`<35` rows), folds multi-strip overflow into one priority recovery line at `80×24`, and brings ALL deck controls into `CONSOLE_TAB_REGIONS`.
- Fixes all light/HC contrast tokens (`$ds-status-*-readable`, `$ds-text-placeholder`) and converts `Menu` to scrollable `height: 1` grouped rows with arrow-key navigation.

#### Option A — `80×24` (Idle · Active Run · Worst-Case Stack)
*Transcript budget: **18 rows idle (`75%`)**, **12 rows worst-case stack (`50%`)** — composer NEVER clips off-screen; draft gets **51 inner cols (`64%`)** idle!*
```text
--- Option A · 80x24 Idle (draft = 51 cols; status fits 80c with 0 scroll!) ---
────────────────────────────────────────────────────────────────────────────────
 Ready · gpt-5.6-terra · ctx 4% · next ~$0.01 · Library: Auto off · Agent off   
█ Menu ▾  Ask, / commands, Ctrl+J newline…▌                     Send  Dictate ▾ 
 Enter send · Ctrl+J newline · / cmd · Alt+M model · F6 pane · F1 keys          

--- Option A · 80x24 Active Run (■ Stop ▾ + Queue fit cleanly; Redirect in ▾) ---
────────────────────────────────────────────────────────────────────────────────
 ● Running 0:18 · gpt-5.6-terra · ctx 7% · $0.38 · Queue 2/10 · +1 ▾            
 Queue 2/10 · Draining · Next: "Add expiry tests"              [Manage] [Pause] 
█ Menu ▾  Also update validate() docstring▌                     ■ Stop ▾  Queue 
 Ctrl+G stop · Enter queue · Ctrl+J newline · F6 pane · F1 keys                 

--- Option A · 80x24 Worst-Case Stack (6 deck rows total; composer 100% visible!) ---
────────────────────────────────────────────────────────────────────────────────
 ! Interrupted turn (blocks send) · +2 sources · 3 queued      [Retry] [More ▾] 
 ! Blocked · claude-2.1 (no images) · [Remove imgs] [Switch model]              
█ Menu ▾  Improved line 1: verify deck cap…                     Send  Dictate ▾ 
█         Improved line 2: stays <= 3 rows at <35h                              
█         Improved line 3: scrolls internally (↓ +5)                Undo · Diff 
 F6 deck · Enter retry · Ctrl+J newline · F1 keys                               
```

#### Option A — `120×40` (Idle · Active Run · Worst-Case Stack)
*Transcript budget: **30+ rows idle (`75%+`)**, **24 rows worst-case stack (`60%`)**; inline `Redirect` works at `120` cols!*
```text
--- Option A · 120x40 Idle (0 blank margins; Library visible; Enter leads footer) ---
────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
 Ready · openai/gpt-5.6-terra · ctx 4% of 200k · $0.00 so far · next ~$0.01               Library: Auto off · Agent off 
█ Menu ▾  Ask, / commands, or paste task…▌                                                             Send   Dictate ▾ 
 Enter send · Ctrl+J newline · / commands · Alt+M model · Ctrl+K chats · F6 next pane · Ctrl+P palette · F1 keys        

--- Option A · 120x40 Active Run (■ Stop ▾ + Queue + Redirect + Dictate ▾ ALL fit!) ---
────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
 ● Running 0:18 · openai/gpt-5.6-terra · ctx 7% of 200k · $0.38 so far · next ~$0.04       Library: Auto off · Agent on 
 Queue 2/10 · Draining · Next: "Add tests for token expiry edge cases"                                [Manage]  [Pause] 
█ Menu ▾  Also update validate() docstring once the write lands▌    Enter queues · ■ Stop ▾  Queue  Redirect  Dictate ▾ 
 Ctrl+G stop · Enter queue · Ctrl+J newline · / commands · Alt+A approval · F6 next pane · Ctrl+P palette · F1 keys     

--- Option A · 120x40 Worst-Case Stack (8 deck rows; all strips keyboard-reachable!) ---
────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
 Staged evidence (2): Architecture Doc · Design Spec (+1 more)                                                  [Clear] 
 ! Interrupted turn — draft preserved; sending blocked until resolved                       [Retry response]  [Discard] 
 Queue 3/10 · Paused for response recovery · claude-2.1 (no images)               [Manage] [Remove imgs] [Switch model] 
 ! Blocked · anthropic/claude-2.1 · ctx 14% · $0.42                                         Library: Auto on · Agent on 
█ Menu ▾  Improved line 1: verifying bounded vertical deck budget at 120x40                   Send (blocked)  Dictate ▾ 
█         Improved line 2: transcript keeps >= 24 rows (60%+) even in worst case                                        
█         Improved line 3: all deck actions are inside the Composer Tab/F6 ring                                         
█ Draft improved (lines 1-4 shown · ↓ +4 more)                                                 [Undo]  [Review changes] 
 Tab deck controls · Enter resolve · Ctrl+J newline · Alt+M switch model · F6 next pane · F1 keys                       
```

---

### 5.3 Option B — Structural Simplification (Consultant's Ideal Control Deck)

*If freed from incremental patch accretion, replace the 7 independent sibling strips + 7,213-LOC `Static` editor + full-screen `Menu` modal with a **3-Layer Bounded Command Deck**:*
1. **Layer 1 — Single Multiplexed Deck Tray (`0` rows idle, `1` row active, expandable on demand):** Instead of mounting 5 independent vertical strips (`staged-evidence`, `dispatch-recovery`, `prompt-queue`, `attachment-block`, `improvement-recovery`) that fight for height and break `Tab` order and popup anchoring, **one** `ConsoleDeckTray` widget owns all pre-send riders & blockers as prioritized pills (`[1: ! Interrupted turn] [2: 📎 2 staged] [3: Queue 3/10]`). Highest-priority blocker exposes its primary action inline (`[Retry] [Discard]`), and `[Expand all ▾]` (or `Alt+D`) opens a focused drawer when `>1` item exists. Guarantees **`<= 2` rows of deck chrome even in worst-case failure** at `80×24`, one `Tab` group, and one `ConsoleCommandPopup` anchor!
2. **Layer 2 — Mode-Aware Composer Row (on a native `TextArea` foundation):**
   - Left slot: `[+ Menu]` opens an anchored **compact 1-row-per-item grouped drawer** directly above the composer (like `ConsoleCommandPopup`, `Up`/`Down` + letter filter, never blocking the whole screen).
   - Center: `TextArea`-backed draft with real partial selection, word navigation, per-line `Home`/`End`, and clean `1–3` (compact) / `1–6` (normal) growth.
   - Right slot: **single-purpose contextual action cluster** (`Send` + `Mic ▾` at idle; `Queue` + `Redirect` + `■ Stop ▾` + `Mic ▾` running; `HOST SHELL (armed)` + `Run (Host)` in Raw CLI — zero dead reserved slots when hidden, anchored right-aligned so the draft edge never jumps on first keystroke!).
3. **Layer 3 — Single-Row Status Telemetry Line (zero scrolling, zero defaults):** Merges run state, active queue pill, context/cost (`next ~$est`), and authority (`Library`, `Local`/`Server`) into one fixed-width priority line.

#### Option B — `80×24` (Idle · Active Run · Worst-Case + Armed Raw CLI)
*Even with 3 deck blockers + armed Raw CLI + `Draft improved`, deck stays **`4` rows total** (`15` transcript rows visible at `80×24`), and `! git status --short` has full readable width!*
```text
--- Option B · 80x24 Idle (draft = 54 cols; 2 deck rows total) ---
────────────────────────────────────────────────────────────────────────────────
 Ready · gpt-5.6-terra · ~$0.01 next                       Library: off · Local 
█ [+ Menu]  Ask, / commands, ! shell, Ctrl+J newline▌               Send  Mic ▾ 
 Enter send · Ctrl+J newline · / cmd · Alt+M model · Ctrl+P · F1                

--- Option B · 80x24 Active Run (Queue pill inline in status; 2 deck rows!) ---
────────────────────────────────────────────────────────────────────────────────
 ● Running 0:18 · Queue 2 (Manage ▾) · $0.38                      gpt-5.6-terra 
█ [+ Menu]  Also update validate() docstring▌                   Queue  ■ Stop ▾ 
 Ctrl+G stop · Enter queue · /redirect · F6 pane · F1                           

--- Option B · 80x24 Worst-Case (3 Deck items + Armed Raw CLI + Draft Improved = 4 rows!) ---
────────────────────────────────────────────────────────────────────────────────
 ▲ Deck (3): ! Interrupted turn [Retry][Discard]              Deck 1/3 [Next ▸] 
█ [+ Menu]  ! git status --short▌  [HOST SHELL]                      Run (Host) 
  Draft improved [Undo] [Review diff]                            Row 1/3 (↓ +5) 
 Tab deck · Enter run · Ctrl+G stop · F6 pane · F1                              
```

#### Option B — `120×40` (Idle · Active Run · Worst-Case + Armed Raw CLI)
```text
--- Option B · 120x40 Idle ---
────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
 Ready · openai/gpt-5.6-terra · ctx 4% (200k) · $0.00 · next ~$0.01               Library: Auto off · Agent off · Local 
█ [+ Menu]  Ask, / commands, ! shell, or Ctrl+J newline…▌                                                  Send   Mic ▾ 
 Enter send · Ctrl+J newline · / commands · Alt+M model · Ctrl+K chats · Ctrl+Z undo · F6 pane · Ctrl+P · F1 keys       

--- Option B · 120x40 Active Run ---
────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
 ● Running 0:18 · Queue 2/10 [Manage ▾] [Pause] · ctx 7% · $0.38 · next ~$0.04                     openai/gpt-5.6-terra 
█ [+ Menu]  Also update validate() docstring once the write lands▌                     Queue  Redirect  ■ Stop ▾  Mic ▾ 
 Ctrl+G stop · Enter queue · /redirect · Ctrl+J newline · Alt+A approval · F6 pane · Ctrl+P · F1 keys                   

--- Option B · 120x40 Worst-Case (Multiplexed Deck + Image Block + Armed Raw CLI + Recovery = 4 rows!) ---
────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
 ▲ Deck (3 items) [1: ! Interrupted turn] [2: 📎 2 staged] [3: Queue 3/10]             [Retry] [Discard] [Expand all ▾] 
 ! Blocked · claude-2.1 (no images) [Remove imgs] [Switch model]                               Library: Auto on · Local 
█ [+ Menu]  ! git status --short▌                                                        HOST SHELL (armed)  Run (Host) 
  Draft improved  [Undo]  [Review diff]                                                      Lines 1-1 of 1 · Esc focus 
 Tab deck · Enter run · Ctrl+G stop · Ctrl+J newline · Alt+M model · F6 pane · Ctrl+P · F1 keys                         
```

#### Option B Trade-Offs & Decisions Requiring Revisit
- **Trade-offs:** Multiplexing 3+ simultaneous deck items into 1 prioritized row means non-top items require 1 keypress (`Next ▸` or `Expand all ▾`) to see individual staged source titles; right-aligned mode-morphing buttons trade strict idle-to-running pixel stasis (`TASK-25826`) for `+14–26` reclaimed draft columns and zero blind-typing failure; replacing `Static` draft rendering with a `TextArea` subclass requires migrating collapsed paste tokens (`_DraftSegment`) and transaction fingerprints cleanly.
- **ADRs / Owner Rulings to Revisit:**
  - `ADR-098` (always-visible standalone queue shelf → multiplexed inside `ConsoleDeckTray` below `35` rows or when a higher-severity blocker exists).
  - `TASK-17654` (`MAX_DRAFT_ROWS = 8` → height-adaptive `3` compact / `6` standard).
  - `TASK-17657/17659` (`margin: 1 0` blank rows around composer → `0` blank rows).
  - `TASK-25826` (permanent `14`-col `Send` width + permanent `6–16`c hidden `Stop`/`Redirect` reserve → dynamic right-edge cluster with `Send` = `6`c).
  - `TASK-37870` (`Ctrl+E` paste expansion → `Alt+E` or adjacent-token-only `Ctrl+E` so Readline EOL works).
  - `ADR-299` (remove `Ctrl+C` clear-draft violation; align `Ctrl+U`/`Ctrl+A` with terminal expectations).

---

## 6. Prioritized Action Roadmap & Strategic Questions

### Phase 1 — Quick Wins (Low Risk, Immediate P0/P1 Lift — No ADR Needed)

1. **Unblock keyboard reachability (`F-03`, `F-12`):** Add `#console-staged-evidence-strip`, `#console-dispatch-recovery`, `#console-prompt-queue`, `#console-attachment-block`, and `#console-status-chips` to a dedicated Control Deck region in `CONSOLE_TAB_REGIONS` + `CONSOLE_FOCUS_PANE_FOR_WIDGET`; exclude `"space"` and modified chords in `ConsoleSetupModal.on_key`.
2. **Fix Raw CLI & attachment 0-col starvation (`F-01`):** Gate `#console-raw-cli-status` and `#console-attachment-indicator` behind the composer's `DRAFT_MIN_RENDER_WIDTH` floor (auto-compacting or moving Raw CLI danger banner above the draft row below `110` cols so the command text is never hidden).
3. **Fix `ConsoleComposerMenuModal` clipping & arrows (`F-04`):** Switch `.console-composer-menu-item` to `height: $ds-control-height-compact` (`1`), wrap items in `VerticalScroll` with `max-height: 80vh`, and bind `up`/`down`/`home`/`end`.
4. **Fix `ConsoleCommandPopup` click & occlusion (`F-05`):** Wire `OptionList.OptionSelected` to accept & refocus composer; add `#console-attachment-block` and `#console-dispatch-recovery` to `reposition()`.
5. **Fix light/dark/HC contrast & token leaks (`F-06`, `F-18`):** Swap raw `$ds-status-warning`/`$ds-status-ready`/`$ds-status-error`/`$ds-status-running` text rules to `-readable` tokens (`$ds-status-warning-readable`, `$ds-status-error-readable`, new `$ds-status-ready-readable`), replace hardcoded `"bright_black"` with `$ds-text-placeholder`, delete dead `rgb(245,245,245)` in `_console.tcss:2599`, fix `high_contrast_yellow_black` `$tldw-focus-fill` contrast, and pass `Expand ▴` + status/menu glyphs through `resolve_glyph_text()`.
6. **Close dispatch & input safety bugs (`F-08`, `F-09`, `F-19`):** Share one dispatch-readiness gate across `sync_action_state()` and `_acknowledged_text()` (eliminating fake `Sending…` flashes, enabled `Locked`/empty `! ` primary CTAs, and enabled `Queue` with staged riders); stop unselected `Ctrl+C` from wiping drafts; dismiss popup on `Shift+Tab` and fix active-run `"Type a message to queue."` tooltip.
7. **Cap compact-height vertical deck (`F-02`):** Enforce `MAX_DRAFT_ROWS = 3` when `screen.size.height < 35`, tighten `ConsoleDispatchRecoveryRegion` to `max-height: 3` with `height: 1` compact buttons, and cap `ConsoleStagedEvidenceStrip` to `max-height: 2` in compact mode.

### Phase 2 — Structural Refactors (Needs Design Spec / ADR-210 Execution)

1. **Execute ADR-210 Step 1 + Step 5 + Step 7 + Step 8 (`F-07`, `F-10`, `F-11`, `F-14`, `F-15`, `F-16`, `F-17`):**
   - Retire `Composer ▾`, idle `"Send disabled: type a message"`, and `Send | $`; morph `Send` ↔ `■ Stop ▾` (bringing `Redirect` inline at `120` cols); unify voice into `Dictate ▾`.
   - Restore always-visible Library policy in the Header (Focus mode: Status strip); compress `ConsoleStatusChips` to ADR-210's 4 zero-noise slots (eliminating horizontal scrolling at `80–160` cols) and show `next ~$0.xx` for keyboard users.
   - Replace `📎 n files` + distant `✕` with named per-item attachment chips (`diagram.png [✕]`).
   - Re-rank footer hints (`Ctrl+G` → `Enter` / `Ctrl+J` / `/` → nav → `Ctrl+Shift+F` → `F1`) and regroup `Menu ▾` with inline shortcut hints.
2. **Build a Unified `ConsoleDeckTray` (Option B) (`F-02`, `F-05`):** Consolidate all 5 transient deck strips behind one priority-multiplexed, keyboard-navigable tray with a hard `<= 40%` deck height ceiling so `80×24` never loses the transcript or composer.
3. **Evaluate `TextArea`-backed Draft Engine (`F-13`):** Decide whether to extend `ConsoleComposerBar`'s bespoke `Static` renderer with partial selection, word navigation, per-line `Home`/`End`, and bottom overflow cues, or migrate onto a thin Textual `TextArea` subclass to retire ~4,000 lines of custom text-layout maintenance.

---

### Strategic Questions for the Product Owner

1. **Zero-jitter buttons vs. `80–120`-col draft survival (`TASK-25826` vs. `F-01`/`F-07`):** Are you willing to give up permanent hidden-slot reservation (`14`c `Send` + `6`c hidden `Stop` + `10`c hidden `Redirect`) so the draft reclaims `26+` columns at `80×24` and `Redirect` becomes visible at `120×40` — or should we adopt ADR-210's primary-slot morph (`Send` ↔ `■ Stop ▾`) which keeps button edges stable *and* reclaims width?
2. **Hard vertical deck ceiling at `80×24` (`ADR-098` vs. `F-02`):** When multiple transient strips (Staged Evidence + Dispatch Recovery + Prompt Queue + Attachment Block) fire simultaneously on a `24`-row terminal, should we **multiplex them into one priority-ordered 1-row `ConsoleDeckTray` (Option B)** to guarantee `>= 12` transcript rows, or keep every strip separately visible with tighter 1–2 row caps (Option A)?
3. **Readline / terminal muscle memory inside the composer (`ADR-299` vs. `F-09`, `F-13`):** Should the composer strictly honor Readline/terminal conventions (`Ctrl+C` never clears draft, `Ctrl+U` kills to BOL, `Ctrl+A`/`Ctrl+E` jump to line start/end, `Alt+E` expands collapsed paste tokens) or CUA/GUI conventions (`Ctrl+A` select-all, `Ctrl+C` copy, `Ctrl+Shift+Backspace` clear)? Right now it mixes both — creating silent data-loss traps.
4. **Menu modal vs. anchored compact Command Drawer (`F-04`, `F-16`):** Should `Menu ▾` remain a centered `ModalScreen` (converted to `height: 1` grouped rows inside `VerticalScroll` with arrow keys), or become an anchored non-modal popover drawer above `Menu ▾` (matching `ConsoleCommandPopup`) with instant type-to-filter?
5. **Custom `Static` editor vs. `TextArea` foundation (`F-13`):** Given `console_composer_bar.py` is now `7,213` lines and still lacks partial selection, word-jump navigation, per-line `Home`/`End`, and vertical goal-column memory, do you want incremental patches on the `Static` engine, or a scoped ADR to migrate the draft surface onto Textual's native `TextArea` while preserving collapsed paste/file segments and revision-pinned send capture?
