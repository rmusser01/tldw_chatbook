# ADR-375: Console Composer Bounded 3-Layer Command Deck, CUA Input Contract, and Native TextArea Hybrid

Status: Proposed (Option B approved by owner on 2026-12-03; pending doc review before implementation)
Date: 2026-12-03
Related Task: N/A (docs-only design package; Backlog tasks created upon plan approval)
Related Review: [Console Composer UX Review 2026-12-03](../../Docs/QA/console-composer-ux-review-2026-12-03.md)
Related Spec: [Console Composer Option B Design](../../Docs/superpowers/specs/2026-12-03-console-composer-option-b-design.md)
Related Plan: [Console Composer Option B Implementation Plan](../../Docs/superpowers/plans/2026-12-03-console-composer-option-b.md)
Supersedes: N/A

Amends (on acceptance):

- [ADR-210](210-console-region-ownership.md) (Console region ownership):
  - Refines the Composer and Deck regions (`210:457-464`, `210:490-507`, `210:682-687`, `210:708-713`) into a bounded 3-layer Command Deck: (1) a single priority-multiplexed `ConsoleDeckTray` owning all transient pre-send riders, chips, and recovery surfaces, (2) a mode-aware composer row backed by a native Textual 8.x `TextArea` + Deck-Chip hybrid implementing ADR-210's `Send ↔ ■ Stop ▾` primary-slot morph, and (3) a 4-slot status telemetry line.
  - Replaces `ConsoleComposerMenuModal` (full-screen centered modal) with an anchored, non-modal, type-to-filter `ConsoleCommandDrawer` directly above `[+ Menu]`.
  - Executes ADR-210's 5-region reading-order `CONSOLE_TAB_REGIONS` and `CONSOLE_FOCUS_REGISTRY` (`210:724`, `210:758`), bringing all deck surfaces into the Control Deck focus region.
- [ADR-098](098-visible-bounded-console-prompt-queue.md) (Visible bounded Console prompt queue):
  - `:56-61` and shelf presentation: below `35` viewport rows (`CONSOLE_COMPACT_HEIGHT_ROWS`) or whenever a higher-severity send blocker (Dispatch Recovery or Vision/Attachment Block) is active, the prompt queue renders as a prioritized pill inside `ConsoleDeckTray` (`[Queue N/10]`) with inline `[Manage]`/`[Pause|Resume]` when active and 1-keypress expansion (`Next ▸` / `Expand ▾`), rather than claiming an unconditional independent vertical strip. All controller, registry, coordinator, revision-check, slot-retention, and pause/recovery invariants in ADR-098 remain unchanged.
- [ADR-299](299-tui-keybinding-and-footer-hint-conventions.md) (TUI keybinding and footer-hint conventions):
  - Formalizes **CUA / GUI editing conventions** inside the focused Console composer text input (`Ctrl+A` select all, `Ctrl+C` copy selection — **never** clears an unselected draft, `Ctrl+X` cut selection, `Ctrl+V` paste, `Ctrl+Z` undo, `Ctrl+Shift+Z`/`Ctrl+Y` redo, `Ctrl+Shift+Backspace` explicit clear draft with undo toast, per-line `Home`/`End`, `Ctrl+Home`/`Ctrl+End` whole-draft bounds, `Ctrl+Left`/`Ctrl+Right` word jump, `Shift+Arrow` selection, `Shift+Enter`/`Ctrl+J` newline, `Ctrl+E` conflict-free paste-chip expand).
  - Removes the existing `Ctrl+C` clear-unselected-draft behavior (`console_composer_bar.py:5190-5199`) that violated ADR-299 Rule 2.
  - Keeps `ctrl+q`, `ctrl+p`, `f1`, and `f6` app-global (Rule 1), keeps announced list-mode single-letter scoping (2026-10-27 refinement), and keeps truthful footer hints (Rule 4).

Amends prior task-level rulings (on acceptance):

- `TASK-17654` (`MAX_DRAFT_ROWS = 8` fixed) → height-adaptive `3` rows below `35` viewport rows (`-console-compact`, per ADR-210:495) and `6` rows at `≥ 35` rows (scrolling internally with symmetric top/bottom overflow cues).
- `TASK-17657` / `TASK-17659` (`margin: $ds-space-1 $ds-space-0` on `#console-native-composer`) → `margin: $ds-space-0` (reclaiming 2 permanent transcript rows at `120×40`–`220×50`, using tonal surface separation and the thick left focus edge per `DESIGN.md:218`).
- `TASK-25826` (permanent `14`-cell `Send` width + permanent `6–16`-cell hidden `Stop`/`Redirect` dead air) → right-aligned mode-morphing primary cluster (`Send` ↔ `■ Stop ▾`, reclaiming `14–26` horizontal cells while preserving zero jitter across typing, focus, and hover within each mode).
- `TASK-37870` (inline `Static` collapsed paste token expanded via `Ctrl+E`) → large pastes (`> 500` chars or `> 6` lines) and attached files move to atomic per-item chips in `ConsoleDeckTray`; `Ctrl+E` expands/re-collapses the selected/latest paste chip without colliding with Readline bindings (retired in favor of CUA).

Preserves:

- [ADR-071](071-focus-mode-chrome-free-console.md) (Focus mode hides nav/header while retaining Library and pending Hooks in the status strip).
- [ADR-079](079-console-library-conversation-authority.md) (Always-visible `Library · Auto {off|on} · Agent {blocked|allowed}` authority guarantee, restored to persistent Console chrome).
- [ADR-094](094-raw-and-virtual-cli-execution-boundaries.md) (Typed-prefix `! ` provenance, launch arming, `\! ` escape, and host execution safety boundaries).
- [ADR-150](150-design-token-system-and-design-language.md) and [ADR-161](161-component-pattern-library.md) (`$ds-*` token governance, `-readable` text tokens, no raw hex or `rgb(...)` literals outside `_variables.tcss` and `Themes/`).
- [ADR-297](297-versioned-prompt-artifacts-and-safe-improvement-transactions.md) (Exact immutable draft snapshots, opaque placeholder projection, and fail-closed SHA-256 improvement transactions).
- [ADR-350](350-local-console-prompt-draft-shelf.md) (Prompt Workbench remains the sole Draft Shelf surface; the deck adds no draft-shelf row).
- `DESIGN.md §7` (`UI/Console_Modules/` decomposition and `Tests/Architecture/test_screen_size_ratchet.py` one-way ceiling) and `Tests/UI/test_console_composer_state_restyle.py` (narrow restyle invariant on draft clear).

Numbering note: `HEAD` (`5e3c8b2bd4`) ends at `ADR-359`, while `origin/dev` (`467160a2de`) and concurrent repository branches already allocate `ADR-360` through `ADR-374`. Selecting `ADR-375` avoids merge-time identifier collisions across active branches while passing `scripts/check_adr_numbers.py` cleanly.

## Decision

We will restructure the Console composer section into a **Bounded 3-Layer Command Deck** backed by a **native Textual 8.x `TextArea` + `ConsoleDeckTray` Chip Hybrid**, unifying horizontal/vertical budgets, keyboard focus, readiness gating, contrast tokens, and CUA editing mechanics under one contract:

1. **Layer 1 — Single Priority-Multiplexed `ConsoleDeckTray` (`0` rows idle, `1` row active, expandable on demand):** Consolidate all transient pre-send riders, blockers, and recovery strips (`ConsoleDispatchRecoveryRegion`, `#console-attachment-block`, narrow-viewport Raw CLI danger banner, `ConsoleStagedEvidenceStrip`, `ConsolePromptQueueRegion`, per-item staged file/paste chips, and `#console-prompt-improvement-recovery`) under one bounded deck container (`#console-deck-tray`). At `< 35` viewport rows or when `≥ 2` items are active simultaneously, display the highest-priority item inline with its primary action(s) and count/switcher controls (`[Next ▸]` / `[Expand ▾]`, `Alt+D`), keeping worst-case deck overhead at `≤ 2` rows at `80×24` so `#console-native-composer` can never be pushed off-screen and the transcript stays visible.
2. **Layer 2 — Mode-Aware Composer Row with ADR-210 Primary-Slot Morph & Native `TextArea` Foundation:**
   - Replace the bespoke ~4,000-LOC `Static` layout/wrapping/caret engine inside `ConsoleComposerBar` with a thin Textual 8.x `TextArea` subclass (`ConsoleDraftTextArea`) coordinated by a pure controller (`UI/Console_Modules/draft_controller.py::ConsoleDraftController`) that owns revision-pinned `ConsoleDraftStash`, `edit_serial`/`generation`, `! ` typed-prefix provenance, `\! ` escape, ADR-297 improvement transactions, prompt-history recall, and ghost text.
   - Move large pastes (`> 500` chars or `> 6` lines) and attached files out of inline `Static` segments into first-class atomic `ConsoleDeckTray` chips with per-item `[✕]` + undo toast and `Ctrl+E` paste expansion.
   - Adopt CUA editing bindings (`Ctrl+A`/`C`/`X`/`V`/`Z`/`Shift+Z`/`Y`, `Ctrl+Shift+Backspace` clear-with-undo, per-line `Home`/`End`, `Ctrl+Left`/`Right`, `Shift+Arrow`, `Shift+Enter`/`Ctrl+J` newline) and protect multiline drafts from `Up`-at-row-0 history clobber (`Alt+Up`/`Alt+Down` for explicit multiline recall).
   - Retire `#console-composer-collapse` (`Composer ▾`), idle `"Send disabled: type a message"`, hover-only `Send | $`, and permanent hidden `Stop`/`Redirect` reservations; adopt ADR-210's primary-slot morph (`Send` ↔ `■ Stop ▾` while running, inline `Redirect` at `≥ 120` cols, unified `Dictate ▾` / `Mic ▾` folding into `[+ Menu]` below `100` cols unless capturing) and protect a hard `max(55% of row, 32 cells)` draft width floor in every state including armed Raw CLI.
   - Replace `ConsoleComposerMenuModal` with an anchored, non-modal, grouped, type-to-filter `ConsoleCommandDrawer` (`height: $ds-control-height-compact`, `overlay: screen` above `[+ Menu]`).
3. **Layer 3 — Single-Row 4-Slot Status Telemetry Line & Single-Source Dispatch Gate:**
   - Compact `ConsoleStatusChips` to ADR-210's four zero-noise slots (`Run` · `provider/model` · `ctx · $spent · next ~$est` · non-default `Flags` + `+N ▾` overflow) with zero mid-word clipping, restoring always-visible `Library` policy (`ADR-079`).
   - Route `ConsoleComposerBar.sync_action_state()`, `ChatScreen.on_key` (`Enter`), and `send_acknowledgement._acknowledged_text()` through one pure `derive_composer_dispatch_gate()` predicate so enabled primary CTAs, disabled reasons, and optimistic `Sending…` acknowledgements can never contradict dispatch admission.
   - Unify focus into ADR-210's 5 reading-order regions (`Top`, `Chats`, `Transcript`, `Inspect`, `Control Deck`), add click selection + full deck occlusion avoidance to `ConsoleCommandPopup`, fix `ConsoleSetupModal` `Space`/chord swallowing, enforce `>= 4.5:1` / `>= 3:1` WCAG contrast via `-readable` tokens and opaque `$tldw-focus-fill` resolution, and complete `appearance.ascii_glyphs=True` fallbacks.

## Context

An independent live/headless and code audit of the Console composer on `HEAD` `5e3c8b2bd4` (`Docs/QA/console-composer-ux-review-2026-12-03.md`, score `20 / 52`) verified five `P0` and seven `P1` defects caused by incremental patch accretion across seven unbudgeted deck widgets, a 7,213-line custom `Static` text renderer, and incomplete ADR-210 migration:

- **Blind host-shell execution hazard (`F-01`, `P0`):** At `80×24`, armed Raw CLI (`RAW CLI · HOST ACCESS`, 23c) and long attachment indicators bypass `_send_reason_width_cap()` and crush `#console-command-visible-text` to `width=2` (`0` inner text cols) while `#console-send-message` displays an enabled primary `Run` button.
- **Total viewport collapse (`F-02`, `P0`):** Seven independent deck strips stack unconditionally and `MAX_DRAFT_ROWS = 8` stays uncapped below `35` rows, pushing `#console-native-composer` (`y=23..32`) 100% off-screen and collapsing the transcript to `0` rows (`0.0%`) at `80×24`.
- **Keyboard deadlocks (`F-03`, `F-12`, `P0`/`P1`):** `#console-staged-evidence-strip`, `#console-dispatch-recovery` (which blocks all sends), and `#console-prompt-queue` are absent from `CONSOLE_TAB_REGIONS` and `CONSOLE_FOCUS_REGISTRY`; `Tab` teleports between bottom composer and top header; `ConsoleSetupModal.on_key` swallows `Space` on focused setup buttons.
- **Broken overlays (`F-04`, `F-05`, `P0`):** `ConsoleComposerMenuModal` (`height: 3` buttons, no `VerticalScroll`) clips 2–5 items off-screen at both `80×24` and `120×40` and ignores `Up`/`Down` arrows; `ConsoleCommandPopup` has zero `OptionList.OptionSelected` handler (dead mouse clicks) and occludes `#console-attachment-block` and `#console-dispatch-recovery`.
- **Contrast and state-integrity failures (`F-06`, `F-07`, `F-08`, `F-09`, `F-10`, `F-11`, `P1`):** Raw decorative tokens drop to `1.08:1–1.51:1` on light themes; hardcoded `"bright_black"` fails (`1.94:1–3.39:1`) across all 5 themes; alpha `$tldw-focus-fill` double-composites over `$ds-input-focus-bg` to `3.55:1` on `high_contrast_yellow_black`; `Enter` flashes false `Sending…` on blocked states while `Queue | $` (with riders), Raw CLI `Locked`, and empty `! ` render enabled primary CTAs; unselected `Ctrl+C` silently wipes drafts; next-send pricing is hover-only; Library authority disappeared from persistent Console chrome; and `ConsoleComposerBar` burns `14–26` cols on dead reservations and hides `Redirect` below `150` cols.

On 2026-12-03, after reviewing interactive terminal mockups of Option A (incremental polish) vs Option B (structural simplification), the owner explicitly selected:
1. **Primary slot:** Adopt ADR-210 (`Send ↔ ■ Stop ▾`).
2. **Deck vertical ceiling:** Option B (`ConsoleDeckTray` 1-row priority multiplexer).
3. **Editing keybindings:** CUA / GUI conventions (`Ctrl+A`/`C`/`X`/`V`/`Z`, never wiping draft on `Ctrl+C`).
4. **Menu surface:** Anchored, non-modal, filterable `ConsoleCommandDrawer`.
5. **Editor architecture:** Native Textual 8.x `TextArea` subclass + `ConsoleDeckTray` Chip Hybrid.

## Alternatives Considered

| Option | Why rejected |
| --- | --- |
| **Option A — Incremental polish on existing 7 sibling strips + `Static` editor + scrollable `Menu` modal** | Fixes P0/P1 defects sooner, but preserves 7 independent deck DOM subtrees that keep fighting for height/focus/popup anchors, keeps ~4,000 LOC of bespoke `Static` layout/caret code missing partial selection and word navigation, and leaves a blocking modal for common composer actions. |
| **Readline / Bash keymap inside composer (`Ctrl+A`/`E`/`K`/`U`/`W`, `Ctrl+C` clear)** | Collides with cross-platform copy/select-all/undo muscle memory (`F-09`), creates destructive draft loss on `Ctrl+C` reflex, and fights Textual's native `TextArea` CUA bindings. |
| **Standalone stacked strips with stricter `max-height` caps (no multiplexing)** | Even capped to `1–2` rows each, 5 active strips + status line + 3-row draft + recovery row still consume `12–15` rows at `80×24`, dropping transcript share below `25%` during multi-failure recovery and fragmenting keyboard focus across 6+ regions. |
| **Retaining the 7,213-LOC bespoke `Static` draft renderer and adding selection/word-nav manually** | Reimplements `TextArea`'s selection, grapheme wrapping, vertical goal column, clipboard cut/copy, and undo stack in bespoke Python while keeping fragile inline-token geometry (`F-13`) and high maintenance cost. |
| **Pure `TextArea` with inline text placeholders for pastes/files (no Deck Tray chips)** | Reintroduces token boundary corruption, partial-delete hazards inside fake inline tokens, and prompt-improvement placeholder fragility; promoting pastes/files to atomic `ConsoleDeckTray` chips keeps the `TextArea` buffer pure plain text while preserving exact payload and provenance guarantees. |

## Consequences

- **Spatial and ergonomic win:** Reclaims `26–30` horizontal cells at `80×24` (raising inner draft width from `23` cols to `49–54` cols, `>= 61%` of terminal), enables inline `Redirect` at `120×40`, guarantees `0` blind-typing states under armed Raw CLI, caps worst-case `80×24` deck height to `4` total rows (`>= 14–15` transcript rows visible), and eliminates `2` blank vertical composer margins at `120×40`–`220×50`.
- **Keyboard and accessibility parity:** Every deck action (including Dispatch Recovery, Staged Evidence, Prompt Queue, Attachment Chips, and next-send cost) is keyboard-reachable without mouse hover; all light/dark/HC/ASCII states pass WCAG AA (`4.5:1` text, `3.0:1` UI boundaries and Legible Disabled).
- **Codebase simplification:** Retires ~4,000 LOC of custom `Static` text layout/caret rendering in `console_composer_bar.py`, centralizes dispatch gating in one pure function, and moves deck/draft state cleanly into `UI/Console_Modules/` without raising `Tests/Architecture/test_screen_size_ratchet.py`.
- **Accepted tradeoffs:**
  - When `≥ 2` deck items are active simultaneously at `< 35` rows, lower-priority items require one keypress (`Next ▸` or `Expand ▾` / `Alt+D`) to inspect full details.
  - Right-aligned mode-morphing buttons trade idle-to-running pixel stasis (`TASK-25826`) for `+14–26` usable draft columns while preserving zero jitter across typing, focus, and hover within each mode.
  - Existing tests directly inspecting `ConsoleComposerBar`'s private `_Static` internals, `ConsoleComposerMenuModal` widget IDs, or `CONSOLE_TAB_REGIONS` tuples will migrate in lockstep across three independently verifiable phases (Phase 1 P0/P1 safety & contrast, Phase 2 Deck Tray + ADR-210 control deck + Command Drawer, Phase 3 `TextArea` + `ConsoleDraftController` cutover).
- **Governance follow-up upon acceptance:** When implementation begins, update `ADR-210`, `ADR-098`, and `ADR-299` headers with `Amended by: [ADR-375](375-console-composer-bounded-command-deck.md)`, rebuild `tldw_chatbook/css/tldw_cli_modular.tcss` via `python tldw_chatbook/css/build_css.py`, and keep `Tests/UI/test_console_composer_state_restyle.py`, `Tests/UI/test_design_token_governance.py`, and `Tests/Architecture/test_screen_size_ratchet.py` green on every phase.

## Links

- Independent audit: [Docs/QA/console-composer-ux-review-2026-12-03.md](../../Docs/QA/console-composer-ux-review-2026-12-03.md)
- Design spec: [Docs/superpowers/specs/2026-12-03-console-composer-option-b-design.md](../../Docs/superpowers/specs/2026-12-03-console-composer-option-b-design.md)
- Implementation plan: [Docs/superpowers/plans/2026-12-03-console-composer-option-b.md](../../Docs/superpowers/plans/2026-12-03-console-composer-option-b.md)
- Amended ADRs: [ADR-210](210-console-region-ownership.md), [ADR-098](098-visible-bounded-console-prompt-queue.md), [ADR-299](299-tui-keybinding-and-footer-hint-conventions.md)
- Preserved ADRs: [ADR-071](071-focus-mode-chrome-free-console.md), [ADR-079](079-console-library-conversation-authority.md), [ADR-094](094-raw-and-virtual-cli-execution-boundaries.md), [ADR-150](150-design-token-system-and-design-language.md), [ADR-161](161-component-pattern-library.md), [ADR-297](297-versioned-prompt-artifacts-and-safe-improvement-transactions.md), [ADR-350](350-local-console-prompt-draft-shelf.md)
