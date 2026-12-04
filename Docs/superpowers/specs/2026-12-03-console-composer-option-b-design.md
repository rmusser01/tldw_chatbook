# Console Composer Option B — Bounded 3-Layer Command Deck Design Spec

- **Date:** 2026-12-03
- **Status:** Proposed for review (docs-only design package; no runtime edits yet)
- **Governing ADR:** [ADR-375: Console Composer Bounded 3-Layer Command Deck, CUA Input Contract, and Native TextArea Hybrid](../../../backlog/decisions/375-console-composer-bounded-command-deck.md)
- **Audit Baseline:** [Console Composer UX Review 2026-12-03](../../QA/console-composer-ux-review-2026-12-03.md) (`HEAD` `5e3c8b2bd4`)
- **Implementation Plan:** [Console Composer Option B Implementation Plan](../plans/2026-12-03-console-composer-option-b.md)
- **Governing Contracts:** `PRODUCT.md`, `DESIGN.md`, `backlog/docs/design-language.md`, `backlog/docs/component-patterns.md`, `Docs/Architecture/console.md`, ADRs `071`, `079`, `094`, `098`, `150`, `161`, `210`, `297`, `299`, `350`

---

## 1. Purpose, Scope & Locked Owner Decisions

The Console composer ("control deck") on `HEAD` `5e3c8b2bd4` accumulates seven independent vertical strips, a 7,213-line bespoke `Static` text editor, a non-scrolling `height: 3` button modal, and unmigrated ADR-210 control duplication. The empirical audit (`Docs/QA/console-composer-ux-review-2026-12-03.md`) documented **20 findings** (`5` P0, `7` P1, `5` P2, `3` P3), including 0-column blind Raw CLI typing (`F-01`), complete composer clipping at `80×24` (`F-02`), three keyboard-unreachable deck strips (`F-03`), modal clipping (`F-04`), broken popup clicks & recovery occlusion (`F-05`), and `1.08:1–1.51:1` light-theme contrast collapses (`F-06`).

This specification defines **Option B**, locking five strategic decisions approved by the owner on 2026-12-03:

1. **Primary Action Slot (Q1):** Adopt ADR-210 — morph the primary action slot between `Send` (idle) and `■ Stop ▾` (active run), keeping `Queue` (and `Redirect` at `≥ 120` cols) right-aligned beside it, retiring `Composer ▾`, idle `"Send disabled"`, and hover-only `Send | $`.
2. **Vertical Deck Ceiling (Q2):** Adopt Option B's single 1-row priority-multiplexed **`ConsoleDeckTray`** so worst-case failure states never exceed `2` rows of deck chrome at `80×24` (`≤ 4` rows total including composer + recovery) and never push `#console-native-composer` off-screen.
3. **Composer Input Keybindings (Q3):** Adopt **CUA / GUI conventions** inside the focused composer (`Ctrl+A` select all, `Ctrl+C` copy — **never** clears unselected draft, `Ctrl+X` cut, `Ctrl+V` paste, `Ctrl+Z` undo, `Ctrl+Shift+Z`/`Ctrl+Y` redo, `Ctrl+Shift+Backspace` explicit clear with undo toast, per-line `Home`/`End`, `Ctrl+Home`/`Ctrl+End` whole draft, `Ctrl+Left`/`Ctrl+Right` word jump, `Shift+Arrow` selection, `Shift+Enter`/`Ctrl+J` newline, `Ctrl+E` conflict-free paste-chip expand).
4. **Menu Surface (Q4):** Replace `ConsoleComposerMenuModal` with an **anchored, non-modal, compact `ConsoleCommandDrawer`** directly above `[+ Menu]` (`height: $ds-control-height-compact`, grouped sections, arrow keys, instant type-to-filter, right-aligned shortcut hints).
5. **Editor Foundation (Q5):** Migrate from bespoke `Static` layout/caret rendering to a **Native Textual 8.x `TextArea` Subclass (`ConsoleDraftTextArea`) + `ConsoleDeckTray` Chip Hybrid**, orchestrated by a pure `ConsoleDraftController` (`UI/Console_Modules/draft_controller.py`).

### Non-Goals / Explicitly Preserved Boundaries
- Backend LLM streaming, agent runtime workers, permission stores, and non-Console screens are out of scope.
- All `ADR-098` prompt-queue controller/coordinator atomicity, context-epoch, and slot-retention semantics remain intact — only deck surface presentation and dispatch gating change.
- All `ADR-094` Raw CLI typed-prefix provenance, launch arming, and host-shell execution safety boundaries remain strictly intact.
- All `ADR-297` prompt-improvement SHA-256 snapshot/projection validation invariants and `ADR-350` Draft Shelf ownership remain strictly intact.

---

## 2. Target Architecture: The Bounded 3-Layer Command Deck

The bottom of `#console-shell` consolidates seven independent siblings into **three bounded layers** plus **two screen-anchored overlays**:

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│  #console-workspace-grid  (Chats rail | Transcript | Inspect rail)           │
├──────────────────────────────────────────────────────────────────────────────┤
│  Layer 1 · #console-deck-tray (ConsoleDeckTray)                              │
│    0 rows when idle; 1 row active (multiplexed at <35h or >=2 items);        │
│    optional expandable drawer (max 4 rows at <35h, max 8 rows at >=35h)      │
│    Owns: Dispatch Recovery · Vision Block · Narrow Raw CLI Host Banner ·     │
│          Staged Evidence · Prompt Queue · Per-Item Attachment/Paste Chips    │
├──────────────────────────────────────────────────────────────────────────────┤
│  Layer 3 (when placement == "above") · #console-status-chips                 │
│    1 row, 4 fixed zero-noise slots + +N ▾ overflow (never mid-word clips)    │
├──────────────────────────────────────────────────────────────────────────────┤
│  Layer 2 · #console-native-composer (ConsoleComposerBar)                     │
│    1..3 rows (<35h) or 1..6 rows (>=35h), margin: 0, dense left focus edge   │
│    [+ Menu]  │  ConsoleDraftTextArea (plain text)  │  Contextual Actions     │
│    Conditional 1-row footer strip: #console-prompt-improvement-recovery      │
├──────────────────────────────────────────────────────────────────────────────┤
│  Layer 3 (when placement == "below") · #console-status-chips                 │
└──────────────────────────────────────────────────────────────────────────────┘
  Anchored Overlays (overlay: screen, anchored above topmost visible deck row):
    • #console-command-popup   (slash-command autocomplete, clickable + arrows)
    • #console-command-drawer  (grouped, filterable composer action drawer)
```

### Placement Symmetry (`status_chips_position`)
The user's `above` / `below` placement preference for `#console-status-chips` (`resolve_status_chips_position`) is preserved. Both overlays (`#console-command-popup` and `#console-command-drawer`) anchor their bottom edge directly above the minimum `region.y` across all visible deck siblings (`#console-deck-tray`, `#console-status-chips`, `#console-native-composer`), so overlays cover transcript rows and **never** occlude recovery banners, staged riders, or status telemetry.

---

## 3. Exact Spatial Budgets & Viewport Degradation Matrix

### 3.1 Horizontal Cell Budget (`#console-native-composer`)

Hard invariant (ADR-210:464, closing `F-01` and `F-07`):
- **`draft_inner_width >= max(int(row_width * 0.55), 32)`** in **every** state (Idle, Active Run, Voice Capture, Armed Raw CLI, Staged Attachments, Blocked).
- Zero horizontal layout snap on first keystroke: no idle `"Send disabled: type a message"` strip exists to collapse when typing begins.
- Zero permanent dead right-cluster air: hidden `Stop`/`Redirect`/`✕` buttons reserve `0` cells at idle. Within a given run mode, button widths stay fixed so typing, focus, and hover produce `0` cells of jitter.

| Viewport (`W×H`) | Usable Row (`W - 3` edge/pad) | Left Slot `[+ Menu]` | Right Cluster (Idle) | Idle Inner Draft (`cols`, `%`) | Right Cluster (Active Run) | Active Run Inner Draft | Armed Raw CLI (`! cmd`) |
|---|---:|---:|---|---:|---|---|---|
| **`80×24`** | `77` | `8` (`+ Menu`) | `Send` (`6`) + `Mic ▾` (`7`) + gaps (`2`) = `15` | **`52` (`67.5%`)** *(was `23`)* | `Queue` (`7`) + `■ Stop ▾` (`10`) + gaps (`2`) = `19` *(Mic folds to Menu, Redirect inside `■ Stop ▾`)* | **`48` (`62.3%`)** | Host banner in `ConsoleDeckTray`; right slot = `Run (Host)` (`12`) → **`55` cols (`71.4%`)** *(was `0`!)* |
| **`100×30`** | `97` | `8` (`+ Menu`) | `Send` (`6`) + `Dictate ▾` (`11`) + gaps (`2`) = `19` | **`68` (`70.1%`)** *(was `32/45`)* | `Queue` (`7`) + `■ Stop ▾` (`10`) + `Dictate ▾` (`11`) + gaps (`3`) = `31` | **`56` (`57.7%`)** | Host banner in `ConsoleDeckTray`; `Run (Host)` (`12`) → **`75` cols** |
| **`120×40`** | `117` | `8` (`+ Menu`) | `Send` (`6`) + `Dictate ▾` (`11`) + gaps (`2`) = `19` | **`88` (`75.2%`)** *(was `33/65`)* | `Queue` (`7`) + `Redirect` (`10`) + `■ Stop ▾` (`10`) + `Dictate ▾` (`11`) + gaps (`4`) = `42` | **`65` (`55.6%`)** *(Redirect visible!)* | Inline badge `HOST SHELL (armed)` (`18`) + `Run (Host)` (`12`) = `31` → **`76` cols (`65.0%`)** |
| **`160×45`** | `157` | `8` | `Send` + `Dictate ▾` = `19` | **`128` (`81.5%`)** | `Queue` + `Redirect` + `■ Stop ▾` + `Dictate ▾` = `42` | **`105` (`66.9%`)** | Inline badge + `Run (Host)` = `31` → **`116` cols (`73.9%`)** |
| **`220×50`** | `217` | `8` | `Send` + `Dictate ▾` = `19` | **`188` (`86.6%`)** | `Queue` + `Redirect` + `■ Stop ▾` + `Dictate ▾` = `42` | **`165` (`76.0%`)** | Inline badge + `Run (Host)` = `31` → **`176` cols (`81.1%`)** |

#### Horizontal Drop Order on `#console-native-composer` (first dropped → last)
1. Inline consequence text (`Enter queues`, `Preparing…`, `Queue full`) — moves to `#console-status-chips` Run slot / footer.
2. Inline `HOST SHELL (armed)` badge — promotes to `ConsoleDeckTray` priority slot 3 whenever `row_width < 110` (or remaining draft `< 55%`).
3. `Dictate ▾` (shortens to `Mic ▾` at `< 100` cols; folds into `[+ Menu] ▸ Voice` at `< 95` cols during active run, **never** folding while actively recording/transcribing or Hands-free is on).
4. `Redirect` button — folds into `■ Stop ▾` popover below `116` cols (stays inline at `≥ 120` cols!).
5. `Queue` button — folds into `Enter` when `row_width < 72` (never below `80` cols in standard states).

### 3.2 Vertical Deck Budget (`F-02`, `F-20`, ADR-210:490-507)

| Viewport Height | Mode Class | Composer Margin | Max Draft Rows | `ConsoleDeckTray` Collapsed Max | `ConsoleDeckTray` Expanded Max | Status Line | Idle Transcript Share | Worst-Case Transcript Floor |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **`< 35` rows (`80×24`, `100×30`)** | `-console-compact` | `$ds-space-0` (`0`) | **`3`** *(scrolls internally with `↑ +N`/`↓ +N`)* | **`1` row** *(2 rows only if Prompt Improvement Recovery also open)* | `4` rows *(explicit user `Expand ▾`, dismissible on `Esc`)* | `1` row | `≥ 15` (`62.5%` pre-compact-nav) / `≥ 18` (`75%` post-ADR-210 Step 8) at `80×24` | **`≥ 10` rows (`41.7%`)** at `80×24` *(was `0` rows & off-screen composer!)* |
| **`≥ 35` rows (`120×40`–`220×50`)** | standard | `$ds-space-0` (`0`, reclaims `2` rows from `TASK-17657/17659`) | **`6`** *(scrolls internally with `↑ +N`/`↓ +N`)* | **`1` row** (multiplexed when `≥ 2` items; `2` rows max if image block + another blocker both demand inline actions) | `8` rows *(scrollable `VerticalScroll`)* | `1` row | `≥ 27` (`67.5%` pre-nav) / `≥ 30` (`75%` post-ADR-210) at `120×40` | **`≥ 22` rows (`55.0%`)** at `120×40` *(was `2–3` rows!)* |

---

## 4. Layer 1 — `ConsoleDeckTray` Priority Multiplexing & Per-Item Chips

### 4.1 Ownership & Pure State Model
A new pure module `tldw_chatbook/UI/Console_Modules/deck_tray.py` derives an immutable `ConsoleDeckTrayState` snapshot from existing store/controller projections (zero DOM access, zero duplicated business logic). A new widget `tldw_chatbook/Widgets/Console/console_deck_tray.py` (`#console-deck-tray`) renders it.

### 4.2 Priority Order (Highest Severity First)

Every active rider or blocker maps to one typed `DeckTrayItem(item_id, kind, priority, severity, summary_compact, summary_full, actions, detail_lines, dismissible, undo_token)`:

| Priority | Kind (`DeckItemKind`) | Source Owner | Compact 1-Row Inline Summary & Actions | Severity / Token |
|---:|---|---|---|---|
| **1** | `DISPATCH_RECOVERY` | `store.dispatch_recovery_for_presentation()` | `! Interrupted turn (blocks send)` · `[Retry]` `[Discard]` *(uses model-owned `action.label` / `disabled_reason`; busy state shows `Working…`)* | Error (`$ds-status-error-readable`) |
| **2** | `ATTACHMENT_BLOCK` | `run_controls.attachment_block` (`ConsoleAttachmentBlock`) | `! <model> can't accept images` · `[Remove imgs]` `[Switch model]` | Warning (`$ds-status-warning-readable`) |
| **3** | `RAW_CLI_BANNER` | `raw_cli_ui.raw_cli_authority()` (only when `! ` typed AND `row_width < 110` or draft floor triggered) | `! HOST SHELL · ARMED — runs unsandboxed as host user` (or `NOT ARMED [Arm…]` / `LOCKED [Settings…]`) | Error (`$ds-status-error-readable`) / Warning |
| **4** | `PROMPT_QUEUE` | `ConsolePromptQueuePresentation` (`count > 0` or `turn_recovery_id`) | `Queue N/10 · <state> · Next: "<preview>"` · `[Manage]` `[<primary_action>]` | Info / Warning (`$ds-active-fg` / `$ds-status-warning-readable`) |
| **5** | `STAGED_EVIDENCE` | `_build_console_staged_evidence_strip_state()` | `Staged evidence (N): <title1>, <title2>` · `[Clear]` | Accent (`$ds-value-fg`) |
| **6** | `ATTACHMENT_CHIP` | `store.pending_attachments()` (1 item per staged file, max 5) | `📎 diagram.png (420 KB)` · `[✕]` *(per-file removal with 5s Undo toast!)* | Accent (`$ds-value-fg`) |
| **7** | `PASTE_CHIP` | `ConsoleDraftController.paste_chips` (large pastes `>500` chars or `>6` lines, or inline files) | `📋 Pasted text (861 chars · 14 lines)` · `[Expand Ctrl+E]` `[✕]` | Muted/Accent (`$ds-text-primary`) |

### 4.3 Multiplexing Rules & Interaction
- **`0` items:** `#console-deck-tray` has `display: none` (`0` rows).
- **`1` item:** Renders directly on 1 compact row (`height: $ds-control-height-compact`) with its full summary and inline `height: 1` `ComposerControlButton` actions. No mux chrome (`Deck 1/1`) is shown.
- **`≥ 2` items (collapsed default):**
  - Renders **1 compact row**:
    - Left: `▲ Deck (N):` + active item pill/summary (defaults to priority #1, e.g., `! Interrupted turn`) + on `≥ 120` cols, compact numbered pills for items `2..K` (`[2: 📎 2 files] [3: Queue 3/10]`).
    - Right: active item's primary action buttons (e.g., `[Retry] [Discard]`), plus `[Next ▸]` (cycles active slot `1→2→…→N`) and `[Expand ▾]` (`Alt+D`, toggles expanded list).
  - **Auto-promotion rule:** Whenever a *new* item of higher priority arrives (e.g., `DISPATCH_RECOVERY` fires while user was viewing `STAGED_EVIDENCE`), `active_item_id` resets to priority #1 automatically.
- **Expanded mode (`Expand ▾` or `Alt+D`):**
  - Renders a bounded `VerticalScroll` list directly inside `#console-deck-tray` (`max-height: $ds-size-4` at `< 35` rows, `$ds-size-8` at `≥ 35` rows), one dense row per item, with per-item buttons (`[Retry]`, `[Remove]`, `[Expand Ctrl+E]`, `[✕]`) and a `[Collapse ▴]` button.
  - Pressing `Esc` while focus is inside the expanded tray collapses the tray first, then returns focus to `#console-native-composer` on the next `Esc` (preserving ADR-299's Esc ladder).
- **Per-item `[✕]` Undo Safety (`F-14`):** Removing an individual attachment chip or paste chip pushes a 1-slot reversible undo record (5-second toast `"Removed diagram.png — Undo"` + `Ctrl+Z` restores a removed paste chip immediately). Bulk `#console-clear-attachment` (`✕` in `#console-composer-actions`) is **retired**.
- **Prompt Improvement Recovery (`#console-prompt-improvement-recovery`):** Remains a 1-row conditional footer inside `#console-native-composer` (`Draft improved · [Undo] [Review diff]` using `$ds-status-ready-readable` for AA contrast on all themes) and shares the compact row cap.

### 4.4 Legacy Sibling Compatibility Strategy
During Phase 1 (before `ConsoleDeckTray` lands in Phase 2), the existing `#console-staged-evidence-strip`, `#console-dispatch-recovery`, `#console-prompt-queue`, and `#console-attachment-block` widgets receive immediate P0/P1 fixes (keyboard focus inclusion, `max-height` caps, readable warning tokens, popup occlusion avoidance). In Phase 2, `ConsoleDeckTray` subsumes their visual layout inside `#console-shell` while preserving their public controller/action callbacks and semantic IDs on the rendered sub-rows (or delegating tests cleanly in the same PR, per ADR-210 migration rules).

---

## 5. Layer 2 & 3 — Primary-Slot Morph, Single-Source Dispatch Gate & Telemetry Line

### 5.1 Single-Source Dispatch Readiness Gate (`F-08`)

A new pure function in `tldw_chatbook/UI/Console_Modules/composer_dispatch_gate.py`:

```python
@dataclass(frozen=True, slots=True)
class ComposerDispatchGate:
    mode: Literal["send", "queue", "raw_cli", "preparing", "blocked"]
    can_submit: bool                 # True iff Enter / primary click may submit
    can_acknowledge_optimistic: bool # True iff optimistic "Sending…" row may paint
    primary_label: str               # "Send" | "Queue" | "Run (Host)" | "Arm…" | "Locked" | "Queue full" | "Preparing…"
    primary_variant: Literal["primary", "default", "warning", "error"]
    primary_disabled: bool           # Always == not can_submit (except Arm… which opens arm modal)
    primary_tooltip: str             # Exact reason or action copy (never stale "send" in Queue mode)
    inline_consequence: str          # Short status/reason text (never idle "Send disabled")
    refusal_code: str | None         # Machine code for tests & refusal routing
```

`derive_composer_dispatch_gate(...) -> ComposerDispatchGate` is the **sole authority** consumed by:
1. `ConsoleComposerBar.sync_action_state()` (sets `#console-send-message` label, `disabled`, `variant`, and `tooltip`).
2. `ChatScreen.on_key` (`Enter` branch — checks `gate.can_submit` or `gate.refusal_code` rather than bypassing `send_button.disabled`).
3. `send_acknowledgement._acknowledged_text()` (checks `gate.can_acknowledge_optimistic` — guarantees **zero** false `Sending…` flashes on provider-setup block, vision-attachment block, emergency-stop hold, dispatch-recovery block, wake turn, or empty/blocked raw CLI!).

#### Truth Table (Closing All 4 Contradictions in `F-08`)

| State | `mode` | `can_submit` | `can_acknowledge_optimistic` | Primary Button (`label`, `disabled`, `variant`) | Behavior on `Enter` / Click |
|---|---|---:|---:|---|---|
| Idle, empty draft, no attachment | `send` | `False` | `False` | `Send`, `disabled=True`, `default` | No-op (silent; no nag strip) |
| Idle, ready draft (or valid vision image) | `send` | `True` | `True` *(chat only; `False` for `/cmd`)* | `Send`, `disabled=False`, `primary` | Paints `Sending…`, submits |
| Idle, setup / vision / dispatch-recovery / e-stop / wake blocked | `blocked` | `False` | **`False`** *(fixes false `Sending…`!)* | `Send`, `disabled=True`, `default` | Surfaces refusal / focuses recovery; **never** flashes `Sending…` |
| Active run, empty draft | `queue` | `False` | `False` | `■ Stop ▾` (primary slot) + `Queue` (`disabled=True`, tooltip `"Type a message to queue."`) | No-op |
| Active run, text-only draft, queue `< 10` | `queue` | `True` | `False` *(queue has own pill)* | `■ Stop ▾` (`error`/`warning`) + `Queue` (`disabled=False`, `primary`) | Enqueues prompt |
| Active run, draft + staged attachment or staged evidence | `blocked` | **`False`** *(fixes `F-08` #2!)* | `False` | `■ Stop ▾` + `Queue` (**`disabled=True`**, `default`, tooltip `"Remove attachments or staged evidence before queueing."`) | Refuses cleanly; never advertises enabled `Queue` |
| Active run, queue full (`10/10`) or `Preparing…` | `preparing` / `blocked` | `False` | `False` | `■ Stop ▾` + `Queue` (`disabled=True`, consequence in Status Run slot) | Refuses cleanly |
| Typed `! ` + empty command (`"!   "`) | `raw_cli` | **`False`** *(fixes `F-08` #4!)* | `False` | `Run (Host)` (**`disabled=True`**, `default`, tooltip `"Type a command after ! to run."`) | No-op / polite hint |
| Typed `! cmd`, Raw CLI `locked` | `raw_cli` | **`False`** *(fixes `F-08` #3!)* | `False` | `Locked` (**`disabled=True`**, `default`, tooltip `"Unlock Raw CLI in Settings > Privacy & Security."`) | Opens hint / Settings link on explicit deck action; never enabled primary CTA |
| Typed `! cmd`, Raw CLI `unlocked` (not armed) | `raw_cli` | `False` *(opens Arm modal)* | `False` | `Arm…` (`disabled=False`, `warning`, tooltip `"Arm raw CLI for this launch."`) | Opens `_ARM_TITLE` confirmation modal; draft preserved intact |
| Typed `! cmd`, Raw CLI `armed` | `raw_cli` | `True` | `False` *(raw CLI has own card)* | `Run (Host)` (`disabled=False`, `error` / danger accent, tooltip `"Execute unsandboxed host shell command."`) | Executes via `raw_cli_ui` |

### 5.2 Primary-Slot Morph & Action Controls (`F-07`, `F-10`, `F-17`)
- **Idle right cluster:** `[Send]` (`w=6`) + `[Dictate ▾]` (`w=11`, or `Mic ▾` `w=7` at `< 100` cols).
- **Active-run right cluster:** `[Queue]` (`w=7`, enabled when draft ready & rider-free) + conditional `[Redirect]` (`w=10`, visible at `≥ 120` cols) + **`[■ Stop ▾]`** (`w=10`, primary stop action; `▾` opens a 2-row anchored popover with `Redirect current turn` and `Stop all sub-agents` per ADR-210 Step 1) + `[Dictate ▾]` (folded into `[+ Menu]` below `95` cols during active run unless capturing/hands-free).
- **Voice unification:** `Dictate ▾` hosts both `Speak replies: Off/On/Paused` and `Hands-free: Off/Starting…/On` (with existing ADR-338 / TASK-33626.1 consent flows), retiring the duplicate switches in `#console-workbench-header` in the same PR.
- **Retired controls:** `#console-composer-collapse` (`Composer ▾` / `Expand ▴`), `#console-send-disabled-reason` idle nag (`"Send disabled: type a message"`), `#console-clear-attachment` (`✕`), and the hover-only `| $` label suffix on `#console-send-message`.

### 5.3 Layer 3 — 4-Slot Status Telemetry Line & Library Policy (`F-10`, `F-11`, `F-15`)

`ConsoleStatusChips` (`#console-status-chips`) renders four whole-slot compacted groups (zero defaults shown, zero mid-word clipping, no `◀ ▶` scroll arrows needed at `≥ 80` cols):

1. **Slot 1 — Run & Urgent Safety:**
   - Emergency stop held (`! Held — Clear`) / Config unreadable (`! Config error`) / `Temp` marker (`◌ Temp`) when active;
   - Run state (`Ready` · `● Running 0:18` · `◆ Waiting · 1 call · Alt+A` · `✗ Failed` · `Preparing…` · `Queue full`);
   - In Focus mode (`ADR-071`), pending Hooks count and `Library` chip pin immediately after Run and never fold.
2. **Slot 2 — Provider/Model:** Single merged segment (`openai/gpt-5.6-terra` at `≥ 110` cols; short id `gpt-5.6-terra` at `< 110` cols; warning indicator if save retry pending per ADR-095). Clicking or `Alt+M` opens Switch Model.
3. **Slot 3 — Context & Keyboard-Accessible Cost (`F-10`):**
   - Full (`≥ 110` cols): `ctx 4% (200k) · $0.00 · next ~$0.01`
   - Compact (`80–109` cols): `ctx 4% · ~$0.01 next` (or `$0.38 · ~$0.04` when spend `> 0`)
   - Focused segment or `Enter` opens Chat Details ▸ Usage & Cost; next-send estimate updates via ADR-088's lightweight projection with zero mouse-hover requirement!
4. **Slot 4 — Authority & Non-Default Flags:**
   - **Library Authority (`ADR-079`, closing `F-11`):** Always visible in `#console-workbench-header` (`Library: Auto off · Agent blocked`) AND in Focus mode inside `#console-status-chips` (never folds); also registered in `Ctrl+P` command palette (`Console: Library access…`). Until ADR-210 Step 2 moves it into the unified header, Slot 4 renders `Library: Auto off · Agent blocked` (compact `Library: off` at `80` cols) so the ADR-079 guarantee is restored immediately and never lapses!
   - Non-default flags ONLY (`System: custom`, `Persona: <name>`, `Hands-free on`, `Speaking replies`, `Sources: N`). Zero/default values (`System Prompt: off`, `Assistant: General`, `Sources: 0`, `Approvals: 0 pending`) are **omitted**.
   - Any excess flags fold whole into a focusable `+N ▾` segment (ADR-210:453).

---

## 6. Anchored Compact `ConsoleCommandDrawer` (Replacing `ConsoleComposerMenuModal`)

Closing `F-04` and `F-16`:
- **Widget:** `tldw_chatbook/Widgets/Console/console_command_drawer.py` (`ConsoleCommandDrawer`, `#console-command-drawer`), mounted in `#console-shell` with `overlay: screen` and anchored directly above `[+ Menu]` (bottom edge above the topmost visible deck row, identical to `ConsoleCommandPopup.reposition()`).
- **Geometry:**
  - Width: `min(54, screen.width - 2)`.
  - Height: `auto`, clamped to `max-height: min(18, screen.height - bottom_deck_height - 3)` inside a `VerticalScroll` container with a `▼ more` indicator whenever `max_scroll_y > 0`.
  - Every action row uses `height: $ds-control-height-compact` (`1` row), left-aligned label + right-aligned muted shortcut badge (`$ds-text-muted`).
  - Disabled rows keep Legible Disabled contrast (`>= 3:1`, `$ds-text-disabled-readable`) with a 1-row inline or compact sub-line reason (`$ds-status-warning-readable`).
- **Instant Type-to-Filter & Navigation:**
  - Opening `[+ Menu]` (click, `Tab`+`Enter`/`Space`, or `Alt+.` / palette) places focus on an inline 1-row filter input (`Filter actions…`) at the top of the drawer.
  - `Up`/`Down` (and `Home`/`End`, plus `j`/`k` when filter is empty) move highlight across enabled rows (disabled rows remain readable and navigable with reason preview, inert on `Enter`).
  - Typing any letter filters live across group headers, labels, and slash aliases (`"img"` → `Generate Image`, `Paste image`, `Attach file`).
  - `Enter` invokes the highlighted action, closes the drawer, and restores focus cleanly to `#console-native-composer` (unless the action opens a follow-up modal).
  - `Esc`, clicking outside the drawer, or switching tabs dismisses cleanly and restores focus to `#console-native-composer` (`ADR-299` safe-dismissal contract).
- **Grouped IA (ADR-210 Step 7):**
  - **Add:** `Attach file…` · `Paste image` (`Alt+V`) · `Search Library…` (`/library`)
  - **Draft:** `Improve current draft…` *(disabled-with-reason when empty, consistent rule!)* · `Prompts & Mix-ins (N)…` (`/prompt`) · `Save draft to shelf…` · `Undo prompt improvement` *(when applicable)*
  - **Create:** `Generate Image…` (`/generate-image`) · `Generate Caption…` *(disabled-with-reason without image)* · `Generate Video…` (`/generate-video`)
  - **Roleplay:** `Impersonate` · `Buddy…`
  - **Chat & Authority:** `Library access…` · `Save chat` *(ephemeral only)* · `Save as Chatbook…`
  - **Voice *(shown when `Dictate ▾` is folded at narrow widths)*:** `Start dictation` (`Ctrl+Shift+V`) · `Speak replies: Off/On` · `Hands-free: Off/On` (`Ctrl+Shift+H`)

---

## 7. Native `TextArea` + `ConsoleDraftController` Hybrid Editor (`F-09`, `F-13`)

### 7.1 Why Hybrid (`TextArea` Buffer + `ConsoleDeckTray` Chips)
`ConsoleComposerBar` currently spans 7,213 LOC largely because it reimplements soft-wrap layout, cursor geometry, blinking, scrolling, and inline collapsed segment spans inside a `Static` widget — yet still lacks partial text selection, word navigation, per-line `Home`/`End`, goal-column memory, and bottom scroll indicators (`F-13`).

Under Option B:
1. **`ConsoleDraftTextArea(TextArea)`** (thin ~250-LOC Textual 8.x `TextArea` subclass in `Widgets/Console/console_draft_text_area.py`) owns **plain-text editing only**: native soft-wrapping, partial selection (`Shift+Arrow`, `Ctrl+A`, mouse drag), CUA clipboard (`Ctrl+C`, `Ctrl+X`, `Ctrl+V`), word movement/deletion (`Ctrl+Left`/`Right`, `Ctrl+Backspace`/`Delete`), per-line `Home`/`End` + `Ctrl+Home`/`End`, vertical goal-column memory, native undo/redo, and 1–3 (`-console-compact`) / 1–6 (standard) auto-growth with internal scrolling.
2. **`ConsoleDraftController`** (pure ~400-LOC controller in `UI/Console_Modules/draft_controller.py`) owns **all Console domain invariants**, independent of Textual DOM internals:
   - **Revision-pinned send capture (`ConsoleDraftStash`):** Maintains monotonic `edit_serial` and `generation` counters incremented on every buffer edit or chip mutation; builds immutable `ConsoleDraftStash` assembling the `TextArea` body + attached `PasteChip` payloads in deterministic order (matching existing canonical text semantics).
   - **Raw CLI provenance (`ADR-094`):** Tracks `raw_cli_prefix_typed: bool`. Set `True` **only** when the user manually types `"!"` then `" "` at `(row=0, col=0..1)` via key events (`Paste` events NEVER arm `raw_cli_prefix_typed`; loading history or programmatically restoring a non-raw stash NEVER arms it; editing away `"! "` immediately resets it to `False`). Escaped `"\! "` classifies as `escaped_chat` and strips the leading backslash identically via `unescape_console_raw_chat_stash()`.
   - **Large paste & inline file chips (`TASK-37870` migration):** Intercepts `events.Paste` inside `ConsoleDraftTextArea`. When `collapse_large_pastes` is enabled and `len(pasted) > paste_collapse_threshold` (default `500` chars) OR `pasted.count("\n") >= 6`, the paste is stored as an atomic `PasteChip(chip_id, label, payload, char_count, line_count, origin="paste"|"file", insert_anchor)` inside `ConsoleDraftController` and projected into `ConsoleDeckTray` (stripping leading `\n` from display previews while preserving exact raw bytes in `payload`, fixing `F-13`'s blank row 0!). Pressing `Ctrl+E` expands the newest/focused `PasteChip` into the `TextArea` buffer (or re-collapses if unchanged).
   - **Prompt Improvement Transactions (`ADR-297`):** `capture_snapshot()` builds `ComposerDraftSnapshot` + SHA-256 `fingerprint` covering both `TextArea` text and ordered `PasteChip` entries; `project_for_model()` emits `ComposerModelProjection` with opaque nonce-bound placeholders for inline-file chips; `apply_improvement()` validates exact `(edit_serial, generation, fingerprint)` fail-closed and populates the 1-row `#console-prompt-improvement-recovery` bar (`Undo` / `Review changes`).
   - **Prompt History Recall & Ghost Text (`F-13`):**
     - `Up` recalls previous prompt history **only** when the draft is empty OR single-line with caret on row 0 (never clobbering a multi-line unsent draft when navigating up past row 0!).
     - `Alt+Up` / `Alt+Down` explicitly cycle prompt history even while editing a multi-line draft, saving and restoring the exact `(text, cursor_location, paste_chips)` when returning past the newest entry.
     - Ghost text renders via a lightweight overlay/placeholder suffix styled in `$ds-text-placeholder` + `italic` (never hardcoded `"bright_black"`), accepted by pressing `Right` at end-of-document.
   - **Symmetric Overflow Indicators (`F-13`):** When `ConsoleDraftTextArea` content exceeds visible height (`3` compact / `6` standard), the composer border/footer badge displays symmetric cues (`↑ +N` when `scroll_y > 0`, `↓ +N` when `scroll_y < max_scroll_y`, or `Row L/T (↓ +N)`).

### 7.2 CUA Editing Keybinding Table (`ADR-299` Amendment, Closing `F-09`)

| Key | Action Inside Focused `ConsoleDraftTextArea` | Notes |
|---|---|---|
| `Enter` | Submit (`Send` / `Queue` / `Run (Host)` / accept open slash popup) | Obeys `derive_composer_dispatch_gate()` |
| `Shift+Enter` / `Ctrl+J` | Insert newline (`\n`) | Works in all terminals (Kitty/CSI-u + legacy `Ctrl+J`) |
| `Ctrl+A` | Select entire draft | CUA standard |
| `Ctrl+C` | Copy selected text to clipboard (**no-op + subtle hint `"Select text to copy"` when nothing is selected — NEVER clears draft!**) | Fixes `F-09` ADR-299 Rule 2 violation |
| `Ctrl+X` | Cut selected text to clipboard | CUA standard |
| `Ctrl+V` | Paste text (large pastes route to `PasteChip`) | CUA standard |
| `Ctrl+Z` | Undo last edit / paste-chip removal / prompt improvement | Native + controller history |
| `Ctrl+Shift+Z` / `Ctrl+Y` | Redo | CUA standard |
| `Ctrl+Shift+Backspace` | Explicitly clear entire draft (pushes undo entry + `"Draft cleared — Ctrl+Z to undo"` toast) | Safe replacement for destructive `Ctrl+C`/`Ctrl+U` |
| `Ctrl+U` | Delete from start of **current logical line** to caret (matching POSIX/editor line-start kill, never deleting past caret) | Fixes `F-09` tail-deletion bug |
| `Home` / `End` | Start / end of current visual/logical line | Fixes `F-13` whole-draft jump |
| `Ctrl+Home` / `Ctrl+End` | Start / end of entire draft | CUA standard |
| `Ctrl+Left` / `Ctrl+Right` (`Alt+B`/`F`) | Jump previous / next word | Fixes `F-13` |
| `Ctrl+Backspace` / `Ctrl+Delete` | Delete previous / next word | CUA standard |
| `Shift+Arrow` / `Shift+Home` / `Shift+End` | Extend selection | Fixes `F-13` |
| `Ctrl+E` | Expand / collapse latest `PasteChip` | Conflict-free under CUA |
| `Alt+Up` / `Alt+Down` | Explicit prompt-history recall (safe in multiline drafts) | Fixes `F-13` multiline clobber |
| `PageUp` / `PageDown` | Scroll `#console-native-transcript` without leaving composer | Preserved passthrough (`_CONTROL_PASSTHROUGH_KEYS`) |
| `Ctrl+G` | Stop active Console run | Preserved (`STOP_RUN_KEY`) |
| `Esc` | Esc ladder: close popup/drawer → collapse expanded deck tray → discard provisional voice → return to draft | Preserved ADR-299 / ADR-338 |

### 7.3 Narrow-Restyle Performance Contract (`test_console_composer_state_restyle.py`)
`ConsoleComposerBar` preserves `INTERACTION_CLASSES = ("console-composer-focused", "console-composer-has-draft")` and `INTERACTION_STYLED_DESCENDANTS` targeting only `#console-native-composer`, `#console-draft-input` (aliasing `#console-command-visible-text` test ID contract or updating the narrow-set assertion in lockstep), and `#console-send-message`, so `load_draft("")` on send acceptance never restyles unrelated buttons or deck siblings.

---

## 8. Focus Ring, Overlays, Setup Modal & Footer Contracts

### 8.1 5-Region Reading-Order Focus Ring (`F-03`, `F-12`, ADR-210:724)

Replace the current disjoint 4-tuple `CONSOLE_TAB_REGIONS` (`chat_screen.py:926-936`) with ADR-210's 5 reading-order regions:

1. **Top (`console-top-bar`):** `("console-workbench-header", "console-control-bar", "console-native-tab-strip")`
2. **Chats Rail (`console-left-rail`):** `("console-context-rail-handle", "console-left-rail")`
3. **Transcript (`console-transcript-surface`):** `("console-transcript-region",)`
4. **Inspect Rail (`console-right-rail`):** `("console-inspector-rail-handle", "console-right-rail")`
5. **Control Deck (`console-native-composer`):** `("console-deck-tray", "console-status-chips", "console-native-composer")` *(during Phase 1 before `ConsoleDeckTray` merges siblings: `("console-staged-evidence-strip", "console-dispatch-recovery", "console-prompt-queue", "console-attachment-block", "console-status-chips", "console-native-composer")`)*

- **`Tab` / `Shift+Tab`:** Walks strictly within the current region in top-to-bottom, left-to-right visual order — **never** teleporting from bottom composer to top header!
- **`F6` / `Shift+F6`:** Cycles the 5 regions in visual reading order (skipping hidden panes; collapsed right rail uses `CONSOLE_PANE_COLLAPSED_STAND_IN`).
- **`CONSOLE_FOCUS_PANE_FOR_WIDGET`:** Maps every deck strip ID (`console-deck-tray`, `console-status-chips`, plus Phase-1 sibling IDs) to `"console-native-composer"`, and header/control-bar/tab-strip IDs to `"console-top-bar"`.
- **Palette Twins (`ADR-011`):** Register `Console: Clear staged evidence`, `Console: Manage prompt queue`, `Console: Retry / Discard interrupted turn`, `Console: Expand / Collapse deck tray (Alt+D)`, and `Console: Library access…` in the Console action registry so every deck action is reachable both in-region and via `Ctrl+P`.

### 8.2 `ConsoleSetupModal` `Space` & Chord Fix (`F-12`)
In `tldw_chatbook/Widgets/Console/console_setup_modal.py:398-414`, exclude `event.key == "space"` (when focus sits on an action `Button`) and `_is_modified_chord(event.key)` from the printable-key swallow in `on_key`, and ensure setup action buttons bind `Binding("space", "press", show=False)` (or reuse `ComposerControlButton`).

### 8.3 `ConsoleCommandPopup` Click, Occlusion & Race Fixes (`F-05`, `F-19`)
1. **Mouse selection:** Add `@on(OptionList.OptionSelected, "#console-command-popup-options")` on `ConsoleCommandPopup` posting `ConsoleCommandPopup.SuggestionSelected(suggestion)`; handle in `ChatScreen` via `_accept_console_command_popup(suggestion)` and restore focus to `#console-native-composer`.
2. **Complete occlusion avoidance:** `reposition()` queries all visible deck siblings (`#console-deck-tray`, `#console-status-chips`, `#console-staged-evidence-strip`, `#console-dispatch-recovery`, `#console-prompt-queue`, `#console-attachment-block`, `#console-native-composer`) and clamps `height = min(len(suggestions), MAX_VISIBLE_ROWS, max(3, bottom_y - 3))` so it never covers any blocker or clips into the nav bar.
3. **Focus/freshness races:** Dismiss popup in `action_focus_previous` (`Shift+Tab`) and on composer blur; call `self._ensure_console_command_popup_current()` before `self._accept_console_command_popup()` in `action_focus_next` (`Tab`).

### 8.4 ADR-210 Ranked Footer Hints (`F-16`)
Re-rank `_register_console_footer_shortcuts()` (`chat_screen.py:4937-4996`) strictly by ADR-210:465-474:
1. State-critical: `Ctrl+G stop run` (active run), `Alt+A approval` (pending approval), `Ctrl+Shift+F exit focus` (**only** when `focus_mode == True`), setup `Enter` (when setup blocked).
2. Focused-region active keys:
   - Composer focused: `Enter send` (or `Enter queue` / `Enter run`), `Ctrl+J newline`, `/ commands` (plus `Tab deck` when `#console-deck-tray` is visible).
   - Transcript focused: `Transcript keys · Esc to type`, `j/k select`, `Y trace`, `U review reports`.
3. Primary navigation: `Alt+M model`, `Ctrl+K chats`, `F6 pane`.
4. Palette & secondary: `Ctrl+P palette`, `Ctrl+Shift+F focus` (when `focus_mode == False`).
5. Always pinned last: `F1 keys`.

Update `DRAFT_PLACEHOLDER` to `"Ask, / commands, ! shell, or Ctrl+J newline…"`.

---

## 9. Design Tokens, Contrast & ASCII Resilience (`F-06`, `F-18`)

### 9.1 Token Additions & Migrations (`ADR-150`, `ADR-161`)
1. Add `$ds-status-ready-readable: $text-success;` to `tldw_chatbook/css/core/_variables.tcss` (inherits `themes.py::_READABLE_TEXT_HUES` automatic `>= 4.5:1` AA guarantee on all 89 themes).
2. Replace raw decorative status foregrounds on text/borders across `_console.tcss`, `_console_panels.tcss`, and `dispatch_recovery.py`:
   - `#console-prompt-improvement-status` & `.console-composer-has-draft` `border-left` → `$ds-status-ready-readable`
   - `.console-send-disabled-reason`, `.console-composer-recovery`, `#console-attachment-block-copy`, `#console-dispatch-recovery-warning`, `#console-native-composer.console-composer-setup-blocked` → `$ds-status-warning-readable`
   - `.console-voice-status` (listening) → `$ds-active-fg`; `.console-voice-status-error` → `$ds-status-error-readable`
3. Delete dead `color: rgb(245,245,245);` at `_console.tcss:2599-2603` and add `_RGB_RE = re.compile(r"\brgba?\s*\(", re.IGNORECASE)` enforcement to `Tests/UI/test_design_token_governance.py` so raw `rgb(...)`/`rgba(...)` literals are banned outside `_variables.tcss` and `Themes/`.
4. Replace hardcoded Rich `"bright_black"` (`console_composer_bar.py:720, 3589, 3591, 4179`) with theme-resolved `$ds-text-placeholder` (`$text-muted`, verified `4.55:1–6.77:1` across all 5 themes), using `italic` + `$ds-text-placeholder` for history ghost text.
5. **Opaque `$tldw-focus-fill` & Primary Contrast Fix (`tldw_chatbook/css/Themes/themes.py`):**
   - Root cause verified on `high_contrast_yellow_black`: `_focus_fill()` returned an alpha-bearing color (`#dedede4c`) which double-composited over `#console-native-composer`'s `$ds-input-focus-bg` to `#7D7D7D` (`3.55:1` against `#EEEEEE` text, `2.26:1` disabled focused).
   - Fix `_focus_fill()` to emit an **opaque** resolved focus fill (blended against `panel` and tested against `text` `>= 4.5:1` AND `text-muted` `>= 3.0:1` for focused disabled buttons), and verify `Button.-primary` rest/focus contrast (`>= 4.5:1`) in `Tests/UI/test_theme_contrast.py` across `textual-dark`, `textual-light`, `paper_light`, and `high_contrast_yellow_black`.
6. Rebuild `tldw_chatbook/css/tldw_cli_modular.tcss` via `python tldw_chatbook/css/build_css.py` on every TCSS change.

### 9.2 Complete ASCII Fallback Coverage (`F-18`)
- Add `"▴": "^"`, `"◀": "<"`, `"▶": ">"`, `"■": "#"`, `"▲": "^"`, `"📋": "[P]"` to `ASCII_GLYPH_FALLBACKS` in `tldw_chatbook/Widgets/glyph_fallback.py` (while keeping punctuation `·`/`…` resolved explicitly on chrome labels via `resolve_glyph()` so user filenames are never altered by `resolve_glyph_text()`).
- Route every label in `ConsoleComposerBar`, `ConsoleDeckTray`, `ConsoleStatusChips`, and `ConsoleCommandDrawer` through `resolve_glyph_text()` / `resolve_glyph()`.
- Add an automated ASCII-mode composer cluster render test asserting `all(ord(ch) < 128 for ch in rendered_chrome)` across idle, active-run, Raw CLI, Deck Tray, and Drawer states.

---

## 10. Module Decomposition, Ratchet Compliance & Migration Risks

### 10.1 Module Ownership (`DESIGN.md §7` & `test_screen_size_ratchet.py`)
`ChatScreen` (`chat_screen.py`) MUST NOT grow in lines or method count. All new logic lives in dedicated modules:
- `tldw_chatbook/UI/Console_Modules/composer_dispatch_gate.py` — Pure single-source dispatch readiness predicate.
- `tldw_chatbook/UI/Console_Modules/deck_tray.py` — Pure priority multiplexer state & action derivation.
- `tldw_chatbook/UI/Console_Modules/draft_controller.py` — Pure draft revision, Raw CLI provenance, `PasteChip`, ADR-297 snapshot/projection, history recall, and ghost-text controller.
- `tldw_chatbook/Widgets/Console/console_deck_tray.py` — `ConsoleDeckTray` widget (`#console-deck-tray`).
- `tldw_chatbook/Widgets/Console/console_command_drawer.py` — Anchored filterable `ConsoleCommandDrawer` widget (`#console-command-drawer`).
- `tldw_chatbook/Widgets/Console/console_draft_text_area.py` — Thin Textual 8.x `TextArea` subclass with CUA bindings, auto-growth (`1..3` / `1..6`), paste interception, and overflow cues.
- `tldw_chatbook/Widgets/Console/console_composer_bar.py` — Slim shell composing `[+ Menu]` + `ConsoleDraftTextArea` + contextual actions + `#console-prompt-improvement-recovery` (retires ~4,000 LOC of bespoke `Static` layout/caret code in Phase 3).

### 10.2 Phased Delivery & Risk Controls
1. **Phase 1 (Immediate Risk Retirement — Tasks 1–5):** Ships all P0/P1 safety, keyboard reachability, single-source dispatch gating, WCAG contrast, popup click/occlusion, CUA `Ctrl+C` safety, and compact height caps **without** requiring `TextArea` cutover yet. Every PR is independently shippable and shrinks regression blast radius.
2. **Phase 2 (Option B Control Surface — Tasks 6–9):** Ships `ConsoleDeckTray`, ADR-210 primary-slot morph (`Send ↔ ■ Stop ▾` + `Dictate ▾`), 4-slot zero-noise `ConsoleStatusChips` + `Library` policy restoration + ranked footer, and `ConsoleCommandDrawer`. Retires `ConsoleComposerMenuModal` and `Composer ▾`.
3. **Phase 3 (Native `TextArea` Hybrid Cutover — Tasks 10–12):** Extracts `ConsoleDraftController`, introduces `ConsoleDraftTextArea`, migrates large pastes/files to `ConsoleDeckTray` chips, cuts over `ConsoleComposerBar`, deletes ~4,000 LOC of legacy `Static` layout/caret code, updates `Docs/Architecture/console.md`, and verifies the full viewport/theme/WCAG matrix.

### 10.3 Verification Matrix (Required Before Declaring Complete)
- **Unit & Integration Tests:** Targeted `pytest` suites per task (never running full sweep unless requested).
- **Governance Guards:** `Tests/UI/test_design_token_governance.py`, `Tests/UI/test_css_bundle_sync_guard.py`, `Tests/UI/test_console_composer_state_restyle.py`, `Tests/UI/test_theme_contrast.py`, `Tests/Architecture/test_screen_size_ratchet.py`, `Tests/Chat/test_console_glyphs.py`.
- **Headless Visual/WCAG/Geometry Census (`run_test()` in isolated temp profile):**
  - Viewports: `80×24`, `100×30`, `120×40`, `160×45`, `220×50` — assert `draft_inner_width >= max(0.55 * row_width, 32)`, `composer.region.bottom <= footer.region.y`, transcript `>= 10` rows worst-case at `80×24` (`>= 22` at `120×40`), zero mid-word status clips, zero popup occlusion of deck items.
  - Themes: `textual-dark`, `textual-light`, `paper_light`, `high_contrast_yellow_black`, `NO_COLOR=1` + `ascii_glyphs=True` — assert `>= 4.5:1` text, `>= 3.0:1` boundaries & Legible Disabled, `0` non-ASCII chars in ASCII chrome.
