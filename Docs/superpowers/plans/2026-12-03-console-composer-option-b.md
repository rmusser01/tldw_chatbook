# Console Composer Option B (Bounded 3-Layer Command Deck) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Restructure the Console composer ("control deck") into ADR-375's **Bounded 3-Layer Command Deck** — a priority-multiplexed `ConsoleDeckTray`, a native Textual 8.x `TextArea` + Deck-Chip hybrid composer row with ADR-210's `Send ↔ ■ Stop ▾` primary-slot morph, a 4-slot zero-noise telemetry line, and an anchored filterable `ConsoleCommandDrawer` — closing all 20 findings (`F-01`–`F-20`) from the 2026-12-03 UX audit.

**Architecture:** Three independently shippable phases keep `ChatScreen` (`chat_screen.py`) at or below its `test_screen_size_ratchet.py` ceiling by placing all new logic in pure `UI/Console_Modules/` controllers (`composer_dispatch_gate.py`, `deck_tray.py`, `draft_controller.py`) and thin `Widgets/Console/` views (`console_deck_tray.py`, `console_command_drawer.py`, `console_draft_text_area.py`). Phase 1 retires immediate P0/P1 safety, focus, dispatch-integrity, popup, and contrast hazards; Phase 2 delivers the multiplexed `ConsoleDeckTray`, ADR-210 primary-slot morph, 4-slot telemetry line, Library authority restoration, and `ConsoleCommandDrawer`; Phase 3 extracts `ConsoleDraftController`, cuts over `ConsoleComposerBar` to `ConsoleDraftTextArea`, retires ~4,000 LOC of bespoke `Static` layout/caret code, and verifies the full viewport/theme/WCAG matrix.

**Tech Stack:** Python 3.12+, Textual 8.x (`TextArea`, `OptionList`, `VerticalScroll`, `overlay: screen`), Rich, pytest, `pytest-asyncio`, `tldw_chatbook/css/build_css.py`.

**Spec:** [Console Composer Option B Design](../specs/2026-12-03-console-composer-option-b-design.md)

## Global Constraints

- **Screen-size ratchet (`Tests/Architecture/test_screen_size_ratchet.py`):** Never raise `chat_screen.py` line or method budgets. New state/policy lives in `UI/Console_Modules/`; new UI regions live in `Widgets/Console/`; wiring uses late-binding keyword-only lambdas in `UI/Console_Modules/wiring.py` per `DESIGN.md §7`.
- **Design-token & CSS governance (`ADR-150`, `ADR-161`):** Define any new visual constant as a `$ds-*` token in `tldw_chatbook/css/core/_variables.tcss` first; ban raw `#hex` and `rgb(...)`/`rgba(...)` literals outside `_variables.tcss` and `Themes/`; never edit `tldw_chatbook/css/tldw_cli_modular.tcss` directly — always rebuild via `.venv/bin/python tldw_chatbook/css/build_css.py` and keep `Tests/UI/test_css_bundle_sync_guard.py` green.
- **Preserved domain invariants:**
  - `ADR-098`: Prompt-queue controller/coordinator atomicity, revision checks, context epoch, slot retention, and pause/recovery contracts remain unchanged.
  - `ADR-094`: Raw CLI `! ` typed-prefix provenance (never armed by paste or history recall), `\! ` escape, and launch arming remain fail-closed.
  - `ADR-297`: Exact immutable draft snapshots, nonce-bound opaque placeholders, and SHA-256 improvement transactions remain fail-closed.
  - `ADR-079` / `ADR-071`: `Library · Auto {off|on} · Agent {blocked|allowed}` stays persistently visible on Console and never folds in Focus mode.
  - `Tests/UI/test_console_composer_state_restyle.py`: Clearing the draft on send acceptance (`load_draft("")`) must restyle only the narrow interaction set, never the whole composer subtree.
- **Test hygiene (`AGENTS.md`):** Use isolated temporary profiles (`HOME`, `XDG_CONFIG_HOME`, `XDG_DATA_HOME`); never touch `~/.config/tldw_cli/`; run only targeted `pytest` suites per task unless the user explicitly asks for a full sweep.
- **ADR acceptance gate:** Before Task 1 commits runtime code, transition `ADR-375` from `Proposed` to `Accepted` and add `Amended by: [ADR-375](375-console-composer-bounded-command-deck.md)` headers to `ADR-210`, `ADR-098`, and `ADR-299`.

ADR required: yes

ADR path: `backlog/decisions/375-console-composer-bounded-command-deck.md`

Reason: Amends ADR-210 (3-layer Bounded Command Deck, anchored Command Drawer, 5-region focus ring), ADR-098 (compact/multiplexed queue pill in `ConsoleDeckTray`), and ADR-299 (CUA keybindings inside Console composer; retires unselected `Ctrl+C` clear-draft), and replaces bespoke `Static` rendering with a `TextArea` + Deck-Chip hybrid.

## Review Focus

- **Zero blind Raw CLI execution (`F-01`):** At `80×24` armed Raw CLI (`! git status`), `#console-command-visible-text` / `#console-draft-input` retains `>= 32` inner cols (`>= 55%` of row) with the host-shell warning promoted to `#console-deck-tray` (Tasks 2, 6, 7).
- **Zero off-screen composer (`F-02`):** Worst-case simultaneous deck state at `80×24` renders `#console-native-composer` fully above the footer (`composer.region.bottom <= footer.region.y`) with `>= 10` transcript rows visible (Tasks 5, 6).
- **Zero keyboard deadlocks (`F-03`, `F-12`):** Full `Tab`/`Shift+Tab`/`F6` walk reaches Dispatch Recovery (`Retry`/`Discard`), Staged Evidence (`Clear`), Prompt Queue (`Manage`/`Pause`), Attachment Block, and Status Chips without teleporting to the header; `Space` activates focused `ConsoleSetupModal` buttons (Task 1).
- **Single-source dispatch truth (`F-08`):** `Enter`, `#console-send-message`, and optimistic `Sending…` share `derive_composer_dispatch_gate()`; zero false `Sending…` flashes, zero enabled `Queue` with staged riders, zero enabled `Locked` or empty `! ` CTAs (Task 2).
- **WCAG AA & Legible Disabled across all 5 modes (`F-06`, `F-18`):** All status/recovery/placeholder/ghost/button states clear `4.5:1` (text) / `3.0:1` (UI/disabled) across `textual-dark`, `textual-light`, `paper_light`, `high_contrast_yellow_black`, and `NO_COLOR=1` + ASCII, with zero non-ASCII chrome chars in ASCII mode (Task 3).
- **Safe CUA editing & hybrid `TextArea` cutover (`F-09`, `F-13`):** Unselected `Ctrl+C` never wipes drafts; `Up` at row 0 of a multiline draft never clobbers it; leading-`\n` paste chips never paint a blank row 0; `ADR-297` improvement transactions and `ADR-094` typed-prefix provenance stay 100% green after `TextArea` cutover (Tasks 5, 10, 11, 12).

## File Map

| File | Phase | Responsibility |
| --- | --- | --- |
| `backlog/decisions/{375,210,098,299}-*.md` | Pre-P1 | Canonical ADR-375 acceptance + amended-by cross-links |
| `tldw_chatbook/UI/Console_Modules/composer_dispatch_gate.py` *(new)* | P1 (T2) | Pure `ComposerDispatchGate` + `derive_composer_dispatch_gate()` |
| `tldw_chatbook/UI/Console_Modules/send_acknowledgement.py` | P1 (T2) | Route `_acknowledged_text()` through `derive_composer_dispatch_gate()` |
| `tldw_chatbook/UI/Console_Modules/composer_run_controls.py` | P1–P2 (T1, T7) | Deck key ownership, primary-slot morph helpers, footer hints |
| `tldw_chatbook/UI/Console_Modules/dispatch_recovery.py` | P1 (T3, T5) | Compact `max-height: 3`, `height: 1` buttons, `$ds-status-warning-readable` |
| `tldw_chatbook/Widgets/Console/console_setup_modal.py` | P1 (T1) | Allow `Space` and modified chords on focused setup buttons |
| `tldw_chatbook/Widgets/Console/console_command_popup.py` | P1 (T4) | `OptionSelected` mouse click, full deck occlusion avoidance, height clamp |
| `tldw_chatbook/css/core/_variables.tcss` | P1 (T3) | Add `$ds-status-ready-readable: $text-success;` + compact deck tokens |
| `tldw_chatbook/css/Themes/themes.py` | P1 (T3) | Opaque `$tldw-focus-fill` resolution preventing double-alpha dimming on HC |
| `tldw_chatbook/css/features/{_console,_console_panels}.tcss` | P1–P3 | Readable status tokens, delete dead `rgb(245,245,245)`, `margin: 0`, Deck Tray / Drawer / TextArea styles |
| `tldw_chatbook/Widgets/glyph_fallback.py` | P1 (T3) | Add `▴`, `◀`, `▶`, `■`, `▲`, `📋` ASCII fallbacks |
| `tldw_chatbook/UI/Console_Modules/deck_tray.py` *(new)* | P2 (T6) | Pure priority multiplexer (`DeckItemKind`, `DeckTrayItem`, `ConsoleDeckTrayState`, `derive_deck_tray_state()`) |
| `tldw_chatbook/Widgets/Console/console_deck_tray.py` *(new)* | P2 (T6) | Bounded 1-row / expandable `ConsoleDeckTray` widget (`#console-deck-tray`) |
| `tldw_chatbook/Widgets/Console/console_command_drawer.py` *(new)* | P2 (T9) | Anchored, grouped, type-to-filter `ConsoleCommandDrawer` replacing `ConsoleComposerMenuModal` |
| `tldw_chatbook/Widgets/Console/console_status_chips.py` | P2 (T8) | 4-slot zero-noise telemetry line + `+N ▾` overflow + Library policy restore |
| `tldw_chatbook/UI/Console_Modules/draft_controller.py` *(new)* | P3 (T10) | Pure draft revision, `ConsoleDraftStash`, `PasteChip`, Raw CLI provenance, ADR-297 transactions, history & ghost text |
| `tldw_chatbook/Widgets/Console/console_draft_text_area.py` *(new)* | P3 (T11) | Thin Textual 8.x `TextArea` subclass (CUA bindings, 1–3/1–6 growth, paste interception, overflow cues) |
| `tldw_chatbook/Widgets/Console/console_composer_bar.py` | P1–P3 | Slim Option B composer bar; retires ~4,000 LOC of bespoke `Static` editor code in Task 12 |
| `tldw_chatbook/UI/Screens/chat_screen.py` | P1–P3 | 5-region `CONSOLE_TAB_REGIONS`, popup click/dismiss wiring, deck/drawer/composer mounting (net line reduction!) |
| `Docs/Architecture/console.md` | P3 (T12) | Living architecture documentation update for 3-Layer Command Deck |

---

# Phase 1 — P0/P1 Safety, Focus, Contrast, Popup & Dispatch Integrity

*Goal of Phase 1: Immediately retire all P0/P1 defects (`F-01` narrow guard, `F-02` compact cap, `F-03`, `F-05`, `F-06`, `F-08`, `F-09`, `F-12`, `F-18`, `F-19`, `F-20`) on the live composer before structural consolidation in Phase 2.*

## Task 1. Unify the 5-Region Focus Ring and Fix `ConsoleSetupModal` `Space` Activation (`F-03`, `F-12`)

**Interfaces:**
- **Consumes:** `ChatScreen.CONSOLE_FOCUS_REGISTRY`, `CONSOLE_TAB_REGIONS`, `CONSOLE_FOCUS_PANE_FOR_WIDGET` (`tldw_chatbook/UI/Screens/chat_screen.py:860-949`), `ConsoleSetupModal.on_key` (`tldw_chatbook/Widgets/Console/console_setup_modal.py:398-421`), `_is_modified_chord` (`console_composer_bar.py:154`).
- **Produces:** 5-region reading-order `CONSOLE_FOCUS_REGISTRY` (`console-top-bar`, `console-left-rail`, `console-transcript-surface`, `console-right-rail`, `console-native-composer`), updated `CONSOLE_TAB_REGIONS` placing all deck strips (`console-staged-evidence-strip`, `console-dispatch-recovery`, `console-prompt-queue`, `console-attachment-block`, `console-status-chips`, `console-native-composer`) in the Control Deck region, palette actions for deck recovery/queue/evidence, and `Space`/chord pass-through on `ConsoleSetupModal`.

- [ ] **Step 1.1 — Accept ADR-375 & mark amended headers.** Change `ADR-375` `Status:` to `Accepted` and add `Amended by: [ADR-375](375-console-composer-bounded-command-deck.md)` to `backlog/decisions/{210,098,299}-*.md`. Run `.venv/bin/python scripts/check_adr_numbers.py` and verify exit `0`.
- [ ] **Step 1.2 — Write failing focus & setup-modal regression tests.** Add tests in `Tests/UI/test_console_composer_run_controls.py` and `Tests/UI/test_console_setup_card_keyboard.py`:

```python
@pytest.mark.asyncio
async def test_tab_and_f6_reach_all_active_deck_strips_without_header_teleport():
    host = _ready_host()
    async with host.run_test(size=(120, 40)) as pilot:
        console = host.screen_stack[-1]
        # Mount visible staged evidence, dispatch recovery, and prompt queue
        console._stage_test_evidence_and_recovery_and_queue()
        await pilot.pause(0.1)
        composer = console.query_one("#console-native-composer")
        composer.focus()
        visited_ids: list[str] = []
        for _ in range(30):
            await pilot.press("tab")
            focused = host.focused
            if focused is not None and focused.id:
                visited_ids.append(focused.id)
        assert "console-staged-evidence-unstage" in visited_ids
        assert any(i.startswith("console-dispatch-recovery-") for i in visited_ids)
        assert "console-prompt-queue-manage" in visited_ids
        assert "console-status-text" in visited_ids
        # Tab inside Control Deck must NEVER teleport to top header
        assert "console-workbench-header" not in visited_ids
        assert "console-control-bar" not in visited_ids


@pytest.mark.asyncio
async def test_setup_modal_space_activates_focused_button():
    received: list[str] = []
    app = _StyledCardApp()
    async with app.run_test(size=(120, 40)) as pilot:
        modal = app.query_one(ConsoleSetupModal)
        modal.sync_state(_BLOCKED_CARD_STATE)
        await pilot.pause(0.05)
        app.on_workbench_action_requested = lambda ev: received.append(ev.action_id)
        primary = modal.query_one(_PRIMARY, Button)
        primary.focus()
        await pilot.press("space")
        await pilot.pause(0.05)
        assert received, "Space on focused setup button must activate it, not toast typing-locked"
```

- [ ] **Step 1.3 — Run targeted tests to verify red failure.**
  Run: `.venv/bin/python -m pytest Tests/UI/test_console_composer_run_controls.py Tests/UI/test_console_setup_card_keyboard.py Tests/UI/test_workbench_pane_focus.py -q`
  Expected: New tests fail (deck buttons absent from `visited_ids`; `Space` swallowed by `ConsoleSetupModal.on_key`).
- [ ] **Step 1.4 — Update `CONSOLE_FOCUS_REGISTRY`, `CONSOLE_TAB_REGIONS`, and `CONSOLE_FOCUS_PANE_FOR_WIDGET`.**
  In `tldw_chatbook/UI/Screens/chat_screen.py:860-949`:
  - Split top chrome into `("console-workbench-header", "console-control-bar", "console-native-tab-strip")` mapped to `"console-top-bar"`.
  - Keep `("console-context-rail-handle", "console-left-rail")`, `("console-transcript-region",)`, and `("console-inspector-rail-handle", "console-right-rail")`.
  - Unify Control Deck region as `("console-staged-evidence-strip", "console-dispatch-recovery", "console-prompt-queue", "console-attachment-block", "console-status-chips", "console-native-composer")` mapped to `"console-native-composer"`.
  - Register command-palette twins (`Console: Clear staged evidence`, `Console: Manage prompt queue`, `Console: Retry interrupted turn`, `Console: Discard interrupted turn`) in `UI/Console_Modules/command_handoff.py` (or existing palette registry).
- [ ] **Step 1.5 — Fix `ConsoleSetupModal.on_key`.**
  In `tldw_chatbook/Widgets/Console/console_setup_modal.py:398-415`:
  - Return early when `event.key == "space"` (and `isinstance(self.app.focused, Button)`) or `_is_modified_chord(event.key)`.
  - Ensure action buttons inside `ConsoleSetupModal` accept `space` (`Binding("space", "press", show=False)` or `ComposerControlButton`).
- [ ] **Step 1.6 — Verify tests & screen ratchet.**
  Run: `.venv/bin/python -m pytest Tests/UI/test_console_composer_run_controls.py Tests/UI/test_console_setup_card_keyboard.py Tests/UI/test_workbench_pane_focus.py Tests/UI/test_console_chip_focus_contract.py Tests/Architecture/test_screen_size_ratchet.py -q`
  Expected: All pass. Commit Task 1.

---

## Task 2. Introduce Single-Source `derive_composer_dispatch_gate()` (`F-08`, `F-01` Interim Guard, `F-19` Tooltip)

**Interfaces:**
- **Consumes:** `ConsoleDraftStash`, `classify_console_raw_draft()`, `ConsoleSessionActivity`, `ConsoleRunState`, `ConsoleAttachmentBlock`, `setup_blocked_reason`, `dispatch_recovery_blocked`, `emergency_stop_held`, `wake_turn_active`, `has_pending_attachments`, `has_staged_evidence`, `raw_cli_authority`.
- **Produces:** New pure module `tldw_chatbook/UI/Console_Modules/composer_dispatch_gate.py` exporting `ComposerDispatchGate` (frozen dataclass) and `derive_composer_dispatch_gate(...) -> ComposerDispatchGate`. Consumed by `ConsoleComposerBar.sync_action_state()`, `ChatScreen.on_key` (`Enter`), and `send_acknowledgement._acknowledged_text()`.

- [ ] **Step 2.1 — Write failing unit & UI tests for all 4 state-machine contradictions (`F-08`).**
  Create `Tests/UI/test_composer_dispatch_gate.py`:

```python
from tldw_chatbook.UI.Console_Modules.composer_dispatch_gate import (
    derive_composer_dispatch_gate,
)


def test_blocked_send_never_allows_optimistic_acknowledgement():
    for blocker in ("setup", "vision_attachment", "emergency_stop", "dispatch_recovery", "wake_turn"):
        gate = derive_composer_dispatch_gate(
            draft_text="hello",
            raw_cli_kind="chat",
            raw_cli_authority="locked",
            run_active=False,
            preparing=False,
            queue_count=0,
            queue_cap=10,
            has_pending_attachments=(blocker == "vision_attachment"),
            has_staged_evidence=False,
            setup_blocked_reason="No provider configured" if blocker == "setup" else "",
            attachment_block_reason="claude-2.1 can't accept images" if blocker == "vision_attachment" else "",
            dispatch_recovery_blocked=(blocker == "dispatch_recovery"),
            emergency_stop_held=(blocker == "emergency_stop"),
            wake_turn_active=(blocker == "wake_turn"),
        )
        assert gate.can_submit is False
        assert gate.can_acknowledge_optimistic is False
        assert gate.primary_disabled is True


def test_active_run_with_attachment_or_staged_evidence_disables_queue_cta():
    gate = derive_composer_dispatch_gate(
        draft_text="follow up",
        raw_cli_kind="chat",
        raw_cli_authority="locked",
        run_active=True,
        preparing=False,
        queue_count=0,
        queue_cap=10,
        has_pending_attachments=True,
        has_staged_evidence=False,
    )
    assert gate.can_submit is False
    assert gate.primary_disabled is True
    assert "Remove attachments or staged evidence" in gate.primary_tooltip


def test_raw_cli_locked_and_empty_prefix_are_disabled_not_enabled_primary():
    locked = derive_composer_dispatch_gate(
        draft_text="! ls", raw_cli_kind="raw", raw_cli_authority="locked",
        run_active=False, preparing=False, queue_count=0, queue_cap=10,
        has_pending_attachments=False, has_staged_evidence=False,
    )
    assert locked.primary_label == "Locked"
    assert locked.primary_disabled is True
    assert locked.primary_variant == "default"

    empty_raw = derive_composer_dispatch_gate(
        draft_text="!   ", raw_cli_kind="raw", raw_cli_authority="armed",
        run_active=False, preparing=False, queue_count=0, queue_cap=10,
        has_pending_attachments=False, has_staged_evidence=False,
    )
    assert empty_raw.can_submit is False
    assert empty_raw.primary_disabled is True


def test_active_run_empty_draft_tooltip_says_queue_not_send():
    gate = derive_composer_dispatch_gate(
        draft_text="", raw_cli_kind="chat", raw_cli_authority="locked",
        run_active=True, preparing=False, queue_count=0, queue_cap=10,
        has_pending_attachments=False, has_staged_evidence=False,
    )
    assert gate.primary_tooltip == "Type a message to queue."
```

- [ ] **Step 2.2 — Run new test suite to confirm red failure.**
  Run: `.venv/bin/python -m pytest Tests/UI/test_composer_dispatch_gate.py -q`
  Expected: `ModuleNotFoundError: No module named '...composer_dispatch_gate'`.
- [ ] **Step 2.3 — Implement `composer_dispatch_gate.py` per Spec §5.1 Truth Table.**
  Implement `ComposerDispatchGate` and `derive_composer_dispatch_gate(...)` in `tldw_chatbook/UI/Console_Modules/composer_dispatch_gate.py`.
- [ ] **Step 2.4 — Wire all 3 consumers (`sync_action_state`, `send_acknowledgement._acknowledged_text`, `ChatScreen.on_key`) + interim `F-01` narrow-width floor guard.**
  - Update `tldw_chatbook/UI/Console_Modules/send_acknowledgement.py:460-488` so `_acknowledged_text()` delegates readiness to `derive_composer_dispatch_gate()` (eliminating false `Sending…` flashes on setup/vision/e-stop/wake blockers).
  - Update `tldw_chatbook/Widgets/Console/console_composer_bar.py:2667-2765` (`sync_action_state`) to read `gate.primary_label`, `gate.primary_disabled`, `gate.primary_variant`, and `gate.primary_tooltip` directly from `derive_composer_dispatch_gate()`.
  - Add an interim horizontal floor guard in `console_composer_bar.py` (`_sync_raw_cli_state`, `set_pending_attachment`) capping `#console-raw-cli-status` and `#console-attachment-indicator` to `0` inline width whenever `row_width - left - actions - badge < DRAFT_MIN_RENDER_WIDTH` (showing compact `"!Host"` in primary button tooltip/status until `ConsoleDeckTray` takes ownership in Task 6, immediately eliminating the `0`-col blind Raw CLI hazard at `80×24`!).
- [ ] **Step 2.5 — Verify targeted tests.**
  Run: `.venv/bin/python -m pytest Tests/UI/test_composer_dispatch_gate.py Tests/UI/test_console_native_send_pump.py Tests/UI/test_console_prompt_queue.py Tests/Chat/test_console_first_send_raw_cli_native.py Tests/UI/test_console_composer_state_restyle.py -q`
  Expected: All pass. Commit Task 2.

---

## Task 3. Remediate WCAG Contrast Tokens, Opaque `$tldw-focus-fill`, `rgb(...)` Governance & ASCII Fallbacks (`F-06`, `F-18`)

**Interfaces:**
- **Consumes:** `tldw_chatbook/css/core/_variables.tcss`, `tldw_chatbook/css/Themes/themes.py` (`_focus_fill`, `ensure_readable_text_hues`), `tldw_chatbook/css/features/{_console,_console_panels}.tcss`, `tldw_chatbook/UI/Console_Modules/dispatch_recovery.py`, `tldw_chatbook/Widgets/Console/console_composer_bar.py`, `tldw_chatbook/Widgets/glyph_fallback.py`, `Tests/UI/test_design_token_governance.py`.
- **Produces:** `$ds-status-ready-readable: $text-success;` token, zero raw `rgb(...)`/`rgba(...)` governance check, opaque `$tldw-focus-fill` guaranteed `>= 4.5:1` on `text` and `>= 3.0:1` on `text-muted` even over `$ds-input-focus-bg`, replacement of all hardcoded `"bright_black"` with theme-resolved `$ds-text-placeholder`, complete ASCII fallback glyphs, and rebuilt `tldw_cli_modular.tcss`.

- [ ] **Step 3.1 — Write failing governance, contrast, and ASCII tests.**
  1. In `Tests/UI/test_design_token_governance.py`, add `test_no_rgb_literals_outside_token_definitions` scanning active declarations across `_source_modules()` with `_RGB_RE = re.compile(r"\brgba?\s*\(", re.IGNORECASE)`.
  2. In `Tests/UI/test_theme_contrast.py`, add a parameterized test over `("textual-dark", "textual-light", "paper_light", "high_contrast_yellow_black")` asserting:
     - `$ds-status-ready-readable`, `$ds-status-warning-readable`, `$ds-status-error-readable`, `$ds-text-placeholder` clear `>= 4.5:1` on `$surface` and `$panel`;
     - `tldw-focus-fill` is opaque (`a == 1.0`) and clears `>= 4.5:1` against `$text` and `>= 3.0:1` against `$text-muted` (including when rendered inside a focused `$ds-input-focus-bg` composer container).
  3. In `Tests/Chat/test_console_glyphs.py`, add `test_composer_ascii_mode_emits_only_ascii_chrome()` checking `"▴"`, `"◀"`, `"▶"`, `"■"`, `"▲"`, `"📋"`, `Expand ▴`, and status/Raw-CLI labels resolve strictly to `ord(ch) < 128`.
- [ ] **Step 3.2 — Run targeted tests to verify red failure.**
  Run: `.venv/bin/python -m pytest Tests/UI/test_design_token_governance.py Tests/UI/test_theme_contrast.py Tests/Chat/test_console_glyphs.py -q`
  Expected: Fails on dead `rgb(245,245,245)` at `_console.tcss:2602`, alpha `$tldw-focus-fill` on `high_contrast_yellow_black`, missing `$ds-status-ready-readable`, and missing ASCII fallbacks.
- [ ] **Step 3.3 — Apply token, theme, TCSS, and glyph fixes.**
  - `tldw_chatbook/css/core/_variables.tcss`: add `$ds-status-ready-readable: $text-success;` beside `$ds-status-warning-readable` (`:73`).
  - `tldw_chatbook/css/features/_console.tcss`:
    - `:976` `.console-composer-has-draft` `border-left` → `$ds-status-ready-readable`
    - `:993`, `:1081`, `:1094` warning text → `$ds-status-warning-readable`
    - `:1113` `.console-voice-status` → `$ds-active-fg`; `:1120` `.console-voice-status-error` → `$ds-status-error-readable`
    - `:2599-2603` delete dead `.console-composer-menu-item:disabled` `rgb(245,245,245)` rule completely.
  - `tldw_chatbook/css/features/_console_panels.tcss`:
    - `:1272` `#console-prompt-improvement-status` → `$ds-status-ready-readable`
    - `:1833` `#console-attachment-block-copy` → `$ds-status-warning-readable`
  - `tldw_chatbook/UI/Console_Modules/dispatch_recovery.py:92`: `color: $warning;` → `color: $ds-status-warning-readable;`.
  - `tldw_chatbook/Widgets/Console/console_composer_bar.py:720, 3589, 3591, 4179`: replace hardcoded `"bright_black"` with theme-resolved `$ds-text-placeholder` (`app.theme_variables.get("text-muted")`, adding `italic` for history ghost text).
  - `tldw_chatbook/css/Themes/themes.py`: update `_focus_fill()` (`:260-296`) to return an opaque hex color resolved over `panel`/`surface` that satisfies `_contrast_ratio(_ink(text, bg), bg) >= _AA_RATIO` AND `_contrast_ratio(_ink(muted, bg), bg) >= _NON_TEXT_RATIO` (fixing `high_contrast_yellow_black` focused secondary `3.55:1` and disabled focused `2.26:1`), and ensure `Button.-primary` rest/focus clears `>= 4.5:1` on `textual-dark` and `textual-light`.
  - `tldw_chatbook/Widgets/glyph_fallback.py`: add `"▴": "^"`, `"◀": "<"`, `"▶": ">"`, `"■": "#"`, `"▲": "^"`, `"📋": "[P]"` to `ASCII_GLYPH_FALLBACKS`; route `Expand ▴`, Raw CLI badges, and status/menu chrome through `resolve_glyph_text()` / `resolve_glyph()`.
- [ ] **Step 3.4 — Rebuild bundled CSS & run tests.**
  Run: `.venv/bin/python tldw_chatbook/css/build_css.py`
  Run: `.venv/bin/python -m pytest Tests/UI/test_design_token_governance.py Tests/UI/test_css_bundle_sync_guard.py Tests/UI/test_theme_contrast.py Tests/UI/test_task_25822_disabled_button_contrast.py Tests/Chat/test_console_glyphs.py -q`
  Expected: All pass. Commit Task 3.

---

## Task 4. Fix `ConsoleCommandPopup` Click Selection, Deck Occlusion & Focus/Tab Races (`F-05`, `F-19`)

**Interfaces:**
- **Consumes:** `ConsoleCommandPopup` (`tldw_chatbook/Widgets/Console/console_command_popup.py`), `ChatScreen.action_focus_next` / `action_focus_previous` (`chat_screen.py:1915-1950`).
- **Produces:** Typed message `ConsoleCommandPopup.SuggestionSelected(suggestion: CommandSuggestion)`, `@on(OptionList.OptionSelected, "#console-command-popup-options")` handler, expanded deck-anchor tuple in `reposition()` with viewport top clamp, `Shift+Tab`/blur popup dismissal, and `_ensure_console_command_popup_current()` before `Tab` acceptance.

- [ ] **Step 4.1 — Write failing popup click, occlusion, and focus-race tests.**
  Extend `Tests/UI/test_console_command_popup.py`:

```python
@pytest.mark.asyncio
async def test_popup_option_click_accepts_suggestion_and_refocuses_composer():
    host = _ready_host()
    async with host.run_test(size=(120, 40)) as pilot:
        console = host.screen_stack[-1]
        composer = console.query_one("#console-native-composer")
        composer.focus()
        await pilot.press("/")
        await pilot.pause(0.1)
        popup = console.query_one("#console-command-popup")
        assert popup.is_open
        option_list = popup.query_one("#console-command-popup-options")
        option_list.action_select()  # triggers OptionList.OptionSelected (same as mouse click)
        await pilot.pause(0.1)
        assert not popup.is_open
        assert composer.draft_text().startswith("/")
        assert host.focused is composer


@pytest.mark.asyncio
async def test_popup_never_occludes_attachment_block_or_dispatch_recovery():
    class _DeckPopupApp(ConsolidatedCSSApp):
        def compose(self) -> ComposeResult:
            yield Static("transcript", id="console-transcript-surface")
            yield Static("recovery", id="console-dispatch-recovery")
            yield Static("vision block", id="console-attachment-block")
            yield Static("anchor", id="console-native-composer")
            yield ConsoleCommandPopup()

    app = _DeckPopupApp()
    async with app.run_test(size=(120, 40)) as pilot:
        popup = app.screen.query_one(ConsoleCommandPopup)
        recovery = app.screen.query_one("#console-dispatch-recovery")
        attach = app.screen.query_one("#console-attachment-block")
        popup.show_suggestions(SUGGESTIONS)
        await pilot.pause(0.15)
        topmost_strip_y = min(recovery.region.y, attach.region.y)
        assert popup.region.bottom <= topmost_strip_y


@pytest.mark.asyncio
async def test_shift_tab_dismisses_open_command_popup():
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)
    async with host.run_test(size=(120, 40)) as pilot:
        console = host.screen_stack[-1]
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.focus()
        await pilot.press("/")
        await pilot.pause(0.1)
        popup = console.query_one("#console-command-popup", ConsoleCommandPopup)
        assert popup.is_open
        await pilot.press("shift+tab")
        await pilot.pause(0.05)
        assert not popup.is_open
```

- [ ] **Step 4.2 — Run popup tests to verify red failure.**
  Run: `.venv/bin/python -m pytest Tests/UI/test_console_command_popup.py Tests/UI/test_console_popup_etiquette.py -q`
  Expected: New tests fail.
- [ ] **Step 4.3 — Implement popup fixes.**
  - `tldw_chatbook/Widgets/Console/console_command_popup.py`:
    - Add `class SuggestionSelected(Message)` carrying `self.suggestion: CommandSuggestion`.
    - Add `@on(OptionList.OptionSelected, "#console-command-popup-options")` posting `self.SuggestionSelected(option.suggestion)` and stopping event propagation.
    - Expand `reposition()` (`:173-177`) strip tuple to `("#console-deck-tray", "#console-status-chips", "#console-staged-evidence-strip", "#console-dispatch-recovery", "#console-prompt-queue", "#console-attachment-block")`, and clamp effective height to `min(len(self._suggestions), MAX_VISIBLE_ROWS, max(3, bottom_y - 3))` so short terminals never clip past the top nav bar.
  - `tldw_chatbook/UI/Screens/chat_screen.py`:
    - Add `@on(ConsoleCommandPopup.SuggestionSelected)` handler delegating to `self._accept_console_command_popup(event.suggestion)` + restoring composer focus (delegating implementation to `UI/Console_Modules/command_handoff.py` to stay flat on the screen-size ratchet).
    - In `action_focus_next` (`:1917`), call `self._ensure_console_command_popup_current()` before `_accept_console_command_popup()`.
    - In `action_focus_previous` (`:1931`), call `self._hide_console_command_popup()` before stepping focus.
- [ ] **Step 4.4 — Verify targeted tests.**
  Run: `.venv/bin/python -m pytest Tests/UI/test_console_command_popup.py Tests/UI/test_console_popup_etiquette.py Tests/Architecture/test_screen_size_ratchet.py -q`
  Expected: All pass. Commit Task 4.

---

## Task 5. Enforce Safe CUA `Ctrl+C`/`Ctrl+U` Guard, Compact `MAX_DRAFT_ROWS = 3` Cap & `margin: 0` (`F-09`, `F-02`, `F-20`)

**Interfaces:**
- **Consumes:** `ConsoleComposerBar.handle_console_key` (`console_composer_bar.py:5185-5240`), `ConsoleComposerBar.MAX_DRAFT_ROWS` (`:674`), `_console.tcss:957-968`, `dispatch_recovery.py:73-104`, `console_staged_evidence_strip.py`.
- **Produces:** Unselected `Ctrl+C` never clears drafts; `Ctrl+Shift+Backspace` explicitly clears drafts with undo; `Ctrl+U` kills start-of-current-line to caret only; height-adaptive `max_draft_rows()` (`3` when viewport `< 35` rows, `6` when `>= 35` rows); `#console-native-composer` `margin: $ds-space-0`; compact `max-height: 3` on `ConsoleDispatchRecoveryRegion` with `height: 1` buttons.

- [ ] **Step 5.1 — Write failing safety & vertical-ceiling tests.**
  Extend `Tests/UI/test_console_composer_keymap.py` and `Tests/UI/test_console_composer_overflow.py`:

```python
@pytest.mark.asyncio
async def test_ctrl_c_without_selection_preserves_draft():
    host = _ready_host()
    async with host.run_test(size=(120, 40)) as pilot:
        composer = await _mounted_composer(host, pilot)
        composer.focus()
        composer.load_draft("important unsent prompt")
        await pilot.press("ctrl+c")
        assert composer.draft_text() == "important unsent prompt"


@pytest.mark.asyncio
async def test_ctrl_u_deletes_only_to_start_of_current_line_not_tail():
    host = _ready_host()
    async with host.run_test(size=(120, 40)) as pilot:
        composer = await _mounted_composer(host, pilot)
        composer.focus()
        composer.load_draft("alpha beta gamma")
        composer.set_cursor_index(6)  # between "alpha " and "beta gamma"
        await pilot.press("ctrl+u")
        assert composer.draft_text() == "beta gamma"


@pytest.mark.asyncio
async def test_compact_viewport_clamps_draft_to_3_rows_and_keeps_composer_onscreen():
    host = _ready_host()
    async with host.run_test(size=(80, 24)) as pilot:
        composer = await _mounted_composer(host, pilot)
        composer.load_draft("\n".join(f"line {i}" for i in range(1, 13)))
        await pilot.pause(0.1)
        assert composer.region.height <= 4  # 3 draft rows + optional recovery row
        footer = host.screen_stack[-1].query_one("Footer")
        assert composer.region.bottom <= footer.region.y
```

- [ ] **Step 5.2 — Run targeted tests to confirm red failure.**
  Run: `.venv/bin/python -m pytest Tests/UI/test_console_composer_keymap.py Tests/UI/test_console_composer_overflow.py Tests/UI/test_console_dispatch_recovery.py -q`
  Expected: `Ctrl+C` wipes draft, `Ctrl+U` deletes tail, `80×24` draft grows to `8` rows.
- [ ] **Step 5.3 — Implement CUA safety & vertical ceiling fixes.**
  - `tldw_chatbook/Widgets/Console/console_composer_bar.py`:
    - Remove unselected `Ctrl+C` clear-draft branch (`:5190-5199`); copy selection if present, else notify subtle hint `"Select text to copy."` without mutating draft.
    - Bind `ctrl+shift+backspace` to clear entire draft (pushing undo snapshot + toast `"Draft cleared — Ctrl+Z to undo"`).
    - Fix `ctrl+u` to delete `[line_start:cursor_index]` only, preserving `[cursor_index:]`.
    - Add `effective_max_draft_rows() -> int` returning `3` when `self.screen.size.height < CONSOLE_COMPACT_HEIGHT_ROWS` (`35`) else `6`.
  - `tldw_chatbook/css/features/_console.tcss:960-967`: update `#console-native-composer` `max-height: $ds-size-6;` (and `$ds-size-3` under `.-console-compact`), `margin: $ds-space-0;`.
  - `tldw_chatbook/UI/Console_Modules/dispatch_recovery.py:73-104`: clamp `max-height: 3;`, compact action row `height: 1;`, compact `height: 1` buttons (`min-width: 10`).
  - `tldw_chatbook/Widgets/Console/console_staged_evidence_strip.py`: cap compact mode height to `max-height: 2`.
- [ ] **Step 5.4 — Rebuild CSS & verify targeted tests.**
  Run: `.venv/bin/python tldw_chatbook/css/build_css.py`
  Run: `.venv/bin/python -m pytest Tests/UI/test_console_composer_keymap.py Tests/UI/test_console_composer_overflow.py Tests/UI/test_console_dispatch_recovery.py Tests/UI/test_css_bundle_sync_guard.py Tests/UI/test_console_composer_state_restyle.py -q`
  Expected: All pass (update single-separator test if it asserted `TASK-17657/17659`'s old `margin: 1 0` rule, noting ADR-375 amendment). Commit Task 5.

---

# Phase 2 — Bounded `ConsoleDeckTray`, ADR-210 Control Surface & Anchored `ConsoleCommandDrawer`

*Goal of Phase 2: Replace the 7 competing sibling strips, dead horizontal budget, flat blocking Menu modal, and noisy status strip with ADR-375's 3-Layer Bounded Command Deck (`F-01`, `F-02`, `F-04`, `F-07`, `F-10`, `F-11`, `F-14`, `F-15`, `F-16`, `F-17`).*

## Task 6. Build Priority-Multiplexed `ConsoleDeckTray` with Per-Item Attachment Chips (`F-01`, `F-02`, `F-03`, `F-14`)

**Interfaces:**
- **Consumes:** `ConsoleDispatchRecoveryPresentation`, `ConsoleAttachmentBlock`, `ConsolePromptQueuePresentation`, `ConsoleStagedEvidenceStripState`, pending attachments list (`store.pending_attachments()`), raw CLI authority/draft state, and (in Phase 3) `PasteChip` tuples from `ConsoleDraftController`.
- **Produces:**
  - `tldw_chatbook/UI/Console_Modules/deck_tray.py`: `DeckItemKind(Enum)`, `DeckTrayAction`, `DeckTrayItem`, `ConsoleDeckTrayState`, and `derive_deck_tray_state(...) -> ConsoleDeckTrayState` implementing the exact 7-tier priority order from Spec §4.2.
  - `tldw_chatbook/Widgets/Console/console_deck_tray.py`: `ConsoleDeckTray(Widget)` (`#console-deck-tray`) emitting typed messages (`DeckActionRequested(item_id, action_id)`, `DeckChipRemoveRequested(item_id, kind)`, `DeckExpandToggled(expanded)`), supporting `Next ▸` cycle, `Expand ▾` (`Alt+D`), `Esc` collapse-first ladder, and 1-slot Undo toast on individual attachment chip removal.

- [ ] **Step 6.1 — Write failing pure multiplexer + mounted worst-case `80×24` tests.**
  Create `Tests/UI/test_console_deck_tray.py`:

```python
from tldw_chatbook.UI.Console_Modules.deck_tray import (
    DeckItemKind,
    derive_deck_tray_state,
)


def test_priority_order_promotes_dispatch_recovery_over_queue_and_evidence():
    state = derive_deck_tray_state(
        dispatch_recovery=sample_recovery_presentation(),
        attachment_block=sample_vision_block(),
        raw_cli_banner=None,
        prompt_queue=sample_queue_presentation(count=3),
        staged_evidence=sample_staged_evidence(count=2),
        attachments=(sample_attachment("diagram.png", 420_000),),
        paste_chips=(),
        active_item_id="staged-evidence",  # previously viewed lower item
        previous_top_priority=5,
        expanded=False,
    )
    assert state.visible is True
    assert state.items[0].kind is DeckItemKind.DISPATCH_RECOVERY
    # Auto-promotion resets active item to priority #1 when higher-severity arrives
    assert state.active_item_id == state.items[0].item_id
    assert len(state.items) == 5


@pytest.mark.asyncio
async def test_worst_case_deck_at_80x24_keeps_composer_onscreen_and_transcript_at_least_10_rows():
    host = _ready_host()
    async with host.run_test(size=(80, 24)) as pilot:
        console = host.screen_stack[-1]
        console._populate_worst_case_deck_tray()
        await pilot.pause(0.1)
        tray = console.query_one("#console-deck-tray")
        composer = console.query_one("#console-native-composer")
        transcript = console.query_one("#console-transcript-surface")
        footer = console.query_one("Footer")
        assert tray.region.height == 1  # collapsed 1-row mux
        assert composer.region.bottom <= footer.region.y
        assert transcript.region.height >= 10
```

- [ ] **Step 6.2 — Run new test suite to confirm red failure.**
  Run: `.venv/bin/python -m pytest Tests/UI/test_console_deck_tray.py -q`
  Expected: `ModuleNotFoundError`.
- [ ] **Step 6.3 — Implement `deck_tray.py` and `console_deck_tray.py` + TCSS styling.**
  - Build `deck_tray.py` with strict priority ordering (`DISPATCH_RECOVERY=1`, `ATTACHMENT_BLOCK=2`, `RAW_CLI_BANNER=3`, `PROMPT_QUEUE=4`, `STAGED_EVIDENCE=5`, `ATTACHMENT_CHIP=6`, `PASTE_CHIP=7`) and pure immutable dataclasses.
  - Build `console_deck_tray.py` using `ComposerControlButton` (`height: $ds-control-height-compact`) so focus stewardship and type-to-compose work identically to composer controls.
  - Add token-clean `#console-deck-tray` CSS to `_console_panels.tcss` (zero hex/rgb literals, zero raw spacing).
  - Mount `#console-deck-tray` in `chat_screen.py` via `UI/Console_Modules/wiring.py`, wire `Alt+D` expand/collapse toggle + per-file attachment remove with 5s undo toast (retiring bulk `#console-clear-attachment` from `#console-composer-actions`), and update `CONSOLE_TAB_REGIONS` Control Deck tuple to `("console-deck-tray", "console-status-chips", "console-native-composer")`.
  - Retire the 4 redundant sibling mounts (`#console-staged-evidence-strip`, `#console-dispatch-recovery`, `#console-prompt-queue`, `#console-attachment-block`) from `compose_content()` once their controllers project into `#console-deck-tray`, keeping model-owned action handlers unchanged.
- [ ] **Step 6.4 — Rebuild CSS & verify targeted tests.**
  Run: `.venv/bin/python tldw_chatbook/css/build_css.py`
  Run: `.venv/bin/python -m pytest Tests/UI/test_console_deck_tray.py Tests/UI/test_console_dispatch_recovery.py Tests/UI/test_console_prompt_queue.py Tests/UI/test_console_command_popup.py Tests/UI/test_design_token_governance.py Tests/Architecture/test_screen_size_ratchet.py -q`
  Expected: All pass. Commit Task 6.

---

## Task 7. Ship ADR-210 Primary-Slot Morph (`Send ↔ ■ Stop ▾`), Unified `Dictate ▾`, and Horizontal Floor (`F-01`, `F-07`, `F-10`, `F-17`)

**Interfaces:**
- **Consumes:** `ComposerDispatchGate` (Task 2), `ConsoleDeckTray` Raw CLI narrow banner (Task 6), speech/hands-free state (`UI/Console_Modules/dictation.py`, `hands_free.py`).
- **Produces:** Morphing right action cluster (`Send` `w=6` + `Dictate ▾`/`Mic ▾` idle; `Queue` `w=7` + `Redirect` `w=10` at `>=120` cols + `■ Stop ▾` `w=10` running; `Run (Host)` `w=12` in Raw CLI), anchored `■ Stop ▾` popover (`Redirect current turn`, `Stop all sub-agents`), unified `Dictate ▾` popover (`Speak replies`, `Hands-free`, retiring duplicate header switches in the same PR per ADR-210 Step 1), retirement of `#console-composer-collapse` (`Composer ▾`), idle `"Send disabled"` strip, and `Send | $` suffix.

- [ ] **Step 7.1 — Write failing horizontal-budget & primary-morph tests across all 5 viewports.**
  Create `Tests/UI/test_console_composer_horizontal_budget.py`:

```python
@pytest.mark.parametrize("size", [(80, 24), (100, 30), (120, 40), (160, 45), (220, 50)])
@pytest.mark.asyncio
async def test_draft_always_meets_55_percent_or_32_cell_floor_including_armed_raw_cli(size):
    host = _ready_host()
    async with host.run_test(size=size) as pilot:
        composer = await _mounted_composer(host, pilot)
        row_w = composer.content_region.width
        floor = max(int(row_w * 0.55), 32)
        # Idle
        draft_w = composer.draft_viewport_width()
        assert draft_w >= floor, f"{size} idle draft_w={draft_w} < {floor}"
        # Typing first char produces 0 horizontal width snap
        await pilot.press("h")
        assert composer.draft_viewport_width() == draft_w
        # Armed Raw CLI
        composer.set_test_raw_cli_armed(True)
        composer.load_draft("! git status --short", raw_cli_prefix_typed=True)
        await pilot.pause(0.05)
        assert composer.draft_viewport_width() >= floor


@pytest.mark.asyncio
async def test_redirect_button_is_visible_inline_at_120x40_during_active_run():
    host = _ready_host()
    async with host.run_test(size=(120, 40)) as pilot:
        composer = await _mounted_composer(host, pilot)
        composer.sync_action_state(run_active=True, stop_available=True, send_label="Queue")
        await pilot.pause(0.05)
        assert composer.query_one("#console-redirect-generation").display is True
        assert composer.query_one("#console-stop-generation").display is True
```

- [ ] **Step 7.2 — Run horizontal-budget tests to verify red failure.**
  Run: `.venv/bin/python -m pytest Tests/UI/test_console_composer_horizontal_budget.py -q`
  Expected: Fails (`80×24` draft = `23 < 32`; `+32c` snap on `"h"` at `120×40`; `Redirect` hidden at `120×40`).
- [ ] **Step 7.3 — Implement ADR-210 Step 1 composer layout & popovers.**
  - Retire `#console-composer-collapse` (`Composer ▾` / `Expand ▴`), `#console-composer-collapsed`, idle `#console-send-disabled-reason` (`"Send disabled: type a message"`), and `| $` label suffix from `ConsoleComposerBar`.
  - Implement right-aligned morphing `#console-composer-actions` obeying Spec §3.1 drop order (`Send` `w=6`, `Queue` `w=7`, `Redirect` `w=10` at `>= 116` usable cols, `■ Stop ▾` `w=10`, `Dictate ▾` `w=11` / `Mic ▾` `w=7` folding into `[+ Menu]` at `< 95` cols during active run unless capturing/hands-free).
  - Add lightweight anchored sub-menus for `■ Stop ▾` (`Redirect current turn`, `Stop all sub-agents`) and `Dictate ▾` (`Speak replies`, `Hands-free` with existing consent dialogs), and remove the duplicate `Speak replies` / `Hands-free` switches from `#console-workbench-header` in the same PR.
  - Retire obsolete collapse-button tests (`test_console_composer_collapse.py`, `test_task_25835_collapsed_composer_footer.py` — or retarget assertions to Focus mode `Ctrl+Shift+F` per ADR-210:687).
- [ ] **Step 7.4 — Rebuild CSS & verify targeted tests.**
  Run: `.venv/bin/python tldw_chatbook/css/build_css.py`
  Run: `.venv/bin/python -m pytest Tests/UI/test_console_composer_horizontal_budget.py Tests/UI/test_console_composer_run_controls.py Tests/UI/test_console_composer_state_restyle.py Tests/UI/test_focus_mode.py Tests/Architecture/test_screen_size_ratchet.py -q`
  Expected: All pass. Commit Task 7.

---

## Task 8. Compact Status Line to 4 Zero-Noise Slots, Restore Library Policy & Rank Footer Hints (`F-10`, `F-11`, `F-15`, `F-16`)

**Interfaces:**
- **Consumes:** `ConsoleStatusChips` (`tldw_chatbook/Widgets/Console/console_status_chips.py`), `ConsoleLibraryPolicy` (`ADR-079`), `ConsoleCostState` (`ADR-088`), `ChatScreen._register_console_footer_shortcuts` (`chat_screen.py:4937-4996`).
- **Produces:** 4-slot `ConsoleStatusChips` (`Run` · `provider/model` · `ctx · $spent · next ~$est` · `Library` / non-default `Flags` + `+N ▾` overflow) fitting `80×24` with `max_scroll_x == 0`, persistent Library authority chip in Header / Focus-mode strip + `Ctrl+P` palette entry, and ADR-210 ranked footer hints (with `Enter` visible at `80×24` and `120×40` and `Ctrl+Shift+F` promoted to slot #1 only when `focus_mode=True`).

- [ ] **Step 8.1 — Write failing status-line, Library-visibility, and footer-rank tests.**
  Extend `Tests/UI/test_console_status_chips.py`:

```python
@pytest.mark.parametrize("size", [(80, 24), (100, 30), (120, 40), (160, 45)])
@pytest.mark.asyncio
async def test_idle_status_strip_fits_without_mid_word_clipping_and_shows_cost_and_library(size):
    host = _ready_host()
    async with host.run_test(size=size) as pilot:
        console = host.screen_stack[-1]
        chips = console.query_one("#console-status-chips")
        rendered = chips.rendered_plain_text()
        assert chips.max_scroll_x == 0
        # Zero/default noise omitted
        assert "System Prompt: off" not in rendered
        assert "Assistant: General" not in rendered
        assert "Sources: 0" not in rendered
        assert "Approvals: 0 pending" not in rendered
        # Keyboard-accessible cost & Library authority visible (ADR-079 / F-10)
        assert "Library:" in console.persistent_authority_text()
        assert "~$" in rendered or "next" in rendered


@pytest.mark.asyncio
async def test_footer_shows_enter_and_ctrl_j_at_80x24_and_120x40():
    host = _ready_host()
    async with host.run_test(size=(80, 24)) as pilot:
        footer_text = host.screen_stack[-1].rendered_footer_text()
        assert "Enter" in footer_text
        assert "Ctrl+J" in footer_text
        assert "F1" in footer_text
```

- [ ] **Step 8.2 — Run status-chip tests to verify red failure.**
  Run: `.venv/bin/python -m pytest Tests/UI/test_console_status_chips.py Tests/UI/test_focus_mode.py -q`
  Expected: Fails (`max_scroll_x > 0` at `80..160`, zero defaults rendered, `Library:` absent, `Enter` clipped from footer).
- [ ] **Step 8.3 — Implement 4-slot telemetry line, Library restore, and ADR-210 footer ranking.**
  - `tldw_chatbook/Widgets/Console/console_status_chips.py`: refactor `_build_segments()` into ADR-210's 4 slots with whole-slot compaction per Spec §5.3 (merging provider/model, folding non-default flags into focusable `+N ▾`, surfacing `next ~$est` directly on the status line, hiding zero/default values).
  - Restore `Library · Auto {off|on} · Agent {blocked|allowed}` (compact `Library: off` at `80` cols) in persistent Console chrome (Header / Slot 4 + non-folding in Focus mode per `ADR-079` and `ADR-071`) and register `Console: Library access…` in the `Ctrl+P` palette.
  - Re-rank `_register_console_footer_shortcuts()` via helper in `UI/Console_Modules/composer_run_controls.py` matching Spec §8.4, and update `DRAFT_PLACEHOLDER` to `"Ask, / commands, ! shell, or Ctrl+J newline…"`.
- [ ] **Step 8.4 — Verify targeted tests.**
  Run: `.venv/bin/python -m pytest Tests/UI/test_console_status_chips.py Tests/UI/test_focus_mode.py Tests/UI/test_console_temporary_status_copy.py Tests/Architecture/test_screen_size_ratchet.py -q`
  Expected: All pass. Commit Task 8.

---

## Task 9. Replace `ConsoleComposerMenuModal` with Anchored Filterable `ConsoleCommandDrawer` (`F-04`, `F-16`)

**Interfaces:**
- **Consumes:** `build_composer_menu_entries()` (extended with `group`, `shortcut`, `search_aliases`, plus `Paste image`, `Search Library…`, `Generate Video…`, and folded `Voice` items), composer region anchor math (`ConsoleCommandPopup.reposition()` pattern).
- **Produces:** `tldw_chatbook/Widgets/Console/console_command_drawer.py` (`ConsoleCommandDrawer`, `#console-command-drawer`) with grouped `height: $ds-control-height-compact` rows inside `VerticalScroll` (`max-height: min(18, screen_h - deck_h - 3)`), top 1-row filter input, `Up`/`Down`/`Home`/`End` navigation, right-aligned shortcut badges, Legible Disabled reasons, `Esc`/outside-click safe dismissal, and retirement of `ConsoleComposerMenuModal`.

- [ ] **Step 9.1 — Write failing drawer geometry, arrow-nav, and filter tests.**
  Create `Tests/UI/test_console_command_drawer.py`:

```python
@pytest.mark.parametrize("size", [(80, 24), (120, 40)])
@pytest.mark.asyncio
async def test_command_drawer_fits_viewport_scrolls_and_supports_arrows_and_filter(size):
    host = _ready_host()
    async with host.run_test(size=size) as pilot:
        console = host.screen_stack[-1]
        composer = console.query_one("#console-native-composer")
        await pilot.click("#console-composer-menu-button")
        await pilot.pause(0.05)
        drawer = console.query_one("#console-command-drawer")
        assert drawer.is_open
        # Never clips past top or overlaps composer
        assert drawer.region.y >= 1
        assert drawer.region.bottom <= composer.region.y
        # Down arrow advances highlight
        initial = drawer.highlighted_action_id
        await pilot.press("down")
        assert drawer.highlighted_action_id != initial
        # Type-to-filter narrows to Library
        await pilot.press("l", "i", "b")
        await pilot.pause(0.05)
        visible = drawer.visible_action_ids()
        assert any("library" in a for a in visible)
        # Esc closes cleanly and restores composer focus
        await pilot.press("escape")
        assert not drawer.is_open
        assert host.focused is composer
```

- [ ] **Step 9.2 — Run drawer tests to verify red failure.**
  Run: `.venv/bin/python -m pytest Tests/UI/test_console_command_drawer.py -q`
  Expected: `NoMatches` / `ModuleNotFoundError`.
- [ ] **Step 9.3 — Implement `ConsoleCommandDrawer` & grouped menu entries.**
  - Extend entry builder (reusable from `UI/Console_Modules/composer_menu_entries.py` or `console_command_drawer.py`) with Spec §6 groups (`Add`, `Draft`, `Create`, `Roleplay`, `Chat & Authority`, conditional `Voice`), right-aligned shortcuts, and consistent disabled-with-reason presentation (e.g., `Improve current draft…` disabled with reason when empty rather than vanishing).
  - Implement `ConsoleCommandDrawer` using `overlay: screen`, `VerticalScroll` with `▼ more` fold cue when `max_scroll_y > 0`, `height: $ds-control-height-compact` rows, filter input, and `ActionSelected(action_id)` message.
  - Wire `[+ Menu]` button (`#console-composer-menu-button`) and `Alt+.` to toggle `#console-command-drawer`; retire `ConsoleComposerMenuModal` push from `ChatScreen` (keep thin deprecated import alias only if external tests import constants, migrating `test_console_composer_menu.py` and `test_task_25825_composer_menu_density.py` to `ConsoleCommandDrawer` in the same PR).
- [ ] **Step 9.4 — Rebuild CSS & verify targeted tests.**
  Run: `.venv/bin/python tldw_chatbook/css/build_css.py`
  Run: `.venv/bin/python -m pytest Tests/UI/test_console_command_drawer.py Tests/UI/test_console_composer_menu.py Tests/UI/test_task_25825_composer_menu_density.py Tests/UI/test_design_token_governance.py Tests/Architecture/test_screen_size_ratchet.py -q`
  Expected: All pass. Commit Task 9.

---

# Phase 3 — Native `TextArea` + `ConsoleDraftController` Hybrid Cutover

*Goal of Phase 3: Retire ~4,000 LOC of bespoke `Static` layout/caret code in `ConsoleComposerBar` by migrating to `ConsoleDraftController` + `ConsoleDraftTextArea` + `ConsoleDeckTray` paste/file chips (`F-13`, `F-09`), while keeping 100% of ADR-094, ADR-297, and restyle-performance invariants green.*

## Task 10. Extract Pure `ConsoleDraftController` (Revision Stash, `PasteChip`, ADR-094 Provenance, ADR-297 Transactions, Safe History & Ghost Text)

**Interfaces:**
- **Consumes:** `ConsoleDraftStash`, `ComposerDraftSnapshot`, `ComposerModelProjection`, `classify_console_raw_draft()`, `unescape_console_raw_chat_stash()`, prompt history store (`ConsolePromptHistory`).
- **Produces:** Pure Python module `tldw_chatbook/UI/Console_Modules/draft_controller.py` (zero Textual DOM imports) exporting:
  - `PasteChip(chip_id, label, payload, char_count, line_count, origin: Literal["paste", "file"])`
  - `ConsoleDraftController`:
    - `apply_text_edit(new_text: str, cursor_loc: tuple[int, int], *, typed_key: str | None = None, from_paste: bool = False)` (tracks monotonic `edit_serial`, `generation`, and strict `! ` typed-prefix provenance — NEVER armed by paste or history recall!)
    - `stage_paste_or_file(payload: str, *, origin: Literal["paste", "file"], label: str | None = None) -> PasteChip` (strips leading `\n` in display preview while preserving exact raw bytes in `payload`, fixing `F-13`)
    - `expand_paste_chip(chip_id: str | None = None) -> tuple[str, PasteChip] | None` (backs `Ctrl+E`)
    - `remove_paste_chip(chip_id: str) -> PasteChip | None` + `restore_removed_paste_chip()` (backs `[✕]` + `Ctrl+Z` undo)
    - `capture_stash() -> ConsoleDraftStash` & `restore_stash(stash: ConsoleDraftStash)`
    - `capture_improvement_snapshot() -> ComposerDraftSnapshot`, `project_for_model() -> ComposerModelProjection`, `apply_improvement(...)` (fail-closed SHA-256 validation per `ADR-297`)
    - `recall_history(direction: Literal[-1, 1], *, multiline: bool, explicit_chord: bool, current_cursor: tuple[int, int])` (guards multiline drafts from `Up`-at-row-0 clobber; `Alt+Up`/`Alt+Down` sets `explicit_chord=True` and restores exact `(text, cursor_loc, paste_chips)` on return!)
    - `ghost_suffix(current_text: str, cursor_at_end: bool) -> str`

- [ ] **Step 10.1 — Write failing unit tests for every `ConsoleDraftController` contract.**
  Create `Tests/Chat/test_console_draft_controller.py`:

```python
from tldw_chatbook.UI.Console_Modules.draft_controller import ConsoleDraftController


def test_raw_cli_provenance_requires_typed_bang_space_never_paste():
    ctrl = ConsoleDraftController()
    ctrl.apply_text_edit("! ls", (0, 4), from_paste=True)
    assert ctrl.capture_stash().raw_cli_prefix_typed is False

    ctrl.load_text("")
    ctrl.apply_text_edit("!", (0, 1), typed_key="!")
    ctrl.apply_text_edit("! ", (0, 2), typed_key="space")
    ctrl.apply_text_edit("! ls", (0, 4), typed_key="s")
    assert ctrl.capture_stash().raw_cli_prefix_typed is True


def test_multiline_draft_is_not_clobbered_by_plain_up_but_alt_up_recalls_and_restores_cursor():
    ctrl = ConsoleDraftController(history=["previous prompt"])
    ctrl.load_text("line one\nline two\nline three")
    # Plain Up at row 0 of multiline draft must NOT replace draft
    res = ctrl.recall_history(-1, multiline=True, explicit_chord=False, current_cursor=(0, 3))
    assert res is None
    assert ctrl.text == "line one\nline two\nline three"
    # Explicit Alt+Up recalls and Alt+Down restores exact cursor (0, 3)
    recalled = ctrl.recall_history(-1, multiline=True, explicit_chord=True, current_cursor=(0, 3))
    assert recalled is not None and recalled.text == "previous prompt"
    restored = ctrl.recall_history(1, multiline=True, explicit_chord=True, current_cursor=(0, 15))
    assert restored is not None
    assert restored.text == "line one\nline two\nline three"
    assert restored.cursor_loc == (0, 3)


def test_leading_newline_paste_chip_display_has_no_blank_first_line_but_preserves_payload():
    ctrl = ConsoleDraftController()
    raw = "\n" + ("x" * 860)
    chip = ctrl.stage_paste_or_file(raw, origin="paste")
    assert not chip.label.startswith("\n")
    assert chip.payload == raw
    assert ctrl.capture_stash().text == raw
```

- [ ] **Step 10.2 — Run controller tests to verify red failure.**
  Run: `.venv/bin/python -m pytest Tests/Chat/test_console_draft_controller.py -q`
  Expected: `ModuleNotFoundError`.
- [ ] **Step 10.3 — Implement `tldw_chatbook/UI/Console_Modules/draft_controller.py`.**
  Port and unify the pure domain logic from `console_composer_bar.py` (`ConsoleDraftStash`, `ComposerDraftSnapshot`, `ComposerModelProjection`, `_snapshot_fingerprint`, `_projection_fingerprint`, undo/redo stack, prompt history, ghost text) with zero Textual widget dependencies.
- [ ] **Step 10.4 — Verify targeted tests.**
  Run: `.venv/bin/python -m pytest Tests/Chat/test_console_draft_controller.py Tests/UI/test_console_composer_improvement_transaction.py Tests/Chat/test_console_raw_cli_custody.py -q`
  Expected: All pass. Commit Task 10.

---

## Task 11. Build `ConsoleDraftTextArea` (Native Textual 8.x `TextArea` Subclass with CUA Bindings, Paste Interception & Overflow Cues)

**Interfaces:**
- **Consumes:** Textual `TextArea`, `ConsoleDraftController` (Task 10), `ConsoleComposerBar.effective_max_draft_rows()`.
- **Produces:** `tldw_chatbook/Widgets/Console/console_draft_text_area.py` (`ConsoleDraftTextArea(TextArea)`, `#console-draft-input`):
  - `Enter` emits `SubmitRequested` (never inserts raw newline); `Shift+Enter` / `Ctrl+J` inserts `\n`.
  - Full CUA bindings (`Ctrl+A`, `Ctrl+C` copy-only — never clears unselected draft, `Ctrl+X`, `Ctrl+V`, `Ctrl+Z`, `Ctrl+Shift+Z`/`Ctrl+Y`, `Ctrl+Shift+Backspace` clear, `Ctrl+U` line-start kill, per-line `Home`/`End`, `Ctrl+Home`/`Ctrl+End`, `Ctrl+Left`/`Right`, `Shift+Arrow`, `Ctrl+E` paste-chip expand, `Alt+Up`/`Alt+Down` history recall, `PageUp`/`PageDown` transcript passthrough).
  - `on_paste` intercepts large pastes (`> paste_collapse_threshold` chars or `>= 6` lines when `collapse_large_pastes=True`) and posts `LargePasteCaptured(text)` for `ConsoleDraftController` → `ConsoleDeckTray`.
  - Auto-grows cleanly `1..3` rows (`-console-compact`) or `1..6` rows (standard), publishing symmetric overflow metadata (`lines_above: int`, `lines_below: int`) so the composer displays both `↑ +N` and `↓ +N`.
  - Renders placeholder and history ghost suffix in `$ds-text-placeholder` (`italic` for ghost), accepting ghost text on `Right` at end-of-document.

- [ ] **Step 11.1 — Write failing `ConsoleDraftTextArea` ergonomic tests.**
  Create `Tests/UI/test_console_draft_text_area.py`:

```python
from textual.app import App, ComposeResult
from textual.events import Paste
from tldw_chatbook.Widgets.Console.console_draft_text_area import ConsoleDraftTextArea


class _DraftEditorApp(App):
    def __init__(self, *, max_rows: int = 3) -> None:
        super().__init__()
        self.max_rows = max_rows
        self.captured_pastes: list[str] = []

    def compose(self) -> ComposeResult:
        yield ConsoleDraftTextArea(id="console-draft-input", max_rows=self.max_rows)

    def on_console_draft_text_area_large_paste_captured(
        self, event: ConsoleDraftTextArea.LargePasteCaptured
    ) -> None:
        self.captured_pastes.append(event.text)


@pytest.mark.asyncio
async def test_textarea_supports_partial_selection_word_nav_per_line_home_end_and_goal_column():
    app = _DraftEditorApp(max_rows=6)
    async with app.run_test(size=(80, 24)) as pilot:
        editor = app.query_one("#console-draft-input", ConsoleDraftTextArea)
        editor.focus()
        editor.load_text("alpha beta\ngamma delta")
        editor.cursor_location = (1, 11)
        await pilot.press("home")
        assert editor.cursor_location == (1, 0)
        await pilot.press("ctrl+home")
        assert editor.cursor_location == (0, 0)
        await pilot.press("ctrl+right")
        assert editor.cursor_location[1] >= 5
        await pilot.press("shift+right", "shift+right", "shift+right")
        assert editor.selected_text != ""
        # Unselected Ctrl+C must NEVER wipe the draft
        editor.cursor_location = (0, 0)
        await pilot.press("ctrl+c")
        assert editor.text == "alpha beta\ngamma delta"


@pytest.mark.asyncio
async def test_textarea_intercepts_large_paste_into_chip_and_reports_symmetric_overflow():
    app = _DraftEditorApp(max_rows=3)
    async with app.run_test(size=(80, 24)) as pilot:
        editor = app.query_one("#console-draft-input", ConsoleDraftTextArea)
        editor.focus()
        large = "\n" + ("x" * 860)
        editor.post_message(Paste(large))
        await pilot.pause(0.05)
        assert app.captured_pastes == [large]
        assert editor.text == ""
        editor.load_text("\n".join(f"line {i}" for i in range(1, 13)))
        await pilot.pause(0.05)
        editor.cursor_location = (0, 0)
        await pilot.pause(0.05)
        assert editor.lines_above == 0 and editor.lines_below > 0
        editor.cursor_location = (11, 0)
        await pilot.pause(0.05)
        assert editor.lines_above > 0 and editor.lines_below == 0
```

- [ ] **Step 11.2 — Run `ConsoleDraftTextArea` tests to verify red failure.**
  Run: `.venv/bin/python -m pytest Tests/UI/test_console_draft_text_area.py -q`
  Expected: `ModuleNotFoundError`.
- [ ] **Step 11.3 — Implement `console_draft_text_area.py` and TCSS styles.**
  - Subclass `textual.widgets.TextArea` with `soft_wrap=True`, `show_line_numbers=False`, `tab_behavior="focus"` (so `Tab` walks `CONSOLE_TAB_REGIONS` or accepts `ConsoleCommandPopup` instead of inserting `\t`!), and custom `on_key` / `on_paste` hooks delegating domain state to `ConsoleDraftController`.
  - Style `#console-draft-input` in `_console_panels.tcss` using `$ds-*` tokens (transparent border, zero chrome rows, `$ds-text-placeholder` placeholder/ghost, `$ds-surface-raised` / `$ds-input-focus-bg` surface).
- [ ] **Step 11.4 — Rebuild CSS & verify targeted tests.**
  Run: `.venv/bin/python tldw_chatbook/css/build_css.py`
  Run: `.venv/bin/python -m pytest Tests/UI/test_console_draft_text_area.py Tests/UI/test_design_token_governance.py Tests/UI/test_css_bundle_sync_guard.py -q`
  Expected: All pass. Commit Task 11.

---

## Task 12. Cut Over `ConsoleComposerBar`, Retire Legacy `Static` Editor (~4,000 LOC), Update Docs & Run Full Verification Matrix

**Interfaces:**
- **Consumes:** `ConsoleDraftController` (Task 10), `ConsoleDraftTextArea` (Task 11), `ConsoleDeckTray` (Task 6), `ConsoleCommandDrawer` (Task 9), `ComposerDispatchGate` (Task 2).
- **Produces:** Slim `ConsoleComposerBar` mounting `#console-draft-input` (`ConsoleDraftTextArea`) instead of bespoke `#console-command-visible-text` `Static` renderer (maintaining all public `ConsoleComposerBar` methods — `draft_text()`, `load_draft()`, `capture_draft_stash()`, `restore_stashed_draft()`, `sync_action_state()`, `focus_draft_from()`, `INTERACTION_CLASSES` narrow restyle compliance), lowered `test_screen_size_ratchet.py` budgets if `chat_screen.py` shrank, updated `Docs/Architecture/console.md`, and passing headless 5-viewport × 5-theme verification matrix.

- [ ] **Step 12.1 — Write failing cutover integration & restyle-scope tests.**
  Update/add assertions in `Tests/UI/test_console_composer_state_restyle.py` and create `Tests/UI/test_console_option_b_verification_matrix.py`:
  - Assert `ConsoleComposerBar` mounts `ConsoleDraftTextArea` (`#console-draft-input`) and zero legacy `_draft_renderable` / `_Static` wrap helpers remain.
  - Assert `load_draft("")` on send acceptance restyles only the narrow interaction set (`console-native-composer`, `console-draft-input`, `console-send-message`).
  - Parameterized headless verification across `(80, 24)`, `(100, 30)`, `(120, 40)`, `(160, 45)`, `(220, 50)` and `("textual-dark", "textual-light", "paper_light", "high_contrast_yellow_black")` + `NO_COLOR=1` + `ascii_glyphs=True` asserting:
    - Idle & armed Raw CLI draft floor `>= max(0.55 * row_w, 32)`;
    - Worst-case `80×24` composer fully on-screen & transcript `>= 10` rows;
    - Full keyboard reachability of all deck controls;
    - Clickable popup with zero occlusion;
    - WCAG AA (`>= 4.5:1` text, `>= 3.0:1` UI/disabled) across all themes;
    - Pure ASCII chrome (`ord(ch) < 128`) in ASCII mode.
- [ ] **Step 12.2 — Cut over `ConsoleComposerBar` to `ConsoleDraftTextArea` + `ConsoleDraftController`.**
  - Replace `#console-command-visible-text` `Static` widget and bespoke caret/blink/wrap/scrolling methods in `tldw_chatbook/Widgets/Console/console_composer_bar.py` with `ConsoleDraftTextArea` backed by `ConsoleDraftController`.
  - Wire `ConsoleDraftTextArea.LargePasteCaptured` and `ConsoleDraftController.paste_chips` into `ConsoleDeckTray` (`PASTE_CHIP` items) and `Ctrl+E` chip expansion.
  - Delete obsolete dead `Static` layout/caret/wrap helpers (~4,000 LOC) and dead TCSS rules in `_console.tcss` / `_console_panels.tcss`.
  - Update `Tests/Architecture/test_screen_size_ratchet.py` budgets downward to match any line/method reductions achieved in `chat_screen.py`.
  - Update `Docs/Architecture/console.md` to document the 3-Layer Bounded Command Deck, `ConsoleDeckTray`, `ConsoleCommandDrawer`, `ConsoleDraftController`, `ConsoleDraftTextArea`, `derive_composer_dispatch_gate()`, and CUA editing contract.
- [ ] **Step 12.3 — Rebuild CSS & run all targeted composer, governance, and verification-matrix suites.**
  Run: `.venv/bin/python tldw_chatbook/css/build_css.py`
  Run:
  ```bash
  .venv/bin/python -m pytest \
    Tests/UI/test_console_option_b_verification_matrix.py \
    Tests/UI/test_console_composer_state_restyle.py \
    Tests/UI/test_console_composer_horizontal_budget.py \
    Tests/UI/test_console_deck_tray.py \
    Tests/UI/test_console_command_drawer.py \
    Tests/UI/test_console_draft_text_area.py \
    Tests/UI/test_composer_dispatch_gate.py \
    Tests/UI/test_console_command_popup.py \
    Tests/UI/test_console_status_chips.py \
    Tests/UI/test_console_composer_run_controls.py \
    Tests/UI/test_console_composer_keymap.py \
    Tests/UI/test_console_composer_history.py \
    Tests/UI/test_console_composer_undo.py \
    Tests/UI/test_console_composer_overflow.py \
    Tests/UI/test_console_composer_token_enter.py \
    Tests/UI/test_console_composer_token_expand_key.py \
    Tests/UI/test_console_composer_improvement_transaction.py \
    Tests/UI/test_console_native_chat_flow.py \
    Tests/UI/test_theme_contrast.py \
    Tests/UI/test_design_token_governance.py \
    Tests/UI/test_css_bundle_sync_guard.py \
    Tests/UI/test_non_obscuring_focus_contract.py \
    Tests/Chat/test_console_draft_controller.py \
    Tests/Chat/test_console_glyphs.py \
    Tests/Chat/test_console_raw_cli_custody.py \
    Tests/Architecture/test_screen_size_ratchet.py -q
  ```
  Run Ruff check on modified Python files and `.venv/bin/python scripts/check_adr_numbers.py`.
  Expected: 100% green across every targeted suite and governance check. Commit Task 12.
