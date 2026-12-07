# ADR-376: Top-level Writing destination (`f10`) and two-mode harness

Status: Accepted
Date: 2026-12-04
Renumbering-Provenance: Originally drafted as ADR-360; renumbered to ADR-376 under the 2026-10-25 oldest-Date ownership rule because ADR-360 belongs to 360-beautifulsoup4-core-dependency.md.
Amends: [ADR-071](071-focus-mode-chrome-free-console.md) (screen-local `ctrl+shift+f` hook on `WritingScreen`)
Related Spec: [Writing Harness Screen — Distractionless Two-Mode Authoring Design](../../Docs/superpowers/specs/2026-12-04-writing-harness-screen-design.md)
Related Plan: [Writing Harness Screen Implementation Plan](../../Docs/superpowers/plans/2026-12-04-writing-harness-screen.md)
Related Tasks: `TASK-21295`, `TASK-21125`, `TASK-34908`

## Context

The legacy `WritingScreen` lived as a folded legacy route under `library.legacy_routes` and hosted an intermediate browse-only `WritingWindow` container (`TASK-34908`). Authors working on long-form manuscripts (`Project -> Manuscript -> Chapter -> Scene`) need a first-class, distractionless writing harness reachable in a single keypress without navigating through Library or carrying heavy shell chrome while drafting.

At the same time, [ADR-071](071-focus-mode-chrome-free-console.md) defines `ctrl+shift+f` (`TldwCli.action_toggle_focus_mode`) as an app-global toggle that sets `app.focus_mode` and navigates to the Console (`chat`) when triggered from any other screen. On a distractionless writing screen, pressing `ctrl+shift+f` expecting to enter or exit distraction-free mode and being jumped away from the open manuscript to Console violates user intent.

## Decision

1. **Top-level `writing` destination (`f10`) in lockstep (ADR-299 / ADR-152):**
   - Remove `"writing"` from `library`'s `legacy_routes` and `_ROUTABLE_LEGACY_ROUTES` in `tldw_chatbook/UI/Navigation/shell_destinations.py`.
   - Append a dedicated `ShellDestination` entry for `"writing"` (`label="Writing"`, `primary_route="writing"`, `palette_aliases=("manuscript", "chapters", "scenes", "prose")`, `navigation_priority=45`) to `SHELL_DESTINATION_ORDER` immediately after `"kanban"`.
   - Assign `"writing": "f10"` in `SHELL_DESTINATION_SHORTCUTS` in lockstep, continuing the left-to-right F-row keyboard walk (`f2` Lab, `f3` Logs, `f4` Settings, `f5` Research, `f7` Meetings, `f8` Plugins, `f9` Kanban, `f10` Writing; `f1` Help and `f6` Next Pane remain reserved app-globals). No existing destination's shortcut or strip position changes.
   - Keep `TAB_WRITING = "writing"` and `ScreenRoute("writing", ...)` in `screen_registry.py` so existing links and palette aliases continue resolving.

2. **Two CSS-switched modes on one mounted `WritingScreen` and `WritingWindow` retirement:**
   - Retire the intermediate `WritingWindow` container (`TASK-34908`): `WritingScreen(BaseAppScreen)` composes the writing surface directly with lazy screen-owned CSS (`screen_feature_writing.tcss`).
   - Switch between **Quiet** (`-writing-quiet`) and **Workbench** (`-writing-workbench`) modes purely via CSS classes on the single mounted `WritingScreen` (mirroring ADR-071's CSS suppression precedent). The prose editor (`WritingProseEditor(DetachSafeTextArea)`) is never recomposed or swapped, preserving cursor position, selection, undo stack, and scroll offset across mode toggles.
   - In Quiet mode, `MainNavigationBar`, `DestinationHeader`, outline rail, and agent sidepanel are suppressed via `display: none`; a single 1-row bottom status strip stays visible. Navigating away to any other destination restores normal shell chrome automatically because `-writing-quiet` is scoped strictly to `WritingScreen`.

3. **Amendment to ADR-071 — screen-local `ctrl+shift+f` hook:**
   - `TldwCli.action_toggle_focus_mode()` (`ctrl+shift+f`) checks the active content screen (`self._navigation_outgoing_screen()`) for a duck-typed `handle_focus_toggle() -> bool` method before falling through to `self._set_focus_mode(not self.focus_mode)`.
   - When `handle_focus_toggle` is callable and returns truthy, `TldwCli` treats the toggle as handled locally without modifying `app.focus_mode` or navigating to Console. `WritingScreen` implements `handle_focus_toggle()` to toggle Quiet ↔ Workbench locally and return `True`.
   - All other screens do not implement `handle_focus_toggle()` and preserve ADR-071's Console focus-mode behavior unchanged. `app.py` stays free of screen imports via duck-typing, matching `_apply_focus_chrome`.

## Alternatives Considered

- **Keep `writing` folded under Library (`library.legacy_routes`):** Rejected — long-form drafting is a primary authoring workflow distinct from Library's source-browsing and RAG workbench; requiring multi-step Library navigation or palette lookup creates friction and prevents a clean F-row mental model.
- **Two swapped screens (`WritingQuietScreen` and `WritingWorkbenchScreen`):** Rejected — swapping screens or recomposing the prose widget destroys or forces fragile serialization of editor cursor, selection, undo stack, and scroll offset on every mode toggle, repeating the exact failure mode ADR-071 rejected for Console focus mode.
- **Embed full Console rails inside Writing Workbench:** Rejected — pulls full agent-run, approval, tool-execution, and workspace chrome into a prose-focused surface, bloating layout and coupling Writing to Console internals. Instead, Writing uses a slim read-only `WritingAgentPanel` backed by a narrow `WritingAssistantBackend` protocol with one-action escalation via `open_chat_with_handoff`.
- **Keep `ctrl+shift+f` unconditionally Console-only:** Rejected — `ctrl+shift+f` is the app's established focus-mode muscle memory; having it jump out of an active manuscript to Console is surprising and disruptive, whereas a duck-typed screen hook keeps `app.py` decoupled and leaves every non-Writing screen untouched.

## Consequences

- **Positive:** Single-keypress access (`f10`) to Writing without shifting any existing destination shortcut; instant, lossless Quiet ↔ Workbench mode toggles preserving full editor state; zero screen imports added to `app.py`; clean extension seam for Writing's lazy stylesheet and assistant panel.
- **Trade-offs:** `SHELL_DESTINATION_ORDER` grows from 15 to 16 destinations (overflow menu handles narrower widths cleanly); `WritingScreen` owns a screen-local interpretation of `ctrl+shift+f` documented alongside ADR-071; legacy documentation and navigation contract tests that enumerate exact destination lists or F-row runs must include `f10` Writing.

## Links

- [ADR-071: Focus mode — chrome-free Console presentation](071-focus-mode-chrome-free-console.md)
- [ADR-150: Design token system and design language](150-design-token-system-and-design-language.md)
- [ADR-152: Roleplay mode keys single letters; nav layer reserved](152-roleplay-mode-keys-single-letters-nav-layer-reserved.md)
- [ADR-299: TUI keybinding and footer hint conventions](299-tui-keybinding-and-footer-hint-conventions.md)
- [Spec: Writing Harness Screen — Design](../../Docs/superpowers/specs/2026-12-04-writing-harness-screen-design.md)
