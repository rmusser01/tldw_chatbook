# Writing 🚧

The **Writing** destination (nav strip: **F10 Writing**, or **F10** from anywhere; command palette: "writing" / "manuscript" / "chapters" / "scenes" / "prose") is a distractionless two-mode prose authoring harness over the Writing Suite storage (`Project -> Manuscript -> Chapter -> Scene`).

## Getting there

- Press **F10** from anywhere (works even while a text field has focus).
- Click **F10 Writing** in the nav bar (or **More ▾** on narrower terminals).
- Press **Ctrl+P** → "Tab Navigation: Switch to Writing".

## Modes

Writing switches between two CSS-driven modes on one mounted screen so editor cursor position, selection, undo stack, and scroll offset stay intact:

- **Quiet mode** — centered prose canvas with shell chrome and side rails hidden, keeping a single bottom status row.
- **Workbench mode** — reveals the outline rail and slim writing-assistant sidepanel around the same prose editor.

Pressing **Ctrl+Shift+F** while Writing is active toggles Quiet ↔ Workbench locally rather than jumping to Console focus mode ([ADR-376](../../backlog/decisions/376-writing-destination-and-two-mode-harness.md), amending [ADR-071](../../backlog/decisions/071-focus-mode-chrome-free-console.md)).

Governance: [ADR-376](../../backlog/decisions/376-writing-destination-and-two-mode-harness.md).
