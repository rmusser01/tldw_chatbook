# Console Effective Access Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal** — Show selected-chat access before and during a run, as specified in TASK-659.1.
**Architecture** — Compare session-owned run admission with a read-only workspace preview and live restrictions. Render a pinned control and a details dialog.
**Tech stack** — Python, Textual and pytest.

ADR required: yes
ADR path: backlog/decisions/417-console-effective-access.md
Reason: The Console displays security boundaries across runtime and workspace services.

## Global constraints

No new authority, persisted state, SSH probes, private paths or exclusion names. Keep the existing Settings controls responsible for changes.

## 1. Access projection

- [x] Write failing tests in Tests/Chat/test_console_effective_access.py for scope, counts, live restrictions and missing data. Run with `.venv/bin/python -m pytest -q Tests/Chat/test_console_effective_access.py`.
- [x] Implement Chat/console_effective_access.py and capture the composed profile and roots in Chat/console_agent_reply.py. Release with the stream in Chat/console_chat_controller.py. Verify that a mode change invalidates the admitted folder until the next run. Repeat the tests.

## 2. Console integration

- [x] Write failing Textual tests in Tests/UI/test_console_access.py for keyboard navigation, refreshed details and management links.
- [x] Add Widgets/Console/console_access.py beside the existing status text in console_status_chips.py. Connect UI/Screens/chat_screen.py to the selected session and reject stale results.
- [x] Run `.venv/bin/python -m pytest -q Tests/UI/test_console_access.py Tests/UI/test_console_status_chips.py Tests/UI/test_console_status_row_collapse.py`, check styles and update Docs/Architecture/console.md and TASK-659.1.

## Verification

245 targeted tests passed, including 41 performance and layout checks. The streaming harness uses its isolated file-backed send fixture. A selected-folder regression test showed that frozen snapshots had no registry metadata, so the admission helper now reads their explicit exclusions. The display uses strict permission reads to keep corrupt files untouched. The timer awaits its off-loop read and reuses an unchanged immutable permission snapshot. Both idle scenarios returned to zero storage admissions with the original thresholds.

Ruff, the Textual worker check and CSS reproduction passed. Comparison with HEAD found no new formatting or Bandit issues. Repository preflight still flags duplicate task IDs 34991 and 35028, duplicate ADRs 237, 238 and 240, and a timestamp writer in Evals. The task ID, ADR and six Console modules passed those checks individually.
