---
id: task-51259
title: Move Console stale-default convergence and provider/workspace/agent-runtime core sync into off-screen reconciler (Slice 3)
status: In Progress
assignee:
  - '@agent'
created_date: '2026-12-29 22:16'
labels:
  - architecture
  - ratatui
  - console
  - adr-385
dependencies:
  - task-51258
priority: high
---

## Description

Slice 3 of ADR-385 Rule 5 Console off-screen side-effect ownership stacked on `TASK-51258` (`#4647`): move the remaining core provider/workspace/agent-runtime selection and pristine default-convergence side effects off `ChatScreen`'s suppressed 0.2 s poll and wire real non-blocking production providers into `AppConsoleShellBridge`:

1. **Pristine stale-default convergence off-screen**: extend `ConsoleOffscreenReconciler.reconcile_active_session_settings` so pristine active sessions (`follows_saved_defaults`) converge onto freshly saved config defaults while hidden, preserving the persona invariant (`system_prompt`, `character_label`, `persona_memory_mode`) and TOCTOU re-checking before `replace_session_settings`.
2. **App-free provider/workspace selection & agent-runtime gate sync off-screen**: add `ConsoleOffscreenReconciler.reconcile_provider_and_runtime_state` using the canonical domain `build_console_provider_selection_from_settings`, keeping `store.set_workspace_context`, `controller.update_provider_selection`, and `controller.update_agent_runtime` (`[console] agent_runtime` kill-switch + bridge) fresh while Textual is paused, while respecting `ordered_resume_pending` and per-session workspace/endpoint-policy/identity invariants.
3. **Production non-blocking wiring in `AppConsoleShellBridge`**: wire real app-level warm config reading (never blocking the asyncio loop on cold config rebuild locks, with coalesced off-loop warm-up when cold), read-only generation-memoized workspace context resolution, `console_new_chat_default_generation`, ordered-resume detection, agent bridge lookup, and `global_user_name` into `ConsoleOffscreenPollDriver`.

ADR required: no
ADR path: N/A
Reason: Direct implementation of ADR-385 Rule 5 extending the `ConsoleOffscreenReconciler`, `ConsoleOffscreenPollDriver`, and `AppConsoleShellBridge` seams introduced in `TASK-51256` and `TASK-51258`.

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] `tldw_chatbook/Chat/console_offscreen_reconciler.py` remains strictly Textual-free and `UI.*`-free while adding pristine stale-default convergence (with persona invariant & TOCTOU guards) in `reconcile_active_session_settings` and `reconcile_provider_and_runtime_state` (provider/workspace selection + `[console] agent_runtime` gate & bridge sync) wired into `reconcile_once` and `ConsoleOffscreenPollDriver`.
- [ ] `tldw_chatbook/Web_Server/external_shell_host.py::AppConsoleShellBridge` wires non-blocking warm config reading (with coalesced off-loop cold warm-up), read-only generation-memoized workspace resolution, `build_default_settings`, `read_default_generation`, `ordered_resume_pending`, `read_agent_bridge`, and `read_global_user_name` into `ConsoleOffscreenPollDriver`, with zero upward layer-direction imports.
- [ ] `ChatScreen` stays within `test_screen_size_ratchet.py` budgets and `test_layer_direction.py` passes cleanly.
- [ ] `Docs/security/production-diagnostic-inventory.json` is verified via `check_persistent_diagnostic_inventory.py --diff` (and updated if any diagnostic statements changed).
- [ ] Unit, integration, architecture, and preflight checks pass with Gemini 4 Neon `/requesting-code-review` sign-off.
<!-- AC:END -->
