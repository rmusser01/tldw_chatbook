---
id: TASK-47106
title: Widgets query children a removal already dropped from callbacks outside their own loop
status: Done
assignee:
  - '@claude'
created_date: '2026-12-14 03:16'
updated_date: '2026-12-17 09:48'
labels:
  - ui
  - bug
  - textual
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-45983's review found the llama.cpp snapshot manager's removal-window bug in four other widgets. In Textual 8.2.8 a removal marks the subtree `_pruning`, closes the widget's message loop, drops its children, and only then runs `on_unmount`. `is_mounted` and `is_attached` both stay True through that window. A callback that arrives from outside the widget's own loop (an app-owned worker resuming after an await, or a model or service listener) and is guarded only by one of those flags then queries a child that is already gone, and raises `NoMatches`.

Fatal (app-owned workers with the default `exit_on_error=True`, so the error ends the app):
- `Widgets/Console/console_prompt_queue_modal.py:463-489`: `_accept_mutation` guards on `is_attached`, then `_show_feedback` calls `query_one` (:459). It is reached from the `_toggle_pause` and `_recover` workers (:587, :603). Its comment says closing the modal makes `_accept_mutation` a no-op; during the window it is not.
- `Widgets/settings_web_search_panel.py:183-197`: `refresh_status` (guarded by `is_mounted`) runs via `model.view_changed`, fired by `UI/Settings_Modules/settings_web_search.py:66-69` after the `to_thread` await in `test_saved` (:365). The callback is unhooked only in `on_unmount` (:142).
- `Widgets/settings_advanced_config_panel.py`: `refresh_state` (:82) and the unguarded `editor_text` (:74), through `settings_advanced_config.py:54-57` after the await in `inspect_current` (:104).

Non-fatal (`exit_on_error=False`, logged only):
- `UI/LLM_Management/vllm_setup_view.py:754-755`: `apply_state` → `_render_projection`, reached via `UI/Screens/llm_screen.py:2747` from screen workers that guard only on the screen's `is_attached`.

Already defended: `UI/LLM_Management/llamacpp_setup_view.py` catches `QueryError`. Textual `Signal` subscribers are safe, because Signal skips pruning owners. Line numbers are from dev b11544bd2a. The review did not enumerate widget-owned `@work` coroutines that query their own children after an await across the 110 files that use `is_mounted`.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each listed path, driven for real (the widget or screen removed while its worker or listener is pending), fails before the fix and is a quiet no-op after it
- [x] #2 None of the fatal paths can end the app when the user closes the modal or panel mid-operation
- [x] #3 The widget-owned post-await lookup shape is checked across the widget packages; each further site is fixed or filed
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Fixed in PR #4214 (merged 2026-12-17 as 5bc953255f). That branch was cut before this task file reached dev, so these notes and the Done status follow in a later PR, as #4214's description said they would.

Each site skips its paint once the node is `_pruning` or `_closing`, or, for a dialog's own controls, once it is not `is_running`. This is the guard TASK-45983 added to the llama.cpp snapshot manager. The guards skip only painting and navigation, never persistence or bookkeeping: a character repair committed while its dialog closes still invalidates search.

- **AC#1 and AC#2.** The four listed widgets are fixed: the Console prompt-queue modal, the Web search settings panel, the Advanced config panel (`refresh_state` and `editor_text`) and the vLLM setup view (`apply_state`, `show_profile_validation_error`). Each has a real-path test that holds the node inside its removal window with the new `Tests/UI/removal_window.py` (`hold_exit`, `until`). Each test fails with the named `NoMatches` when that site's product change is reverted alone.
- **AC#3.** The survey fixed the rest of the roughly 30 workers, across the audio troubleshooting dialog, the continuation and trace recovery callouts, the agent history modal, Buddy management and character review, the Petdex review, character repair, research Add Sources, STTS audiobook imports, the exchange and trace exports, the Chat settings modal, the MCP workbench and the MCP inspector's Test Tool panel. The close paths covered are Cancel and Close, navigation's `dismiss(None)`, a raw `pop_screen()` and a parent recompose.
- **Filed from the survey:** TASK-47109 (Personas), TASK-47110 (five non-fatal views), TASK-47111 (sibling-probe races) and TASK-47112 (lookups reached through helper methods, which the lexical scan could not see). The first three are fixed in their own PRs.
- **Size budgets:** none was raised; each site was offset in place.
- **Review:** four local rounds, until clean.
- **Lessons:** `lessons-testing-evidence.md` gained three entries:
  - Cancel-only close flags do not defend against navigation;
  - an AST survey under Python 3.9 skipped files with 3.10+ syntax;
  - the size-ratchet recurrence.
- **Owner question left open in #4214:** should navigation refuse to close the Buddy character review while a publish is running? Today it closes and the publication rolls back cleanly.
- **Owner decision (2026-12-17): keep today's clean rollback.** Navigation during a Buddy character publish may still close the review; the publication rolls back cleanly, as pinned. Navigation is not refused.
<!-- SECTION:NOTES:END -->
