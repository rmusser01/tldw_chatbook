---
id: TASK-47106
title: Widgets query children a removal already dropped from callbacks outside their own loop
status: To Do
assignee: []
created_date: '2026-12-14 03:16'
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
- [ ] #1 Each listed path, driven for real (the widget or screen removed while its worker or listener is pending), fails before the fix and is a quiet no-op after it
- [ ] #2 None of the fatal paths can end the app when the user closes the modal or panel mid-operation
- [ ] #3 The widget-owned post-await lookup shape is checked across the widget packages; each further site is fixed or filed
<!-- AC:END -->
