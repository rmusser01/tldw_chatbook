---
id: TASK-47110
title: Five views paint into removed children when a worker finishes after they leave
status: To Do
assignee: []
created_date: '2026-12-14 05:50'
labels:
  - ui
  - bug
  - textual
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-47106's survey found five non-fatal sites of the removal-window bug. Each is a worker with `exit_on_error=False`, so the `NoMatches` is logged rather than ending the app. Each guard is `is_mounted` or a currency check that is not removal-aware. Line numbers are from the TASK-47106 branch (base dbac09a11f).
- **MCP recovery review.** `UI/MCP_Modules/mcp_workbench.py` `_record_mcp_recovery_review` (3449) checks `_mcp_recovery_current` (3312) after `local_external_catalog`, then calls `query_one(MCPInspector)` (3521).
- **Speech playground audio.cpp lifecycle.** `UI/Speech/speech_playground_pane.py` `_run_audio_cpp_lifecycle` (2164) guards with `is_mounted` only (2200) before its lookups at 2231 (via `speech_synthesis_mixin.py:201`) and 2284.
- **Studio TTS settings save.** `UI/Speech/speech_settings_pane.py` `save_preferences` (1296): `_set_busy(False)` in the `finally` (1329) reaches `query_one` (1278) past an `is_mounted`-only guard (1270), on the Unmount cancel as well; then 1346.
- **Project index binding card.** `Widgets/Settings_Widgets/project_index_binding_card.py` nested `run` in `_launch` (497/487): a token and `is_mounted` check at 569, then lookups at 299 (via `_keyword_inputs()`, 597), 304 and 650. `on_unmount` bumps `_visit` too late.
- **First-run provider discovery.** `UI/Wizards/first_run_provider_step.py` `_discover_selected_provider` (1183): `_owns_selected_discovery` (1154) is not removal-aware; the lookup is at `first_run_provider_detection.py:638` via 1265.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 For each site, a real-path test removes the view while its worker is pending and fails on dev
- [ ] #2 After the fix each site paints nothing and logs no error once its view is leaving, and no guard skips persisting a result
<!-- AC:END -->
