---
id: TASK-47893
title: Resolve overlapping write tools and starter tool defaults
status: Done
created_date: 2026-12-19 21:27
labels:
- agents
- tools
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). Two write paths exist (write_file gate vs fs_write via Full agent tools); Read file / List directory default off while Multi-model code review defaults on (Agents/tool_catalog.py _GATEABLE_BUILTINS). Trace and record the cause (file:line) before changing behaviour.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Overlapping file tools are consolidated or clearly differentiated in the gate copy
- [x] #2 Default gate choices are recorded with reasons; any changed default has a migration note
- [x] #3 Regression tests cover the defaults
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Trace both write paths and every default before changing anything; record file:line.
2. TDD: pin the full fresh-profile default table for every gate in `all_tool_gates()` (AC3) and pin that Write file's and Full agent tools' copy name each other (AC1).
3. Differentiate the overlap in the gate copy only (no tool consolidated, no default flipped); the folder-mode design is the place to consolidate.
4. Record each default with its reason in the notes and in Docs/User_Guide/mcp.md; options and a recommendation for the product question.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The two write paths are told apart in the gate copy, every default is recorded with its reason, and a regression table pins all fourteen defaults. No tool was consolidated and no default changed, so no migration note is needed.

Trace (base 64e6b4b137 + task files, 2026-12-19):
- `write_file`: a `_GATEABLE_BUILTINS` row (Agents/tool_catalog.py:1197-1205, gate `[tools] write_file_enabled`, default off via `all_tool_gates()`, builtin_tool_gate.py:1070-1084). Plain chat offers it once on. Relative paths go to the run's scratch; absolute paths reach read-write local Workspace folders. Tools/file_operation_tools.py:184-198 already tells a model that `write_file` takes no `root_alias` and points it at `fs_write`.
- `fs_write`: a local workspace tool (Agents/local_tool_provider.py:339-355, `_PATH_AUTHORITY_LOCAL_NAMES`) under the `[console] local_tools_enabled` master (default on, builtin_tool_gate.py:814-815). Plain chat gets it only with `[tools] full_agent_tools_enabled` (default off, Agents/plain_chat_tool_surface.py:88-89). It addresses bound folders by `root_alias`, edits and patches, and has the stale-write guard.
- Defaults: every `_GATEABLE_BUILTINS` gate reads `tools_cfg.get(key, False)` (builtin_tool_gate.py:1079), the off-by-default policy in CLAUDE.md "New Tool" step 4, so Read file and List directory start off with the rest. Multi-model code review is hand-listed with `CODE_REVIEW_DEFAULT_ENABLED = True` (Agents/code_review_models.py:25-28: "the guide alone starts no paid work"). `ask_user` defaults on (local_tool_provider.py:126-133, PRD A12: it touches only attention). Character cards default on (local_tool_provider.py:135-139, owner decision TASK-32954, every save asks).

Changes:
- Write file's blurb (wizard Tools step + hub tooltip) now opens "Plain chat's file writer" and says Full agent tools adds `fs_write`, which also edits.
- Full agent tools' description names `fs_read`/`fs_write` and the fs_* tools working in bound Workspace folders, and that the Write file switch alone gives plain chat one simpler writer. The one-line wizard blurb is unchanged (its row fits one line).
- Docs/User_Guide/mcp.md: a "Defaults, and the two ways to write files" section; fixed the line that said every Agent built-ins gate defaults off (code review defaults on).
- Tests/Agents/test_tool_gate_defaults.py: the full fresh-profile default table (passes on base; a pin, since nothing changed) and the copy cross-reference (red before the copy change).

Product question, left to the owner (not implemented):
- A. Keep both writers, differentiated (done here).
- B. Retire the `write_file` gate and send writers to Full agent tools: one write tool, but plain chat loses its one-switch writer.
- C. Make the Write file switch offer `fs_write` in plain chat, with no separate `write_file`: one tool, still one switch; needs a `write_file_enabled` migration.
- D. Turn Read file / List directory on by default: easier starts, but each call still asks, and it breaks the off-by-default gate policy.
Recommendation: A now. Decide B/C inside the coming folder-mode design, which already lets folder tools reach chats without the global switch; leave D off.
Coordinator decision (2026-12-19): no tool merge and no default change in this stream. The folder-mode design already hides the built-in write_file in folder workspaces, and Read file stays off.


Tests: Tests/Agents/test_tool_gate_defaults.py (2) plus test_gateable_builtin_tools, test_first_run_tools_posture, test_mcp_full_agent_tools_gate and test_console_light_tool_surface: 126 passed.
Review r1 (2026-12-20): `test_fresh_profile_gate_defaults_match_the_recorded_table` is kept as a pin. Nothing changed, so it passes with the copy change reverted, but flipping a default fails it (mutation: `CODE_REVIEW_DEFAULT_ENABLED = False`, 2026-12-20).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
