---
id: TASK-47856
title: Apply tool-gate changes to open chats at their next send
status: Done
created_date: 2026-12-19 21:12
labels:
- agents
- ux
priority: medium
assignee:
- '@claude'
updated_date: 2026-12-21 18:10
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). 'Full agent tools (next chat)': turning it on did not affect the open chat, forcing a new tab. Trace and record the cause (file:line) before changing behaviour. Check for deliberate reasons (tool-surface stability, prompt caching) and record them.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A gate change takes effect at the next send of an open chat, or the reason it cannot is recorded in an ADR and shown where the gate is changed
- [x] #2 Regression test covers an open chat picking up a gate change
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Probe: an open chat (real ChatScreen bridge) sends, the gate is flipped with the hub's own save call, the same session sends again; compare the tools on the wire.
2. Trace where the gate is read per send and look for deliberate per-chat pinning (surface stability, prompt caching, ADR-104).
3. Fix what the probe shows: the behaviour if the second send is stale, otherwise the hub's promise.
4. Keep the probe as the regression test (full agent tools on and off, plus a built-in gate), with a mutation check.
5. Docs: mcp.md and First_Run_Setup.md.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
**Cause (traced at cea07dab0e).** The behaviour already applied at the next send; the label said otherwise.
- Behaviour: an open chat already picks up a gate flip at its next send. Chat/console_agent_bridge.py:5957 (light_surface_for) calls the light-surface reader on every send. Chat/console_runtime.py:4925 wires that reader to light_surface_configured, which reads the live [tools] config (Agents/plain_chat_tool_surface.py:106-129). The hub's save goes through save_setting_to_cli_config and mirrors into app_config. Each run also builds its tool catalog fresh, so a built-in gate such as Read file applies the same way. The probe below passed unchanged on the base code.
- Wrong promise: the label read 'next chat'. Agents/builtin_tool_gate.py:829 rendered EFFECT_SCOPE_NEXT_CHAT as 'next chat', and tool_gate_effect_suffix put it on every hub gate button (UI/MCP_Modules/mcp_servers_mode.py:231) and the first-run Tools step. 'Full agent tools (next chat)' read as 'open a new chat', which is what the walkthrough did.
- Likely contributing factor (unverified; the live session is not reproducible here): the walkthrough model was llama.cpp with an unverified window. Its planning window is capped at 4,096, so the full surface could not fit, and the next send would have looked unchanged anyway. The chip said nothing about why; TASK-47904 now names that.

**Deliberate reasons checked.**
- TASK-40715: a turn admitted on the light surface stays light for that one submission (Chat/console_agent_preparation.py:429). This covers one turn only, not the next send.
- light_surface_for keeps the full surface while sub-agents or unread progress reports are live (console_agent_bridge.py:5964). Turning Full agent tools off mid-run must not strand the wake turn, so an off-flip waits for that work to finish.
- Prompt caching: nothing pins a chat's tool surface across sends. A flip changes the tools block, so the next request misses the provider's prompt cache for that prefix once. The user asked for the change, so this is the right cost.

None of these blocks next-send pickup, so no ADR was needed (AC#1, first branch).

**Fix.** The scope label now reads 'next send', in the one label table that the hub and the wizard share. The internal scope id 'next-chat' keeps its spelling, to avoid touching every gate row. The pinned labels moved to match in Tests/Agents/test_builtin_tool_gate.py, Tests/UI/test_mcp_full_agent_tools_gate.py, test_mcp_servers_mode.py, test_mcp_workbench.py and test_settings_tools_hub.py.

**Regression test.** Tests/Chat/test_console_light_surface_context_meter.py::test_an_open_chat_picks_up_a_gate_flip_at_its_next_send. It uses the real ChatScreen bridge and session: one send, a flip through save_setting_to_cli_config, a second send, and a check of the tools on the wire. It covers Full agent tools on and off, plus Read file on. A mutation that caches the first light-surface read makes both Full agent tools cases fail.

**Runs.** The gate, hub, settings and wizard files gave 1,083 passed and 7 failed under -n 3. The 7 were MCP workbench and voice-wizard tests unrelated to the label, and all 7 pass when rerun serially.

**Docs.** Docs/User_Guide/mcp.md and Docs/User_Guide/First_Run_Setup.md.

**Review round 1 (2026-12-22).** "(next send)" overpromised for two cases light_surface_for keeps on the full surface: a turn running a skill (`$name`), and a conversation with live sub-agents or unread progress reports. The Full agent tools note (FULL_AGENT_TOOLS_DESCRIPTION, static text) now says so, as do Docs/User_Guide/mcp.md and agent-runs-and-tools.md.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
