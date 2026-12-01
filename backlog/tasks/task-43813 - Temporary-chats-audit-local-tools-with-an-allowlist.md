---
id: TASK-43813
title: "Temporary chats: audit local tools with an allowlist (allow verified reads, refuse durable-store writers by name)"
status: Done
assignee: []
created_date: '2026-12-01 14:30'
updated_date: '2026-12-01 15:25'
labels:
- console
- agents
- tools
- security
priority: medium
references:
- tldw_chatbook/Chat/console_ephemeral.py
- tldw_chatbook/Chat/console_agent_bridge.py
- backlog/decisions/367-local-tools-in-a-temporary-chat-allowlist.md
dependencies:
- TASK-43781
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
In a temporary chat, `Chat/console_ephemeral.py` refuses every tool whose source is not on its audited list, and only the built-ins are on it. Local tools were added later, so all 46 of them are refused in a temporary chat, reads included, while the bridge still offers their names to the model. Nobody chose that for local tools; it is the fail-closed default catching a source nobody audited. The model is offered tools that can only fail, with a message that misdescribes them ("provided by an unaudited provider").

Let a temporary chat run the local tools that write nothing durable, refuse the rest with a reason that names what each one writes, and stop offering the refused ones. The owner's ruling (2026-12-01) is that a temporary chat is read-only for every durable-store tool; this task applies it to local tools. Because that loosens a security default, it is recorded in ADR-367.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 In a temporary chat a local tool runs only if it is on `EPHEMERAL_ALLOWED_LOCAL_TOOLS`; any other local tool, including one added later, is refused at the registry's dispatch point with a reason.
- [x] #2 Every local tool is classified: each one verified to write nothing that outlives the chat is allowed, and each other one is refused with a reason naming what it writes (a file on disk, the character store, the Watchlists store, the Kanban board) or why it is not certified (`git_status`, `fs_search_index`).
- [x] #3 A temporary chat's run offers the model only the allowed local tools: neither the allow-list nor the registered catalog contains a refused one.
- [x] #4 Outside a temporary chat no local tool's behaviour changes.
- [x] #5 A completeness test builds the real local catalog with every gate on and fails on any tool that is not classified.
- [x] #6 The decision is recorded in ADR-367 and the architecture doc and user guide say what a temporary chat can do with local tools.
<!-- AC:END -->

## Implementation Plan

```text
ADR required: yes
ADR path: backlog/decisions/367-local-tools-in-a-temporary-chat-allowlist.md
Reason: Loosens the temporary chat's fail-closed tool policy (Chat/console_ephemeral.py) for one source; a security decision about what an agent may do in a chat that is never saved.
```

1. ADR-367: the audit of all 46 local tools, the allowlist rule, and the four calls the owner approved (file writes stay refused; web tools allowed; `git_status` and `fs_search_index` not certified; ships stacked on TASK-43781).
2. Tests first, in `Tests/Chat/test_console_ephemeral_local_tools.py`: classification is total against the real catalog, default-refuse for an unknown local name, registry-level allow and refuse, and the composed run offering only allowed names.
3. `Chat/console_ephemeral.py`: `EPHEMERAL_ALLOWED_LOCAL_TOOLS`, `EPHEMERAL_LOCAL_TOOL_REASONS`, `local_tool_blocked_reason`, and `local_tools_view`; `tool_blocked_reason` gains the `local` branch.
4. `Chat/console_agent_bridge.py`: register the filtered view and build the allow-list from it in a temporary run; the ordinary tree still binds the real provider (it rejects anything else).
5. Docs and pins: architecture doc, user guide, the Kanban docs and config comment written under the earlier "none of them" wording, and the bridge's size-ratchet row raised by this change's own lines.

## Implementation Notes

- **Approach.** The policy lives in `Chat/console_ephemeral.py` next to the built-in one: `EPHEMERAL_ALLOWED_LOCAL_TOOLS` (30 names), `EPHEMERAL_LOCAL_TOOL_REASONS` (16), `local_tool_blocked_reason`, and `local_tools_view`. `tool_blocked_reason` gained one branch, so the registry's existing dispatch gate enforces it with no change to `Agents/tool_catalog.py`. Run composition (`_compose_run_registry_and_allowed`) registers a name-filtered view of the local provider in a temporary run and builds the allow-list from it, reusing `CollisionFilteredMCPProvider`, the view class the bridge already used for colliding MCP tools.
- **Decisions.**
  - An allowlist, not a blocklist: a local tool added later is refused in a temporary chat until it is classified. The built-ins keep their blocklist because they are a small, fixed set.
  - File-writing tools stay refused, including to the chat's scratch, matching the built-in `write_file`. A temporary session's file authority comes from its workspace's bindings with no ephemeral check, so a writable folder binding would otherwise receive real project files.
  - `git_status` (runs without `--no-optional-locks`) and `fs_search_index` (its package writes to disk; the index's storage was not traced) are refused as not certified read-only.
  - The view is what gets registered; the light surface's ordinary tree is still handed the real provider, because `bind_local_provider` raises for anything that is not the native class. A first draft bound the view and would have broken temporary chats on the light surface; the composition test pins the real provider with a stand-in tree.
  - `Agents/local_tool_provider.py` is untouched: the architecture boundary forbids it importing this policy, and it is size-pinned. `Chat/console_agent_bridge.py` grew by 6 lines and its size-ratchet row was raised by exactly that, with a dated comment.
- **Tests.** `Tests/Chat/test_console_ephemeral_local_tools.py` (9): the audit is total against a static scan of every `LocalToolSpec` name in both spec modules and against a fully-loaded provider; only in-memory mutators are allowed; an unknown local name is refused by default; the policy applies to the `local` source and only in a temporary chat; each refusal names what the tool writes; a temporary registry runs allowed tools and refuses the rest with a saved-chat control; the view filters only for a temporary chat; a temporary run offers only allowed local tools and binds the real provider. `Tests/Chat/test_console_ephemeral.py`'s copy sweep now covers the local reasons. `Tests/Agents/test_kanban_local_tools.py`'s temporary-chat test now pins the three Kanban reads running and the three writers refused.
- **Verification.** Local runs on this branch: 301 passed across the policy tests, Kanban tools, config guard, both size ratchets, the agents/chat architecture boundary and the boot-budget guard; 412 passed across the local provider, registry, bridge-composition, turn-posture and light-surface suites. One failure in that batch, `test_custom_initial_capture_keeps_its_original_sync_route`, fails identically on a clean `origin/dev` checkout and predates this task.
- **Modified or added files.**
  - Added: `Tests/Chat/test_console_ephemeral_local_tools.py`, `backlog/decisions/367-local-tools-in-a-temporary-chat-allowlist.md`, this task.
  - Modified: `tldw_chatbook/Chat/console_ephemeral.py`, `tldw_chatbook/Chat/console_agent_bridge.py`, `tldw_chatbook/Chat/console_provider_composition.py` and `tldw_chatbook/Agents/kanban_tool_specs.py` (docstrings), `tldw_chatbook/Config_Files/default_config.toml` (the Kanban gate comment), `Docs/Architecture/tool-catalog.md`, `Docs/User_Guide/console/agent-runs-and-tools.md`, `backlog/decisions/237-kanban-board-port-and-data-ownership.md` and the TASK-43781 notes (both had the earlier "none in a temporary chat" wording), and the pins `Tests/Architecture/test_module_size_ratchet.py` and `Tests/test_config_load_settings_table_guard.py`.
- **Not done here.** Allowing scratch-only file writes (needs authority-aware policy); certifying `git_status` and `fs_search_index`; any change for other sources (skills, MCP, the virtual CLI and raw-shell providers keep the default). The ADR number 367 was the next free on `origin/dev` at the time and must be re-verified at merge.
