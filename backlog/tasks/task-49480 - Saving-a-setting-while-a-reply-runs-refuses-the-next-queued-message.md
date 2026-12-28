---
id: TASK-49480
title: "Saving a setting while a reply runs refuses the next queued message"
status: Done
assignee:
- '@claude'
created_date: '2026-12-25 18:25'
labels:
- bug
- console
- agents
priority: high
references:
- tldw_chatbook/Agents/native_source_storage.py
- tldw_chatbook/Agents/ordinary_tree.py
- tldw_chatbook/Tools/raw_cli_executor.py
- Tests/UI/test_console_settings_save_during_reply.py
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found while fixing TASK-43601. With the agent runtime on (the default), send a message, queue a second one while the first is answered, and save any setting before the reply ends. The reply finishes, but the queue stops at "Start refused", and "Try again" is refused too, until the app restarts.

A running turn treats every settings save as a change of its storage. Its return is then refused, its cleanup counts as unproven, and its claim on the workspace is held until restart (TASK-40716, TASK-41315), which refuses every later send. The save also makes the running turn lose run-log records and refuse its remaining tool calls. TASK-43755 closed one case only, the one-time Full agent tools write.

A saved setting that leaves the profile's storage where it is should apply to later turns and leave the running one alone. A save that does move storage must still be refused.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A message queued behind a running agent reply is sent after an unrelated setting is saved in Settings > Advanced Config during that reply
- [x] #2 Turning `[console] agent_runtime` off during a reply also lets the queued message send
- [x] #3 The running turn can still use its tools and write its run log after an unrelated save
- [x] #4 A save, reload or config path change that moves the profile's data, a database, the model cache, the vector store, the agents' file sandbox or the skill script output folder is still refused as a changed storage source
- [x] #5 The user guide says what a setting saved during a reply applies to
<!-- AC:END -->

## Implementation Plan

1. Reproduce in a mounted Console test on dev: a held first reply, a queued second message, a save through the Advanced Config model.
2. Replace the two "any config change" clauses of the turn's storage check (config generation; identity of the app's config object) with a comparison of the storage the config selects, reusing the selection `config.py` already compares for external edits.
3. Drop the config object's identity from the raw shell projection the turn's tool calls compare; its permission and armed checks stay.
4. Pin the moves that must still be refused, a reload that adds no generation and a write in flight included.
5. Compare neighbouring suites with dev, then check the real app.

## Implementation Notes

A save now ends a running turn only when it moves storage. `_AgentSources` compares where the config keeps data (`config._storage_selection`, plus `[tools] file_sandbox_root` and `[skills] script_scratch_root`) instead of the config generation and the identity of `app.app_config`. It looks again only when a save, reload or path change moves a cheap key, so an ordinary check costs what it did. The key includes the cache install count, because a forced reload adds no generation; dev missed a move made that way.

- The check reads the config through the loader, so it waits for a write in flight and judges what readers are served when the file cannot be loaded. Only with a cold cache, right after a save or reload, can it block and read the file.
- A config whose paths cannot be read still starts a turn, as before; any save during that turn is then refused, a rail toggle included (TASK-48853 let that one through).
- `OrdinaryTurn.check_local_sources` no longer compares config object ids. It still refuses a replaced raw shell runtime, and a shell that became reachable after capture. The shell reads its permission and arming on every call.
- Workflows keep their own strict config policy, and so do raw commands the user types: a setting saved while one runs can still hold the workspace until restart.
- TASK-48853 landed on dev first and let only screen state (rails, filters) through. For a turn's agent sources this storage check replaces it; workflows, raw commands, Undo, the selected MCP store and the first-send save keep `config_source_identity()`. Its fleet-child test now expects a saved tool gate to pass and a moved file sandbox to be refused. ADR-285 records the ruling.

Consequence: a tool switched off in the config during a reply stays usable in that reply. Before, the same save broke the whole turn. A queued message keeps the model and agent mode it was queued with, and reads the tool gates when it starts.

Criterion 2 also needs TASK-43601 (PR 4463, on dev since 2026-12-26), where admission and source preparation use the turn's frozen agent route.

Evidence: the mounted test holds a reply, queues a message, saves through the Advanced Config model, then has the running turn call a tool. dev leaves the message queued; the storage half alone fails the tool call with "ordinary raw shell maximum changed"; the full change passes. The same scenario passed in the real app on a scratch profile with a local fake model. Eleven neighbouring suites were compared with dev. The failures seen are on dev too, except one marker-file timeout in `test_native_v2_command_events.py` that passed in every repeat on both sides. `test_workflow_launch_freshness.py` passed on both sides once and later failed identically on both.

Modified: `Agents/native_source_storage.py`, `Agents/ordinary_tree.py`, `Chat/console_ordinary_tree.py`, `Docs/User_Guide/console/chat-basics.md`, ADR-285. Tests: `Tests/UI/test_console_settings_save_during_reply.py`, `Tests/Chat/test_console_agent_storage_sources.py`, `Tests/Chat/test_console_ordinary_tree_widening.py`.
