---
id: TASK-62417
title: >-
  Replies fail when a tool is set to Off, or a write tool is on in a temporary
  chat
status: Done
assignee:
- '@claude'
created_date: '2026-12-29 22:35'
labels:
- bug
- console
priority: high
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A Console reply is replaced by "Agent run failed: unexpected provider error (ordinary builtin call outside original maximum)" in two situations. In a temporary chat it happens while `write_file`, `create_note` or `update_note` is switched on. In any chat it happens while a built-in or local tool is set to Off in Permissions, or while the kill switch is on together with a switched-on built-in tool. A tool the turn may not use must be left out of the reply, not end it.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A temporary chat gets its reply while write_file, create_note or update_note is switched on, and is not offered that tool
- [x] #2 The write tools are still refused when they are called in a temporary chat
- [x] #3 A chat that was temporary when its send began and was saved during the check keeps the tools of a temporary chat for that reply
- [x] #4 A built-in or local tool set to Off, or the kill switch, leaves the tool out and the chat gets its reply
- [x] #5 A tool that is switched on and not denied is still offered in a saved chat
<!-- AC:END -->

## Implementation Plan

1. Reproduce it on dev through the real controller, store, permission store and agent turn, for each tool and for denied tools.
2. Let the two steps that bind a turn's built-in and local tools report the names they refuse, and leave those out of the offered tools.
3. Take "temporary" from how the turn began.

## Implementation Notes

A turn freezes the most tools it may use when its send starts. The two steps that bind its built-in and local tools passed over the ones the turn refuses, but the list of offered tools still named them, and the final check then ended the reply. This has been so since the check was added (2026-11-02).

Both steps now return the names they refuse, and `_compose_run_registry_and_allowed` leaves those out of the offered tools. That happens only after the name-collision checks for skills and MCP tools, so a refused name cannot be taken over. A tool outside the frozen set still raises, and a direct call to a refused tool is still blocked.

The turn also read the MCP global default for built-in tools, which their own permission gate never does. With the global default on Off, a switched-on built-in would now have disappeared without a word. Both places use the gate's rule (`builtin_tool_denied`).

`OrdinaryTurn.temporary` records how the turn began. A chat saved while its send is being checked keeps the tools of a temporary chat for that one reply. On dev such a send still fails for other reasons; PR 4585 (TASK-55873) makes it go out, and adds the same line.

Which chats were hit by a tool set to Off: a switched-on built-in tool in any chat; a local tool where it is on the turn's tool surface, so most of them only with Full agent tools on.

Verified in the real app on 2026-12-29 (scratch profile, fake model, read_file Off, write_file on): on dev 084ae8e78a both a saved and a temporary chat failed and nothing reached the model; with the fix both replied, and write_file was offered only in the saved chat.

Not changed: the Next Send preview is built outside a turn, so it can still list a tool that the reply leaves out.

Tests: 13 new cases. On dev 10 fail and the 3 controls pass. Two tests seen red on the branch are red on dev too (`test_prospective_hook_context_excludes_disabled_mcp_tools`, `test_builtin_child_binds_its_own_native_continuation_under_custom_parent`).

Changed files: `Agents/ordinary_tree.py`, `Chat/console_ordinary_tree.py`, `Chat/console_agent_bridge.py`, `Tests/Chat/test_console_ordinary_tree.py`, `Docs/User_Guide/mcp.md`, `Docs/User_Guide/console/agent-runs-and-tools.md`.
