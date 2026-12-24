---
id: TASK-47902
title: Link failure messages to the matching help section
status: Done
assignee:
  - '@claude'
created_date: 2026-12-19 21:29
labels:
- docs
- ux
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). No help appeared at any failure point; the Console guide is a 3,399-line page.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Console failure messages for context, tools, folder access and provider stalls link to a short help section that explains the fix
- [x] #2 The linked sections exist and are short
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Search for an existing help-link or F1 mechanism. F1 opens route actions and shortcuts only, with no doc anchors. The one precedent for linking the guide from the app is `Utils/launch_options.SECOND_MACHINE_URL`: the published guide's URL anchored at the section, because the wheel ships no Docs/.
2. Add a short page, `Docs/User_Guide/console/when-a-send-fails.md`, with one short section per category (context, agent stopped/stuck, folder access, provider stall). Each section says what to change and links to the full section. Link the page from the User Guide index.
3. Add `Chat/console_help_links.py` with one `Help: <url>#<anchor>` constant per section.
4. Append the link at the one place each message is composed, without rewording other streams' copy: `context_overflow_alert_copy` (its trailing hint), `describe_stream_failure` (a wrapper that adds the stall link for `StreamStallError`), `_agent_failure_visible_copy` (RUN_STUCK, before the wrap-up summary; no net controller growth), and the two folder lock details in `console_tool_inventory`.
5. TDD: `Tests/Chat/test_console_help_links.py` resolves every anchor against the page's real headings, caps each section's length, checks the page's onward links, and pins the link on each failure path.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The four failure categories now end with a plain label, "Help: User Guide ▸ When a send fails ▸ <section>", naming a section of a new short page, `Docs/User_Guide/console/when-a-send-fails.md`. Each section is 7-14 non-blank lines: what the message means, the fix with real control names, and a link to the full section. The page is linked from the User Guide index and from chat-basics "When a reply fails".

Why a label and not a URL: F1 opens the route's actions and shortcuts and has no doc anchors, and the wheel ships no Docs/. The first version appended a raw GitHub URL. Review found that only ASSISTANT transcript rows render Markdown links; the system rows these messages reach (context refusals, plain-chat stalls, stuck and denial stops) and the Tools tooltip show text, so users saw about 150 characters of raw URL, and the RUN_ERROR wrapper put a period straight after it. That URL also pointed at `blob/main`, where the page does not exist until it ships to main. The label is short in every surface, never picks up punctuation, and does not depend on the page being published. `Chat/console_help_links.py` keeps each section heading as a constant.

Where each label is appended. Every hunk adds the label and leaves the other streams' wording alone:
- Context: `context_overflow_alert_copy` adds it to its trailing hint (one line), so all three refusal causes carry it.
- Provider stall: `describe_stream_failure` is now a thin wrapper over the unchanged classifier (renamed `_describe_stream_failure`). It appends the label only for `StreamStallError`, so the Console row, the agent error step and the trace all get it.
- Tools: `_agent_failure_visible_copy`'s RUN_STUCK branch puts the label before the wrap-up summary, so `_without_duplicated_summary` still strips the summary. This covers the loop guard, denials, empty responses and budget stops. Net controller size change is -1 line.
- Folder access: `_make_item` appends the label to the NO_ADMITTED_ROOTS and READ_ONLY_BINDING lock details (Tools inspector tooltip and tool details). The lock strings themselves belong to Stream B and keep their wording; the help page does not quote them.

The folder section was checked against the code: no admitted root means the chat is in the built-in Default workspace or its named Workspace has no folder (`capture_run_admitted_workspace_roots` admits every folder when no project folder is selected), and the `fs_*`/Git tools still work in scratch unless the folder is the session's project folder. The section says both, in plain words; a second review replaced the bullet that named the `fs_*`/Git tools and project instructions with what the user sees (Console asking which folder to use) and what happens until they pick one.

All imports of the labels module are lazy, so nothing is added to the UI-ready module census.

Tests: `Tests/Chat/test_console_help_links.py` (21 cases).
- Every label names a real heading of the page, using GitHub's slug rule (the em-dash case is pinned), carries no URL, and each section has at most 20 non-blank lines.
- The page's onward links also resolve.
- Each failure path carries its label.
- Negative control: renaming "The provider stopped sending" turned the heading test red.
- `Tests/Chat/test_first_reply_failure_copy.py::test_an_agent_failure_reason_that_ends_a_sentence_gets_no_second_period` is parametrized: the bare stall reason (ends with a period) fails with the `rstrip('.')` guard removed, which the earlier single case did not. Three exact-copy pins in `Tests/Chat/test_console_chat_controller.py` (stuck without summary, loop-guard lead-in, budget prefix) include the label.

Files: `Chat/console_help_links.py` (new), `Chat/provider_failures.py`, `Chat/console_context_budget_copy.py`, `Chat/console_chat_controller.py`, `Chat/console_tool_inventory.py`, `Docs/User_Guide/console/when-a-send-fails.md` (new), `Docs/User_Guide/index.md`, `Docs/User_Guide/console/chat-basics.md`, and the three test files.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
