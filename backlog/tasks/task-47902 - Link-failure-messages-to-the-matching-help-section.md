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
The four failure categories now end with `Help: <url>#<section>`, pointing at a new short page, `Docs/User_Guide/console/when-a-send-fails.md`. Each section is 7-14 non-blank lines: what the message means, the fix with real control names, and a link to the full section. The page is linked from the User Guide index and from chat-basics "When a reply fails".

Existing mechanism: F1 opens the route's actions and shortcuts and has no doc anchors. The only in-app guide link is `Utils/launch_options.SECOND_MACHINE_URL`, the published guide URL anchored at a section, because the wheel ships no Docs/. The new `Chat/console_help_links.py` follows that convention. Transcript rows render Markdown with linkify on, so the bare URL is a link the transcript's LinkClicked handler opens. markdown-it drops a trailing period from the link.

Where each link is appended. Every hunk adds a link and leaves the other streams' wording alone:
- Context: `context_overflow_alert_copy` adds it to its trailing hint (one line), so all three refusal causes carry it.
- Provider stall: `describe_stream_failure` is now a thin wrapper over the unchanged classifier (renamed `_describe_stream_failure`). It appends the link only for `StreamStallError`, so the Console row, the agent error step and the trace all get it.
- Tools: `_agent_failure_visible_copy`'s RUN_STUCK branch puts the link before the wrap-up summary, so `_without_duplicated_summary` still strips the summary. This covers the loop guard, denials, empty responses and budget stops. Net controller size change is -1 line.
- Folder access: `_make_item` appends the link to the NO_ADMITTED_ROOTS and READ_ONLY_BINDING lock details (Tools inspector tooltip and tool details). It does this away from the detail strings that Stream B is rewording.

All imports of the links module are lazy, so nothing is added to the UI-ready module census.

Tests: `Tests/Chat/test_console_help_links.py` (21 cases).
- Every link resolves to a real heading in the console guide, using GitHub's slug rule (the em-dash case is pinned), and each section has at most 20 non-blank lines.
- The page's onward links also resolve.
- Each failure path carries its link.
- Negative control: renaming "The provider stopped sending" turned the anchor test red.
- `Tests/Chat/test_first_reply_failure_copy.py::test_an_agent_failure_reason_that_ends_a_sentence_gets_no_second_period` now expects the stall link before the single closing period. Three exact-copy pins in `Tests/Chat/test_console_chat_controller.py` (stuck without summary, loop-guard lead-in, budget prefix) now include the link.

Files: `Chat/console_help_links.py` (new), `Chat/provider_failures.py`, `Chat/console_context_budget_copy.py`, `Chat/console_chat_controller.py`, `Chat/console_tool_inventory.py`, `Docs/User_Guide/console/when-a-send-fails.md` (new), `Docs/User_Guide/index.md`, `Docs/User_Guide/console/chat-basics.md`, and the three test files.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
