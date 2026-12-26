---
id: TASK-48853
title: Toggling a rail while an agent works holds the workspace
status: Done
created_date: 2026-12-24 23:20
assignee:
- '@claude'
labels:
- bug
- console
- agents
priority: high
references:
- tldw_chatbook/config.py
- tldw_chatbook/Agents/native_source_storage.py
- backlog/decisions/285-native-phased-agent-workflows.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Opening or closing a Console rail while an agent works makes the agent's return fail and holds the workspace until Chatbook restarts. Seen live on 2026-12-24: a sub-agent worked for 90 seconds, the Inspect rail was opened meanwhile, and its result was refused with `OriginalSourceChanged`. The next send, in another chat, was refused with "Not sent: Workspace activity is held until Chatbook restarts".

Running work pins the config it started with, and every config write counts as a change of it, including saves of what the app only remembers about its own screens.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 An agent that is working while a Console rail is opened or closed returns its result, and the next send is accepted.
- [x] #2 The same holds for the other view state a user can change meanwhile: conversation browser groups, theme, Home, Library, Lab and Watchlists panes, the Buddy, MCP hub sections, the last Kanban board, file picker history and last folders, Library search history and Logs filters.
- [x] #3 Workflow runs, raw commands and a confirmed Undo use the same rule.
- [x] #4 The rule holds for an encrypted config as well.
- [x] #5 Any other setting, another config file, and an outside edit that a view-state save brings in are still refused.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce with a test that saves rail state while a fleet child runs; pair it with a tool gate that must still refuse.
2. Give config a source identity that a view-state-only write does not move, and record the rule in ADR-285.
3. Switch the checks made during running work to it; leave the checks made while a send is prepared.
4. Test the rule, raw commands and Undo in both directions, then check it live.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
`_check_original_sources` compared `current_config_identity()`, whose generation every config write raises. A rail save during a run therefore looked like a changed source, the return was refused, and the claim stayed held.

**The rule.** `config_source_identity()` is the config path plus the generation of the last write that was not view state only. A write keeps it when every key it touches is in `_VIEW_STATE_PATHS` and the rest of the config it installs equals the config in force before. The second condition is there because a save re-reads the file: a rail save can bring in an outside edit of a tool gate or data folder, and that must still refuse. An encrypted config gets a new salted password verifier with every write, so the comparison leaves that one value out. The ruling is in ADR-285.

**Who uses it.** Ordinary tree sources, workflow phases and preparation, the MCP store selected for a turn, raw commands, confirmed Undo and the deferred first-send save. The last one matters because a rail toggled during the very first send would otherwise lose the "first send completed" flag.

**Not changed**
- Checks made while a send or a workflow phase is being prepared keep the plain generation, so a rail toggled in that short window can still fail it. By reading the code it does not hold the workspace; this was not tested.
- An outside edit that a read has already taken up raises no generation, as before. A later rail save used to turn it into a refusal and no longer does.
- Other settings, such as provider defaults and Settings values, still count as a changed source while an agent works.

**Tests.** A fleet child and a raw command each with a rail save and with a tool gate; Undo with both; the rule itself in `Tests/test_config_view_state_identity.py`. The fleet test failed before the fix. The outside-edit, raw command and Undo tests fail when their part of the fix is removed. There is no such test for the workflow preparation and MCP store switches; the workflow policy and the first-send save have one.

**Live check** (scratch profile, scripted model): two rail saves landed while a sub-agent worked. Its result returned, the turn that reports it completed, the next message in another chat was answered, and the first-send flag was saved.

**Review of PR 4406.** The first version did nothing for an encrypted config and missed the Library panes, the Buddy, the MCP hub sections, the last Kanban board and the remembered folders; an empty table also counted as a difference. All are fixed. The list is kept by hand, so a new screen that saves its layout needs a row in it. The "do not offer again" button in Meetings still counts as a setting, because the recorder reads it.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
