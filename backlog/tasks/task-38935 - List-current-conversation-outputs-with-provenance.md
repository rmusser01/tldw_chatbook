---
id: TASK-38935
title: List current conversation outputs with provenance
status: In Progress
created_date: 2026-11-05 16:08
updated_date: 2026-12-25 18:01
labels:
- console
- artifacts
- library
priority: high
references:
- https://uxplanet.org/anthropic-just-shipped-claude-2-0-bbb46a9c1383
documentation:
- Docs/Architecture/artifacts.md
- Docs/Architecture/canvas.md
- Docs/Architecture/console-file-authority.md
- backlog/decisions/172-library-artifacts-browse-and-navigation.md
- backlog/decisions/121-local-versioned-canvas-artifacts-and-browser-sandbox.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Give users one reliable place to find deliverables created during a conversation. Preserve the distinction between temporary output, saved content, and generated files that are no longer available.

This task is the read-only list. Acting on an entry (open, revise, export, locate in Library) is separate follow-up work that builds on it.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A current-conversation Outputs section lists supported generated files, Canvas revisions, and saved notes/artifacts only when their existing owners establish a valid relationship to that conversation.
- [ ] #2 Each entry identifies its type, actual source turn/run where known, and temporary/saved/missing status; unlinked or legacy provenance is labeled unknown.
- [ ] #3 The list is read-only: it offers no open, revise, export, or locate actions, and rendering it changes no item.
- [ ] #4 Items retain their canonical storage and lifecycle owners; the feature creates no aggregate artifact database, duplicate content store, or automatic retention promise.
- [ ] #5 Entries follow exact conversation, branch/revision, workspace, and file authority; missing files, revoked bindings, and owner read failures remain explicit.
- [ ] #6 Mounted and targeted owner-integration checks cover mixed output kinds, revisions, empty/unavailable states, and session switching without stale entries.
<!-- AC:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [ ] #1 Implementation planning records ADR required: yes/no, ADR path, and reason; any required new or amended ADR is accepted and linked before implementation begins.
- [ ] #2 Automated tests (unit + integration) cover any new logic, the linter and formatter pass, and `./scripts/preflight.sh` passes, per CLAUDE.md's Definition of Done.
- [ ] #3 Relevant user guidance and living Architecture documentation describe the delivered behavior and its limits.
<!-- DOD:END -->

## Implementation Plan

Plan: Docs/superpowers/plans/2026-12-25-conversation-outputs.md
Design: Docs/superpowers/specs/2026-12-22-conversation-outputs-design.md (approved by the owner 2026-12-25)
ADR required: yes. ADR path: backlog/decisions/436-console-conversation-outputs-read-projection.md (accepted). Reason: a new read projection over six owners, and a new link recorded on save.
1. Record the conversation and saved reply on every Console save
2. Entry types and row wording
3. Read the six owners
4. The panel section
5. Guides, live run and final checks
