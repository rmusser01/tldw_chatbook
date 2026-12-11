---
id: TASK-38932
title: Answer side questions using bounded parent conversation context
status: Done
created_date: 2026-11-05 16:08
updated_date: 2026-12-11 02:03
labels:
- console
- side-chat
priority: high
references:
- https://uxplanet.org/anthropic-just-shipped-claude-2-0-bbb46a9c1383
- TASK-17167
documentation:
- Docs/superpowers/specs/2026-08-14-console-selection-annotations-design.md
- Docs/User_Guide/console/text-selection-and-feedback.md
- tldw_chatbook/Chat/console_side_chat.py
- backlog/decisions/068-console-text-selection-and-annotations.md
assignee:
- '@codex'
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Let users ask a contextual question about ongoing work without selecting and copying all of its surrounding conversation or redirecting the primary task. Preserve the existing ephemeral side-chat experience while making its available context explicit.

Today the side chat (`Chat/console_side_chat.py`, `ConsoleSideChatService`) sends a fixed system prompt plus one user message: the user's prompt (the rendered More Details template or a typed question) followed by the selected transcript text, to the `[console] sidechat_model` destination when set (else the session's provider/model), with no tools and nothing persisted. This task adds the bounded parent-conversation snapshot; the destination rules and the no-tools, no-persistence posture stay as they are.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Users can open a side question from the composer without a selection or from the existing transcript-selection actions.
- [x] #2 The side question uses a bounded snapshot of the authorized parent conversation captured for that side chat; omitted or truncated context is disclosed.
- [x] #3 Context preparation respects the selected side-chat model's capacity, provider-destination disclosure rules, workspace scope, and existing instruction visibility restrictions.
- [x] #4 Side-chat questions and replies do not enter parent history, change its draft, interrupt its run, execute tools, or update Personal Context.
- [x] #5 Stop, retry, dismissal, and parent navigation retain exact side-chat ownership; late responses cannot attach to another conversation.
- [x] #6 Targeted service and mounted checks cover both entry points, continued primary streaming, oversized context, provider failures, and parent-context changes.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: backlog/decisions/068-console-text-selection-and-annotations.md (accepted amendment)
Reason: Bound parent context disclosure.
Freeze the active transcript at opening, enforce destination and capacity, add a composer action and test independent streaming.
PR #4071 follow-up. Repair the first-use test to open the current side-question handler with a real Console store. Keep the side-chat styling within the startup CSS limits under ADR-097 and ADR-068. Re-run the focused guardrails and mounted side-chat checks before updating the PR.
PR #4071 provider-destination review follow-up. Bind existing ADR-068 parent-history disclosure to the exact resolved provider identity and endpoint. Cover a changed path on the same origin and a registered provider whose display name differs from its selected provider. Treat unverified destinations conservatively.
Recheck the same side-question owner before a physical non-streaming fallback. Verify both gateway fallback paths with a cancelled or changed origin.
<!-- SECTION:PLAN:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [x] #1 Implementation planning records ADR required: yes/no, ADR path, and reason; any required new or amended ADR is accepted and linked before implementation begins.
- [x] #2 Automated tests (unit + integration) cover any new logic, the linter and formatter pass, and `./scripts/preflight.sh` passes, per CLAUDE.md's Definition of Done.
- [x] #3 Relevant user guidance and living Architecture documentation describe the delivered behavior and its limits.
<!-- DOD:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Added selection and composer side questions backed by an immutable, bounded snapshot of the active conversation branch. The gateway checks workspace, provider, effective endpoint and model input capacity before dispatch, reports omitted history, and keeps the request ephemeral. The mounted regression exercises a concurrently streaming main reply and is registered in the UI PR gate. The Console guide and chat-pipeline architecture document describe the behavior. Amended ADR-068 (backlog/decisions/068-console-text-selection-and-annotations.md). Verification: 151 targeted tests passed, including both UI entry points, the independent main stream, modal ownership and SQLite Notes. Ruff passed on the edited lines and new files. All repository preflight checks passed.
PR #4071 hosted-check follow-up. The first-use probe now opens the current handler with a real chat session and verifies that history capture and retention ownership are loaded on demand. Side Chat loads its token-backed stylesheet on first open through the existing modal CSS split. The scoped Button selector is gone from startup CSS. Startup CSS measures 608,017 bytes against the 608,090-byte limit. The 94 focused checks, narrow and wide mounted checks, both CSS guardrails, and repository preflight passed.
PR #4071 independent review follow-up. Side questions compare the live parent provider and exact endpoint path with the side request. The credential-free proof survives the live turn handoff, including registered llama.cpp and QwenCloud destinations. Both physical stream fallback paths recheck the side request owner before dispatch. The combined run passed 135 targeted tests including mounted concurrent streaming, and both module size limits, targeted Ruff, and repository preflight passed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
