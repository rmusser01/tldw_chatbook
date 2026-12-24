---
id: TASK-38934
title: Consult a configured advisor model without switching the primary chat
status: Done
assignee:
  - '@codex'
created_date: '2026-11-05T16:08:00Z'
updated_date: '2026-12-23T03:00:00Z'
labels:
  - agents
  - console
  - model-routing
  - side-chat
dependencies:
  - TASK-38932
references:
  - https://uxplanet.org/anthropic-just-shipped-claude-2-0-bbb46a9c1383
  - TASK-35582
  - TASK-32477
  - TASK-38932
documentation:
  - tldw_chatbook/Chat/console_side_chat.py
  - Docs/Architecture/agent-runtime.md
  - Docs/Architecture/llm-providers.md
  - backlog/decisions/344-agent-provider-routing.md
  - backlog/decisions/281-primary-agent-multi-model-code-review.md
  - backlog/decisions/068-console-text-selection-and-annotations.md
  - Docs/Architecture/chat-pipeline.md
  - Docs/User_Guide/console/text-selection-and-feedback.md
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Let users obtain focused strategic advice from a chosen second model while their primary model remains responsible for the ongoing task. Make the consultation's scope, destination, and resource use visible so its value can be assessed.

The advisor is the existing side chat, not a separate surface. `[console] sidechat_model` already sends a side chat to a configured provider/model without switching the primary chat, with no tools and nothing persisted (`Chat/console_side_chat.py`, `_build_selection`). This task extends that service with a per-consultation choice among configured provider/models or presets (today only the one config key exists) and with the response's provider/model and accounting. Its context is TASK-38932's bounded parent snapshot; it builds no second context path.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Users can explicitly request one advisory consultation using an existing configured provider/model or preset; the primary chat's selected provider/model remains unchanged.
- [x] #2 The consultation includes the user question and TASK-38932's bounded, inspectable parent-conversation snapshot, subject to ordinary provider-disclosure, routing, permission, and budget gates.
- [x] #3 The advisor returns guidance without tools, file effects, recursive consultation, automatic task execution, or implied approval of its recommendations.
- [x] #4 The response identifies its actual provider/model, source consultation, available token/cost accounting, and any unknown pricing; unavailable destinations are not silently substituted.
- [x] #5 Cancellation, provider failure, timeout, and exhausted capacity leave an explicit outcome without duplicate dispatch or loss of the primary conversation.
- [x] #6 Automated checks against a scripted loopback provider (127.0.0.1; no real or paid provider) demonstrate a primary/advisor exchange that leaves the primary selection unchanged, resource accounting including unknown pricing, context limits, and rejection of unauthorized destinations.
- [x] #7 The owner runs one live consultation against a real configured provider and records the provider/model, the accounting shown, and the outcome in the Implementation Notes.
<!-- AC:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [x] #1 Implementation planning records ADR required: yes/no, ADR path, and reason; any required new or amended ADR is accepted and linked before implementation begins.
- [x] #2 Automated tests (unit + integration) cover any new logic, the linter and formatter pass, and `./scripts/preflight.sh` passes, per CLAUDE.md's Definition of Done.
- [x] #3 Relevant user guidance and living Architecture documentation describe the delivered behavior and its limits.
<!-- DOD:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: backlog/decisions/068-console-text-selection-and-annotations.md (amendment, with ADR-344 for configured identity and ADR-281 for the separate agent review flow)
Reason: A one-off advisor destination needs a disclosure and accounting contract within the existing side question.
1. Offer configured provider/model pairs for an explicit consultation. Bind the selection and preview to the current side question and its authorized, capacity-limited snapshot.
2. Reuse the gateway for a single tool-free consultation and show its resolved identity, usage, estimated charge or unknown price. Preserve primary chat state and existing side-chat defaults.
3. Test selection, dispatch, failure and cancellation in the real modal and exercise the provider boundary on loopback. Update user and architecture docs, run focused checks and preflight. Leave live provider qualification for the owner (AC #7).
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Implemented the one-off advisor in Side Chat under the amendment to [ADR-068](../decisions/068-console-text-selection-and-annotations.md). The composer supplies the current configured model list. ConsoleSideChatModal reviews the question, selection and allowed history. ConsoleSideChatService checks the exact model, workspace, originating chat and endpoint, then uses the prepared, tool-free request. The console_side_chat_advisor helper reports this consultation’s usage and estimated USD cost, including unavailable or unknown values. The normal side-chat setting and primary selection stay unchanged.

A 127.0.0.1 test found that a named endpoint ignoring the stream flag triggered a second generation for one confirmation. Advisor fallback now stops before that dispatch and Retry offers a fresh review without streaming. Tests cover the wire payload, known and unknown prices, capacity, removed models, changed destinations, timeout, partial usage on Stop, and retention while the primary reply streams. Updated the user guide, chat pipeline and testing lessons.

Verification used 72 focused tests and a separate 10-test modal run (one overlapping case), Ruff check and format, git diff --check, and ./scripts/preflight.sh. All passed. No real or paid provider was used for automated verification.

Owner live check (AC #7, 2026-12-22, on this branch rebased onto dev `106ae994d5`, separate test profile): the primary chat ran `deepseek-v4-flash`; the owner reviewed and sent one consultation to `deepseek-v4-pro` at `https://api.deepseek.com`. The modal showed `Advisor #1 · deepseek·deepseek-v4-pro · 122 input · 256 output tokens · estimated $0.000276` and `Complete.`, which matches the catalog prices (0.435 / 0.87 USD per million). The answer covered the question asked ("how to carmelize onions") but also re-answered the earlier main-chat question.

That second answer exposed a TASK-38932 defect: `capture_side_chat_snapshot` dropped every row with a `terminal_receipt_id`, a marker the store puts on each saved reply that completes or fails. Side Chat therefore sent the parent's questions without its answers, for ordinary side questions as well as advisors. The snapshot now ignores the receipt and leaves out failed replies by status and, after a reload, by generation state, reusing the main history's `assistant_state_allows_provider_history`. A reply that is still streaming stays included. It also skips the empty-voice placeholder. `test_saved_replies_reach_the_snapshot_but_failed_rows_do_not` builds its rows through the real store and reloads them.

Review fixes after the 2026-12-24 rebase: the snapshot no longer opens with a reply whose question was cut off or filtered out, because strict providers reject that order (task-427); if the only reply in reach is longer than the character limit, no history is sent and the modal says history was omitted. An advisor answer cut off by an unreadable response, or by any unexpected failure, keeps its partial text and its usage receipt. The guide now says that a provider's own retry setting can resend a failed request.
<!-- SECTION:NOTES:END -->
