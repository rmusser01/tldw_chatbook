---
id: TASK-49483
title: Admit a Console turn with a response prefill on its own reasoning seed
status: Done
assignee:
  - '@claude'
created_date: '2026-12-25 18:30'
updated_date: '2026-12-25 18:30'
labels:
  - console
  - bug
dependencies:
  - TASK-43601
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A turn that carries a response prefill uses the agent only when it also carries a native reasoning seed. Dispatch reads the seed the turn froze, but admission reads the chat's live seed editor. The two can disagree:

- A next-send seed the turn itself has reserved no longer shows in the live editor. Such a turn is admitted without the agent's tools and then dispatched to the agent, and fails with "ordinary builtin catalog widened". No shipped provider accepts both prefills together, so this is latent today.
- A seed typed after a turn was queued does show in the live editor. The queued turn is admitted with the agent's tools and then sent directly, so it claims more than it can use. This happens today; the reply itself is delivered.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A turn with a response prefill and its own reasoning seed is admitted and dispatched on the agent route and completes, when the destination supports both
- [x] #2 A queued turn with a response prefill and no seed is admitted and dispatched on the direct route, whatever seed is typed after it was queued
- [x] #3 A turn resumed after a compaction hold is admitted on the route of the seed it reserved
- [x] #4 Context previews still follow the live seed editor
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Add one failing test per route: manual send, queued send, resumed send
2. Give the admission check the turn that owns the seed (custody request, or the resumed preparation's context) and read the live editor only for previews
3. Run the prefill, ordinary-tree and turn-context suites, the size ratchet and preflight
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Admission now decides the route from the turn's own frozen seed, as dispatch already did.

- `_agent_dispatch_is_eligible` takes a `seed_owner`: the turn's custody request, or the held preparation's context when a turn is resumed. With a frozen configuration it never reads the live seed editor; a turn with no seed owner has no seed.
- Callers that pass neither a context nor a configuration (previews and pre-capture reads) still read the live editor, so previews are unchanged (`test_native_context_prepares_exact_input_without_serializing_seed`).
- The two early-return guards were merged, which keeps `console_chat_controller.py` at its pinned 28,980 lines.

Tests, each failing on the unfixed controller: the manual send in `Tests/integration/test_reasoning_prefill_admission.py` reproduces the failed reply (admitted direct, dispatched agent), the queued send there covers the reverse, and `Tests/Chat/test_console_native_prefill_compaction.py` covers a turn resumed after a compaction hold. All three compare the admitted route with the dispatched one through `record_routes` in `Tests/Chat/test_reasoning_prefill_bridge.py`. The manual case qualifies both prefills in the test, because no shipped provider does.

Verified on 2026-12-25 on top of PR #4463 (af27f5a8d1): the reasoning-prefill, turn-context, received-custody and size-ratchet suites pass, and preflight passes. `test_console_ordinary_tree.py` has two failures (`test_late_subagent_stop_retains_original_tree_until_physical_return`, a timeout, and `test_rag_only_no_index_native_library_provider_binds_and_guards_mutation`) that are identical without this change. In the running app, plain and pinned-prefill sends to a local fake model behave the same with and without it.
<!-- SECTION:NOTES:END -->
