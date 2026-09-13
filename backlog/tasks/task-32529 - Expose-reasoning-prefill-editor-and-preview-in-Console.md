---
id: TASK-32529
title: Expose reasoning prefill editor and preview in Console
status: Done
assignee:
  - '@codex'
created_date: '2026-09-13 03:22'
updated_date: '2026-09-13 23:43'
labels: []
dependencies:
  - TASK-32521
  - TASK-32524
  - TASK-32525
  - TASK-32528
documentation:
  - Docs/superpowers/specs/2026-09-12-console-native-reasoning-prefill-design.md
  - Docs/superpowers/plans/2026-09-12-console-native-reasoning-prefill.md
  - backlog/decisions/159-console-native-reasoning-prefill.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Let Console users edit, enable, disable, and inspect both reasoning prefill lifetimes with clear compatibility and recovery.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Context and /reasoning-prefill open the same multiline editor with independent lifetimes, enable states, Save/Clear, origin checks, and recoverable dismissal.
- [x] #2 Summaries disclose effective source and reservation without seed bodies; Next Send shows exact authored text and the matching compatibility and token estimate.
- [x] #3 Blocked native combinations offer edit, disable, or model change; existing /prefill semantics and keyboard conventions remain intact; mounted navigation and token governance checks pass.
- [x] #4 Saving or clearing one section keeps the modal open, refreshes the revision, and preserves the other dirty draft; edits during asynchronous Save remain dirty and dismissal guards both sections.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no (direct implementation of accepted ADR-159).
ADR path: backlog/decisions/159-console-native-reasoning-prefill.md
Reason: Existing native-prefill lifetime, privacy, custody and provider boundaries govern this UI; no new boundary is planned.

1. Read Task32529, ADR159, approved Task7 brief, Console wiring/live-verification lessons and design language. Reuse canonical state, pin save and read-only preview seams completed through6ea58b69f0.
2. Write mounted failing tests for the real modal, independent two-draft saves, async conflicts/typing/dismissal/origin changes, and real command/Context entry.
3. Implement narrow editor contracts and combined owner revision, including next-send consumption, async pin revision translation and content-free result/summary. Compose token-based UI with Save/Clear/Disable/Reset/release and explicit dirty guard.
4. Wire /reasoning-prefill and Context through declared view hooks, preserve /prefill literal answer semantics, and provide disposable exact-body Next Send preview with honest nullable accounting and compatibility.
5. Verify mounted normal/narrow layout and focus, runtime ownership, token/bundle governance, targeted privacy/lifecycle/ordinary prefill regressions and scoped static checks. Update user guide. Independent spec then quality review; no full suite without opt-in.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Console Context and /reasoning-prefill now open the same multiline editor for independent next-send and conversation-pinned native reasoning input. Saving or clearing one section keeps the other draft, preserves edits made during asynchronous Save, and applies a combined owner revision that changes when a next-send value is consumed. Failed saves remain recoverable and cannot activate unsaved input.

The screen-owned host reuses existing pin persistence, custody and preview APIs; no unused controller/runtime hook was added. Content-free summaries show compatibility and accepted reservations independently of current drafts, including failed-owner release. Exact authored text is acquired only in the explicit Next Send payload pane, kept outside serialized snapshots/exports, and cleared on departure or stale asynchronous completion. Existing /prefill remains literal answer-prefix input. Token-based source CSS, generated bundle and Console guides are updated.

ADR required: no; direct implementation of accepted backlog/decisions/159-console-native-reasoning-prefill.md. Modified areas are canonical reasoning state, command grammar/suggestions, thin ChatScreen routing, focused Console UI host/modal, Inspector/authority rows, CSS and guides.

Verification:80targeted UI/runtime checks passed (7 documented baseline-family exclusions),110regression/token/bundle checks passed plus3amended command-inventory checks. Spec fixes passed9focused lifecycle/privacy checks plus1strengthened natural Costs-prefetch check. Existing3architecture size-ratchet failures reproduced from already-over-budget base line counts; no caps raised. DifferentialRuff, changed-range formatting, compileall and diffcheck passed. Known dependency/runtime/cleanup warnings remain. Real80x24CLI PTY verified command opening, exact typing, dirtyEscape, keyboardSave, cleanEscape/focus and exit0 with temporaryconfig/data and networkdenied; userconfig hash unchanged, no provider generation. Provider qualification remains Task32530.

Independent spec review identified and verified fixes for explicit preview body lifetime, accepted reservation visibility after edits, and missing runtime/async-save evidence. Independent quality review identified and verified nested-editor suspension/resume invalidation;4regression reds became8focused passes, with no remaining blocking findings. The minor copy-based readiness coupling and existing warning noise are recorded for final branch review.
<!-- SECTION:NOTES:END -->
