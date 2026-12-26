---
id: TASK-46173
title: Lab execution and continuity
status: In Progress
assignee: [Codex]
created_date: '2026-12-11'
labels: [lab, ux]
dependencies: []
---
## Description

Lab execution and continuity for the Lab review in Docs/Reviews/2026-12-11-lab-ux-review.md.

## Acceptance Criteria

- [x] L01 satisfies section 14 and the corresponding interaction and lifecycle recommendations in sections 16–18 within this scope.
- [x] L02 satisfies section 14 and the corresponding interaction and lifecycle recommendations in sections 16–18 within this scope.
- [x] L03 satisfies section 14 and the corresponding interaction and lifecycle recommendations in sections 16–18 within this scope.
- [x] L04 satisfies section 14 and the corresponding interaction and lifecycle recommendations in sections 16–18 within this scope.
- [x] L05 satisfies section 14 and the corresponding interaction and lifecycle recommendations in sections 16–18 within this scope.
- [x] L06 satisfies section 14 and the corresponding interaction and lifecycle recommendations in sections 16–18 within this scope.
- [x] L07 satisfies section 14 and the corresponding interaction and lifecycle recommendations in sections 16–18 within this scope.
- [x] L08 satisfies section 14 and the corresponding interaction and lifecycle recommendations in sections 16–18 within this scope.
- [x] L09 satisfies section 14 and the corresponding interaction and lifecycle recommendations in sections 16–18 within this scope.
- [x] L10 satisfies section 14 and the corresponding interaction and lifecycle recommendations in sections 16–18 within this scope.
- [x] Targeted automated checks and independent agent validation recorded.

## Implementation Plan

ADR required: yes
ADR path: backlog/decisions/403-lab-execution-and-continuity.md
Reason: Cross-screen navigation, execution identity and data lifetime.

1. Trace the relevant screens and service ownership against the review.
2. Implement lab execution and continuity with the existing workbench patterns and explicit execution state.
3. Exercise the section 19 scenarios with synthetic data, document results, review independently and correct regressions.

## Implementation Notes

Applied [ADR-403](../decisions/403-lab-execution-and-continuity.md) across the Lab workbench, Models, Speech, Dictation and Evals. See the [validation record](../../Docs/Reviews/2026-12-11-lab-ux-validation.md) and [Lab guide](../../Docs/User_Guide/lab.md). The three specialist agents cross-reviewed the implementation. Automated checks used isolated profiles, synthetic fixtures, local SQLite, and no paid calls. No full sweep or participant study was performed. The Backlog CLI was unavailable. Status remains In Progress pending repository completion requirements.

Take-over pass, 2026-12-22: rebased without conflicts onto dev 3386f816d3, reviewed again, and the findings fixed. Details are in the four subtasks. Checked in the running app on a scratch profile. Not checked: a real microphone, paid providers, model downloads, or a real llama.cpp server.

CI follow-up, 2026-12-23: the first push of this pass still failed two PR checks. The new Lab rules put the startup stylesheets 622 bytes over their limit (ADR-097), so unused Speech rules were removed and identical blocks merged; the limit is unchanged and startup CSS is now 607,751 of 608,090 bytes. At 80×24, choosing a GGUF model source in Models could open its picker below the visible area, so the page now scrolls it into view.

Fable review, 2026-12-23: a second reviewer read the whole change. Fixed: Pause now ignores the microphone (it only changed the label); a Stop that skipped nothing no longer marks a run cancelled, for word, character and skill runs; the audio.cpp sample can be undone; a Lab palette entry for the open screen no longer rebuilds it and cancels its run; entry focus waits for controls that mount late; a resize during a rebuild is kept; the replace-take question survives a refreshed view of the same take and says when the take really changed; blocked dictation gives its reason and Remote Whisper names its host; Canary no longer translates dictation; the bench preview names models and size; the sample review says when it adds a target; stale partial-result and sample buttons. A re-review then found that one failed segment left Pause and Stop dead and the microphone open; fixed. Speech that fails or runs out of time at Stop is now reported, without URLs or keys from the engine error. Kept as designed: one segment already being sent when the route changes cannot be recalled (its result is dropped), a wide but short terminal shows one pane (now tested), and Auto may use Qwen2-Audio when it is the only engine, in the same order as before.
