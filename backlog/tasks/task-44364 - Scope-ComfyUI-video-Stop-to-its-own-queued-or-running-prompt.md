---
id: TASK-44364
title: Scope ComfyUI video Stop to its own queued or running prompt
status: Done
created_date: 2026-12-02 17:32
priority: high
references:
- tldw_chatbook/Video_Generation/adapters/comfyui_video_adapter.py
- tldw_chatbook/Video_Generation/worker.py
- tldw_chatbook/UI/Console_Modules/video.py
updated_date: 2026-12-02 19:51
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding MED-06 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Stop either before ComfyUI dispatch or immediately after the server accepts this session’s prompt. A shared ComfyUI endpoint can already be executing another prompt. The adapter requests interruption of the server's current execution without identifying the Console prompt or determining whether it is queued or running. This can interrupt another user's or session's work and leave the intended queued prompt eligible to run. The pre-dispatch case even submits the already-stopped prompt first.

Reached through Console /generate-video (and Regenerate) → run_video_generation → Video_Generation.worker → ComfyUIVideoAdapter; Stop supplies the active session’s event.. Affected code is ComfyUIVideoAdapter.generate, _poll_for_output, _interrupt.

Evidence (measured). mediaextras-comfy-stop-before_worker.json and -after_submit.json: separate real worker/adapter runs, packaged graph, recorded provider endpoints. Both logged GET /object_info, POST /prompt returning our-queued-prompt, then POST /interrupt with no body. No request checked queue ownership, removed the returned ID or named that ID in cancellation. The adapter explicitly describes this as interrupting the current execution. Actual effects on a shared live queue were not tested.

Smallest improvement. Honor already-set Stop before ComfyUI work is submitted. For accepted prompts, use the verified server API to remove this prompt from the pending queue or stop it as the executing prompt. When ownership cannot be established, stop locally and report that the job may continue.

Related work. Searched active and archived tasks for ComfyUI interrupt, global/unscoped interrupt, queued prompt, ownership, wrong job, pre-submit and concurrent jobs. Completed TASK-3401.6 implemented generic interrupt; TASK-3401.14 verified a single running prompt. TASK-33621.50.3 is scoped specifically to MiniMax pre-submit. None covers stopping a queued ComfyUI job alongside another execution.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Pre-dispatch Stop produces no provider requests. Stopping a queued B while A runs removes B and leaves A running in a controlled two-job exercise.
- [x] #2 Stopping the owned running prompt only affects that prompt, and an unconfirmed cancellation is reported accurately. Test the provider contract for supported ComfyUI versions.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no. ADR path: backlog/decisions/044-ephemeral-generated-video-storage-playback-and-streaming.md. Use the upstream job-specific cancellation endpoint and report the confirmed result or uncertainty. Test two jobs, early Stop, and legacy unsupported endpoints.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Stop addresses the exact ComfyUI prompt ID using the provider job cancellation endpoint. Pre-dispatch, concurrent queued/running jobs, an unknown job and a legacy unavailable endpoint all have focused tests. An unconfirmed stop explains the prompt may still run.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
