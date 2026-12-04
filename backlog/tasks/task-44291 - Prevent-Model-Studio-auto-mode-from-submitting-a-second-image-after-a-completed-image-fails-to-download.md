---
id: TASK-44291
title: Prevent Model Studio auto mode from submitting a second image after a completed
  image fails to download
status: Done
created_date: 2026-12-02 17:23
priority: high
references:
- tldw_chatbook/Image_Generation/adapters/modelstudio_image_adapter.py
- tldw_chatbook/Image_Generation/worker.py
- tldw_chatbook/Chat/console_generate_image.py
updated_date: 2026-12-02 19:51
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding MED-02 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Use default auto mode with no reference image. The synchronous submission succeeds and returns an image URL, then retrieving that URL raises an ImageGenerationError. One requested image creates two provider jobs. A transient result-retrieval problem can consume additional credits and replace the originally generated output.

Reached through Console /generate-image → run_generation_batch → Image_Generation.worker.run_generation → registered ModelStudioImageAdapter.generate. The image demo uses the same worker.. Affected code is ModelStudioImageAdapter.generate, _generate_sync, _extract_image_content, _generate_async.

Evidence (measured). mediaextras-image-result.json: real request builder, validator, adapter and image decoder with a recording HTTP seam observed POST multimodal-generation/generation, download of already-generated.png, POST text2image/image-synthesis, and GET for second-generation. The second response returned a valid 77-byte PNG. Provider billing was not exercised.

Smallest improvement. Limit the sync-to-async fallback to an explicit pre-acceptance incompatibility. Retry or report retrieval of the original generation after acceptance without resubmitting the prompt.

Related work. Searched current and archived tasks by Model Studio/ModelStudio, auto/sync/async, generation retry, failure/fallback and double/duplicate submit or billing. TASK-497 added backend happy path/optional live controls; TASK-498 concerns output host policy. Neither specifies preventing resubmission of an accepted generation.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A successful sync response followed by a download failure issues exactly one generation POST and reports or retries the original output.
- [x] #2 An explicit provider response declining an unsupported sync request can still select async when safe, with separate tests for ambiguous submission and output-retrieval failures.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no. ADR path: N/A. Limit auto fallback to an explicit pre-acceptance provider refusal and verify ambiguous acceptance and output retrieval do not resubmit.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
An accepted synchronous result and ambiguous submission errors retain their original request. Only an explicit HTTP 405 decline allows one async submission in auto mode. Verified offline HTTP controls for accepted-output download failures, ambiguous timeout and rejection.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
