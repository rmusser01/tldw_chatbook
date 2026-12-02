---
id: TASK-44494
title: Let Chatbook export use its private temporary fallback when the configured
  profile path cannot be resolved
status: Done
created_date: 2026-12-02 18:10
priority: medium
references:
- tldw_chatbook/Chatbooks/chatbook_creator.py
- tldw_chatbook/Chatbooks/local_chatbook_service.py
updated_date: 2026-12-02 19:51
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding LX-02 on b2ecb269f0b01355e40ff65c99afedf8fa561491.

The configured profile data directory cannot be resolved while starting local Chatbook export, with ordinary system temporary storage still available. Export raises the path error before creating a temporary working directory, although the constructor explicitly provides a safe alternative for this condition.

Reached through The Library local export service constructs ChatbookCreator at local_chatbook_service.py:1011. Its content_call source selector resolves get_user_data_dir before the constructor’s fallback is entered.. Affected code is _content_sources; ChatbookCreator.__init__; LocalChatbookService.create_chatbook.

Evidence (measured). library-chatbook-temp-result.json: the public constructor created its private working directory under a valid scratch profile root. Making only the selected root resolver raise OSError yielded the same OSError and zero tempfile.mkdtemp calls. The repository’s existing test_the_temp_dir_fallback_survives_a_symlinked_system_temp_root also fails before its fallback assertions with the same configured path error; this probe uses no symlinks.

Smallest improvement. Resolve and admit the actual working-directory choice at one boundary before the export starts. Preserve backup/recovery ownership and refusal rules for both the configured path and a validated private temporary fallback.

Related work. Searched open/completed/archive tasks by ChatbookCreator, configured temp dir unavailable, symlinked system temp root, private temporary fallback, content_call and _content_sources. TASK-34000.19 logs unrelated prior reds and concerns keyword round trips. No task addresses the constructor source selector preventing its fallback.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 When ordinary configuration path resolution fails while private temporary storage is available, the public creator or Library export can proceed with an admitted private temporary directory.
- [x] #2 A valid profile still uses its configured directory. A backup/recovery refusal and an unavailable or unsafe temporary target remain failures. The existing fallback regression test passes.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no. ADR path: backlog/decisions/011-chatbook-workbench-ui-system.md. Resolve the actual temporary directory before content admission, preserving gate refusal and private-directory validation. Test the public constructor with configuration errors and regular operation.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The creator acquires the producer admission before resolving temporary storage, then acquires leases for its actual directory. The 38 focused tests include private system fallback through a symlinked root, failed configured path, valid profile, explicit recovery refusal and an unsafe fallback.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
