---
id: TASK-44252
title: Keep the ZIP file extension on individual artifact-share downloads
status: Done
created_date: 2026-12-02 17:18
priority: medium
references:
- tldw_chatbook/Web_Server/artifact_share_server.py
- tldw_chatbook/Web_Server/artifact_share_manifest.py
assignee:
- '@codex'
updated_date: 2026-12-02 19:13
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding WEB-07 on 23b402e74f47f5f5377f5829dd376da8396a945c.

A shared chatbook has an ordinary user title such as Research notes, or a title ending in .txt. The downloaded ZIP uses the display title as its filename. Some recipients receive extensionless files and others receive ZIP content labeled .txt, which the OS can open in the wrong application.

Reached through Library → Artifacts → Share → recipient index → individual Download. Affected code is ArtifactShareServer._resolve_staged, handle_artifact, _file_response; stage_share.

Evidence (measured). Actual stage_share, share server HTTP responses and Chromium download events. Research notes was staged as 1-Research-notes.zip and downloaded as Research notes. Meeting notes.txt downloaded as Meeting notes.txt. Both byte streams exactly matched the source ZIP and had application/zip MIME. The combined download was correctly Reading shelf-bundle.zip. See web-share-results.json.

Smallest improvement. Derive the suggested download filename from the known archive format and a sanitized display name, adding .zip when needed. Keep the user-visible title independent.

Related work. Searched chatbook and artifact-share tasks for download filenames, extensions, suffixes, MIME and names. Existing share implementation and header-safety work govern encoding and containment, without a matching extension ticket.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Individually downloaded artifacts always receive a valid .zip suffix, including titles without an extension and titles ending in .txt.
- [x] #2 A title already ending in .zip receives one suffix; Unicode titles retain a usable Content-Disposition filename.
- [x] #3 Individual and combined downloads still have the intended contents and names in Chromium.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no. ADR path: backlog/decisions/123-artifact-share-web-export.md. Confirm individual and bundle filenames with Chromium; append the known ZIP extension at the response boundary and verify archive bytes.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The individual response sanitizes the display filename and appends the archive extension when absent. Actual Chromium downloads matched the staged bytes for extensionless, .txt and Unicode .ZIP titles. The combined ZIP retained its name and every source payload. 52 targeted cases passed with the manifest path test on its bootstrap profile.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
