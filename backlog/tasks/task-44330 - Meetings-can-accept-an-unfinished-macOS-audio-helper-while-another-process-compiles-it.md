---
id: TASK-44330
title: Meetings can accept an unfinished macOS audio helper while another process
  compiles it
status: Done
created_date: 2026-12-02 17:28
priority: medium
references:
- tldw_chatbook/Audio/system_audio_tap.py
- tldw_chatbook/Audio/meeting_owner.py
assignee:
- '@codex'
updated_date: 2026-12-02 19:29
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding PKG-04 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Two Meetings preparations share a user data directory with no bundled/precompiled helper. A second preparation checks the cache after the compiler has created its output and before the first compile has finished. The second preparation advertises an incomplete helper as ready and can fail to capture system audio. A compiler or parent process terminated after creating a partial output can leave subsequent preparations reusing the same path.

Reached through MeetingSessionOwner.prepare calls the platform probe. On macOS it calls ensure_helper, then publishes a native_macos TapMode containing the returned executable path.. Affected code is ensure_helper (lines 250–270), probe and MeetingSessionOwner.prepare.

Evidence (measured). With the pinned ensure_helper and its injectable compiler, the first call published 10 nonexecutable bytes and waited. A concurrent real ensure_helper returned that path with the initial bytes before the compiler was released. The completed first call then returned the same path with the final contents. The Swift source shipped in the wheel; stock timeout and missing-source tests cover different states.

Smallest improvement. Compile into a unique temporary sibling, validate the result, and publish the finished executable atomically. Discard only the calling compiler’s private output after failure.

Related work. Searched ensure_helper, _discard_partial_helper, audiotap, swiftc and concurrent/partial/interrupted publication across active, Done, archived and draft tasks. TASK-31551 describes capture and helper compilation; existing source tests cover normal failure/timeout cleanup but not publication before completion.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A second process preparing Meetings during an initial compile can receive only a completed executable or an honest unavailable/busy result.
- [x] #2 A compiler interrupted after it begins writing leaves no reusable truncated final helper.
- [x] #3 Existing bundled and already completed cache hits continue to work without compilation.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Use a private compile target in the cache filesystem and publish only on compiler success. Exercise an overlapping process, interruption, retry and both cache hit paths.

ADR required: no
ADR path: N/A
Reason: Preserve the existing helper source, build boundary and cache key while fixing atomic publication.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The cache now compiles to a per-invocation private directory on the target filesystem and publishes the completed output atomically. A separate interpreter saw no helper during the first compile, then recognized the completed cache entry. Killing a writer after its first bytes never exposed a partial cache entry. The existing bundle/cache, failure and timeout paths and targeted Meetings tests passed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
