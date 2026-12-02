---
id: TASK-44197
title: Reject invalid minute offsets in portable profile timestamps
status: Done
created_date: 2026-12-02 17:05
priority: low
references:
- packages/tldw_profile_core/src/tldw_profile_core/canonical.py
- packages/tldw_profile_core/src/tldw_profile_core/models.py
- packages/tldw_profile_core/src/tldw_profile_core/v2_contract.py
- tldw_chatbook/Personal_Context/native_codec.py
updated_date: 2026-12-02 19:21
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding NTS-06 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Decode a profile manifest timestamp containing offset minutes from 60 through 99, such as 2026-08-29T12:00:00+00:60. Profile validation accepts malformed offset text and silently assigns a different canonical time. A peer validating the specified offset grammar can reject the same portable record.

Reached through Shared ProfileManifest model and Chatbook native profile decoding → PortableDatetime validator → parse_portable_datetime. Affected code is parse_portable_datetime (canonical.py:42), PORTABLE_DATETIME_PATTERN (canonical.py:16), decode_native_profile (native_codec.py:228).

Evidence (measured). notes-time-probe.log and notes-time-native.log exercised the shared manifest and the actual native profile decoder with a standard V1 fixture. +00:60 normalized to 11:00Z and +01:99 to 09:21Z, while valid +00:59 produced 11:01Z for local noon. The local JSON Schema format checker also accepted the malformed examples. No peer implementation was tested.

Smallest improvement. Constrain offset-minute components to 00–59 before calling datetime.fromisoformat, and keep the exported wire schema and shared runtime validation aligned.

Related work. Searched portable datetime, parse_portable_datetime, RFC3339 offset, offset minute and literal +00:60 across current/historical tasks and drafts. Done TASK-26832 established the shared profile contract and fixtures but does not cover invalid minute components.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The package model and native codec reject minute values 60 and 99 for both offset signs.
- [x] #2 Boundary offsets and existing valid timezone normalization and canonical hashing fixtures continue to pass.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: backlog/decisions/192-personal-context-v2-canonical-data-contract.md
Reason: enforce the existing portable timestamp grammar before Python normalizes inputs.
1. Reproduce invalid positive and negative offset minutes at shared, wire schema and native boundaries.
2. Constrain the shared wire grammar, regenerate the versioned schemas and compare fixtures.
3. Verify valid boundary timestamps and the canonical hash fixtures.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The shared portable timestamp grammar now limits timezone offset hours to 00–23 and minutes to 00–59 before datetime.fromisoformat normalizes its value. Regenerated the V2 schema and its distribution copy. V1 uses the shared parser through its required semantic vocabulary and retains its structural conformance fixtures. Both signs of minutes 60/99 fail through the shared manifest, Chatbook native decoding and both versioned contracts. Both signs of 00:59 preserve UTC conversion. 540 focused profile/core/native tests and 33 V2 package/distribution tests passed, including canonical digest fixtures and offline wheel checks. Ruff and git diff --check passed. Documented the boundaries in Docs/Architecture/personal-context.md. Existing ADR-192 applies.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
