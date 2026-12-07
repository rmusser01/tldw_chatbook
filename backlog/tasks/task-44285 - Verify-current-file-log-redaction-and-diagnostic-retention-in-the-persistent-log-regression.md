---
id: TASK-44285
title: Verify current file-log redaction and diagnostic retention in the persistent-log
  regression
status: Done
created_date: 2026-12-02 17:21
priority: low
references:
- Tests/test_persistent_log_is_not_empty.py
- tldw_chatbook/Logging_Config.py
assignee:
- '@codex'
updated_date: 2026-12-02 19:54
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding QA-03 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Run the named repository test against the audited dev revision in a disposable checkout. The test reports retained ordinary diagnostic text as a policy failure, obscuring regressions in credential and PII redaction.

Reached through Persistent logging tests → installed real private file sink. Affected code is test_no_message_text_reaches_the_persistent_log and _configure_private_file_logging.

Evidence (measured). The targeted guard wrote a synthetic message and expected its entire arbitrary sentinel to disappear. Completed TASK-32047 explicitly preserves ordinary text and the implementation removes the legacy metadata-only filter.

Smallest improvement. Retarget the real sink assertion to separate an allowed diagnostic from an actual secret/PII-shaped value.

Related work. TASK-32047 established the current retention policy. TASK-1330 concerns startup ordering. Neither addresses the outdated assertion.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A normal diagnostic appears in the nonempty file while a synthetic credential or PII value is redacted.
- [x] #2 The test would fail if redaction is bypassed or the sink drops all diagnostics.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Check that real file logging persists safe diagnostics and redacts a controlled sensitive value. Verify both assertions with control mutations.

ADR required: no
ADR path: N/A
Reason: Repair regression fixtures while preserving production behavior and the existing ownership contracts.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
An admitted private file sink preserves a harmless diagnostic and redacts a synthetic email. Dropping the body and bypassing redaction each failed their respective assertions.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
