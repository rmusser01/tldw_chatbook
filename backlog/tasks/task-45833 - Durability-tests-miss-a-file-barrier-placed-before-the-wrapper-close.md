---
id: TASK-45833
title: Durability tests miss a file barrier placed before the wrapper close
status: To Do
assignee: []
created_date: '2026-12-10 23:37'
labels:
  - follow-up
  - backup-recovery
  - test-gap
dependencies: []
priority: low
references:
  - tldw_chatbook/Backup_Recovery/raw_participants.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-38733's review mutated `raw_participants.file` and moved the fsync barrier to before the file wrapper's last flush or close. Only the writeback test went red, and for an unrelated reason.

These tests both still passed with the mutation:
- `test_published_bytes_are_fsynced_before_the_rename`
- `test_dictionary_history_publication_flushes_its_own_bytes`

A barrier that runs before buffered bytes reach the file is therefore not caught: bytes written after the fsync can be published without being durable.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A test fails when the file barrier runs before the wrapper's buffered bytes are flushed, and passes on the current code
- [ ] #2 The test checks what was fsynced, not only that an fsync happened
<!-- AC:END -->
