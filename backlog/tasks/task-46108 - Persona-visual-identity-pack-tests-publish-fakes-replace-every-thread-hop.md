---
id: TASK-46108
title: 'Persona visual identity pack tests: publish fakes replace every thread hop'
status: To Do
assignee: []
created_date: '2026-12-10 23:00'
labels:
  - roleplay
  - tests
dependencies:
  - TASK-33910.52
references:
  - Tests/UI/test_personas_persona_visual_identity_pack.py
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`failed_publish` (dev ~511-516) and `successful_publish` (dev ~558-561) in the visual identity pack tests replace every `_drain_to_thread` call. The editor's own configure load therefore gets a publication error or result as its draft, and `_configure_persona_visual` logs repository_read_failed (personas_screen.py ~9613). They return at once, so nothing hangs. TASK-33910.52 (burn-down) moves these lines to ~599-604 and ~646-649. It also routes `blocked_publish` through to the real helper for every other call, but leaves these two as they are. On dev the file fails plain with RecoveryRequired until TASK-33910.52's bootstrap_profile marker lands. It exists on dev today; the burn-down does not fix it. Found during the B3 follow-up burn-down (Roleplay frame B3, TASK-33910.5; ledger .worktrees/.b3-fu/ledger.md).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Both fakes answer only the publish call and pass every other call to the real helper, so the configure load logs no repository_read_failed in either test
- [ ] #2 The file passes whole under -n 8 in 10 of 10 runs, with the load recorded
<!-- AC:END -->
