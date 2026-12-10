---
id: TASK-46103
title: 'Roleplay stale-preview test cannot catch removal of the shared identity''s authority checks'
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
test_persona_preview_stale_after_resolve_does_not_paint stays green with all three authority checks in `_render_persona_shared_visual_identity_preview` removed. Its stub cache's `get_pil` returns None (test ~396 on dev), so `_build_avatar_pixels` returns None and the paint path also ends in `set_preview_unavailable`. The test does not pin "does not paint". The gap exists on dev today, but it was measured on TASK-33910.52's branch (mutation MC): on dev the file fails plain with RecoveryRequired, and TASK-33910.52 rewrites this test's assertion to record only the test's own calls. TASK-33910.52 (burn-down) does not fix the gap, so this task builds on its version of the file. Found during the B3 follow-up burn-down (Roleplay frame B3, TASK-33910.5; ledger .worktrees/.b3-fu/ledger.md).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The test's stub cache returns a small real image, and removing the authority checks turns the test red (named mutation)
<!-- AC:END -->
