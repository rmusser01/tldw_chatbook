---
id: TASK-46102
title: 'Roleplay shared visual identity browser''s first preview can stay on Loading'
status: To Do
assignee: []
created_date: '2026-12-10 23:00'
labels:
  - roleplay
  - bug
dependencies:
  - TASK-33910.52
references:
  - tldw_chatbook/UI/Screens/personas_screen.py
  - tldw_chatbook/Widgets/Persona_Widgets/personas_visual_identity_pack_widget.py
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
When the persona editor loads a shared visual identity, `_configure_persona_shared_visual_identity` (personas_screen.py ~9145) mounts the browser, whose `on_mount` selects the first asset and posts a preview request at once. The load sets `_persona_shared_visual_identity_authority` (~9228) only after three more off-thread re-reads, and the screen's handler `_handle_visual_identity_preview_requested` (~11702-11724) drops a request while the author snapshot is None. The first preview can then stay on "Loading…" until the user picks another asset. This was reproduced in a Pilot test with an injected 1 s delay in the post-mount get_active_actor_pack re-read (TASK-33910.52's evidence, .worktrees/.b3-fu/d3/forcing-dropped-preview.log); it has not been seen in the live app yet. It exists on dev today; the burn-down does not fix it. The forcing test belongs in the visual identity pack test file, which needs TASK-33910.52's bootstrap_profile marker and bounded editor-open wait to run. Found during the B3 follow-up burn-down (Roleplay frame B3, TASK-33910.5; ledger .worktrees/.b3-fu/ledger.md).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A preview request that arrives before the author snapshot is set is answered once the snapshot lands, so the first preview never stays on Loading; a forcing test that delays the load's re-read pins it, with a named mutation
- [ ] #2 A preview request for an asset the user has since left is still dropped (no stale paint), pinned by a test
<!-- AC:END -->
