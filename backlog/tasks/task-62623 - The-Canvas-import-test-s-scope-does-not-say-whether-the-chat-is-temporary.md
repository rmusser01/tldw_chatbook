---
id: TASK-62623
title: 'The Canvas import test''s scope does not say whether the chat is temporary'
status: To Do
assignee: []
created_date: '2026-12-30 08:45'
labels:
  - backup-recovery
  - dev-red
dependencies: []
references:
  - TASK-46190
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found on 2026-12-30 by running every backup test file that no workflow names (table: `backlog/docs/backup-tests-without-a-job-2026-12-30.md`, dev 0dd8cc6063).

**Side: the test.**

**Evidence.** `Tests/Backup_Recovery/test_canvas_view_binding_lifetime.py::test_pending_canvas_import_survives_only_same_view_store_observation[same]` and `[successor]` fail with `RuntimeError: canvas_scope_unavailable`, also alone.

**Cause.** Since 40dc6c053a ([PR 3345](https://github.com/rmusser01/tldw_chatbook/pull/3345), on dev since 2026-12-24) a `CanvasScope` says whether its chat is temporary (`ephemeral`), and `_is_temporary` in `Canvas/native_authority.py` refuses a scope that leaves it open. The test creates a temporary chat, but builds its scope without that field.

**Proof.** With `ephemeral=True` in the test's scope, both cases pass.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Both cases pass on dev
- [ ] #2 The scope in the test says that the chat is temporary
<!-- AC:END -->
