---
id: TASK-50461
title: 'Console: plugin material and bundled files miss a message that has an image'
status: To Do
assignee: []
created_date: '2026-12-26 18:30'
labels:
  - console
  - plugins
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A message with an image has multipart content, and three steps look only for plain text. A manual plugin rule or command typed with an image is ignored, and `@plugin:rule` goes to the model as literal text (`_legacy_native_substitution`). A skill's bundled files and the diff-feedback block are attached to an earlier user message instead of the current one (`_append_to_last_user_message`, which skips multipart content on purpose).
Found by reading in the review of PR 4485; not reproduced yet, and older than that change.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A manual plugin rule and a plugin command sent with an image have the same effect as without one
- [ ] #2 A skill's bundled files and diff feedback go with the current message when it has an image
- [ ] #3 No image is dropped or duplicated
<!-- AC:END -->
