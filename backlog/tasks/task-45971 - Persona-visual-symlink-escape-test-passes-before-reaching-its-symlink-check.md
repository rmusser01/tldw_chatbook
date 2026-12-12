---
id: TASK-45971
title: Persona visual symlink-escape test passes before reaching its symlink check
status: To Do
assignee: []
created_date: '2026-12-11 22:10'
labels:
  - testing
  - follow-up
  - architecture-review-2026-10-25
  - persona-visual
dependencies: []
priority: medium
references:
  - Tests/Persona_Visual/test_persona_visual_publication.py
  - tldw_chatbook/Persona_Visual/publication.py
---

## Description

Found while reviewing TASK-45926 (dev 82280a724f, 2026-12-11), by reading the code; no test was run. `test_profile_owned_publication_rejects_symlink_escape` still uses the unbound `environment` fixture and publishes a loose file inside the profile.

Since b5251e9a6e (TASK-32628), `_publication_roots` checks a source that overlaps the profile with `validate_publication_sources`. With no repository bound to the profile, that check refuses, so the `source_component` and `destination` cases end in a generic `publication_denied` before any symlink check runs. The test therefore passes whether or not publication detects a symlink escape.

TASK-45926 fixed the same pattern in the neighbouring publication tests by moving them to a profile-bound repository and an issued workspace or import review.

## Acceptance Criteria
- [ ] Each case of the test reaches the symlink check it names, with the refusal shown to come from that check and not from the source-authority check
- [ ] A negative control (the symlink check disabled) turns each case red, and the test passes again after a byte-for-byte restore
