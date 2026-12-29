---
id: TASK-64211
title: A forked chat drops its Capture Off and PII choices
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-29 23:30'
updated_date: '2026-12-29 23:30'
labels:
  - console
  - privacy
  - bug
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A Console chat can have its own trace privacy choices: Capture Off and masked PII. A fork of that chat silently goes back to the global default, so it records traces the user had turned off. ADR-337 decision 11 says forks inherit these settings.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A saved fork uses the Capture and PII choices of its source chat, also after its policy is read back from the database
- [ ] #2 A temporary fork has the same choices, and keeps them when it is saved
- [ ] #3 A fork of a chat without its own choices follows the global default, and a one-time Next send choice is not copied
- [ ] #4 A choice changed while the fork is being named refuses the fork as changed
- [ ] #5 A chat whose saved choices could not be read is not forked, and the reason says what to do
- [ ] #6 The user guide says what a fork inherits
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce with real forks on a real SQLite file.
2. Carry both choices in the fork configuration, its field checks and its fingerprint.
3. Give them to the registered session, and write them in the durable fork's own transaction.
4. Update the guide and ADR-334; run the fork, capture policy and architecture tests; get a review.
<!-- SECTION:PLAN:END -->
