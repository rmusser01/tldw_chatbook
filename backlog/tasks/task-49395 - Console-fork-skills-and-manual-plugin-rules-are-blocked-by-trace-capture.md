---
id: TASK-49395
title: 'Console: fork skills and manual plugin rules are blocked by trace capture'
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-26 00:23'
labels:
  - console
  - plugins
  - trace
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
With trace capture on (the default), a message that names a skill with `context: fork`, or a manual plugin rule (`@plugin:rule`), stops at the "Trace capture blocked" card with `trace_owner_unavailable`. Measured on `dev` 03ada2ae09: the rule in the real app, the user's own fork skill in the controller harness. In both cases the user's message is rebuilt without the id that ties it to its saved message. By reading, plugin commands (`/plugin:command`) are built the same way; typed in the composer, one was answered with "Unknown command" before it got that far. A fork skill also drops the earlier messages from the request, so a second message needs checking too.
Found while working on TASK-49393.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 With capture on, a message that names a fork skill is answered and captured, for the user's own skills and for plugin skills
- [ ] #2 The same holds for a manual plugin rule, with and without text after it
- [ ] #3 The next message in the same chat is answered and captured too
- [ ] #4 Whether a plugin command can be sent from the composer is established, and it is answered and captured if so
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce in the harness: own and plugin fork skills, manual rules with and without text, plugin commands; two rounds with a plain message between, both lanes.
2. Keep the user row's ids where `_substitute_skills` and `_legacy_native_substitution` rebuild it.
3. Establish in the real app whether `/plugin:command` can be sent from the composer.
<!-- SECTION:PLAN:END -->
