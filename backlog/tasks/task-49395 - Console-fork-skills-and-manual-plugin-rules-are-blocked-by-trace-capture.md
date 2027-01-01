---
id: TASK-49395
title: 'Console: fork skills and manual plugin rules are blocked by trace capture'
status: Done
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
- [x] #1 With capture on, an ordinary send that names a fork skill is answered and captured, for the user's own skills and for plugin skills, except in the cases TASK-49610 lists (replays of such a message, one sent with a prompt mix-in and an `AGENTS.md`, and a few narrow ones)
- [x] #2 The same holds for a manual plugin rule, with and without text after it
- [x] #3 The next message in the same chat is answered and captured too, with the same exceptions
- [x] #4 Whether a plugin command can be sent from the composer is established, and it is answered and captured if so
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce in the harness: own and plugin fork skills, manual rules with and without text, plugin commands; two rounds with a plain message between, both lanes.
2. Keep the user row's ids where `_substitute_skills` and `_legacy_native_substitution` rebuild it.
3. Establish in the real app whether `/plugin:command` can be sent from the composer.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The row that a fork skill, a manual rule or a plugin command rebuilds now keeps the ids that tie it to its saved message. A manual rule with text after it is joined to that text, as an always-on rule is (TASK-49394).

**Fork skills after earlier messages.** Without an `AGENTS.md`, and in the direct lane with one, keeping the ids was enough. In an agent chat with an `AGENTS.md`, or where a prompt hook adds context, the request leaves the history out and carries a second new row, which ADR-337 did not admit. The owner approved two rules (ADR-337, 2026-12-25 and 2026-12-26): the step that runs the fork skill declares it, and the planner and the dispatch binding accept exactly that turn; and the message after a captured fork, or after any recorded message that was sent without the earlier chat, may record a chat of more than 256 rows again. TASK-49610 holds what is still refused: replays of a fork-skill message, one sent with a prompt mix-in and an `AGENTS.md`, and a few narrow cases. Criteria 1 and 3 name that list as their exception.

**Speed.** Measuring that long recording showed that two ownership lookups (`_REMOVED_ROWS_SQL`, `_EARNED_ROWS_SQL`) scanned every trace event for each row, in any long chat with an `AGENTS.md`. The tables have no statistics, so SQLite chose that order; `CROSS JOIN` now fixes it. At about 2,000 rows an ordinary message went from 3.7 s to 1.25 s of CPU. The message after a fork takes about 0.6 s longer than an ordinary one, once.

**Criterion 4.** A plugin command can be sent from the composer, checked in the real app on 2026-12-25. The first Enter shows "Unknown command /alias:id ..." and a second Enter sends it. The command and the two messages after it were answered; the harness tests check the captured calls. A command that declares no arguments refuses any text after its name, as designed. `$alias:command:id {}` is sent at the first Enter (by reading).

A manual rule was also checked in the real app: two rule messages and a plain one, all answered. In a chat with no project folder it also shows a wrong "@-references: REFUSED" notice, which is older than this change and does not stop the message (TASK-49620). The wrong hint for a plugin command is TASK-49621.
<!-- SECTION:NOTES:END -->
