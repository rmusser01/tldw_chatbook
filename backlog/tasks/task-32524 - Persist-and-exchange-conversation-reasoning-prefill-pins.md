---
id: TASK-32524
title: Persist and exchange conversation reasoning prefill pins
status: Done
assignee:
  - '@codex'
created_date: '2026-09-13 03:19'
updated_date: '2026-09-13 06:13'
labels: []
dependencies:
  - TASK-32521
  - TASK-32523
documentation:
  - Docs/superpowers/specs/2026-09-12-console-native-reasoning-prefill-design.md
  - Docs/superpowers/plans/2026-09-12-console-native-reasoning-prefill.md
  - backlog/decisions/159-console-native-reasoning-prefill.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Keep enabled and disabled reasoning prefill pins with their owning conversation across supported persistence and exchange boundaries.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Pin text and enabled state round-trip through SQLite resume, promotion, lossless conversation and Chatbook exchange, and Sync v2 with content protection.
- [x] #2 Concurrent sibling metadata edits survive; stale or failed pin saves remain recoverable; malformed and unknown versions cannot silently enable sending.
- [x] #3 Next-send state never reaches disk snapshots, defaults, fork inheritance, or exports; unsupported persistent backends refuse lossy saves.
- [x] #4 Editor, import, and Sync seed validation uses the content-free boundary and rejects invalid records before mutation without exposing raw validation input.
- [x] #5 After an outbox failure, superseded unprojected pin edits coalesce against proven delivery state without retaining historical seed bodies; already-enqueued predecessors and source-version ordering remain intact.
- [x] #6 Explicit pin clears retain content-free configured provenance across restart and lossless exchange, publish null when no delivery baseline exists, and ordinary never-configured conversations bypass the new peer capability gate.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes. ADR path: backlog/decisions/159-console-native-reasoning-prefill.md. Reason: implement accepted conversation ownership and protected exchange. Use strict Task 1 codec in version-guarded SQLite repository; integrate live store, hydration, promotion and backend support refusal. Validate pins before lossless import/Chatbook writes, exclude transient state and pins from forks/defaults. Project exact committed conversation source intents into encrypted Sync records with peer capability gates, idempotent outbox receipts and conflict handling. Verify targeted SQLite, exchange, Sync and privacy cases, run scoped lint/format, review, document and commit.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Implemented version-guarded SQLite pin persistence, async owner-checked saves, promotion/resume, lossless JSON/Chatbook exchange, and encrypted Sync v2 pin records. ADR159 governs strict clear provenance, source-intent coalescing against delivery receipts/heads, peer capability advertisement, and conflict behavior; no SQL migration or seed-history retention. Transient next-send/reservation state stays outside serialized session models. Added real SQLite/encrypted exchange/privacy and write-barrier regressions. Verification: 100 focused persistence/exchange tests passed, 58 affected Sync tests passed after spec fixes, and 46 persistence/answer-prefill/fork tests passed after quality fix. New files pass Ruff lint/format; changed lines in existing files and git diff check are clean. Two legacy promotion/leaf tests reproduce against HEAD modules; fork inventory set differences are identical to HEAD. Spec and quality reviews approved after fixing received-clear provenance, actual registration advertisement, and a displaced existing answer-prefill decorator. Changes are in Chat persistence/store, conversation/Chatbook exchange, Sync producer/adapter/services/schemas, and focused tests.
<!-- SECTION:NOTES:END -->
