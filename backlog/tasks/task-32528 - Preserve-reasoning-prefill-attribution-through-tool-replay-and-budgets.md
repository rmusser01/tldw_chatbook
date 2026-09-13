---
id: TASK-32528
title: Preserve reasoning prefill attribution through tool replay and budgets
status: Done
assignee:
  - '@codex'
created_date: '2026-09-13 03:21'
updated_date: '2026-09-13 22:59'
labels: []
dependencies:
  - TASK-32521
  - TASK-32525
  - TASK-32526
  - TASK-32527
documentation:
  - Docs/superpowers/specs/2026-09-12-console-native-reasoning-prefill-design.md
  - Docs/superpowers/plans/2026-09-12-console-native-reasoning-prefill.md
  - backlog/decisions/159-console-native-reasoning-prefill.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Keep authored seeds distinct from generated reasoning while preserving exact provider-required history and input accounting.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Only the primary first model call injects the seed; later tool rounds replay the completed owner record with no extra injection and no child inheritance.
- [x] #2 Exact adapter echo contracts produce generated-only display thinking; required continuation preserves replay bytes and optional suffix-only replay fails or omits according to policy.
- [x] #3 Preview, direct and agent requests budget the same projection; seed input is counted once and never manufactured as output; selected-generation ownership survives retry and persistence.
- [x] #4 Thinking-envelope v2 and persistence capability advertisements agree; v1 history remains readable and ordinary unseeded records round-trip to v1-only peers, while v2 replay-ineligible suffixes cannot be silently downgraded or partially saved.
- [x] #5 The verified llama.cpp parser may omit authored leading ASCII whitespace from its echoed prefix; only the adapter-declared echo rule removes that prefix from display, while native input and mandatory replay retain the exact original seed. Literal-echo targets never silently retry with a trimming heuristic.
- [x] #6 Local protected continuation v2 preserves the exact completed assistant/tool owner and requires fresh matching target identity; peers without explicit version support retain incompatible intent without downgrade or partial mutation.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: backlog/decisions/159-console-native-reasoning-prefill.md
Reason: implement accepted provider continuation, generated attribution and versioned exchange contracts.

1. Milestone6a: red/green generated-output projection, thinking v1/v2 serialization, actual backend/registration/committed-intent compatibility; independent spec and quality review (completed in 5deb9ecc1b).
2. Milestone6b-1: exact localV2 codec/builders, hardened native tool transport, shared required-wire/provenance/accounting map and recovery expansion; independent spec and quality review (completed in ace79f8421 after two P1 fixes).
3. Milestone6b-2: explicit primary scope and child suspension, runtime canonical-first owner markers, actual bridge/direct/controller routing and final-wire budgets. Preserve provider usage; carry only optional content-free prepared input counts when usage is absent. Preview shares pure selection without custody or serialized seed bodies.
4. Complete real cold active-owner resume under existing generation lock/token, preserving checkpoint and earlier generated thinking while replacing the live final-answer buffer. Validate backend support and exact current target before mutation. Gate actual DB writer, delegated service, selected generation, Sync source-intent and ingress before advertising continuation v2; ordinary V1 remains compatible.
5. Run targeted actual runtime/HTTP/SQLite/peer/preview controls and scoped static checks, self-review, then independent spec and quality review. Update documentation and Implementation Notes only after full Task6 completion. Task remains In Progress; production qualification belongs to Task8.

The shared plan records exact seams and root rulings. Reuse existing prepared request, protected continuation, and generation ownership; no second payload owner or persistent accepted seed snapshot. No full repository test sweep.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Console native reasoning prefill now belongs only to the first actual primary call and remains attached to the exact protected tool-history owner across later rounds, persistence, Sync and cold recovery. Generated Thinking excludes authored input and survives owner resume; children, auxiliary compaction and unowned retries cannot inherit the seed.

Implemented in three reviewed slices: thinking envelope v2 and backend negotiation (5deb9ecc1b); local continuation v2, exact projected wire/provenance and hardened tool parsing (ace79f8421); primary runtime ownership, usage accounting, actual writer/Sync gates, controller recovery and disposable Context accounting (this final Task6b2 slice). ADR required: yes; existing backlog/decisions/159-console-native-reasoning-prefill.md governs the interfaces and is updated with refinements. No additional schema migration or production support qualification was introduced.

Context reuses full first-request assembly and optional thinking policy where runtime inputs are available. Otherwise it reports accounting unavailable; automatic compaction preserves effective memory and skips estimation, while actual prepared requests retain pre-HTTP capacity admission. Explicit manual compaction refuses unavailable accounting. Detached Context snapshots omit protected bodies; durable continuation and established capture policy remain unchanged.

Validation: targeted envelope/exchange/backend, native serializer/provenance, real HTTPX bridge/AgentService/runtime with SQLite, controller next-turn/retry/cold resume, encrypted Sync old-peer/writer and privacy controls. Task6a affected run679passed with12 fixture mismatches resolved by21 amended controls; Task6b1 affected434passed with12 amended failures covered by52passing controls, then47review-fix controls passed. Task6b2 regression141passed with2 independently reproduced baseline expectations corrected in5amended controls; native bridge31passed, final preview/preflight23passed and controller/cold2passed; review fixes12passed plus6privacy/unavailability controls. These are separate scoped runs, not a distinct-test aggregate or full-suite claim. Differential Ruff, changed-range formatting, compileall and diff checks passed. Existing Requests dependency and Kokoro temporary-directory cleanup warnings remain baseline.

Independent specification and quality reviews cover each slice. Review fixes reject malformed native tool output before fallback, bind the canonical first replay owner, disallow historical owners from authorizing retries, preserve caller owner markers across controller next turns, and include optional thinking in preview accounting. Production qualification and mounted editor delivery remain their separate tasks.

Quality review additionally repaired eviction counter row-subset handling: canonicalize caller markers only in accounting copies, validate original owners, retain active replay, and forward historical groups only with retained units.14targeted eviction/HTTP controls passed after the fix; scoped quality rereview approved with no open findings.
<!-- SECTION:NOTES:END -->
