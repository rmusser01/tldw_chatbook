---
id: TASK-32530
title: Qualify native reasoning prefill and Console recovery end to end
status: Done
assignee:
  - '@codex'
created_date: '2026-09-13 03:22'
updated_date: '2026-09-14 00:36'
labels: []
dependencies:
  - TASK-32521
  - TASK-32526
  - TASK-32527
  - TASK-32528
  - TASK-32529
documentation:
  - Docs/superpowers/specs/2026-09-12-console-native-reasoning-prefill-design.md
  - Docs/superpowers/plans/2026-09-12-console-native-reasoning-prefill.md
  - backlog/decisions/159-console-native-reasoning-prefill.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Establish release evidence for actual native continuation and the complete Console lifecycle across the supported target inventory.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Every Console provider family and API mode has an evidence-backed support classification; at least one native target is live-qualified before enabled execution ships.
- [x] #2 Advertised tool support has live multi-round evidence; wire and available rendered-boundary evidence, echo attribution, streaming and fallback outcomes identify exact tested constraints.
- [x] #3 Targeted Console lifecycle, queue, recovery, persistence, exchange, privacy, existing-prefill, and UI checks pass or document unrelated baseline failures; no full sweep runs without user opt-in.
- [x] #4 Final Console qualification revalidates the earlier feasibility target and does not treat the standalone probe as release evidence; attempt-safe recovery and mixed thinking-envelope versions pass production-path checks.
- [x] #5 A pin staged before the first durable Console send survives atomic conversation creation and cold reopening, without losing concurrent edits, sibling metadata or failure recovery; next-send input remains ephemeral.
- [x] #6 Normal durable acceptance preserves an exact live queue drain through two waiting entries; lost-chain, stale-owner and dispatch-recovery cases remain paused without implicit resumption.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no (qualification and direct implementation of ADR-159).
ADR path: backlog/decisions/159-console-native-reasoning-prefill.md
Reason: Provider qualification uses the already accepted exact-target evidence boundary; no new provider contract or storage owner is planned.

1. Read Task32530, ADR159, Task8 brief and completed Task6/7 reports. Inventory every offered Console provider/API family and its explicit support classification.
2. Add hermetic production ConsoleRuntime/editor/controller/bridge + real SQLite/HTTP responder release checks for native first injection, multi-round protected replay, settlement, queue/rearm/retry and cold reopen/privacy. Reuse prior evidence without claiming standalone feasibility proves release.
3. Implement explicit --live qualification helper with existing configured provider resolution and temporary credential-free bootstrap. Candidate-only injected capability is confined to exactly the test target; ordinary production remains Unverified until reviewed evidence.
4. Refresh exact configured llama_cpp localhost9099 identity before bounded live tests. Record stream/nonstream, native boundary/echo/generated answer, tool multi-rounds when claimed, stop/retry and answer-prefix coexistence when claimed. No endpoint/model substitution, unrequested paid probe, stored credentials or automatic startup discovery.
5. Add only proven exact-target support records and honest inventory/limitations; if no eligible target is available retain InProgress and report concrete missing target. Run targeted release slice, exchange/version/lifecycle/privacy/UI and static/token checks, not full suite. Independent spec and quality reviews, then whole-branch final review with deferred minors.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Implemented a production-path qualification helper, complete offered-family/API inventory, synthetic evidence and real ConsoleRuntime/editor/SQLite release tests under ADR-159 (backlog/decisions/159-console-native-reasoning-prefill.md); no new ADR required.

Only the exact tested localhost llama.cpp deployment is Supported: captured endpoint/model/build/template/model-path hashes, thinking unset, answer prefill disabled, tools off/on. Both modes prove native boundary, generated-only thinking, final answer, retry and Stop; tools use two real calculator rounds. Answer coexistence fails its rendered boundary and remains gated. Model identity hashes the reported path, not bytes; nonstream Stop proves settlement after response bytes; retry failures are QA-injected before real retry generation. Other targets remain explicitly gated.

Release tests exposed and repaired staged-pin omission from the first atomic durable acceptance and unconditional pausing of an exact live queue drain. Captured-revision acknowledgement, rollback/concurrent edits, cold disabled-pin restoration and lost/stale/recovery queue guards are covered. Corrected one unchanged-HEAD future-version fixture from now-known v2 to v3 without weakening strict v2 validation.

Validation: requested release slice 110 passed plus one QA variable failure subsequently covered by the 20-pass final integration run; final changed functionality/exchange 47 passed, CLI/inventory/token governance 9 passed, exact qualified-record controls 2 passed. Scoped Ruff, new-file formatting, changed-range existing formatting and diff whitespace checks pass. Existing RequestsDependencyWarning remains; no full sweep. Independent spec and quality review approved without blocking findings; minor helper verification/classification improvements proceed to final branch review.

Main files: Helper_Scripts/QA/reasoning_prefill.py, Tests/integration/test_reasoning_prefill_end_to_end.py, console_chat_store.py, console_prompt_queue.py/coordinator.py, LLM_Calls/reasoning_prefill.py, user guide, qualification guide and retained evidence. Reproduction and exact evidence bounds: backlog/docs/console-native-reasoning-prefill-qualification.md.
<!-- SECTION:NOTES:END -->
