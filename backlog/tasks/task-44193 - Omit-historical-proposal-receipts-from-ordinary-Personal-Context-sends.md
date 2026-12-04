---
id: TASK-44193
title: Omit historical proposal receipts from ordinary Personal Context sends
status: Done
created_date: 2026-12-02 17:03
priority: medium
references:
- tldw_chatbook/Personal_Context/service.py
- tldw_chatbook/Personal_Context/repository.py
- tldw_chatbook/Personal_Context/context_service.py
updated_date: 2026-12-04 02:49
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding NTS-02 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Send with Personal Context enabled after resolving many profile proposals, even when the profile has no current records to include. Per-send authenticated data reads and decryptions grow with past proposals. The caller discards every proposal it fetched.

Reached through Console agent bridge → ProfileContextService.build_snapshot → authorized_context_view → read_export_snapshot. Affected code is PersonalContextService._authorized_context_view (service.py:1747), PersonalContextRepository.read_export_snapshot (repository.py:3771).

Evidence (measured). notes-profile-probe.py used a real encrypted SQLite profile with 1/16/64/256/512 normally shaped rejected receipts and zero records. One stock context snapshot authenticated exactly 1/16/64/256/512 proposals and 27/42/90/282/538 manifests. A five-run median for the authorized-view stage only was 33.25/40.16/49.03/65.37/143.97 ms. All snapshots were empty.

Smallest improvement. Add an authorized context read that materializes the manifest, scopes and records without reading proposal heads. Retain repository transaction, compatibility and permission checks. Continue using the complete snapshot for explicit export.

Related work. Searched proposal receipts, read_export_snapshot, authorized_context_view, per-send hardening, context snapshots and decryption. Done TASK-31504 removes repeated hardened connections from sends. Its performance test covers opens, and its receipt keeps the two authorization views. It does not cover loading discarded proposal rows.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Increasing only the number of terminal proposals does not increase proposal decryptions or manifest authentications for ordinary context selection.
- [x] #2 Current record and scope selection, post-read authorization, locked/incompatible profiles and proposal-inclusive exports pass existing parity tests.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: backlog/decisions/102-personal-context-profile-authority-sync-and-encryption.md and backlog/decisions/192-personal-context-v2-canonical-data-contract.md
Reason: retain the same profile-wide compatibility, authorization and authenticated record boundaries.
1. Count body decryptions on real encrypted proposals and ordinary sends at multiple sizes.
2. Use a proposal-free snapshot projection inside the existing guarded read transaction without changing explicit export.
3. Verify fixed manifest work, full export, locked/incompatible and concurrent-policy controls, package and send behavior.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Ordinary authorized context views skip proposal head selection and body decryption inside the existing SQLite read transaction. Full exports retain all proposal heads by default, and the profile-wide legacy/native compatibility guard runs before reading any projection. Global/workspace authority and concurrent version checks remain in place. A real encrypted fixture with 1/16/64/256/512 terminal proposals authenticated 0 proposal bodies and exactly 26 manifests per send at every size (previously N and N+26). The five-run authorized-view median stayed 30.44–36.79 ms. Verified locked/incompatible reads, post-read policy and mapping races, record selection, proposal-inclusive export, fixed send costs, offline/barrier routes: 235 targeted tests plus 22 send and owner tests passed. Ruff and git diff --check passed. ADR-102/192 apply.

The #3919 integration repair now uses one snapshot-local decoder for scope, record and proposal heads. Each read retains its consumer identity and SQLite transaction. Full exports still include proposals by default. Ordinary sends still skip the proposal query and decryption. All 203 selected export, context, compatibility and proposal cases passed, including the concurrent SQLite export and the historical-proposal read counter. The module and its size limit now measure 4,990 lines.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
