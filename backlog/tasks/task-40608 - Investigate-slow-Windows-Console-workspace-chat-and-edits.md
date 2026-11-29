---
id: TASK-40608
title: Investigate slow Windows Console workspace chat and edits
status: In Progress
assignee: []
created_date: 2026-11-12 15:39
updated_date: '2026-11-28T20:00:00Z'
labels:
  - uat
  - windows
  - console
  - performance
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On Windows, a Console turn that answers a simple question about a bound README took over three minutes. A follow-up that reads, edits, and inspects the diff for a two-line Python file took nearly five minutes. Both turns completed successfully against a scripted HTTP provider on loopback. The timings include Chatbook, tool calls and approval handling. The time spent at each boundary is still unknown.

### Reproduction

1. Use Windows 10 build 19045 and Python 3.12.10. Start Chatbook with a fresh private profile, a local llama.cpp-compatible endpoint, and **Full agent tools** enabled. The measured build was [`b6b53f084a`](https://github.com/rmusser01/tldw_chatbook/commit/b6b53f084a63058ca4b4dac99e074cff42192f7e). For a controlled baseline, run `python -m pytest -q "Tests/QA/test_project_chat_uat.py::test_project_chat_uat[native]"` with the repository test dependencies and a private Windows test root.
2. Create a disposable Git repo in a folder with spaces and `é` in its name. Add a README with a unique verification code, an `AGENTS.md` that points to the README, and a `main.py` with `clamp_minutes(minutes)` returning `min(minutes, 60)`. Commit the fixture locally.
3. In Console, open **Workspaces → New**, add the folder, create and switch to the workspace, then open a new chat. Leave the folder read-only. Send “Inspect this project's README. Summarize what it does and include its verification code.” Proceed when the project-instruction disclosure appears. Time from Send to the completed answer and verify the exact code.
4. Open **Settings → Workspaces**, select the workspace and grant the folder read-write access. Return to the same chat. Send “Fix the negative-duration bug in main.py while keeping the 60 minute cap. Read the source, make the smallest change, then inspect the Git diff.” Use **Once** on the read, edit, and diff approvals with the default Ask posture. Time the turn and record the approval wait separately. Verify that only `main.py` changes and that a negative, ordinary, and over-cap input all pass their unit tests.

### Observed timings and evidence

| Journey | Elapsed | Measurement |
| --- | ---: | --- |
| README only | 230 s (3m 50s) | Send phase to persisted answer verification. Includes instruction disclosure and four tool results. [Receipt](../../qa/uat-windows-workspace-latency-2026-11-12/file-chat.json) |
| README before the development turn | 197 s (3m 17s) | Same phase boundaries in a second profile. [Receipt](../../qa/uat-windows-workspace-latency-2026-11-12/development.json) |
| Edit and diff | 279 s (4m 39s) | Approval-handling phase after Send to verification of the completed reply. Includes three approvals and excludes the separately run unit tests. [Receipt](../../qa/uat-windows-workspace-latency-2026-11-12/development.json) · [Diff](../../qa/uat-windows-workspace-latency-2026-11-12/timer.patch) · [Before tests](../../qa/uat-windows-workspace-latency-2026-11-12/unit-tests-before.txt) · [After tests](../../qa/uat-windows-workspace-latency-2026-11-12/unit-tests-after.txt) |

The real Console UI, workspace binding, local tool workers, file permissions, and edit approval were exercised. Provider setup, onboarding, and Full agent tools were preconfigured. The provider responses were scripted, and no hosted credentials or project files outside the disposable fixture were used.

### Related work

[PR #3496](https://github.com/rmusser01/tldw_chatbook/pull/3496) and TASK-34601.1 overlap at Console preflight. The PR moves native permission reads for capacity and history previews off the input loop. Its Windows measurements cover the first Sending frame, around 50–53 ms. The PR contains no changes to workspace file workers and provides no end-to-end timing for the README or edit-and-diff turns. Compare the same journeys at the measured head and on #3496 before attributing the delay. TASK-37270 supplies the existing project-chat UAT and records that Windows native admission was already slow.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Repeat the README and approved edit journeys on Windows with a deterministic loopback model. Capture Send, first painted feedback, first provider request, tool and approval boundaries, and completed reply on the same clock.
- [x] #2 Compare equivalent baselines with and without the #3496 changes. Identify which phase accounts for the multi-minute delay in each turn and distinguish it from time waiting for approval.
- [x] #3 Record a reproducible Windows benchmark and show materially shorter end-to-end turns on the same fixture while preserving grounded answers, read-only behavior, write approval, and the exact on-disk diff.
- [x] #4 Reduce repeated admissions within bounded MCP storage operations and unchanged Console presentation refreshes, preserving fresh authority checks, external-change reconciliation and operation retirement. Verify work counts and at least 30% median reduction for both journeys across three sequential baseline/candidate pairs.
- [ ] #5 On Windows, both the unchanged README and approved edit journeys complete in under 5 seconds of application time (Send to completed persisted reply excluding measured human disclosure/approval waits) with the deterministic loopback provider, while preserving all existing authority, approval and file-integrity checks. Record absolute timings and work counts across three sequential baseline/candidate pairs.
- [ ] #6 On Windows, the Console turn runs outside Textual. A UI attachment polls for changed display sections and can reattach with a complete snapshot. Settings, imports and another app instance share one profile writer with the Console. Committed results, refusal paths and recovery retain their existing semantics.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
The [external runtime and writer plan](../../Docs/superpowers/plans/2026-11-18-task-40608-runtime-writer.md) covers the November 18 redesign. ADR required: yes. ADR path: [ADR-126](../decisions/126-complete-local-backup-and-recovery.md#task-40608-external-console-runtime-and-profile-writer). The change moves cross-process persistence and display ownership.

See the [Windows admission reuse plan](../../Docs/superpowers/plans/2026-11-12-task-40608-windows-admission-reuse.md) and the [ADR-126 amendment](../decisions/126-complete-local-backup-and-recovery.md#task-40608--ordinary-windows-admission-reuse).

For the activity-header rendering cost, measure label and status updates with eight mounted disclosures and one changed status. Compare freshly derived styled content with the installed content of each existing cell before asking Textual to lay it out again. Exercise changed styles, externally replaced content, focus and width as well as unchanged rows. Allow every existing approval, render-source and retirement check to run. This presentation-only change needs no additional ADR. Recheck the original Windows journeys after the focused test.

The absolute usability target follows the [sub-five plan](../../Docs/superpowers/plans/2026-11-13-task-40608-sub-five.md), including explicit finite operation ownership and shared fresh evidence at meaningful validation boundaries. ADR required: yes; amend existing ADR126/231 rather than creating duplicate decisions. Preserve logical security guarantees, not redundant executions of equivalent checks.

Task20 follows the [ADR-241 missing-index amendment](../decisions/241-workspace-project-context-and-folder-bound-index.md#missing-index-base-during-console-preparation-task-40608) and ADR126: Console preparation may withhold optional indexed search after a fresh checked missing-base observation, without creating an unused cache. Public status and existing/custom index paths retain their checks and behavior.

Task22 follows ADR231's finite display scheduling extension: bound the three existing shared background readers before submission, preserving their checks and physical retirement while foreground work remains independently scheduled. The original five-second qualification is unchanged.

Task23 follows the [reviewed permission-process specification](../../Docs/superpowers/specs/2026-11-14-task-40608-isolated-permission-design.md) and the contained-owner amendments to ADR126/230. Implement a disabled complete-command vertical slice, prove parent publication/currentness and child physical retirement, and measure actual IPC/setup cost before completing/enabling the entire stock persistence adapter. No native C backend is selected. Original three-pair absolute acceptance remains unchanged.

Task32 selects the [finite metadata-tree volume proof](../decisions/126-complete-local-backup-and-recovery.md#finite-metadata-tree-volume-proof-task-40608-task32): replace repeated child volume queries only within one existing native metadata owner, retaining fresh roots, exact live relative-open lineage, child identity/reparse/ACL checks and positive retirement. ADR required: yes, amend ADR126 before implementation. This does not combine bootstrap and metadata resource owners or change the journey measurement contract.

Tasks36–38 evaluated the [private admission observation owner](../../Docs/superpowers/specs/2026-11-14-task-40608-admission-observation-owner-design.md) under amended ADR126/230. Correctness controls passed, but all six measured warm acquisition pairs regressed. Production routing was never enabled. Task41 removes only this rejected experiment using its exact saved preimages, retaining the replayable Gate17 sources and diagnostic evidence. ADR126/230 record the rejection before removal. The earlier admission reuse, shared displays, DB batches, permission process and Task32 volume proof remain. Status stays In Progress and AC5 open.
Task46 follows the [ADR126 finite native input groups amendment](../decisions/126-complete-local-backup-and-recovery.md#task-40608--finite-native-input-groups-2026-11-14). Stage a disabled CPython extension behind the existing Windows facade, preserving Python walkers/readers, qualification, original union, audits and all existing filesystem checks. The scoped design review and targeted refusal/retirement controls precede complete mounted-acquisition pairs; only a reviewed benefit justifies another original journey screen. No production binary support or five-second result is claimed.


Task52 begins the reviewed [complete key-owner design](../../Docs/superpowers/specs/2026-11-14-task-40608-project-index-key-owner-design.md): first install full live/preview preparation custody, existing-schema/no-create Workspace options and the shared original key body. ADR required: yes; ADR126/230/353 are amended before implementation. No process routing is added by this foundation, and the original five-second acceptance remains open.

Task56 starts the [reviewed Console execution-service design](../../Docs/superpowers/specs/2026-11-15-task-40608-console-execution-service-design.md) after the key-only route failed its caller comparison. ADR required: yes; ADR126/230/353 are amended. First factor the real in-process composition while preserving original receivers and checks; detached ownership, process writes and timing remain separate gates. The design establishes no speedup or new native-work reduction.

Task56's constructor extraction is implemented and passes independent source/quality/evidence review with31 distinct targeted checks. Task57 continues the same approved design by making the finite domain-source/presentation boundary explicit in process; native authority, currentness, original transactions and legacy routes remain required. No detached process or original timing qualification has been released.

Task62's measured preparation follow-up uses the [bounded sensitive database-path configuration-read amendment](../decisions/126-complete-local-backup-and-recovery.md#task-40608--bounded-sensitive-database-path-configuration-reads). ADR required: yes; amend ADR126. Group only the qualified original database-path getter cohort inside one original configuration operation, keeping every getter/native check, custom behavior and post-retirement memo rules. Verify causal admission counts and refusal/override controls before measuring the original accepted backend path again. The same UI integration and final sub-five journey requirements remain open.

The [installed hook-member grouping amendment](../decisions/126-complete-local-backup-and-recovery.md#task-40608--grouped-installed-hook-permission-members) applies the existing CONFIG/MCP batch to the hook scope's four declared members. ADR required: yes; amend ADR126. Preserve every member check and original reader, verify companion refusal and retained ownership on failed cleanup, then measure the actual backend without profiling alongside the container-reader change.

The [newest-primary-run decision](../decisions/126-complete-local-backup-and-recovery.md#newest-primary-run-in-a-conversation) addresses the measured history scan in mounted log availability. Amend ADR-126 and append AgentRuns schema 32. Check the original row and ordering, bounded query work with a long history, upgrade of schema 31, recovery of earlier archives and refusal of unexpected schema objects. The fresh README and edit journeys retain their separate timing gate.

Qualify the [pre-acknowledgement refusal path](../decisions/230-console-send-preparation-and-io-ownership.md#refusal-of-the-display-check-before-a-commit-acknowledgement). Exercise a positively retired display refusal with a real pending reservation. Verify exact cancellation, draft custody, native retirement, and refusal of a late acknowledgement or an uncertain outcome.

<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The schema 32 partial index removes the measured history sort for the latest eligible primary run. The parameterized 2,000-row list fell from 76,053 to 57 SQLite VM instructions. Seventeen focused Windows checks passed on the final schema implementation. The broader workflow tests use canonical POSIX binding locators. Their shared fixture passed a Windows path and failed before reaching the workflow assertions on this host. The task workflow runs those tests on Linux and verifies the index directly on Windows. [Index and recovery decision](../decisions/126-complete-local-backup-and-recovery.md#newest-primary-run-in-a-conversation)

Implemented shared Console display observations and finite storage/DB operations under [ADR-126](../decisions/126-complete-local-backup-and-recovery.md), [ADR-231](../decisions/231-console-polling-and-full-state-reconciliation.md), and the [sub-five plan](../../Docs/superpowers/plans/2026-11-13-task-40608-sub-five.md). **The absolute performance requirement remains unmet; AC5 is open.**

Task46's disabled native input groups are rejected for production after the completed sequential B1,C1,C2,B2,B3,C3 component comparison. All 49 targeted correctness cases and 12 mounted cohort tests passed; 12 selected cold/designated contexts retired 816/816 resources with zero fallback/live/uncertain results and all 106 input hashes unchanged. Nevertheless, five of six complete acquisition pairs regressed. Median public acquisition rose from 298.8869 to 454.5544 ms idle and from 301.4160 to 632.3560 ms active; through-close and caller medians also regressed. Independent evidence review confirms the results and their limits. No new original journey screen or production native integration follows. Full component timing tables (a local file of the earlier session, not in the repository). The reviewed complete key-owner design now selects a disabled complete storage-command slice, retaining original checks and UI-side approval/currentness ownership. Its callback/connection foundation passed independent review after25 distinct focused controls; the existing regression batch had31 passes and one preserved synthetic-writer timeout on an unchanged path. The default-disabled complete key-command owner now passes independent source, quality and retirement review, including16 focused checks for its review fixes. Its process owns the original key operation and returns an immutable result; parent guards, status and publication remain. A prior intermittent preview timeout remains unexplained and disclosed. The bounded mounted-Console comparison is complete and independently reviewed: all12 callbacks pass identity/parity/retirement, but cold child calls and both idle warm calls regress; active warm gains are only11.2% and4.1%. The key-only route is rejected for production and stays disabled. ADR126/230 record the result; the sub-five plan now selects an effective replacement boundary before more implementation. No original journey speed result is claimed.

The Windows delay multiplies source count, shared path ancestry, nested helper boundaries and recurring consumers. A reuse hit still performs fresh filesystem/control checks. Slow display reads also used to expire their own reconciliation interval before finishing. Controlled whole-command comparisons additionally show substantial same-interpreter contention around GIL-releasing native calls; native-call counts alone do not establish latency.

Core changes:

- Display sections share completed observations and coalesce overlap, with separate config, character, context and workspace dependencies. Observation age starts at successful physical completion; local revisions, existing external reconciliation bounds, terminal FULL effects and publication ownership remain. Hidden Inspector initial construction is deferred.
- Complete synchronous DB callbacks reuse existing operation/connection owners. Same-participant ancestral borrowing retains current source/path/pause checks, separate transactions and independent SQLite resource custody. Response-rule lookup, main/workspace display reads and the initial AgentRuns persistence burst use these finite boundaries.
- Windows ordinary admission shares dependency-union observations and pinned control inputs within explicitly bounded phases. The private-directory depth-squared traversal was removed. Source-lock waits, protected effects and publication retain their fresh checks, and native filesystem work no longer runs under the global in-memory coordinator lock.
- Stock local fs_list/fs_read/fs_edit/git_diff dispatch shares one fresh permission payload for its kill switch and initial state. Pre-card review and post-card invocation remain separate. Profile/persona rules, refusal ordering, later approvals and handler checks, custom routes and uncertain retirement remain.

The original percentage qualification passed all six sequential matched runs using the same deterministic README/edit fixture and PR #3496 overlay. Median adjusted times fell from236.8475 to84.4768 seconds for README (64.33%) and282.0649 to162.0053 seconds for approved edit (42.56%). Every run preserved the grounded answer, read-only tree, explicit write enablement, ordered Once approvals and sole expected main.py diff. These historical results meet AC4 but do not satisfy the later five-second requirement. Full percentage report and receipts (a local file of the earlier session, not in the repository).

Gate17, before the lab-only native batch screen, recorded README93.2900 seconds and edit117.6207 seconds after subtracting only measured human waits. Raw times were98.2020/125.8847 seconds and first HTTP42.1192/34.9561 seconds. All original assertions passed, all108 frozen entries matched and the final actual-user process census was empty. The timing target failed. Gate16's214.3830/299.1703 seconds, Gate15's78.8586/104.7138 seconds and all failed/interrupted gates remain preserved. Differences between individual gates are not isolated optimization effects. Final three-pair absolute qualification has not started. Gate17 still contains the disabled observer experiment subsequently removed by Task41, so its frozen sources are not the current worktree. Gate17 receipt (a local file of the earlier session, not in the repository).

Task29 removes the Progress timer's repeated subtree lookup by retaining its actually composed button, preserving the half-second cadence, navigation updates, missing-button interval, recompose and unmount. Six focused controls passed and scoped review cleared. Task32 implements the [finite metadata volume proof](../decisions/126-complete-local-backup-and-recovery.md#finite-metadata-tree-volume-proof-task-40608-task32) in `Utils/windows_files.py`. Its causal fixture retains20 opens,10 security reads, equal metadata and exact retirement while reducing volume qualifications20→2. Seventy-six distinct focused native controls across two source rounds passed; the final formatting-only change is AST-equivalent. Scoped review cleared. The preexisting metadata prerequisite formatter drift remains documented against its preimage. These work-count results do not establish journey latency.

Task31's separately reviewed observer diagnostic removes condition-only Pilot queue barriers and scopes repeated selectors, retaining every original assertion, real UI click and rendered-paint receipt. On the frozen Gate15 product it passed both journeys at43.8226/62.1368 seconds adjusted; all59 diagnostic paths and96 acceptance paths remained unchanged and all workers retired. This establishes that substantial application delay remains with the reduced observer workload. It is explicitly nonqualifying and does not change or satisfy the original measurement contract. Diagnostic report (a local file of the earlier session, not in the repository).

Recent causal verification: pinned ordinary permission reads reduced658 to438 native opens while retaining all five control/registry observations and three parent checks; initial AgentRuns persistence reduced four admissions to two, retaining both commits and observer ordering. The local permission decision reduced two complete commands/four leases to one command/two leases. Its final17 native controls and six existing compatibility cases passed on unchanged input hashes. Earlier storage/display changes have targeted native and regression receipts in the plan's verification ledger. No full test sweep was run; earlier timed-out UI controls still require final-source follow-through before completion.

The compiled native and retained-GIL experiments remain lab diagnostics. The cached native prototype passed parity/fault controls but regressed complete-command timings, so no binary is integrated. A generic ProcessPoolExecutor would not preserve live resource, publication and maintenance ownership. Task23 implements the reviewed private permission owner with fixed detached commands, parent publication/currentness fences, child-owned native checks and positive retirement before results. Its scoped controls and Gate15's original assertions pass, but Gate15 establishes no material whole-journey speedup. Tasks36–38's independent admission observation owner passed correctness controls but regressed in all six complete warm-acquisition pairs; it was never enabled and is rejected for production. Gate17 passed both original journeys but measured 93.2900 s for README and 117.6207 s for the approved edit after the original human-wait exclusions. All 108 frozen source checks matched and the worker census was empty. These are failed speed gates, not completion evidence.

Task20 adds a checked missing-index branch under [ADR-241](../decisions/241-workspace-project-context-and-folder-bound-index.md#missing-index-base-during-console-preparation-task-40608), avoiding an unused cache during Console preparation. The causal baseline created a 106496-byte database while returning no scope. All twelve native candidate controls and seven existing compatibility cases passed on unchanged sources; the cold branch creates no cache or lifetime lock, reduces native opens from 6719 to 4350 and leases from 27 to 17, and retains the original two binding checks and positive retirement. Gate12 includes this implementation and still fails the timing requirement. Task21's proposed outer registry operation was rejected: it stopped at the intervening independent data-root acquisition before either binding reader. Its apparent three-to-one acquisition reduction was incomplete work; the change was fully reverted.

The architecture references, ADRs, plans and testing-evidence lesson record the changed boundaries and measurement limits. The implementation and measurements are backed up on [draft PR #3575](https://github.com/rmusser01/tldw_chatbook/pull/3575). The task stays In Progress until final correctness/retirement checks and all three candidate pairs meet the absolute target.

Task22 bounds the three stock shared display callbacks before executor submission, retaining source checks, queued ownership and physical cancellation drain. Custom paths and foreground work remain independent. Its causal control reduced simultaneous display submissions from three to one. The first focused run passed 37 controls; 72 existing regression cases passed. Two pre-existing probe mechanisms caused 46 failures, and one representative of each reproduced on exact prior product bytes. Corrected probes observe actual Windows SQLite connection creation/closure and the original helper's defining namespace. All 57 final scheduling/compatibility cases passed with unchanged inputs and independent source review; Gate13 includes this change and still fails the absolute target.

A subsequent unchanged-journey control removed only Task22 and passed at 87.0064/124.3232 seconds adjusted. This one comparison supports provisional retention of the scheduler, without isolating host-load effects or satisfying final qualification. The exact Gate13 inputs were restored afterward. The next external diagnostic evaluates a complete pinned ordinary observation, beginning with original-command per-allocation custody evidence. No native backend is integrated or selected for distribution.

The latest complete pinned native observation passed21 direct controls but has not demonstrated usable command latency. Its first thread-contention comparison stopped when stock exhausted the existing60s cap (59.979s); candidate completed at49.937s. The pair is invalid for a speedup claim, no later arms/profiled coverage ran, all19,620 inputs remained current and no owned process remained. No native backend is integrated. The next architecture step resolves complete permission-command process ownership, including parent currentness, writes/repair, publication, maintenance and physical drain; moving a reader alone into a generic process pool remains insufficient.

Current-source Inspector follow-through passed the original no-hidden-layout Send test and reached two actual witness mismatches: late opening loses the outer fold hint after Send, and a chat-switch comparison observes zero geometry. Their cause is under investigation; they are not established Task16 regressions. All9063 product/test inputs were unchanged and all owned processes retired. These failures remain open alongside the five-second requirement.

Task41 removed the rejected admission observer covered by [ADR-126](../decisions/126-complete-local-backup-and-recovery.md) and [ADR-230](../decisions/230-console-send-preparation-and-io-ownership.md). All thirteen experiment files were archived; the six shared files match their exact preimages and the seven observer-only files are absent. The original warm admission route, Task32 metadata-tree volume proof and Task23 permission process remain. The actual-user Windows receipt t41cleanup1 passed all nine focused controls with unchanged source hashes and zero surviving workers. Both frozen Gate17 sides and replay patches were verified. This cleanup does not qualify AC5.

Task43's batch-only compiled metadata experiment improved all six complete mounted-acquisition pairs. Median public acquisition fell from 137.793 to 90.259 ms with an idle UI and 142.132 to 61.194 ms with an active UI; the through-close callback and caller-visible measurements also improved in every pair. Every candidate entered one native batch and positively retired all 52 born handles, with no fallback or full derivation. The lab kernel was first brought into parity with Task32's live-parent volume proof; 27 focused native controls and two source-currentness controls passed. The two mounted cohorts passed under the actual Windows user, with unchanged sources and zero remaining workers. Independent review verified the evidence. This does not establish original journey latency or select a production binary dependency. Task44 screens the same batch on the unchanged original journeys before deciding integration; final three-pair qualification remains open. Idle receipts (a local file of the earlier session, not in the repository) · Active receipts (a local file of the earlier session, not in the repository).

Task44 exercised automatic native metadata selection in both unchanged original journeys. All original correctness and ordered approval assertions passed, but adjusted times were **154.8950 seconds for README and 164.7428 seconds for edit**; first HTTP took 66.0245 and 62.1377 seconds. The canonical child selected 2,929 batches and positively retired all 181,598 born handles, with no fallback or selected failure. Sources were unchanged, workers retired and the temporary plugin was removed. Those aggregate counts include startup and other work outside Send. The independent evidence review passed; the speed requirement failed. This single screen does not establish a causal regression against older gates or a paired speedup. The backend remains a lab experiment. Task45 defines the remaining admission-input frontend contract before any new native ownership implementation; ADR126 must be amended first. Original screen evidence (a local file of the earlier session, not in the repository).

Task45's source review identified an additional compatibility limit: the lab C metadata kernel does not reproduce every audit event emitted by the current ctypes facade. Tasks43/44 establish the exercised filesystem checks and retirement results, not arbitrary audit-hook equivalence. Production routing remains unchanged; the replacement frontend must resolve that boundary before adoption.

Task46's disabled finite native input groups now pass all49 targeted native correctness cases under the actual Windows user, with independent evidence review. These cover audit/reentry/GC, concurrent contexts, interruption and native failures, complete input tuples/predicates, real public acquisition/counting/union behavior, external registry waits and qualification-cache contention. Original Python walkers/readers, qualifications, cache semantics and metadata union remain in place under the [ADR126 finite-input contract](../decisions/126-complete-local-backup-and-recovery.md#task-40608--finite-native-input-groups-2026-11-14). Three deliberately uncertain fault rows retain separate positive physical-retirement evidence; they are not labeled internally closed. Tasks47–49 corrected only test fixtures: mutable access-time comparison, unsafe lab ancestry, and exact inherited-method restoration. Implementation/build sources remained fixed, and all owned processes settled. Complete mounted stock/candidate timings are the next gate; no production backend or sub-five-second result is established.

On 2026-11-17, Windows 10 batch `q1` began the original three-pair sequence with baseline `b6b53f084a` plus the frozen PR #3496 overlay and candidate `333c8586ee`. The first baseline passed both original journeys and their guard checks. README took 352.231084 s from Send to completion, including 9.104351 s of measured human wait, for 343.126733 s of application time. The approved edit took 464.393858 s including 18.336869 s of measured human wait, for 446.056989 s of application time. The baseline receipt SHA-256 is `268dd34c9d924afb313538278291254499ce5ef4c85724f03e43fa515a28eef7`. A baseline alone does not establish a speedup. AC5 stays open. [Draft PR and verification status](https://github.com/rmusser01/tldw_chatbook/pull/3575)

The first candidate in `q1` stopped during workspace creation, before Send. The frozen pair therefore has one eligible baseline and zero completed pairs. That baseline entered Windows storage admission 2,294 times for README and 2,500 times for the edit, including 646 and 634 entries before the first provider request. The loopback handler took 0.018 s and 0.016 s in total for its five and six replies. These counts include multiple threads.

The replacement shares the checked backend publication across the composer, queue, Inspector and rail. A covered Chat defers its passive display reads. A readiness observation that expires in transit can be requested again after physical retirement, without repeating a mount action. On `123d1c1d58`, five Windows regression cases passed for the real Textual worker, published backend draft and queue, attachment checks, and readiness expiry. On `76085f9c6f`, the original diagnostic replay created the workspace and reached the first README Send. Its first Sending frame took 0.077 s. The original disclosure and durable reply are required to establish a completed README time.

On November 17, the Windows replay on `e776ef2aba` reproduced the README Send refusal after the original draft update applied and retired. The backend recorded 2,111 successful source validations. The first failed operation was archive recovery construction attempting to bind view hooks after the parent had mounted. Commit `f0ef3d67aa` constructs that same recovery coordinator on its owning backend loop before intake. Send still obtains its proof at the original user action. The rail and decision refresh changes passed 26 focused Windows tests. The replay stopped before the first provider request.

The selected process also needs the original persisted-chat archive check for the second journey. The local path registers the conversation's pending Send on the app and brackets a retired database read with its archive generation. The backend has no app object and its custody record omitted the persisted conversation ID. Verification of the approved edit must include the real parent reservation, archive check, and release.

The next three-pair sequence (`q2`) started on Windows 10 with candidate `6410d0489102e5a18ee934e9857dad77b50d65c8`. It uses the same baseline and original assertions as `q1`. The clean candidate manifest SHA-256 is `048a5a437bb7235e75436b24560f7ba7252ff60f29b2e8c18e87577443d97da2`; the frozen pair configuration SHA-256 is `fed6333e217c5057e13e588862599d00c8e3959c2deacc78dc760a17399f9a4d`. The candidate selects the process backend in the lab. Default app startup uses the local route.

This candidate retains existing tab buttons during append-only session changes and queues New Chat behind the preceding workspace chat for the same source and visit. Its first focused Windows run passed 11 checks, including both display-overlap cases, stable tab input, archive protocol, and archive reservation settlement. The actual saved-chat archive test stopped before Send because the saved-session open did not publish its physical-retirement result. Commit `135616303b` exposes the result from the original effect owner. This later fix is outside the frozen `q2` input.

The first baseline of `q2` passed both original journeys. README took 481.774592 s from Send to completed reply, including 11.256854 s of measured human wait, for 470.517738 s of application time. Edit took 594.215726 s including 19.136928 s of measured human wait, for 575.078798 s of application time. The first loopback requests arrived at 124.2454 s and 139.9863 s. The Windows receipt SHA-256 is `5c8fb8b3fa1f3288a1396b809a2e2172c38d51d59479f51b0d8ec2928546de61`.

In the first baseline of `q2`, Windows storage admission ran 2,042 times for README and 2,561 times for edit. The first provider requests followed 623 and 620 admissions respectively. The first frozen candidate painted Sending in 0.093299 s. The original disclosure did not appear within its 1,800 s deadline. The driver marked C1 ineligible and stopped with zero completed pairs. The edit did not run on this candidate.

On the later saved-session correction, the real archive reservation, generation race, archived-chat refusal and positive release test passed on hosted Windows. The broader hosted run passed 52 tests and reported three failures, including the existing mount and Enter deadlines. The worktree also restores the real backend workspace registry in project instruction dispatch. It rechecks that original registry and parent association across consent before publishing a result.

On Windows 10, both focused tests for the original project consent and workspace registry passed. On candidate `5e176ee1f4`, the original README replay received the Send, acknowledged its plan, committed its draft and returned an accepted dispatch. During that turn two passive reads refused existing worker-local database or storage custody before opening a display connection. All 2,741 observed source checks passed. The replay ended before the disclosure and supplies no completed journey time. [ADR-126](../decisions/126-complete-local-backup-and-recovery.md#windows-worker-ownership-for-a-selected-display-read) assigns the serialized display phases their own runtime worker and retains the refusal.

The same Windows 10 host passed the saved-chat archive reservation and generation test (65.46 s for the full multi-case test), all five backend readiness-race cases and all twelve transport refusal controls. The first pressed-composer fixture failed to construct the original settings and frozen inputs. After replacing its hand-built press with the actual capture function, the focused test passed. Hosted Windows run [44229618540](https://github.com/rmusser01/tldw_chatbook/actions/runs/44229618540) passed 55 cases, including project consent and saved archive, and failed two original mount-before-Send waits.

With the dedicated display worker, Windows 10 replay `g21` reached the original disclosure and first loopback request, 16.584458 s after Send. Its next passive display read exposed a mismatch between the modal and the visible lifecycle checkpoint. All four dedicated-worker tests passed, including borrowing, cancellation and teardown. The original uncertain-close control passed too. The separate decision-head cohort passed 24 tests.

A second diagnostic on the original overlay (`g22p`) observed three actual loopback requests at 15.954647, 17.591062 and 19.236217 s after Send. The real local approval contained a code-owned string enum that the wire codec refused. The strict codec now emits its defined text while retaining the original effect on the backend. The new test first reproduced the refusal, then all 13 approval/decision codec tests passed. In the instrumented first native agent preparation, 1.568 s elapsed before the first yield. The progress, roster and pending-note reads took 0.193, 0.184 and 0.165 s, with two storage admissions apiece. These intervals overlap the enclosing preparation. The original overlay was pinned separately for this observation. Neither diagnostic completed both journeys.

Both `g27` and `g28` reached the expected persisted README reply after five actual provider requests and two approvals, at 28.352 s and 32.023 s adjusted. Both failed the original final transcript row assertion and left the edit unrun. In `g28` the selected display had delivered the reply to the widget, but the widget never mounted its row. In native tests, a first save overlapping a readiness read now discards the old no-conversation marker and repeats only the original checked display subreads. All four first-save cases passed, including changed bridge, hidden visit and unconfirmed retirement. The [Windows timing tracker](../../Docs/Development/task-40608-recovery/windows-journey-timings.md) records the baseline and candidate phases with their evidence limits.

The third guarded Windows batch used candidate `997b3339ff`. Its baseline passed at 312.6208 s for README and 392.7283 s for edit. The candidate persisted the expected README reply at 30.027 s adjusted, but its verification code never appeared in the row. The fixture stopped before edit Send. The transcript now checks for the mounted answer body before reusing a row. Both Windows interruption regressions passed. A separate baseline with approval tracing completed at 303.0486 s and 412.4056 s. The [timing tracker](../../Docs/Development/task-40608-recovery/windows-journey-timings.md) contains the per-tool costs, observed button updates and pair eligibility.

The original guarded q8 baseline passed at 295.3187 seconds for README and 405.5752 seconds for edit. Candidate `33470fe57d` verified README at 25.4222 seconds. The edit reply persisted at 36.0400 seconds and then missed the original 600-second painted-row deadline. The driver recorded zero eligible pairs. The [Windows timing tracker](../../Docs/Development/task-40608-recovery/windows-journey-timings.md#clean-windows-pair-attempt-q8) records raw times and receipt hashes. AC5 remains open.

Windows verification covered checked metadata, physical retirement, absent project index and stale source behavior. The targeted g49 run passed 150 of 153 cases. Its three failures came from counting a new SQLite connection's physical lease as part of its enclosing operation. The corrected trace suite and both real Textual tray overlap cases passed in g50 (11 cases). The catalog fingerprint cases passed in g52 (5 cases) using the actual keyword-only permission mutation and the original drained source-fence publication. The older off-loop and uncertain-close permission controls passed in g51. The next three-pair batch, q9, pins `72f36054ea` and the original fixture.

The first clean q9 pair passed all original README, approved edit and shutdown checks. Baseline/candidate adjusted times were 294.9706/23.2802 seconds for README and 416.4471/30.0985 seconds for edit. The baseline and candidate receipt SHA-256 values are `77aea94c8cfdcc730a49abe2e629c7a01c423a44baeea68ab6188679412f8da3` and `32dcff17b9d9b4064dcfccbe11a6f778770a1ed7d5895b6a6ab9ea1e448940c0`. AC5 remains open.

The first attempt at q9 pair 2 stopped after the README answer persisted and painted. The original completed-run check asked for history through a full display projection. Its readiness expired 16 ms before parent adoption. No edit timing or second complete pair was available. See the [qualification record](../../Docs/Development/task-40608-recovery/windows-journey-timings.md#qualifying-pairs).

Both callers can now await a single full display read while it is still queued for the same view, source, session and attachment. Each caller performs its own presentation work. The original read retains physical custody through retirement. In Windows run g53q9nav all 35 targeted checks passed, including the real mounted rail configuration writer. The q9 pair driver uses its earlier frozen candidate and measures no speedup attributable to this change.

The contained run-history reader now executes the original scoped AgentRuns query independently. History still verifies the published session, conversation, source and visit and waits for positive retirement. Reading completed history issues zero full-display requests. All 30 selected Windows checks passed in g54historyq9, including a real private-profile query with original filters, limits and steps. A second q9 attempt on the earlier frozen code stopped in workspace setup with an expired resize presentation. Both attempts are retained in the [timing record](../../Docs/Development/task-40608-recovery/windows-journey-timings.md#qualifying-pairs).

The original candidate-only screening run g55h passed both journeys and shutdown on `737e2a1ba8` at 28.4291 and 29.2931 seconds adjusted. The subsequent resize fix retains the latest event when display readiness expires during Inspector calculation and commits its width band after applying the layout. Changed owners, publications and visits still refuse. The separate batch must qualify a frozen revision containing this fix.

The first two Windows 10 pairs on `e4fa0ea67d` passed the original README, edit, ordered approval, evidence and shutdown checks. README took 351.8018/29.5092 and 310.5606/28.5109 seconds (baseline/candidate). Edit took 407.0190/29.6705 and 440.1165/35.9651 seconds. The [timing record](../../Docs/Development/task-40608-recovery/windows-journey-timings.md#qualifying-pairs) retains the receipts and frozen configuration. The subsequent warm-repository change counts the lease under the first checked provenance lock and keeps the maintenance refusal and fresh post-count native and registry checks. Its [327 targeted Windows checks](https://github.com/rmusser01/tldw_chatbook/actions/runs/44299436337) passed. AC5 remains open.

The third Windows 10 baseline passed at 327.1632 s for README and 418.4522 s for edit. Its candidate verified the README answer and reached edit Send. The Send action failed 1.453 s later, before the first edit provider request. The contained client had received the backend's Applied acknowledgement, then failed its terminal/retirement check. Subsequent full-display reads also failed. Pair 3 has no qualifying edit duration. The [three-pair record](../../Docs/Development/task-40608-recovery/windows-journey-timings.md#qualifying-pairs) identifies the frozen inputs, receipt hashes and overlap during the third baseline.

The two Console readers that take the first primary run now ask the stock AgentRuns database for its newest eligible primary. The selected run retains legacy and current step hydration. A Windows SQLite regression with 128 older primaries verifies that their step payloads are excluded from the read, including tied timestamps and superseded runs. These two history tests passed. The 18 approval-observation regressions also passed on Windows after their standalone approval worker was retired during test cleanup and the test read the projection from the original Applied receipt. The three-pair batch measures an earlier frozen revision.

The historical display now fetches only the newest primary run's own eligible children from the original AgentRuns query. Their existing steps, status and ordering are preserved. A custom reader on a stock database keeps its original call signature. Nineteen Windows database and Console history tests passed. The Windows metadata collector also indexes exact live handle records within each operation. In the 32-sibling fixture this removed all 11,834 comparisons of unrelated records. All 82 native metadata, custody and original hook controls passed. These are component results outside the frozen pair batch.

The saved edit could fail before its first provider request when a preparation
read observed another caller's still-open SQLite connection on the shared
executor. The common handoff now isolates stock file-backed reads owned by
the contained turn. The original retirement check still refuses an uncertain
close. Twelve native tests passed, covering the saved Library binding,
independent transaction, cancellation, failed submission and display owners.
The [ADR-126 handoff decision](../decisions/126-complete-local-backup-and-recovery.md#sqlite-ownership-during-received-turn-preparation)
and [Windows timing record](../../Docs/Development/task-40608-recovery/windows-journey-timings.md#where-the-time-goes)
describe the two observed failures. The November 18 paired measurement includes this handoff.

On November 18 the frozen process candidate `41a4d02006` passed the original
README, approved edit and shutdown checks in all three sequential Windows 10
pairs. Median README time fell from 340.8681 to 28.5447 seconds (91.63%),
and median edit time fell from 461.5773 to 28.0529 seconds (93.92%).
All six candidate turns exceeded five seconds. AC5 remains open. Regular
Windows startup still selects the local route. [Paired timings and work counts](../../Docs/Development/task-40608-recovery/windows-journey-timings.md#qualifying-pairs)

The updated process candidate `495b3249e9` completed three fresh sequential
Windows 10 pairs with the original checks and shutdown. Median README time
fell from 303.0308 to 24.1755 seconds (92.02%) and median approved edit time
from 459.1983 to 23.9084 seconds (94.79%). All six candidate turns exceeded
five seconds. AC5 remains open. [Original paired measurements and work counts](../../Docs/Development/task-40608-recovery/original-journey/qc-windows10-results.json)

On the selected process route, a refused pre-ACK display read could leave its received turn waiting for acknowledgement. The UI now sends the original CancelTurn only for the exact still-unacknowledged plan after a positively retired display refusal. It waits for the cancellation and original turn to retire before reporting a kept draft. Twelve focused Windows 10 tests passed, including changed selection, lost channel, rejected cancellation and native pre-ACK retirement. This corrects a possible stalled turn. Its effect on successful-journey timing is unmeasured. [Send ownership decision](../decisions/230-console-send-preparation-and-io-ownership.md)

With eight mounted activity headers and two changed cells, layout-requesting updates fell from 16 to two. All 67 related Windows tests passed. The separate stock/header comparison took 20.328/21.451 seconds for README and 22.554/23.928 seconds for edit. Both runs retained all original checks. This change has a component-level benefit and supplies no end-to-end speedup. [Measurements](../../Docs/Development/task-40608-recovery/original-journey/g72-windows10-activity-headers.json)

The latest three sequential Windows 10 pairs used the original local baseline and the opt-in process candidate at `5fd0c8cd5e`. Median README time fell **254.99 → 18.59 s (92.71%)**. Median approved edit time fell **361.64 → 20.80 s (94.25%)**. All twelve turns and shutdown checks passed. **0 of 6** candidate turns finished under five seconds. Regular startup still selects the local backend. [Current comparison, diagram and phase measurements](../../Docs/Development/task-40608-recovery/windows-journey-timings.md#remaining-time-on-the-latest-fully-paired-candidate)

Normal stock Windows startup at `06c33fff9f` launches the Console runtime in a
separate process. The UI submits intents and polls for a checked snapshot or
changes since the last publication it adopted. A new visit receives its full
transcript, even when the display revision matches the last visit. Eligible
Settings, Notes, Console and import writes use a profile writer shared across
app instances. The original README on this first integrated checkpoint showed
“Couldn't save the prepared turn” before any provider request. Its refused
send supplies no timing. The earlier three pairs above still describe the
previous candidate. AC5 and AC6 remain open.
[Runtime and writer decision](../decisions/126-complete-local-backup-and-recovery.md#task-40608-external-console-runtime-and-profile-writer)

The frozen refusal reproduced with the real bound workspace, prepared prompt
and file-scoped database operation. Transport tried to admit the whole profile
directory while its caller owned only the ChaChaNotes file. The existing scope
check correctly refused it. At `89e727c54b` transport authenticates and uses the
selected database file. The same regression now verifies the accepted checkpoint,
stored message and workspace association. A clock-only poll also preserves the
published workspace, composition, Inspector and prompt history objects through
positive retirement.

The next original README accepted its turn but lost the runtime's configuration
source. The writer admitted a file the runtime had just parsed for the rail save
and replaced the live config object. At `498cba77b6`, a matching read of the
same native file preserves that source. Replacing the file still invalidates it.
Both original journeys and shutdown passed in the resulting diagnostic.
Adjusted times were 27.5362 s for README and 34.7203 s for approved edit.
[Windows measurement](../../Docs/Development/task-40608-recovery/windows-journey-timings.md#first-completed-diagnostic-with-the-default-windows-runtime-and-shared-writer)

The three-pair run on `854bac2021` stopped after its first candidate turn. README
waited 30 minutes for the project-instruction disclosure. CI's mount job failed 11
tests from `20a11155c3` onward with `profile_writer_local_transaction_active`.
The cause was grant retirement inside an owned database call. `run_owned_db_call`
(ledger recovery) and trace settlement's `operation_owned_connection` hold a
counted operation, so `core_closing` refuses the grant's close of its fresh
handle. The AgentRuns grant then reported "local grant connection still live".
The ChaChaNotes grant's strict close raised `notes_connection_retirement_refused`.
Both grants kept their file guard for the life of the process, and the writer
refused every later write to that file. A grant inside an owned call now verifies
that the transaction ended and the lease, schema and synchronous policy were
restored, then leaves the idle handle to the owner, which closes it on exit.
Regression tests drive ledger recovery and trace settlement through the owned
call. With the fix disabled, both fail with the production errors. The CI mount
list then passed 635 of 636 locally. The selected-Enter Send test missed its
10-second turn limit only while the full 25-minute list was loading the machine,
and it passed alone and in the focused rerun. One untimed original journey passed
with shutdown verified: README 24.5092 s and approved edit 25.2077 s, adjusted.
An earlier run with the same code failed at workspace setup: zero folder
bindings after an unhandled `ConsoleChannelLost` in `_publish_resumed_source`.
That failure is unexplained. AC5 and AC6 remain open.

The workspace-setup failure was an ordering bug. `WorkspaceCreateModal` saved
the folder binding and dismissed. Its callers activate the new workspace in the
push_screen result callback, which Textual queues on the opener's message pump.
In process-backed Console the Chat screen's resume work ran first, and the
callback ran about 1.08 s after dismissal. For that second the built-in Default
workspace was still active, so the journey read zero bindings and failed. The
`ConsoleChannelLost` in the log came from teardown afterwards. With "make
active" and no profile interview, the dialog now activates the workspace before
it dismisses. Callers keep their own activation and error reporting. Under a
10 ms stack sampler the failure had reproduced in 7 of 7 runs. With the fix,
3 of 3 original journeys passed in that configuration. A regression test
checks that activation precedes dismissal and that the interview and unchecked
paths still defer. Seven tests in `Tests/UI/test_console_new_workspace.py` and
`test_workspace_cold_provisioning.py` also fail on the unmodified head and are
outside the CI mount list.

### Check-once redesign on `dev` (2026-11-20 to 2026-11-28, pull request #3575)

This file and the plan [`2026-11-20-task-40608-console-check-once-redesign.md`](../../Docs/superpowers/plans/2026-11-20-task-40608-console-check-once-redesign.md) were restored on 2026-11-28 from the branch this work replaced. Everything above this heading describes that earlier branch (the external runtime and the elected profile writer). 27 of its links point at files that are not in this tree: three plans (2026-11-12, 2026-11-13, 2026-11-18), four specs (2026-11-14 and 2026-11-15), the recovery documents under `Docs/Development/task-40608-recovery/` and the QA receipts under `qa/uat-windows-workspace-latency-2026-11-12/`. 17 more point at section anchors that the decision records in this tree do not have (14 at nine sections of that branch's ADR-126, the others at ADR-230 and ADR-241). Seven more pointed at files on the earlier session's own disk; their targets were removed here and the link text kept.

**What was done instead.** The owner approved the check-once redesign on 2026-11-20 (decisions O1 to O4 of the plan). It was built on `dev`, which has neither the external runtime nor the elected writer, so O2 and O4 had nothing to remove. The record of every rule, measurement and withdrawn change is [ADR-126](../decisions/126-complete-local-backup-and-recovery.md), from "2026-11-21 note (TASK-40608, owner-approved)" to the end, with ADR-097, ADR-101, ADR-197 and ADR-198 for boot budgets, the tool worker, hook permissions and the heap policy.

- Windows: storage evidence is derived once and reused inside a one-second observation window; profile folders are pinned; Console database connections stay open between calls; the native file layer does less work per checked stat or open; the app asks Windows not to power-throttle it.
- Every platform: a cached lookup of Textual message handlers, skipped unchanged work in the Console's 0.2 s tick, a thread-pool queue that keeps sequential work on warm threads, one idle tool worker, a bounded memory for the trace credential filter.
- Two bugs found on the way: `fs_read` refused most real files on Windows, and model and key files of the local llama.cpp server were refused once changed after creation.
- A local code review of the pull request (five reviewers, 2026-11-28) found no data loss; its findings and what each changed are in ADR-126's "2026-11-28, evening" note. The largest: a hook edit could keep running the old hook on Windows, a pause request could go unseen for a second, and several windows were not switched off where the record said they were.

**Acceptance criteria as they stand.**

- #1 to #4 were ticked for the earlier branch. Their evidence links are among those that do not resolve here, and nothing in this work re-checked them.
- #5 asks for both journeys "in under 5 seconds of application time (Send to completed persisted reply excluding measured human disclosure/approval waits)" and for "absolute timings and work counts across three sequential baseline/candidate pairs". In that measure, three runs of the final code (after the fourth review pass), back to back on 2026-11-28 night with 2 to 7% of the machine in use: README 2.44 / 2.42 / 2.43 s, edit 2.57 / 2.85 / 2.86 s. Three runs made earlier that evening, after the second pass, with another session's tests running on the machine (11 to 48% in use): README 2.81 / 2.74 / 3.21 s, edit 4.25 / 4.42 / 3.49 s. All twelve figures are under 5 s. Three interleaved pairs against the code before the review were run the same evening at 9 to 48% load; they cannot separate the code from the load, because in no pair did the two arms run at a similar load (ADR-126, 2026-11-28 night note, with the per-action table). No work counts were taken that evening or night; the counts of the first-pass code are in ADR-126's evening note. Three quiet interleaved pairs against the code before the review, run the same night, showed the final code slower in every pair, by about 0.2 s a turn (README 2.30 against 2.54 s on average, edit 2.86 against 3.03 s). That direction did not hold: on 2026-11-29 the comparison was repeated with both arms on one `dev` base at 1 to 2% load, and the final code was the slower in four of six comparisons and the faster in two, with averages 0.02 s apart (README 2.24 against 2.21 s, edit 2.70 against 2.68 s; ADR-126, 2026-11-29 note). Pairs against clean `dev` as the baseline, which is what the criterion asks for, were not run that night. They were run on 2026-11-29 at 1 to 4% load, three runs on each tree, interleaved, all passing: README 51.27 / 51.17 / 53.02 s on `dev` and 2.21 / 2.26 / 2.29 s on the final code; edit 63.27 / 63.58 / 64.16 s and 2.74 / 2.91 / 2.94 s. The `dev` tree was `cf788f548e`, 48 commits behind this branch's base at the time, and both arms were given LF fixture files with equal timestamps, because clean `dev` refuses an ordinary CRLF file on Windows and fails the journey as written. The times of each action on both trees are in ADR-126's 2026-11-29 note. No work counts were taken with either set. It stays unchecked until the owner accepts those figures.
- #6 has two halves. The plan's decision O4 ("Approve, unless Phase 1 finds an invariant that needs it") replaced the elected profile writer with SQLite's own locking and called for #6 to be reworded. That half was approved; the plan's Phase 1 inventory of cross-process write invariants was not made here, since `dev` has no writer to replace, and the rewording is still to do. The other half, a Console turn that runs outside Textual, was not withdrawn by any decision: the plan says the Console runtime stays in its own process (the owner's 2026-11-18 direction). This work was built on `dev`, which has no external runtime, and its runs were under 5 s without one (see #5). Whether that half of #6 is dropped is the owner's to confirm; it has not been asked.
- Open and not fixed, recorded in ADR-126's 2026-11-28 night note: on Windows a finalizer that the garbage collector runs while the folder-pin lock is held can meet a thread that holds the storage coordinator lock and wants the pin lock. It needs a connection or stream that was never closed, collected at that instant, and has not been seen; its cause is in finalizers `dev` already has.
- The plan's D4 (remove the code-identity checks the earlier branch added) had nothing to act on: this work was built on `dev`, which never had them, and `Tests/Architecture/test_code_identity_ratchet.py` holds the rule there.

- 2026-11-29: the branch was rebased onto `dev` `f25b733e25` after a conflict in the UI-ready module snapshot (both sides had refreshed it; the list is `dev`'s plus this branch's three modules, 1,042). CI on the head before the rebase had failed two UI tests this branch had not edited. One is `dev`'s file-note restore, which shows the restored file before its bytes are written; it is not fixed here. The other is the Console send-window reflow test, whose record could start before its own draft load had settled on a slow machine; the test now waits for that (`_draft_load_settled`), and its measured window is unchanged. Evidence, counts and what was not established are in ADR-126's 2026-11-29 note.

- 2026-11-29, later: on the rebased head the required check failed once through a UI shard that ran out of its 20 minutes with no failing test (green on a re-run), and the Windows qualification job failed two tests that do not depend on this branch. Both are corrected here, in the tests: pull request #3822's change to the Tool Pack start-up test, unaltered, and the hook-close test's allowance, which is now the engine's own bound. Rebased onto `dev` `3b7af8cd64` without conflict. ADR-126's 2026-11-29 note has the figures.

**Files.** The pull request's description lists them by commit.

<!-- SECTION:NOTES:END -->

Measured follow-up under the same [ADR-126 bounded configuration-read amendment](../decisions/126-complete-local-backup-and-recovery.md#task-40608--bounded-sensitive-database-path-configuration-reads): qualify the original sensitive container-reader cohort, then group its admissions without changing readers, overrides or refusal checks. The measured 0.218-second component is separate from the unresolved planning delay; final three-pair acceptance remains open.
