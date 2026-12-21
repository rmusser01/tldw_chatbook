# Research Radar cross-project re-audit

20–21 December 2026 · [Original design](../specs/2026-12-20-research-radar-design.md) · [Previous audit](2026-12-20-research-radar-final-audit.md) · [Operating guide](../../User_Guide/watchlists.md#follow-papers-with-research-radar)

**Update 21 December 2026.** The implementation and verification records cover [TASK-48124 through TASK-48128](#verification-for-tasks-48124-through-48128) and [TASK-48129 through TASK-48133](#verification-for-tasks-48129-through-48133). The comparison, task table and reproduction steps below describe the original audit snapshot.

## What was compared

- Chatbook working tree based on `9eaa21f958`, including the local Radar files outside that commit. The findings refer to this working tree. No application changes are part of this audit.
- The latest checked `rmusser01/tldw_server` remote `dev` was `4b7b7b5270e2aad0a91b7f63e400395a99faa23d`. It advanced from `81cf5e7c255` during the review. Neither tree contained the dedicated Radar modules. The intervening diff had no Watchlists or Research discovery changes. No remote branch matched `*radar*`.
- The local server worktree `tldw_server2/.worktrees/research-radar-phase1` on `codex/research-radar-phase1` has the same Git origin. The inspected head was `d0db7e12f494c1e488e4e10459677048f962a930`. It adds opt-in publication comparisons in Reports to the API previously checked at `58c5dfc6344`. This is branch evidence only. No deployment was queried.
- Server TASK-16942 was in progress. Uncommitted changes in `core/DB_Management/research_radar_trends.py` select titles from the linked observation. The Studio files `ReviewChanges.tsx` and `review-change.ts` and `Docs/Design/Research_Radar_Review_Changes.md` describe a selected, cited revision into a temporary draft. The prototype has no production writer. Its Claim Ledger dependency is separate.

## Design coverage and reuse

| Design area | Verified behavior or boundary | Remaining tasks |
| --- | --- | --- |
| Phase 1 · 47559, 47562–47567 | Provider-specific dated preview, source-owned claims, frozen continuations, mixed failures, shared lists, storage and recovery. Reuse `Research_Interop` and the current Watchlists scheduler. | [48127](#task-48127), [48128](#task-48128), [48132](#task-48132), [48133](#task-48133) |
| Phase 1 · 47568 | The first digest groups both discoveries and retains both IDs. Rechecking an editorial change during generation withheld the narrative. | [48130](#task-48130), [48131](#task-48131), [48132](#task-48132) |
| Phase 2 · 47569–47573 | OpenAlex IDs and filters, Crossref update windows, explicit notices, source history, independent analysis jobs and current card references. | [48124](#task-48124), [48125](#task-48125), [48127](#task-48127), [48129](#task-48129), [48131](#task-48131) |
| Phase 2 · 47574–47576 | Local ranking, reversible votes and seeds remain source-scoped. Historical trend controls held after revisions and late alias consolidation. Inaccurate collection bounds can still feed coverage claims. | [48128](#task-48128) |
| Phase 3 · 47577–47579 | Explicit workspace selection, local retrieval, reviewed pairs, diff and version-checked note additions. Revocation during retrieval was covered. Claim context remains inconsistent. | [48125](#task-48125), [48126](#task-48126) |

**Division of responsibility.** The server's `tldw_Server_API/app/api/v1/endpoints/research_radar.py` exposes gated operations under `/api/v1/watchlists/academic` for preview, monitors, matches, cards, retry, briefing, exploration, passage resolution, handoff, citation watches, feedback, ranking and publication trends. Its `core/DB_Management/research_radar.py` uses owner and Watchlist membership, monitor links and baseline suppression. Reuse those routes if remote operation is approved. No Chatbook Python references to `watchlists/academic`, `academic_monitor_id` or `radar_daily_v1` were found. There is no evidence of duplicate server polling or a second remote scheduler in these paths.

The local design intentionally retains shared subscriptions, source-level choices, a separate briefing clock per list, first-discovery periods, private Library comparison and an explicit versioned local note save. The server compares two publication periods across active topic monitors. Chatbook compares three discovery periods in one source. Reuse cases for date coverage, immutable provenance and stale review rejection across projects. Do not copy the server database, Studio prototype, daily delivery machinery or provider credentials. DOAJ, a remote client and a systematic review engine remain outside this spec.

ADR required: no
ADR path: [ADR-418](../../../backlog/decisions/418-research-radar-source-ownership.md), [ADR-419](../../../backlog/decisions/419-radar-evidence-revisions.md), [ADR-420](../../../backlog/decisions/420-radar-reviewed-evidence.md)
Reason: This audit records observed differences under existing decisions. Each implementation needs its own ADR assessment before changing any contract.

## Findings

The probes used the [SQLite watch fixture](../../../Tests/Subscriptions/test_radar_collection.py), [scripted provider and briefing helpers](../../../Tests/Subscriptions/test_radar_final_audit.py), [recording queue](../../../Tests/Subscriptions/test_radar_revisions.py) and [paper fixtures](../../../Tests/Subscriptions/test_radar_review.py). Each numbered case includes the inputs and observed outcome. Priority reflects the impact if the case occurs. These fixtures provide no estimate of production frequency.

### TASK-48124

High · [Keep unusable analysis blocked after relinking](../../../backlog/tasks/task-48124%20-%20Research-Radar---Keep-unusable-analysis-blocked-after-relinking.md)

**Unusable output becomes eligible without Retry.** Enable a 5,000-token, USD 1 local route with a recording model returning malformed text. After one step the job was `unusable, 1`. Remove the final membership, add the watch back, resume it and enable the same model. The job went through `cancelled, 1` and `pending, 1`. The next step sent the same input again and left `unusable, 2`. The recording model received two calls. The user explicitly re-enabled analysis but never selected Retry. No real provider was billed.

[Final detachment](../../../tldw_chatbook/Subscriptions/watchlist_bundle_service.py#L232) cancels every non-done job. [Discovery](../../../tldw_chatbook/Subscriptions/radar_analysis.py#L220) reactivates cancelled jobs with attempts remaining. Keep the terminal response distinction through membership changes. Preserve the local cost and lease checks. The server already owns its separate match retry action.

### TASK-48125

High · [Keep negation and qualifiers in reported findings](../../../backlog/tasks/task-48125%20-%20Research-Radar---Keep-negation-and-qualifiers-in-reported-findings.md)

**A cropped negation reaches two other outputs.** For an abstract containing “We found no evidence that Recall improved.” supply `Recall improved.` as the findings field. [Pair verification](../../../tldw_chatbook/Subscriptions/radar_pairs.py#L47) rejected it. [The note addition](../../../tldw_chatbook/Subscriptions/radar_synthesis.py#L59) still read “Reported finding · Recall improved. (abstract 51–67)”. With the discovery time in the briefing window, the reopened report displayed that substring under exact quotations without the negation. The cited offsets were accurate. The meaning changed.

Use one local check for finding context across cards, prompts, reports and synthesis. Compare with server `core/Watchlists/academic_cards.py::verify`, which rejected the fragment and accepted the complete affirmative control. Preserve the distinction between a resolvable location and a supported claim.

### TASK-48126

High · [Check full study context before suggesting comparisons](../../../backlog/tasks/task-48126%20-%20Research-Radar---Check-full-study-context-before-suggesting-comparisons.md)

**The other fields can still manufacture comparability.** Use different works with the same question “Does sleep help?” and intact finding “Recall improved.” Supply `adults` and `randomized trial` as the two extracted fields. With young adults on both sides, the second method `nonrandomized trial` produced a replication suggestion. Changing just the population from young to older adults also produced replication. Identical contexts produced the expected positive control.

[The parser](../../../tldw_chatbook/Subscriptions/radar_cards.py#L53) finds the first substring and [the comparison](../../../tldw_chatbook/Subscriptions/radar_pairs.py#L83) compares those fragments. The server verifier rejected the embedded method excerpt. Check population, method and intervention context before offering a direction. Revalidate old judgments under the corrected rule.

### TASK-48127

High · [Unify provider work identifiers before counting pages](../../../backlog/tasks/task-48127%20-%20Research-Radar---Unify-provider-work-identifiers-before-counting-pages.md)

**Provider identity differs between pages and storage.** Return a DOI-less OpenAlex paper with the same title and landing URL on two successive checks. Use `https://openalex.org/W1` followed by `W1`. Real OpenAlex normalization with stubbed transport produced one new item on each run and two works. A two-row page with those forms also passed as complete. Server `core/Research/discovery/monitoring.py::_record_fingerprint` returned `4bb48e76f19de6ebed7d59d4` for both and rejected an invalid ID.

A dated arXiv page with `/abs/2601.01234v1` and `/abs/2601.01234v2?ref=feed` also passed as complete. [Local identity](../../../tldw_chatbook/Research_Interop/radar.py#L187) recognizes the version only at the end of the raw string. Require safe provider-specific forms or classify the page as inconsistent. Preserve provenance and handle ambiguous stored aliases conservatively. Extend contract v1 beyond plain arXiv IDs.

### TASK-48128

High · [Reject contradictory academic coverage dates](../../../backlog/tasks/task-48128%20-%20Research-Radar---Reject-contradictory-academic-coverage-dates.md)

**A contradictory date can close a window.** Use a real OpenAlex adapter with a stubbed one-result response, publication date `2019-02-01`, clock `2026-12-10` UTC and seven-day lookback. Collection inserted one item. The receipt showed `provider_dates=['2019-02-01']`, start December 4, end December 10, state complete and through December 10. [The date projection](../../../tldw_chatbook/Subscriptions/radar_collection.py#L104) records the contradiction but [the commit](../../../tldw_chatbook/Subscriptions/radar_collection.py#L372) advances.

Use the actual capability of each provider. A 2019 publication deposited at Crossref in December 2026 can legitimately fall inside an update window. Server `core/Research/discovery/adapters.py` has its own request filters. This probe tested Chatbook's handling of a contradictory response, without assuming the server rejects the same response.

### TASK-48129

Medium · [Distinguish absent abstracts from substantive revisions](../../../backlog/tasks/task-48129%20-%20Research-Radar---Distinguish-absent-abstracts-from-substantive-revisions.md)

**A missing abstract produces a false change and a second alert on restoration.** For the same OpenAlex ID, DOI and title send `Original evidence.`, then null, then the original string. Insert counts were 1, 1, 1. The current reader text became empty on the middle check. A later genuinely different abstract produced an event as expected.

[Input binding and revision detection](../../../tldw_chatbook/Subscriptions/radar_history.py#L284) compare an absent value as empty text. Preserve each retrieval and distinguish unavailable content from an explicit change or withdrawal. Avoid claiming that previously observed evidence is freshly verified.

### TASK-48130

Medium · [Group equivalent revision events in briefings](../../../backlog/tasks/task-48130%20-%20Research-Radar---Group-equivalent-revision-events-in-briefings.md)

**Revision events bypass the discovery grouping.** Put two independent watches for one DOI into one list. Generate a digest with a recording model, change the abstract in both watches, then generate again. Both selections retained two briefing links. The initial prompt had one academic block. The revision prompt had two blocks, repeated “Abstract changed.” twice and contained zero occurrences of the new abstract. Keep both source events in the reader. Group equivalent evidence once at selection time.

[Annotation](../../../tldw_chatbook/Subscriptions/radar_briefing.py#L354) recognizes events through change-item links, but only observations enter the work grouping. Reuse the existing selection and links. The server's membership deduplication has different baseline and ownership semantics.

### TASK-48131

Medium · [Resolve saved report passages by original job](../../../backlog/tasks/task-48131%20-%20Research-Radar---Resolve-saved-report-passages-by-original-job.md)

**An intact historical source becomes unverifiable after changing the model.** For unchanged text “First sentence. Second sentence.” store the first sentence from model m and publish a report. An hour later authorize model m2 and store the second sentence. Both jobs remained done. The old report went from showing the first sentence to “Verification unavailable” without an editorial, membership or input change. It did not substitute the new quote.

[Report resolution](../../../tldw_chatbook/Subscriptions/radar_briefing.py#L151) checks the saved key against [one latest card per item](../../../tldw_chatbook/Subscriptions/radar_analysis.py#L63). Resolve the exact authorized historical key when still valid. Continue failing closed on lost access or changed evidence.

### TASK-48132

Medium · [Align coverage across Read and empty or populated reports](../../../backlog/tasks/task-48132%20-%20Research-Radar---Align-coverage-across-Read-and-empty-or-populated-reports.md)

**Two coverage calculations disagree.** Start with a successful arXiv and OpenAlex check. Both summaries initially said complete. Simulate a partial restore by deleting only the arXiv progress row in the disposable database. [Read](../../../tldw_chatbook/Subscriptions/radar_collection.py#L613) still returned complete and a populated briefing had no coverage warning. [The empty receipt](../../../tldw_chatbook/Subscriptions/radar_briefing.py#L35) said incomplete and identified arXiv as unchecked.

The empty path enumerates configured providers. The reader path enumerates available cursors. Share one coverage decision and keep presentation specific to each surface. This was a fault-injection case. No spontaneous loss of a cursor was observed.

### TASK-48133

Low · [Avoid repeated validation of collected publications](../../../backlog/tasks/task-48133%20-%20Research-Radar---Avoid-repeated-validation-of-collected-publications.md)

**The normal path validates each publication three times.** Wrap the same [publication constructor](../../../tldw_chatbook/Research_Interop/radar.py#L200) with a counting spy in both importing modules. A single valid OpenAlex result triggered three calls, once in dated preview validation, again in [window validation](../../../tldw_chatbook/Subscriptions/radar_collection.py#L248) and again in [persistence](../../../tldw_chatbook/Subscriptions/radar_collection.py#L275). The second check also made three calls for one row.

Reuse validated immutable evidence within a single fetch. Keep independent validation for untrusted adapters and independent authority checks at commit. This measures duplicate calls only. No wall-clock regression was established.

## Verification record

**47 targeted tests passed** in 119.64 seconds. The two offline release settings, recovery admission, mixed providers, revision history, discovery periods, passage checks and workspace revocation were included. I also ran 11 diagnostic scenarios across three temporary probe files. The diagnostic counts and values above are observations of current behavior, separate from the regression-test pass count. No full-suite, live provider, paid model or deployed server claim is made.

```sh
.venv/bin/python -m pytest -q \
  Tests/Subscriptions/test_radar_contract.py \
  Tests/Subscriptions/test_radar_recovery.py \
  Tests/Subscriptions/test_radar_release.py \
  Tests/Subscriptions/test_radar_insights.py::test_equal_periods_unique_works_and_cooccurrence \
  Tests/Subscriptions/test_radar_review.py::test_scope_revocation_during_retrieval_rejects_late_result \
  Tests/Subscriptions/test_radar_final_audit.py::test_cropped_or_ambiguous_finding_cannot_support_a_judgment \
  Tests/Backup_Recovery/test_activation_radar.py
```

The [offline comparator](../../../scripts/compare_research_radar_contract.py) ran against the selected server worktree using its Python dependencies. The [19 existing examples](../../../Tests/Subscriptions/fixtures/research_radar_contract_v1.json) produced six expected differences and zero failures. The differences concern five DOI punctuation or encoding cases and one repeated passage with an explicit server offset. The additional OpenAlex and method examples above are outside that fixture. Use a trusted checkout and the server's Python environment to reproduce the original comparison.

```sh
/path/to/server-venv/bin/python scripts/compare_research_radar_contract.py --server-root /path/to/tldw_server
```

The server controls support a shared offline test vocabulary. They provide no reason to import server internals at Chatbook runtime. The previous [ownership table and routing details](2026-12-20-research-radar-final-audit.md#server-ownership-and-duplication) remain applicable at the audited head.

## Verification for tasks 48124 through 48128

21 December 2026 · [Regression cases](../../../Tests/Subscriptions/test_radar_reaudit.py) · [Shared examples](../../../Tests/Subscriptions/fixtures/research_radar_contract_v1.json) · [Operating guide](../../User_Guide/watchlists.md#follow-papers-with-research-radar)

| Task | Result and evidence |
| --- | --- |
| [48124](#task-48124) | Detaching the last membership preserves unusable jobs. Recording-model tests cover all three removal paths, surviving membership, reattachment after restart, unsent work, daily charges and the attempt ceiling. |
| [48125](#task-48125) | Read, briefing inputs, reopened Reports, exports and note drafts use the same passage check. Cropped, ambiguous, title-only and cutoff findings are withheld. An intact qualified finding retains its exact offsets. Existing notes and model fingerprints stay unchanged. |
| [48126](#task-48126) | Incomplete method, sample and question labels prevent a suggestion. Tests cover embedded words, age groups, intervention qualifiers, repeated text and different sample counts. Old confirmations are excluded from current reports and proposed additions. |
| [48127](#task-48127) | The same OpenAlex work cannot occupy two page slots or create a second work through direct observation. Tests cover frozen continuations, repeated and distinct identifiers, split aliases, and decorated arXiv URLs followed by a clean revision with the original link and reading status preserved. |
| [48128](#task-48128) | A date outside the frozen interval blocks that provider before insertion. Preview, Runs, Reports and a retry after reopening agree on incomplete coverage. Tests include UTC offsets, both endpoints, partial and missing dates, and a recent Crossref deposit of an older publication. |

**Server comparison.** The dedicated `codex/research-radar-phase1` checkout reached `0ba00076e8c1d1d462c06a8f16f3165fa26d2698`. The server's Studio work had no changes to the compared identity, monitoring, adapter or evidence functions since the audit. The local server remote-tracking revision `7314cb00819` still lacked the dedicated monitoring and card modules. The existing offline comparator exercised the dedicated implementation with its Python environment. All 24 examples met expectations, including five known DOI differences and one repeated-sentence difference. The server can verify a supplied occurrence by offset. Local cards omit the occurrence and abstain. Chatbook made no live requests and introduced no server runtime dependency.

**Checks.** Overlapping targeted runs included 177 passing collection, adapter, database and keyboard tests and 143 passing analysis, recovery, release and related tests. Two overlapping runs encountered `bootstrap_creation_unsettled` in backup storage admission on separate tests. Both passed again with isolated temporary storage. The last serial check covered all 44 re-audit cases plus six related controls. Ruff lint, formatting, the repository lint baseline and whitespace checks passed. Bandit reported five pre-existing findings on unchanged lines, comprising four SQL construction warnings on constants or bound placeholders and the existing arXiv XML parser warning. No dependencies, licenses, schema versions or server files changed.

## Verification for tasks 48129 through 48133

21 December 2026 · [Cross-project regression tests](../../../Tests/Subscriptions/test_radar_reaudit_completion.py) · [Watchlists guide](../../User_Guide/watchlists.md#follow-papers-with-research-radar)

| Task | What changed | Evidence |
| --- | --- | --- |
| [48129](#task-48129) | A missing abstract leaves the last supplied text and link in place. The record is unavailable for new analysis, comparisons and verified quotations until that supplier returns usable evidence. | The original, missing and unchanged sequence now inserts 1, 0 and 0 reader items. A genuinely different abstract after a gap adds one event. Tests cover a second supplier, restart, an excluded title, explicit retraction and an already queued job. |
| [48130](#task-48130) | Equivalent revisions share one prompt excerpt by resolved work, version and normalized abstract. The queued selection leads. Source receipts and item links remain separate. | Two watches yielded two event rows and one revision block. A failed model call left the watermark alone. Replay was empty after successful publication and a second list retained its own selection. Different revisions still produced two blocks. Equal text from separate versions and separate retractions also stayed distinct. |
| [48131](#task-48131) | Report passages resolve by item and saved job key. The latest card remains the default for new selections. | Two different model routes on the same text produced different verified quotations. Both survived a single batched read after restart. Export rechecked membership, and malformed output was withheld. Existing tests cover deleted items, changed inputs, versions and editorial warnings. |
| [48132](#task-48132) | All views evaluate the configured provider list. The report formatter includes local source and run IDs and safe status labels. | Removing one cursor made the watch incomplete across Read, empty and populated reports. A fresh receipt restored coverage. Missing check time, an unreadable cursor and an identifier conflict all withheld completion. |
| [48133](#task-48133) | Dated validation binds a frozen set of publications to its provider, row snapshot and UTC window. The collector still checks continuation, authority and the profile revision. | Instrumentation fell from three publication constructions to one per accepted row, including after page one. Each independent preview and check rejected a malformed link after one construction. The adapter rejected an invalid DOI before construction. Replacing validated rows or editing the profile during fetch could not publish them. |

**Server coordination.** Reviewed the dedicated server implementation at `a0b4b346e7c86afa3ce36a91018c9998688a93ea`. The local remote-tracking branch `origin/dev` at `b4b891ee9fe` still lacked the dedicated modules. In the server's `app/core/DB_Management`, `research_radar.py::_observe` keeps per-monitor observations and watchlist membership separate. `research_radar_briefings.py::cover` reserves previously uncovered matches. `research_radar_cards.py::card` supports a specific authorized observation. `Watchlists/academic_delivery.py::briefing_items` checks each claim against that observation. Chatbook uses its existing source receipts, per-list watermark and job references. The server owns its scheduler, coverage ledger and delivery. No server edits, schema changes, new dependencies or live provider requests were needed.

The existing [offline comparator](../../../scripts/compare_research_radar_contract.py) ran against that checkout's actual implementation. All 24 examples met their expected outcomes, including the six documented local/server differences. This comparison covers provider identities, DOI handling and passage boundaries. Local SQLite tests exercise the five fixes above.

**Local checks.** The targeted run passed 101 tests across the re-audit, revisions, provider windows, collection, Phase 2, release, offline contract, briefing, authority and preview cases. A separate three-case run covered version changes during report lookup and the distinct-version and retraction controls added after the wider run started. These runs overlap. The expanded re-audit file now has 11 cases. Ruff lint and formatting, the repository lint baseline, Bandit at medium severity and confidence on the seven touched Python files, and whitespace checks passed. No timing speedup is inferred from the construction counts.
