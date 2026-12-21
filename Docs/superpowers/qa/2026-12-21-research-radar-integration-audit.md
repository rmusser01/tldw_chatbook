# Research Radar integration audit

21 December 2026 · [Original design](../specs/2026-12-20-research-radar-design.md) · [Previous closure and verification](2026-12-21-research-radar-closure-audit.md) · [User guide](../../User_Guide/watchlists.md#follow-papers-with-research-radar)

## Decision

Keep the change in draft. Resolve the three high-priority findings before relying on paid analysis or cited Library comparisons. A lower budget can miss a reserved send, a denied request can consume a retry or budget, and a paper can show a quotation from a different version of its abstract. The other three findings cover calendar recovery and repeated database reads. All six are open. The tests for the previous closure findings exercise different boundaries.

| Priority | Task | Why it matters |
| --- | --- | --- |
| High | [TASK-48211](#task-48211) | A new spending limit must take effect before the model request. |
| High | [TASK-48212](#task-48212) | A request stopped before the call must preserve its budget and retry allowance. |
| High | [TASK-48213](#task-48213) | The quoted finding and the displayed source must agree. |
| Medium | [TASK-48210](#task-48210) | A damaged upper bound can stop an entire watch. |
| Medium | [TASK-48214](#task-48214) | Shared papers are checked again for each pair in a review. |
| Medium | [TASK-48215](#task-48215) | Paper history evaluates the same notices twice per opening. |

## Design coverage

| Original requirement | Evidence reviewed in the integrated tree | Remaining limits |
| --- | --- | --- |
| Phase 1 · preview and approval | [Provider adapter](../../../tldw_chatbook/Research_Interop/radar.py) and [dialog tests](../../../Tests/Watchlists/test_radar_dialog.py) cover local routing, explicit previews, disambiguation, shared edits and keyboard navigation. | External metadata service behavior was simulated. |
| Phase 1 · collection and delivery | [Collection](../../../tldw_chatbook/Subscriptions/radar_collection.py) uses existing source claims, overlapping windows and separate coverage. [Briefing integration](../../../tldw_chatbook/Subscriptions/briefing_service.py) validates reviewed scope before generation, groups stored evidence and rechecks at publication. | Calendar extremes remain unsafe. The application must be running to collect. |
| Phase 2 · identity, events and analysis | [Evidence history](../../../tldw_chatbook/Subscriptions/radar_history.py), [analysis leases](../../../tldw_chatbook/Subscriptions/radar_analysis.py) and [passage validation](../../../tldw_chatbook/Subscriptions/radar_cards.py) preserve source identity, supersession and review of changed paid inputs. | The last admission step and the History view have distinct gaps below. |
| Phase 2 · ranking and trends | [Ranking and trend tests](../../../Tests/Subscriptions/test_radar_insights.py) cover exclusions, seeds, reversible votes, denominators, backfill and co-occurrence. | The held-out corpus is synthetic. No evidence here establishes live recall or ranking gains. |
| Phase 3 · Library, comparisons and notes | [Review tests](../../../Tests/Subscriptions/test_radar_review.py) exercise explicit local scope, withdrawal, comparable pairs, optimistic saves, selective append and repeated acceptance. | Evidence selection can mix two commits. Resolving overlapping pairs repeats work. Wording overlap remains limited to the authorized corpus. |

## Server comparison

- Compared Chatbook against fetched `rmusser01/tldw_server` [dev at c3d4e5d8ce2](https://github.com/rmusser01/tldw_server/tree/c3d4e5d8ce20d9f82c79465856bddf3784f2ee03). The final dev update changed ingestion source identity. The Research discovery and Watchlists implementations did not change relative to `a84849a9c68`. No published branch matching `*radar*` was visible at the check.
- Inspected the dedicated sibling worktree `tldw_server2/.worktrees/research-radar-phase1` through `1e4ff9dd3a1a8328a5f4a257c7719024b596b4e7`. Since `a2dc28b385f`, TASK-16945 makes absent legacy analysis consent default to off and updates pilot evidence, recovery tests and runbooks. Chatbook already requires an enabled settings row for analysis. The server rehearsal does not establish deployment or grant local execution authority.
- Under the server's `tldw_Server_API/app/core`, `Watchlists/academic_monitor.py` owns remote occurrences and continuation recovery. `DB_Management/research_radar_cards.py` checks the current request and authorization in `CardStore.begin` before charging. `research_radar_briefings.py` freezes selections, ranking and trends expose their own snapshots, and `research_radar_handoff.py` checks Workspace handoff claims. Keep those server services and credentials on the server. Chatbook owns its local subscriptions, token and cost limits, private judgments and note versions under [ADR-418](../../../backlog/decisions/418-research-radar-source-ownership.md), [ADR-419](../../../backlog/decisions/419-radar-evidence-revisions.md) and [ADR-420](../../../backlog/decisions/420-radar-reviewed-evidence.md).
- The [contract comparator](../../../scripts/compare_research_radar_contract.py) ran 24 cases against that dedicated checkout. Five DOI normalization differences and one passage difference matched the [existing fixture](../../../Tests/Subscriptions/fixtures/research_radar_contract_v1.json). Zero unexpected failures. This checks the named primitives only. Importing server Jobs, a second scheduler, a second approval ledger or a cross-owner evidence cache would duplicate existing work.

## Findings and reproduction

Use the real SQLite `setup` and scripted `check` in [collection tests](../../../Tests/Subscriptions/test_radar_collection.py), the recording `worker` and `usage` in [closure recovery](../../../Tests/Subscriptions/test_radar_closure_recovery.py), and the `paper` fixture helper in [review tests](../../../Tests/Subscriptions/test_radar_review.py). Each probe starts with a fresh database. No live providers or model billing were involved.

### TASK-48210

[Recover provider windows outside safe calendar bounds](../../../backlog/tasks/task-48210%20-%20Research-Radar---Recover-provider-windows-outside-safe-calendar-bounds.md) · Phase 1

After a complete empty check with arXiv and OpenAlex on 10 December, advance the clock one day. Change only the stored arXiv cursor's start, end and through dates to `9999-12-31`. Both subsequent checks failed. OpenAlex was called twice but its stored through date stayed at 10 December. The invalid arXiv bound also survived. A same-day probe had reported quiet before the first failure.

[Window validation](../../../tldw_chatbook/Subscriptions/radar_collection.py) catches malformed and reversed bounds. A well-ordered date can still overflow when `_window` adds the lookback. Reuse the existing isolated recovery path and test arithmetic on both ends of the calendar. Preserve valid evidence under ordinary clock skew.

### TASK-48211

[Honor reduced analysis limits](../../../backlog/tasks/task-48211%20-%20Research-Radar---Honor-reduced-analysis-limits-before-sending-a-reserved-job.md) · Phase 2

Enable local model `m` at 30,000 tokens and USD 1. In the policy callback, reauthorize that same route with one token and USD 0.000001. The worker called the recording model once and marked the job done. Its reservation was 969 tokens and USD 0.001353. The probe changed both limits together. Test each separately when fixing this.

[AnalysisQueue](../../../tldw_chatbook/Subscriptions/radar_analysis.py) checks limits in `claim`. Its last `_current` check validates the route, lease, input and notices without comparing the new limits. Reconcile the existing reservation with current approval before dispatch, counting it once. Preserve accounting for requests already sent.

### TASK-48212

[Release attempts stopped before invocation](../../../backlog/tasks/task-48212%20-%20Research-Radar---Release-unsent-attempts-when-final-admission-or-consent-changes.md) · Phase 2

Using the same starting budget, let initial admission succeed and have the synchronous final `execution_scope` yield false. The model saw zero calls. Usage retained 969 tokens and USD 0.001353 and the job entered retry with one attempt. In a separate run, disabling analysis in the policy callback returned usage to zero but left one attempt on the cancelled job.

The worker sets its dispatch flag before [the activation gate](../../../tldw_chatbook/Subscriptions/radar_execution.py) calls the provider. Disabling also clears the lease before attempt reversal. Distinguish proven non-invocation from an exception after the call starts. Keep the existing recovery gate and lease ownership checks. Never refund an ambiguous send.

### TASK-48213

[Keep Library evidence in one snapshot](../../../backlog/tasks/task-48213%20-%20Research-Radar---Resolve-Library-cards-and-source-text-from-one-SQLite-snapshot.md) · Phase 3

After `cards_with_notices` returned, a second SQLite connection committed a replacement abstract before [papers_for](../../../tldw_chatbook/Subscriptions/radar_review.py) fetched paper text. The result contained “Replacement abstract.” alongside the old finding “Recall improved.” The next independent read correctly withheld the card. This demonstrates an inconsistent intermediate result. It does not establish that a stale note was saved.

[SubscriptionsDB.transaction](../../../tldw_chatbook/DB/Subscriptions_DB.py) alone need not start a read transaction. Use the existing `artifact_read_snapshot` boundary for coherent resolution. Keep fresh checks across comparisons and publication. Release the read before waiting on Library services or user input.

### TASK-48214

[Batch overlapping pair reads](../../../backlog/tasks/task-48214%20-%20Research-Radar---Batch-evidence-reads-for-overlapping-reviewed-paper-pairs.md) · Phase 3

Open all six combinations of four distinct card-backed papers. Trace only [current_pairs](../../../tldw_chatbook/Subscriptions/radar_pairs.py) with SQLite's trace callback. Six pairs caused six notice queries, six job selections and twelve paper-detail queries. The single-selection fix in the prior audit still works, but each pair starts its own resolution.

Resolve the distinct selected inputs in bounded groups per source. Reuse the existing comparison and fingerprint rules. Preserve the selection limit for interactive review and recheck independently on publication and note acceptance.

### TASK-48215

[Use one evidence read in Paper history](../../../backlog/tasks/task-48215%20-%20Research-Radar---Share-current-warnings-and-card-eligibility-in-Paper-history.md) · Phase 2

Trace [radar_details._read](../../../tldw_chatbook/UI/Watchlists_Modules/radar_details.py) for one paper with a ready card. Two statements contained `selected(id,original)`. The first came from `ready_cards`, the second from the explicit `notices_for` lookup. The duplicate was measured. A conflicting warning during an intervening commit remains a risk to test.

Use the existing `cards_with_notices` result for both decisions in one read snapshot. Keep historical results separate and repeat verification on reopening.

## Integration and verification

The completed implementation came from the working tree at `9eaa21f958`. The isolated branch started at Chatbook `0c3af114d5`. The move to `87eb18e611` changed a separate sync test and its task. The preview task moved from the already occupied TASK-47561 to TASK-47559 and the three Radar decisions moved from 410–412 to 418–420. The existing tasks and decisions on dev keep their original identifiers.

The integration reuses dev's reviewed briefing scope and generation approval helper. A shared Chat history v91 catalog initially classified as unrecognized once Radar tables were present. The existing historical catalog lookup now follows exact installed predecessor mappings for Subscriptions versions 5 through 10. A direct replay recognized all six versions and retained the matching primary history. No new migration or server schema was required for this integration.

The integrated tree uses the existing generation review for restored subscriptions and preserves reviewed scope checks on briefings. Two post-await lookups in the preview dialog now handle a removed subtree. The focused Textual worker scan found no unguarded lookups in the five Radar UI modules. Both targeted dialog retests passed.

The Backlog checks accepted all task IDs, task files and ADR numbers. All 75 Radar task records have local references that resolve. All 39 added Python files passed Ruff lint and formatting. The changed existing files have the same 20 Ruff diagnostics by file, code and message as the base. The four affected database modules stayed within their mypy baselines. The existing module size ceilings were preserved. Bandit reported two B608 warnings in `RadarStore.conflict_counts` and `RadarStore.conflicts`. Both join a fixed common table expression to fixed SQL. The source, limit and offset are bound values. No warning suppression was added.

Two complementary Radar runs passed 97 and 146 tests. A separate run passed 33 restore, approval, migration and briefing cases. A further 82 checks covered migrations, provider adapters, concurrent collection and Watchlists dialogs after integration. Another 16 covered scheduling, failure handling, Reports and design tokens. The five runs overlap. Collecting their combined selection with repeated files removed yielded **349 distinct tests**, all passing. Five separate diagnostic scenarios reproduced the open findings with scripted providers, a recording model and disposable SQLite databases. They are audit observations and are excluded from the regression counts.
