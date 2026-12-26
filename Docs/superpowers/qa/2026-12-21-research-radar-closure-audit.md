# Research Radar closure audit

21 December 2026 · [Original three-phase design](../specs/2026-12-20-research-radar-design.md) · [Previous re-audit](2026-12-20-research-radar-cross-project-reaudit.md) · [Operating guide](../../User_Guide/watchlists.md#follow-papers-with-research-radar)

**Implementation update** · All eight findings have been addressed. The findings below describe the original audit snapshot. See [briefing and Library verification](#implementation-verification) for TASK-48163 through TASK-48165 and TASK-48168 through TASK-48169, and [recovery and analysis verification](#recovery-and-analysis-verification) for TASK-48166, TASK-48167 and TASK-48170.

## Original decision

The three phases have working paths. Eight narrower findings remain after the 61 completed Radar tasks. Start with revision publication and historical warnings. A later provider check can reverse the conclusion while the original, now stale, interpretation remains visible. The other high-priority findings affect which evidence readers see and what the Library calls possibly novel.

This review adds QA evidence and backlog entries only. [ADR-433](../../../backlog/decisions/433-research-radar-source-ownership.md), [ADR-419](../../../backlog/decisions/419-radar-evidence-revisions.md) and [ADR-420](../../../backlog/decisions/420-radar-reviewed-evidence.md) already define the ownership and verification rules. No new architectural decision was needed.

## Scope and design coverage

| Design area | What the current path does | Residual finding |
| --- | --- | --- |
| Phase 1 · preview, creation, scheduling and recovery | Explicit scoped previews, revisioned profiles, shared source claims, per-provider frozen windows, restart, retry, Read and Runs. The narrow-terminal tests exercise mixed lists and focus recovery. | A malformed persisted window stops healthy peers. [48166](#task-48166) |
| Phase 1 · identity and briefings | Aliases preserve source observations. Briefings have independent per-list selection, queued priority, watermarks, coverage warnings and links to the selected rows. | Grouping can suppress a numbered version when an unversioned record is present. [48165](#task-48165) |
| Phase 2 · publication history, analysis and evidence | Retrieval receipts distinguish missing text, substantive changes and editorial events. Analysis uses leases, consent and daily limits. Reports resolve retained jobs and passages. | Revision publication and historical attribution need a common evidence check. [48163](#task-48163), [48164](#task-48164). The queue can spend budget on an unusable result. [48167](#task-48167) |
| Phase 2 · search, ranking and trends | Identity filters and Crossref extend the initial provider pair. Source-specific votes, seeds, lexical fallback, discovery-period denominators and exclusions remain distinct from editorial decisions. | No additional defect established in these paths. The [ranking fixture](../specs/2026-12-20-research-radar-design.md#local-ranking-evaluation) is synthetic. |
| Phase 3 · selected Library material and synthesis | Local workspace checks, explicit consent, chunked comparison, reviewed pairs, versioned proposals and selective append preserve user control. | Review can miss exact wording or omit a qualifying clause. [48168](#task-48168), [48169](#task-48169) |
| Across phases · repeated work | Both card resolution and its surrounding view evaluate editorial state. | Identical queries within one read. [48170](#task-48170) |

## Server comparison and reuse

Chatbook was inspected in the working tree based on `9eaa21f958`, including uncommitted Radar files. Two server baselines matter.

- GitHub `rmusser01/tldw_server` [dev snapshot](https://github.com/rmusser01/tldw_server/tree/43e5bbf774497673d9b02d602c889dc4a6797ed5) contains Research discovery, including [identity](https://github.com/rmusser01/tldw_server/blob/43e5bbf774497673d9b02d602c889dc4a6797ed5/tldw_Server_API/app/core/Research/discovery/identity.py) and adapters. No dedicated Radar files appeared in that tree. No remote head matched `*radar*` at the check. The advance from `2da57e13f16` changed MCP note task pagination and the separate Reading List digest claim in Collections. The Research discovery and Watchlists paths were unchanged.
- The same-origin local checkout `tldw_server2/.worktrees/research-radar-phase1` on `codex/research-radar-phase1` advanced from `a0b4b346e7c` to `f5a6dbeffd4b718b48182ed69b7a591e32cbe556` during review. The latter commit adds the pilot assessment script, fixture, tests and runbook updates. Server TASK-16943 distinguishes simulated evidence from rollout approval. No deployed endpoint was assumed.

| Concern | Server branch evidence under `tldw_Server_API/app/` unless indicated | Reuse boundary |
| --- | --- | --- |
| Collection and scheduling | `api/v1/endpoints/research_radar.py`, `core/Watchlists/academic_monitor.py`, `core/DB_Management/research_radar.py` | Reuse monitor and match routes if remote operation is later authorized. Preserve the existing local Watchlist claim, recovery approvals and per-source storage. |
| Evidence, selection and delivery | `core/Watchlists/academic_cards.py` checks the observation ID. `academic_delivery.py::briefing_items` selects claims for that observation. `core/DB_Management/research_radar_briefings.py` owns server coverage. | Apply the same identity principle to local receipts. Keep the local per-list watermark and editorial checks. No second delivery engine or cross-account card cache. |
| Ranking, trends and review | `core/Watchlists/academic_ranking.py`, `academic_trends.py`, `academic_passages.py` and server `Docs/Design/Research_Radar_Review_Changes.md` | Share examples for provenance, scope and stale revisions. Server publication periods differ from local discovery periods. The account-bound Studio proposal prototype works in memory. Chatbook already owns explicit optimistic local note edits. |

A search of Chatbook Python sources found no references to `watchlists/academic`, `academic_monitor_id`, `watchlists_radar_v1` or `radar_daily_v1`. The audit found no evidence of a second server poller. Similar responsibilities in different authority domains do not justify copying server workers, credentials or tables. The [contract comparator](../../../scripts/compare_research_radar_contract.py) is the existing cross-project check.

## Findings and reproduction

Use the [collection fixture](../../../Tests/Subscriptions/test_radar_collection.py), [scripted pages and publisher](../../../Tests/Subscriptions/test_radar_final_audit.py) and [review fixtures](../../../Tests/Subscriptions/test_radar_review.py) with disposable SQLite databases. The observations below are from additional offline probes. Their purpose was to expose behavior outside the checked-in regressions.

### TASK-48163

High · [Withhold stale revision conclusions at briefing publication](../../../backlog/tasks/task-48163%20-%20Research-Radar---Withhold-stale-revision-conclusions-at-briefing-publication.md)

**A second revision during generation escapes the publication check.** Configure OpenAlex alone. On the same record and DOI, collect A (“Initial evidence.”), publish item 1, then collect B (“Treatment improves survival.”). Start a briefing with an async recording model and wait for its prompt. While it is suspended, collect C (“Treatment reduces survival.”). Resume the model with “Treatment improves survival [item 2]”. These are synthetic strings.

The prompt contained B. Three receipts linked original item 1 to change items null, 2 and 3. The published report included B’s interpretation and advanced to item 2. [Annotation](../../../tldw_chatbook/Subscriptions/radar_briefing.py#L329) reads the revised abstract from the receipt. [Publication](../../../tldw_chatbook/Subscriptions/radar_briefing.py#L267) compares the reader event’s title and content. A second change leaves that event text intact. Reuse source-specific receipt identity and the existing [transactional recheck](../../../tldw_chatbook/Subscriptions/briefing_service.py#L875) for every represented item.

### TASK-48164

High · [Warn when a saved revision report has newer evidence](../../../backlog/tasks/task-48164%20-%20Research-Radar---Warn-when-a-saved-revision-report-has-newer-evidence.md)

**Earlier revision reports lack the historical warning.** In a separate run, finish publishing B before collecting C. Open both reports with `report_with_warnings`, then revalidate each with `refresh_for_export`. The discovery report gained “Historical report” in both views. The revision report still began with “Unverified model interpretation” in both views. That generic heading gives no indication of the subsequent change.

[The report query](../../../tldw_chatbook/Subscriptions/radar_briefing.py#L149) joins the selected ID to `radar_evidence.item_id`. Revision selections are stored in `change_item`. Reuse the original-item mapping in [notice resolution](../../../tldw_chatbook/Subscriptions/radar_history.py#L197) and distinguish later substantive evidence from the receipt being cited. Keep historical bodies unchanged. This task covers already published reports independently of the in-flight check.

### TASK-48165

High · [Keep ambiguous version evidence separate in discovery briefings](../../../backlog/tasks/task-48165%20-%20Research-Radar---Keep-ambiguous-version-evidence-separate-in-discovery-briefings.md)

**An unversioned abstract displaced a known version.** Create three independent watches on one list. Supply the same DOI with arXiv IDs `2601.01234v1`, `2601.01234v2` and OpenAlex `W1`. Return a different abstract for each. All three observations resolved to work 1, with versions `1`, `2` and empty. The prompt included two blocks. Item 3 led a block matching items 3 and 1, with only the unversioned text. Item 2 had its own block. All three links were saved and the watermark reached 3.

[Discovery grouping](../../../tldw_chatbook/Subscriptions/radar_briefing.py#L370) takes the first known version for a work when one is missing. A common work identifier cannot resolve which competing text an unversioned paper confirms. Apply the conservative evidence matching already used for revision excerpts in TASK-48130. Preserve queued priority and attributed title-only fallback.

### TASK-48166

Medium · [Recover a watch when one provider cursor is unreadable](../../../backlog/tasks/task-48166%20-%20Research-Radar---Recover-a-watch-when-one-provider-cursor-is-unreadable.md)

**Retrying a damaged receipt stops unrelated collection.** After one successful two-provider check, replace only the arXiv `radar_progress.cursor` with `{}` in a disposable database. Advance the clock one day before each of two checks. Read suggested “Check now to retry”. Both runs failed with zero calls to either provider.

[Read](../../../tldw_chatbook/Subscriptions/radar_collection.py#L636) treats an unreadable window as incomplete. [Loading progress](../../../tldw_chatbook/Subscriptions/radar_collection.py#L168) validates all stored windows together before dispatch. TASK-48132 covered the warning. Recovery also needs per-provider isolation and a truthful repair path. Retain usable bounds, distinguish an unknown interval from complete coverage and reuse the existing bounded retry logic.

### TASK-48167

Medium · [Skip automatic analysis of papers with blocking notices](../../../backlog/tasks/task-48167%20-%20Research-Radar---Skip-automatic-analysis-of-papers-with-blocking-notices.md)

**A known retraction still consumes analysis budget.** Collect a paper, enable the fixture’s local recording route, then collect its explicit OpenAlex retraction before the first worker step. `notices_for` already returned a retraction. One request sent the original title and abstract, the queue reported one completion, and `ready_cards` returned no card. With simulated prices of $1 and $2 per million input and output tokens, the usage row reserved 1,005 tokens and $0.001389. No actual model or payment was involved.

[The queue](../../../tldw_chatbook/Subscriptions/radar_analysis.py#L330) and [last pre-dispatch check](../../../tldw_chatbook/Subscriptions/radar_analysis.py#L456) exclude absent abstracts. [Current card verification](../../../tldw_chatbook/Subscriptions/radar_analysis.py#L67) additionally blocks editorial notices. Apply the existing eligibility rules and unsent reservation release. This is a budget-efficiency recommendation. The route was authorized.

### TASK-48168

High · [Search complete authorized chunks before reporting possible novelty](../../../backlog/tasks/task-48168%20-%20Research-Radar---Search-complete-authorized-chunks-before-reporting-possible-novelty.md)

**Review misses an exact match in the selected note.** Build a 631-character local note from 55 copies of “comparison” separated by spaces, followed by “ Neuroplasticity increased.”. Select only this note and a paper with the finding “Neuroplasticity increased.”. The sentence begins at offset 605. With consent, `ReviewSession.compare` returned “No shared terms found” and placed the sentence under possible novelty. Previewing a synthesis for a separate note returned “Shared wording in 1/1 readable selections.” No update was accepted.

[Retrieval](../../../tldw_chatbook/Subscriptions/radar_review.py#L102) clips a chunk to 420 characters before indexing terms. [Draft validation](../../../tldw_chatbook/Subscriptions/radar_review.py#L314) uses the authorized excerpt. Separate scoring from display limits and center the displayed source passage on the actual hit. Keep existing access checks and excerpt limits.

### TASK-48169

High · [Preserve limiting clauses in Library comparison excerpts](../../../backlog/tasks/task-48169%20-%20Research-Radar---Preserve-limiting-clauses-in-Library-comparison-excerpts.md)

**The Library result can omit a restriction that changes meaning.** Construct a paper sentence as `("Results from " + "many " * 52 + "sites show memory improved").ljust(300) + " only in controls, not in treated participants."`. Select a note saying “Memory improved in both groups.”. The overlap display ended after “memory improved” and went straight to the source arrow. There was no indication of the missing clause.

[The result formatter](../../../tldw_chatbook/Subscriptions/radar_review.py#L157) slices both overlap and novelty at 300 characters. This path displays text independently of the [card passage checks](../../../tldw_chatbook/Subscriptions/radar_cards.py#L42) and pair classifier covered by TASK-48094 and TASK-48125. Preserve limiting context or make the incomplete evidence clear. This finding concerns display, with no observed automatic judgment or note write.

### TASK-48170

Low · [Reuse editorial checks within one evidence snapshot](../../../backlog/tasks/task-48170%20-%20Research-Radar---Reuse-editorial-checks-within-one-evidence-snapshot.md)

**The same editorial query runs twice per read.** Create one card-backed paper with the review fixture. Capture SQLite statements separately around `annotate` and `papers_for` using `set_trace_callback`. For each call, filtering on `selected(id,original)` produced two statements and one distinct SQL string.

[Briefing preparation](../../../tldw_chatbook/Subscriptions/radar_briefing.py#L376) and [paper resolution](../../../tldw_chatbook/Subscriptions/radar_review.py#L58) request notices that [card verification](../../../tldw_chatbook/Subscriptions/radar_analysis.py#L75) also resolves. Share results only within one consistent snapshot. Rechecking at publication, after a permission change and during export remains essential. This measurement establishes redundant queries. It does not quantify user-visible latency.

## Verification

Run the focused Chatbook checks from the project root. The test selection includes real SQLite, scripted provider pages, model recorders, recovery tests and Textual pilots.

```sh
.venv/bin/python -m pytest -q Tests/Subscriptions/test_radar*.py \
  Tests/Research/test_radar_preview.py Tests/Watchlists/test_radar_dialog.py \
  Tests/DB/test_radar.py Tests/Backup_Recovery/test_activation_radar.py --tb=short
PYTHONDONTWRITEBYTECODE=1 ../tldw_server/.venv/bin/python \
  scripts/compare_research_radar_contract.py \
  --server-root ../tldw_server2/.worktrees/research-radar-phase1
```

- All 233 targeted Chatbook tests passed in 16 minutes 51 seconds. This included offline release exercises with analysis disabled and enabled, keyboard journeys, restart, recovery and publication. The full repository suite was outside this review.
- The [shared v1 examples](../../../Tests/Subscriptions/fixtures/research_radar_contract_v1.json) ran against Radar branch revisions `a0b4b346e7c` and `f5a6dbeffd4`. Each run reported 24 cases, six expected differences and zero unexpected failures. The five DOI cases concern punctuation, resolver and encoding handling. The passage case concerns repeated text. These differences are already recorded under TASK-48093.
- Nine additional temporary probes exercised the eight findings above. They recorded current behavior, including the failures of the intended safeguards. They are separate from the checked-in regression suite. All inputs were synthetic. This review included no requests to live providers, paid models or a deployed Radar service.
- Before filing, all 61 existing Research Radar tasks were Done. The audit found no matching open task in the local tasks or drafts. The existing [offline measurements](2026-12-20-research-radar-release.md) document the prior release rehearsal and its limits.
- All eight new files passed the backlog ID and file checks. The repository-wide readability check passed. The repository-wide ID check flagged unrelated existing collisions at TASK-34991 and TASK-35028 in this working tree.

## Implementation verification

The [closure regressions](../../../Tests/Subscriptions/test_radar_closure.py) use local SQLite, scripted collection, recording models and a selected workspace note. The first run reproduced nine failures across the five tasks. An additional exact-sentence case caught a citation window that cut off the end of a matching sentence even though the whole sentence fit.

| Task | Implementation and checks |
| --- | --- |
| [48163](#task-48163) | The existing notice query follows each revision to the most recent substantive change on its source, provider, record and version. The publication transaction withholds a stale narrative even when only the non-leading source changes. Unchanged replay, title cleanup and link changes retain the narrative. Both lists can select the later revision. |
| [48164](#task-48164) | Reports and Markdown export consume the same receipt check. Reopening after another collection identifies the affected revision. The other watch and latest revision remain unflagged. Stored text stays intact and a subsequent retraction remains visible. |
| [48165](#task-48165) | Prompt grouping uses normalized text and version evidence before honoring queue order. An unversioned abstract with no unique match stays separate across multiple versions. Tests exercise both arrival orders, failed publication, successful links, replay and an attributed title-only leader. |
| [48168](#task-48168) | The local chunker provides source offsets. Ranking uses the entire authorized chunk and display selects up to 420 characters around a hit. The match at offset 605 appears in overlap and the note preview records one matching selection. Repeated wording, revoked access and unavailable retrieval have regression coverage. |
| [48169](#task-48169) | Overlap and possible novelty retain long sentences. The last statement of a truncated abstract is withheld with a pointer to the original paper. Tests cover limiting clauses beyond character 300, the abstract cutoff and short sentences. |

The implementation follows the existing evidence and ownership decisions in ADR-433, ADR-419 and ADR-420. The server branch at `f5a6dbeffd4` binds claims to observations in `Watchlists/academic_delivery.py` and resolves source spans in `Research/discovery/passages.py`. Chatbook uses its existing source receipts and RAG offsets. The server pilot rehearsal in TASK-16944 remains separate. These changes introduce no server calls, schema changes, new dependencies or new permissions.

**Results** · 92 distinct targeted tests passed. The first group comprised the 15 closure regressions and two re-audit tests for prior confirmations and exported quotations. The other 75 covered review, revisions, the previous audit fixes, offline release, contracts, mixed-list briefings and card eligibility. The single-source audit probe also withheld the stale conclusion and identified the changed selection when reopened. An early test assumed a specific unqueued duplicate would lead its group. The corrected assertion checks the queued leader and independently verifies every attribution.

Ruff lint and formatting, medium-or-higher Bandit checks and whitespace checks passed for the changes. The server comparator reported 24 cases, six documented differences and zero failures. The local server `origin/dev` advance to `a84849a9c68` included no Radar, Watchlists or Research discovery changes. Verification stayed offline with scripted provider and model calls.

## Recovery and analysis verification

The [closure recovery tests](../../../Tests/Subscriptions/test_radar_closure_recovery.py) use disposable SQLite databases, scripted provider responses and recording models. Twelve initial cases reproduced the audit findings. A thirteenth case demonstrated that a parseable receipt could contain a reversed date range and still influence the next fetch.

| Task | Evidence after the change |
| --- | --- |
| [48166](#task-48166) | Invalid JSON, missing fields and contradictory bounds all leave arXiv incomplete while OpenAlex advances using its own overlap. The source claim saves a fresh lookback without a completion date or private continuation. Read, empty and populated briefings and Runs show the gap. After restart, denied execution makes no request. Approval permits one page-one replay with no duplicate item. Daily coverage returns to complete while the backfill marker stays set. |
| [48167](#task-48167) | Retraction, correction and supersession each leave the healthy paper eligible. A blocked row ahead of the only admission slot cannot consume it. A notice at the policy check releases the reservation and attempt. A notice inside the recorded call keeps the charge, releases the lease and prevents a successful card. Changed paid inputs still require explicit approval. |
| [48170](#task-48170) | In both briefing annotation and Library paper resolution, SQLite tracing counted one notice query for one paper and one query for three papers. A correction committed between reads immediately disabled the affected card and preserved its peers. Publication and export keep their independent checks. |

**Server coordination** · The dedicated server checkout at `a2dc28b385f` contains the authenticated recovery rehearsal and paused pilot. Its `Watchlists/academic_monitor.py` clears an expired continuation, and `DB_Management/research_radar_cards.py` checks the current observation and owner before charging. Local recovery differs when the saved date bounds themselves cannot be trusted. The implementation uses the existing Watchlist claim, confirmed lookback, local usage rows and `radar_history.notices_for` under ADR-433 and ADR-419. No server service, queue, schema or deployment change was needed.

**Results** · 107 targeted tests passed across two runs. The first 28 covered the 13 new regressions and existing authority, billing, retry and trend behavior. The remaining 79 exercised collection, date windows, evidence revisions, Library review, publication, restore and mixed briefings. Ruff lint and formatting checks passed. Bandit reported no medium or high severity findings in the five changed modules. The server contract comparison ran 24 cases with six documented differences and zero failures. Verification was offline and used no paid model or live provider.
