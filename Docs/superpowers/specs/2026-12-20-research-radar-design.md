# Research Radar for local Watchlists

Phases 1–3 · 2026-12-20 · Audit of working tree at 9eaa21f958

A researcher should be able to ask “What has changed in long-term agent memory since I last checked?” and inspect both the papers and the limits of the search. The first release ends with a reliable reading list and optional cited digest. Later releases compare evidence against a library selected by the researcher. This is ongoing discovery, not a claim of systematic review completeness.

ADR required: yes
ADR path: backlog/decisions/433-research-radar-source-ownership.md
Reason: durable identity, provider contracts, privacy, local storage and cross-module ownership.
[Decision and alternatives](../../../backlog/decisions/433-research-radar-source-ownership.md). TASK-47559 and TASK-47562 through TASK-47564 cover local preview, persistence, identity and claim tests. TASK-47565 through TASK-47568 add confirmed local watches, scheduled collection, coverage recovery and briefing evidence. See the [operating guide](../../User_Guide/watchlists.md#follow-papers-with-research-radar) for current controls and limitations. TASK-47569 through TASK-47572 add OpenAlex identity filters, Crossref, publication history and opt-in paper analysis. TASK-47573 through TASK-47576 add passage-backed cards, local ranking and feedback, and coverage-aware discovery trends. TASK-47577 through TASK-47579 add [local evidence review](../../User_Guide/watchlists.md#review-papers-with-library), human judgments and selective note updates.

## Audit and reuse boundary

Paths below are relative to tldw_chatbook unless specified. “Gap” means absent from the inspected end-to-end flow. Existing generic functionality should remain available.

| Area | Existing evidence | Gap for recurring research |
| --- | --- | --- |
| Discovery | Research_Interop/academic_providers.py, search_papers and research_source_catalog.py expand categories, query concurrently, tolerate partial failure and deduplicate DOI within a call. TASK-16326 and TASK-16790 cover earlier integrations. | The merged list drops duplicate observations and successful results can hide a failed provider. No durable coverage cursor. |
| Authority | Research_Interop/research_search_scope_service.py routes generic paper_search, paper_detail and paper_ingest through server-only dispatch. Specific local adapters and the local research engine have different capabilities. [Research architecture](../../Architecture/research-workspace.md) | A local subscription needs explicit local permission checks. Do not call a server-only operation as a local fallback. |
| Sources | Subscriptions/local_watchlists_service.py dispatches feeds, podcasts, URL variants, sitemap and mapped JSON API. _items_for_api_source maps fields. site_config_manager.py recognizes arXiv pages. | A feed URL works today. Neither a site extractor nor generic API mapping saves a multi-provider question with coverage and identifiers. |
| Identity and triage | DB/Subscriptions_DB.py constrains subscription_items by subscription, URL and content hash. WatchlistFilterService supports include, exclude and flag. TASK-3791 added unread, Today, corpus search and refresh. | URL changes can split a paper. Ordinary read state supplies no explicit relevance judgment. Keep the reader and add publication links. |
| Execution | LocalWatchlistsService.launch_run, WatchlistProjection and watchlist_check_handler.py share durable claims. Startup reconciliation, run history, source health, alerts and auto-pause exist. TASK-22860/22863. | Track individual provider windows, missed coverage and separate analysis backlog. A source-wide success cannot establish every provider succeeded. |
| Briefing | Subscriptions/briefing_selection.py and briefing_service.py select by watermark and curation, build prompts and check citation IDs. TASK-47560 and ADR-407 separate source checks from fixed or rolling generation. Reports, Keep, notification and audio already exist. [Dataflow](../../Architecture/subscriptions-watchlists.md) | Collapse by work within the selection, explain matches and show coverage. An item ID alone cannot validate an extracted claim. |
| Knowledge | [RAG architecture](../../Architecture/rag.md) documents hybrid retrieval and reranking. Research Workspace has scoped intake, readiness receipts and grounded chat. | No inspected path continuously compares watched publications to authorized notes, reviews claim pairs or proposes a versioned synthesis. |

### Original audit limitations

Targeted pytest on Tests/Research/test_academic_providers.py, Tests/Subscriptions/test_briefing_selection.py, Tests/Subscriptions/test_watchlist_feed_api_in_flight_guard.py and Tests/Scheduling/test_watchlist_scheduling_end_to_end.py returned 58 passed and 13 failures at raw_source_selection_changed on two runs. A diagnostic rerun applying the repository bootstrap_profile marker to these tests returned 68 passed and three failures in the feed overlap suite (“Watchlist run is no longer queued”). Its _run_check always executes the returned ID. The scheduler checks _claim_acquired. Reconcile with the current contract before extending it. This does not establish a production race. No live provider, UI or server verification was performed.

The first increment resolves the original profile and overlap test failures. The new overlap test gates the actual scheduler fetch, observes the manual join receipt and checks the shared terminal result, statistics and alert. Cancellation is covered separately.

## First release

1. From Watchlists Sources select an academic search, or bring a local Research query into that form. Start with arXiv and OpenAlex to exercise distinct identifiers and overlapping coverage. Show selected providers, external query text, required terms, exclusions, lookback, page limit and polling interval. Allow editing proposed search terms. Preview is an explicit network action with no persistent intake, model use or schedule. Show why an example matched and what filters ran locally.
2. Choose an existing or new local Watchlist and confirm. A check runs independently of briefing setup. Attach one subscription to multiple lists using existing membership controls. Warn when editing a shared source. Offer a copy for independent settings. Cancel leaves existing state unchanged.
3. In Read, retain current search, star, ignore and ingest actions. Show title, authors, date, versions, source links, matching criteria and evidence level. Preserve selection during refresh. Surface a short coverage warning linked to Runs. Keep ordinary feeds usable on mixed lists.
4. Opt into the existing briefing schedule separately. Explain that a digest uses stored results at generation time. If a provider is late, show the gap and include newly committed items next time. Stopping a briefing leaves discovery running. Pausing collection preserves history. Removing a membership affects only that list.
5. Use current design tokens, keyboard conventions and focus recovery under ADRs 150, 161 and 299. Verify narrow terminal and keyboard-only flows. Use workers for network and DB work. Discard stale preview responses on edits or scope change.

### Source and progress contract

SubscriptionsDB v5 stores the profile as an API subscription with an opaque radar: identifier. A reservation stays inactive until explicit confirmation links it to a Watchlist. The following logical records describe the target design. Use versioned migration files, foreign keys, parameterized transactions and existing private storage controls. Validate upgrade with populated legacy feeds. Downgrade by disabling new execution and restoring a compatible backup if required. Do not drop completed reader history to disable the feature.

| Record | Identity and invariants |
| --- | --- |
| Profile | Subscription ID plus optimistic revision. Store approved query, provider IDs, filters, window, caps and cadence reference. Secret references resolve at execution. Search changes start a new bounded baseline. Cadence-only changes keep progress. |
| Coverage | Subscription, search revision and provider. Store last complete upper bound, active window, continuation, attempt time, next retry and outcome. Distinguish publication date, provider update time and first seen. |
| Work and observation | Local work ID with normalized DOI aliases or namespaced record IDs. Retain each provider ID, version, URL, retrieval time and content fingerprint. Link source item to work and event. No title-only merges. |
| Event | Unique per source, work and meaningful revision or notice. Keep provenance for all matches. Do not re-alert on metadata cleanup. Preserve link history when a late DOI unifies records. |
| Analysis and feedback | Optional jobs keyed by authorized scope, input fingerprint, work version, model and prompt revision. Feedback is profile-local and reversible. Remove unreferenced private derived state after deletion. Explicit Library copies follow Library retention. |

Research_Interop should expose a bounded provider page with records, effective filters, completeness, continuation and typed error or retry time before search_papers merges results. Validate selection against the catalog and policy on preview and every check. Unsupported required filters must be visible and block confirmation until resolved. Never silently drop a provider. Keep interactive search behavior compatible.

- Freeze an upper bound at check start. Read from the last complete bound minus a configurable overlap to capture delayed indexing. First check uses the confirmed lookback. Prefer update-time filtering where supported. Label ranked top-N results as snapshots with unknown completeness. Never claim exhaustive coverage from them.
- Reuse the existing claim. Only its owner fetches. Joiners observe the receipt. Fetch outside transactions with bounded concurrency and existing rate limits. Recheck profile revision, authority and active status before commit. Persist each page, aliases, item links and continuation atomically. Advance the complete bound only on proven exhaustion. On cursor expiry replay the same window idempotently.
- A complete empty window is quiet. A capped window remains incomplete. Preserve successful providers on mixed failures and retry only outstanding work with backoff. All failed means a failed check under existing health rules. Record coverage separately from run status. On restart show stale windows and resume bounded work. While the app is closed there is no independent outage alarm.
- Group selected items by work and event within each briefing. Preserve mappings to all selected IDs and consume them together only on successful publication under existing watermark rules. Keep curated priority, first-window rules and other lists independent. Never mark a failed digest covered. Missing analysis falls back to available metadata. Coverage warnings remain visible even when generation skips empty input.

**Acceptance example.** Two providers report the same DOI and one later times out on page two. Read shows one paper with two sources and a partial warning. Restart resumes the missing page. A late paper appears once in the next digest. A second list still has its own eligible items. With models disabled the researcher can complete the same reading workflow.

## Phase 2 implementation

[ADR-433](../../../backlog/decisions/433-research-radar-source-ownership.md) extends the same local source boundary. Database v6 preserves v5 profiles, observations and cursors. Provider choices, limits and controls are described in the [Watchlists guide](../../User_Guide/watchlists.md#follow-papers-with-research-radar). The automatic check only sees evidence returned inside the search window. Analysis uses one background slot, daily token and estimated-cost caps, and fenced results. The remaining design below includes later work.

## Later increments

### Coverage and changes

Resolve authors, venues and affiliations with provider identifiers and explicit disambiguation. Explain name-only matches. Distinguish an arXiv identifier-derived DOI from the eventual journal DOI. Link preprints, versions, corrections and retractions only with explicit evidence or user confirmation. Show change history and flag affected conclusions. Extend each remaining adapter according to its tested capabilities. DOAJ would be a new integration and is outside this scope.

### Optional analysis and ranking

An opted-in worker leases durable jobs separately from collection. Bound concurrency, retries, tokens and spend. Pause when a requested monetary cap cannot be enforced. Show throughput and oldest pending age. Estimate drain time only when completions exceed arrivals. Revalidate consent at execution. Treat external text as data with no tool authority. Do not retrieve restricted text or send notes to a provider implicitly.

Validate structured fields against title, abstract or authorized full text. A supported claim needs a source version and resolvable passage or offset. A passage match proves location, not entailment. Show uncertainty, missing fields and author-reported claims separately from generated hypotheses. Reject invented quotations. Retain evidence links through Reports.

Rank eligible items with explained lexical matches, optional seed similarity and reversible relevance judgments. Hard exclusions precede ranking. Keep an exploration view and deterministic fallback. Distinguish reading from relevance. Present citation neighbors and proposed expansions for review. Never change an approved query automatically.

#### Local ranking evaluation

Run `.venv/bin/python -m pytest -q -s Tests/Subscriptions/test_radar_insights.py -k held_out`.
The [fixed synthetic corpus](../../../Tests/Subscriptions/fixtures/radar_ranking.json)
has 20 labeled titles, 12 relevant to agent memory, and one separate example.
The example is excluded from both top-ten lists and the recall denominator.
Labels are available only to the evaluator. The test uses the same stored
candidates and question in all modes, with no votes.

| Mode | Relevant in top ten | Precision@10 | Known-paper recall@10 |
| --- | --- | --- | --- |
| Keywords | 6 | 60% | 6/12 (50.0%) |
| Keywords with one seed | 7 | 70% | 7/12 (58.3%) |
| Local latent semantic indexing with one seed | 7 | 70% | 7/12 (58.3%) |

These fixture results illustrate one extra hit from adding the seed. Semantic
ranking showed no additional lift here. This small example cannot estimate
performance on a live watch. Check the printed explanation for offline fallback
on installations without scikit-learn.

### Trends and living review

Compare equal complete windows using distinct works, counts and corpus shares. Show denominators, scope changes and representative papers. Suppress ratios for zero or insufficient baselines and flag incomplete or backfilled periods. Compare topic pairs for convergence. Keep measured changes separate from generated explanations.

Use only selected, currently accessible local notes and media. Show the model destination and obtain explicit consent before comparison. Retrieve related passages through existing RAG. Report novelty relative to that corpus. Compare population, method, endpoint and direction before proposing contradiction or replication. Allow incomparable and insufficient evidence. Require human review. Invalidate derived comparisons when permissions or evidence change.

Draft a cited synthesis by question with a diff against the last accepted version. Distinguish unreviewed hypotheses from confirmed annotations. Never overwrite notes on refresh. Use existing optimistic editing and conflict handling on explicit acceptance.

#### Phase 3 implementation limits

The comparison destination is an on-device lexical model over selected local
RAG chunks. Excerpts are transient. This measures wording overlap within a
bounded selection. It cannot detect every paraphrase. Paper judgments attach
to two explicitly opened cards in one watch. The classifier accepts simple
English increase, decrease, improvement and decline statements with matching
method and sample passages. It abstains when directions are uncertain.

The accepted version is an existing workspace note. The diff shows only
proposed additions. Stable reference markers prevent duplicate appends and
each note save carries the expected owner version. Previously accepted
passages remain historical if their source disappears. Editorial notices
can add a warning without silently rewriting an earlier conclusion.

## Release evidence and backlog

The first eight tasks form the initial release. The remaining tasks are separately deliverable. Follow ADR-433 for local execution and review each new provider contract. Each implementation task needs its own plan when started. Use recorded provider fixtures, real SQLite, controlled clocks and gated concurrency. Exercise cold restart, normal nonacademic lists and denied egress. Measure retrieval on a frozen labeled corpus with precision at ten and known-paper recall. Report unsupported claims, duplicate alerts, time to first useful item and per-run model cost. Require zero duplicate events on replay, zero unauthorized sends and resolvable references for every displayed evidence claim in fixtures. Document coverage limits and reproduce the first-use journey in the user guide.

| Task | Deliverable | Depends on |
| --- | --- | --- |
| [TASK-47559](../../../backlog/tasks/task-47559%20-%20Research-Radar---Preview-bounded-academic-searches-with-provider-receipts.md) | Preview bounded academic searches with provider receipts | — |
| [TASK-47562](../../../backlog/tasks/task-47562%20-%20Research-Radar---Persist-revisioned-local-academic-source-profiles.md) | Persist revisioned local academic source profiles | — |
| [TASK-47563](../../../backlog/tasks/task-47563%20-%20Research-Radar---Resolve-publication-identity-across-repeated-collections.md) | Resolve publication identity across repeated collections | — |
| [TASK-47564](../../../backlog/tasks/task-47564%20-%20Research-Radar---Reconcile-overlapping-Watchlist-check-tests-with-durable-claims.md) | Reconcile overlapping Watchlist check tests with durable claims | — |
| [TASK-47565](../../../backlog/tasks/task-47565%20-%20Research-Radar---Collect-academic-sources-through-the-existing-Watchlist-scheduler.md) | Collect academic sources through the existing Watchlist scheduler | TASK-47559, TASK-47562, TASK-47563, TASK-47564 |
| [TASK-47566](../../../backlog/tasks/task-47566%20-%20Research-Radar---Create-and-refine-academic-watches-from-a-preview.md) | Create and refine academic watches from a preview | TASK-47559, TASK-47562, TASK-47565 |
| [TASK-47567](../../../backlog/tasks/task-47567%20-%20Research-Radar---Explain-coverage-and-recover-missed-academic-checks.md) | Explain coverage and recover missed academic checks | TASK-47565 |
| [TASK-47568](../../../backlog/tasks/task-47568%20-%20Research-Radar---Deliver-cited-research-briefings-from-stored-papers.md) | Deliver cited research briefings from stored papers | TASK-47565 |
| [TASK-47569](../../../backlog/tasks/task-47569%20-%20Research-Radar---Follow-authors-and-venues-by-stable-identity.md) | Follow authors and venues by stable identity | TASK-47566 |
| [TASK-47570](../../../backlog/tasks/task-47570%20-%20Research-Radar---Extend-monitored-provider-coverage-beyond-the-initial-pair.md) | Extend monitored provider coverage beyond the initial pair | TASK-47565 |
| [TASK-47571](../../../backlog/tasks/task-47571%20-%20Research-Radar---Track-publication-revisions-and-editorial-notices.md) | Track publication revisions and editorial notices | TASK-47563, TASK-47565 |
| [TASK-47572](../../../backlog/tasks/task-47572%20-%20Research-Radar---Queue-bounded-optional-paper-analysis.md) | Queue bounded optional paper analysis | TASK-47565 |
| [TASK-47573](../../../backlog/tasks/task-47573%20-%20Research-Radar---Show-structured-paper-cards-with-verifiable-evidence.md) | Show structured paper cards with verifiable evidence | TASK-47572 |
| [TASK-47574](../../../backlog/tasks/task-47574%20-%20Research-Radar---Rank-papers-against-a-research-question-and-seeds.md) | Rank papers against a research question and seeds | TASK-47566 |
| [TASK-47575](../../../backlog/tasks/task-47575%20-%20Research-Radar---Adapt-ranking-from-reversible-relevance-feedback.md) | Adapt ranking from reversible relevance feedback | TASK-47574 |
| [TASK-47576](../../../backlog/tasks/task-47576%20-%20Research-Radar---Report-trends-with-denominators-and-coverage-checks.md) | Report trends with denominators and coverage checks | TASK-47565 |
| [TASK-47577](../../../backlog/tasks/task-47577%20-%20Research-Radar---Compare-papers-with-explicitly-scoped-Library-evidence.md) | Compare papers with explicitly scoped Library evidence | TASK-47573 |
| [TASK-47578](../../../backlog/tasks/task-47578%20-%20Research-Radar---Review-candidate-contradictions-and-replications.md) | Review candidate contradictions and replications | TASK-47577 |
| [TASK-47579](../../../backlog/tasks/task-47579%20-%20Research-Radar---Maintain-a-reviewable-literature-synthesis-and-open-questions.md) | Maintain a reviewable literature synthesis and open questions | TASK-47577 |
