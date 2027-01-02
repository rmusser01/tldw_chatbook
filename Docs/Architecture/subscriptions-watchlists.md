# Subscriptions and watchlists

This document describes how sources are polled, how items and briefings are produced, and how the Watchlists screen reads them: the scheduler projections, the single-flight claim model, the monitoring engine, briefing selection and generation, and the artifacts chain (scripts, audio, export).

## Authoritative files

| Concern | File | Key symbols |
| --- | --- | --- |
| Run service | `Subscriptions/local_watchlists_service.py` | `LocalWatchlistsService` — `launch_run` (durable receipt), `execute_run`, `wait_for_terminal_run`; executable source types `{rss, atom, json_feed, podcast, url, url_list, sitemap, api}`; disposition ledger |
| Monitoring engine | `Subscriptions/monitoring_engine.py` | `FeedMonitor` (RSS/Atom/JSON-feed, conditional requests), `URLMonitor` (snapshots + change classification), `RateLimiter`, `CircuitBreaker`, `ContentExtractor` |
| Briefings | `Subscriptions/briefing_service.py`, `briefing_selection.py` | `generate_briefing` (claim + execute), watermark-based `select_briefing_items` (modes auto / curated / auto_featured), prompt builder, citation extraction, zombie sweep |
| Briefing artifacts | `briefing_cast.py`, `briefing_audio.py`, `briefing_export.py`, `briefing_keep.py`, `briefing_feed.py`, `daily_reports_view.py` | multi-speaker scripts, TTS audio, markdown/podcast-feed export, kept report copies, Daily Reports derivation (ADR-323) |
| DB | `DB/Subscriptions_DB.py` | `SubscriptionsDB` schema v11; `subscriptions`, `subscription_items`, `url_snapshots`, `local_watchlist_runs`, alert rules, `briefings`/`briefing_items`/presets/scripts/audio; partial unique indexes as single-flight claims; FTS5 with LIKE fallback |
| Scheduler projections | `Scheduling/services/watchlist_projection.py`, `briefing_projection.py` | project DB cadences into synthetic `watchlist:<id>` / `briefing:<id>` tasks (no rows of their own) |
| Handlers | `Scheduling/scheduler/handlers/watchlist_check_handler.py`, `briefing_handler.py` | thin wrappers; briefing generation is fire-and-forget off the scheduler tick |
| Operations | `Subscriptions/watchlists_operation_coordinator.py`, `startup_reconcile.py` | supervised manual ops (semaphore 4, terminal-retry ≤3); startup sweep failing in-progress rows |
| DB offload | `Subscriptions/db_offload.py` | one `to_thread` hop per sync DB call; **inline** for `:memory:` DBs |
| UI | `UI/Screens/watchlists_collections_screen.py` + `UI/Watchlists_Modules/` | Read first (ADR-042), Sources, Runs, Rules, Notifications, Briefings, Overview |

## Local Research Radar

[ADR-433](../../backlog/decisions/433-research-radar-source-ownership.md) covers TASK-47559 and TASK-47562 through TASK-47579. See the [user workflow](../User_Guide/watchlists.md#follow-papers-with-research-radar).

The [integration audit](../superpowers/qa/2026-12-21-research-radar-integration-audit.md) records the six resolved findings and the comparison with the dedicated server implementation.

The [audit](../superpowers/qa/2026-12-20-research-radar-audit.md) captured pre-fix behavior. TASK-48006 through TASK-48020 keep ADR-433's private subscription and execution boundaries.

- `WatchlistBundleService` revokes collection and analysis on final removal, including bulk edits and list deletion. The profile revision fences detached work. Live membership, owner and policy checks guard collection and dispatch. Only a definitely unsent job releases its reservation.
- `Research_Interop/academic_providers.py` follows the `tldw_server` Research discovery gateway's complete arXiv identifier grammar. The existing local derived DOI remains the preprint key. Explicit Atom journal DOIs use the publication history relation. The server adapter and its network policy stay server-owned. Compatibility fixtures live in the server checkout under `tldw_Server_API/tests/fixtures/research_discovery_gateway_adapters/arxiv_{success,empty}.xml`.
- `RadarStore.conflicts` joins quarantined claims with the original alias and projects old truncated arXiv claims without rewriting observations. Read and Runs expose the gap. The local Radar analysis dialog pages through the evidence.
- `Research_Interop/radar.checked_page` validates normalized records before the transaction. The private progress cursor retains the expected total and provider record hashes for unfinished windows only. A contradictory page resets continuation within the same dates. Run receipts exclude hashes. Database exceptions still roll back the complete write.

- `Research_Interop/local_research_search_service.py` exposes `preview_academic` under the existing local provider launch policy. One page per selected adapter returns effective search terms, status, counts and unmerged records. The default is ten results per provider, capped at 100. A complete page refers to the provider's reported total for that query. Preview performs no model call or database write.
- `DB/research_radar.py` exposes `RadarStore` over SubscriptionsDB. Creation reserves an inactive API subscription with an opaque identifier. Edits require the saved revision. Changing search settings resets provider cursors while cadence and pause changes retain them. The generic executor rejects reserved sources.
- `RadarStore.observe` records versioned evidence, resolves aliases and returns a work ID or a review conflict. It joins the caller's transaction. Reader items remain source-local. Use `SubscriptionsDB.delete_subscription` for cleanup. The additive v5 SQL is shared by native upgrades and disposable backup recovery.
- `UI/Watchlists_Modules/radar_dialog.py` serves local Sources and Research. A preview is bound to the current draft. `Subscriptions/radar_collection.save_watch` activates the source in the same transaction as its profile and membership.
- Manual and scheduled runs share the `LocalWatchlistsService` source claim and policy. Collection fetches outside transactions. A guarded write rechecks the run, source and revision before committing items and per-provider date bounds, continuation pages and retry times together. Read projects coverage independently of item availability. Runs renders validated metadata only.
- `Subscriptions/radar_briefing.py` groups prompt evidence by work, warning, version and normalized abstract. An unknown version can join one of several numbered versions only by a unique text match. A title-only leader can borrow an unambiguous attributed abstract. Every selection keeps its briefing junction and watermark semantics.
- `Research_Interop/radar.py` declares monitoring eligibility. Default providers remain arXiv and OpenAlex. Only OpenAlex accepts stable identity filters, which also run against returned metadata.
- `radar_collection._window` overlaps the last completed date by 0–30 days (the form offers 7). [arXiv](https://info.arxiv.org/help/api/user-manual.html) filters submissions. OpenAlex uses publication dates because [update-based sync](https://help.openalex.org/access/sync/) needs paid access. [Crossref](https://www.crossref.org/documentation/retrieve-metadata/rest-api/tips-for-using-the-crossref-rest-api) filters member updates, so prior publication offsets restart on the same dates. The trend scope retains the legacy default for unchanged adapters.
- `_retry_at` accepts the sibling server Research gateway's decimal seconds and strict HTTP date formats within the local one-day bound. Chatbook reuses Watchlists retry validation, source claims and clocks. Server collection and scheduling stay in `tldw_server`. A rejected offset replays the frozen dates once. A repeat or a depth above 30,000 for arXiv or 10,000 for [OpenAlex](https://help.openalex.org/api/paging/) and Crossref stops that provider until a scope change.
- `explain_match` supplies the preview and the first discovery snapshot in item metadata. Read uses the item's run ID and Reports appends the saved reasons after generation. Empty selections store typed provider states and run IDs in the existing receipt. The scheduled notice uses fixed text. A shared copy checks revision and memberships in the creation transaction and starts with its own private source ID.
- `DB/migrations/subscriptions_v5_to_v6_radar_events.sql` adds source-owned editorial relations, analysis consent, job and usage rows. The recovery adapter replays the same migration. `Subscriptions/radar_history.py` follows provider links without coalescing related DOI identities. The Read history dialog opens originals through the existing URL validator.
- `Subscriptions/radar_analysis.py` independently admits one job per minute from the app timer. An immediate transaction reserves UTC-day budgets and leases one immutable source item. The key covers the source, item, evidence, model and prompt. A ten-minute lease and conditional completion fence stale results. The model call uses the approved saved route and the ordinary chat dispatcher. Runs manages consent and retries via `UI/Watchlists_Modules/radar_details.py`.
- `Subscriptions/radar_cards.py` resolves strict JSON quotations against the exact sections used by the job. The analysis queue can rekey unattempted work at first dispatch. A changed digest invalidates reuse. History links the selected original, and briefing preparation reads only available passages with item IDs. No model calls happen on either read path.
- `DB/migrations/subscriptions_v6_to_v7_radar_insights.sql` adds source-owned choices and UTC coverage to native and disposable recovery. `Subscriptions/radar_ranking.py` scores stored papers using query term coverage, best seed overlap and local judgments. Optional TF-IDF with truncated SVD runs in process. The provider adapter retains bounded OpenAlex references. `UI/Watchlists_Modules/radar_explore.py` owns temporary questions and topic previews.
- `Subscriptions/radar_trends.py` records coverage with the provider cursors, including a profile digest and sticky backfill flag. It groups live aliases before filtering by first reader discovery. Pair comparisons use joint corpus share and intersection over union. Missing pre-upgrade receipts remain unknown.
- `UI/Watchlists_Modules/radar_review_dialog.py` opens from the local analysis dialog. `Subscriptions/radar_review.py` intersects named Local membership, current workspace retrieval scope, service policies and explicit selections. It uses the canonical Research workspace adapter for note and media bodies. Local RAG chunking and binary term frequency with inverse document frequency operate only on those excerpts. Revalidate owner identity, membership, note versions, content digests, paper cards and editorial state before reuse.
- `DB/migrations/subscriptions_v7_to_v8_radar_pairs.sql` adds a source-owned review table with cascading reader keys. `Subscriptions/radar_pairs.py` normalizes pair order and fences concurrent decisions with evidence and decision checks. `briefing_service._finish_success` resolves current labels for selected pairs after model generation.
- [ADR-440](../../backlog/decisions/440-radar-evidence-revisions.md) extends the private evidence history. Native and recovery upgrades run `subscriptions_v8_to_v9_radar_evidence.sql`. Each accepted provider observation adds a receipt, and a third identical one replaces the second. `radar_history.record_evidence` normalizes Unicode composition and whitespace for comparison, preserves prior text, and links identical abstract changes to one reader event. Legacy rows receive no synthetic digest. The server discovery identity in `Research/discovery/identity.py` continues to identify a work across revisions.
- `radar_history.notices_for` resolves notices by target DOI and higher numbered versions by provider key. For revision selections it follows each change item to the latest substantive event on the same source, provider, record and version in run order. Card lookup, comparisons and briefings use this check. `radar_briefing.recheck` runs in the same immediate transaction as publication. A changed input or notice withholds the generated narrative. Reports and exports overlay current warnings without writing over a stored report.
- `radar_review.retrieve` scores complete local RAG chunk spans inside the selected excerpt. It uses the original character offsets to display a bounded quotation around a hit. The paper side preserves full sentences and withholds the final fragment of a truncated abstract.
- `AnalysisQueue` compares the full job key when authorizing changed inputs. Explicit revision approval reuses route limits and daily reservations. Previously attempted keys retain their history. Queue estimates include unadmitted work and use admitted arrivals and completions over the same rolling hour. Pair fingerprints cover both the assessment and classifier revision. A changed rule requires another human review.
- [ADR-420](../../backlog/decisions/420-radar-reviewed-evidence.md) adds v10 `radar_passages` via the same SQL in native and recovery upgrades. Briefing publication writes coordinates and job keys beside the selection, including duplicate contributors. `radar_briefing._quotations` checks current membership, version and the exact card input and span on read. A missing or changed source retains the reference with an unavailable label. The model narrative remains unverified.
- `Subscriptions/radar_execution.py` uses the existing recovery admission for both `config` and `db.subscriptions` before discovery, paid analysis and Radar report calls. `RecoveryService.approve_subscriptions` checks the selected generation and paired witnesses, separately from settings review. Existing local policy, source and route checks still apply.
- `Subscriptions/radar_synthesis.py` builds append-only changes in memory, with a stable marker per cited addition. Only explicit acceptance writes via `LocalResearchWorkspaceAdapter.save_note`, preserving tags and provenance with the expected version. Canonical notes own accepted text and history. Gap prompts use transient vocabulary from the approved selection. The note and briefing paths share `radar_pairs.current_pairs` to exclude superseded judgments.

### Radar evidence and authority after the [final audit](../superpowers/qa/2026-12-20-research-radar-final-audit.md)

- TASK-48087–48089 share `Research_Interop/radar.py` publication, DOI and link validation between dated previews and saved watches. The database module re-exports `Publication`. Within a window arXiv uses a case-insensitive base ID. Old version-sensitive continuation hashes trigger a replay on the same frozen dates. Receipts retain the provider ID and version. Keep ambiguous legacy aliases separate and show contradictory claims through the existing conflict view.
- TASK-48090 keeps the analysis fingerprint over title and abstract. Only the normalized abstract identifies a revision alert within a source and resolved work. The original receipt and each provider's later text remain separate.
- TASK-48091 classifies malformed output as `unusable` in the existing job status column. Readers check legacy completions too. Only an explicit retry can requeue such a result under the current input, route, lease and remaining attempt and spending limits.
- TASK-48092 selects the earliest reader item per resolved work, then its first immutable retrieval in the discovery run. Missing receipts withhold comparisons. Reader edits and later runs cannot supply the historical text.
- TASK-48093 records the [offline server contract and ownership boundaries](../superpowers/qa/2026-12-20-research-radar-final-audit.md#offline-contract-v1). The optional comparator is a development script. The local app has no dependency on a server checkout.

- TASK-48083 resolves Radar ownership through the selected reader rows and `radar_profiles` within the selection transaction. A single Radar item, including a revision or notice, subjects the whole model call to `radar_execution.invoke`. The existing publication transaction owns rechecks and watermark advancement.
- TASK-48084 uses the existing source-scoped event relation for filtered explicit notices. The target is a known DOI or a namespaced OpenAlex record key when a DOI is absent. A filtered notice creates no paper observation or analysis input. Replays keep the original target key.
- TASK-48086 keeps `radar_discovery` unchanged and binds the current provider, record ID, version, scope and link in `subscription_items.extracted_data.radar_supplier`. A title-only item may gain a supplying abstract. Exact record identity takes precedence when a late DOI joins works that already have distinct reader rows. Analysis continues to use the existing input digest and reapproval path.
- TASK-48085 renders model lines as literal Markdown. Older report bodies cannot prove the origin of embedded headings and remain unverified. Reports and Watchlists resolve passages again before writing an export. Stored reports keep their original bodies.
- TASK-48094 checks the selected abstract sentence against the same boundaries as the server's `core/Watchlists/academic_cards.py`. Local extraction supplies no occurrence index, so ambiguous repeats also force abstention. The classifier revision invalidates old judgments for new reports and drafts. Reopened reports with changed comparison labels withhold them.

### [Research Radar re-audit](../superpowers/qa/2026-12-20-research-radar-cross-project-reaudit.md#verification-for-tasks-48124-through-48128)

- TASK-48124 preserves both completed and unusable jobs when the last membership disappears. The existing queue owns retry consent, sent attempts, budgets and leases.
- TASK-48125 moves the complete, unique passage check into `radar_cards.Passage`. `ready_cards` reapplies it to stored output without changing the prompt fingerprint. Read, briefing annotations, report and export revalidation, and note drafts use those cards.
- TASK-48126 checks the question and method/sample context against the bounded abstract. The method and sample may share one complete sentence. The comparison fingerprint includes the classifier revision, so historical judgments require review under the new rule.
- TASK-48127 gives OpenAlex work URLs and short identifiers one page key. `RadarStore.bind_record` reuses a single historical alias for reader, event and evidence joins. Conflicting work bindings enter the existing conflict ledger. Old continuation hashes that cannot prove disjointness trigger a page-one replay.
- TASK-48128 supplies the inclusive frozen bounds to `checked_page` in preview and collection. `provider_dates` uses publication, submission or deposit days in UTC and represents partial dates as possible ranges. A disjoint range fails the provider before filtering or persistence. Runs report only exact observed days.

#### [Evidence and coverage follow-up](../superpowers/qa/2026-12-20-research-radar-cross-project-reaudit.md#verification-for-tasks-48129-through-48133)

- TASK-48129 uses the existing `radar_supplier.scope` to distinguish an unavailable abstract from the original title-only input. `radar_history.record_evidence` compares a returned abstract to the last nonempty receipt for that source, record and version. Missing text can block a current claim without changing its job fingerprint. Filtered gaps retain only a redacted receipt for an already known record.
- TASK-48130 resolves change items through `radar_evidence.change_item` and live aliases in `radar_briefing.annotate`. The prompt combines matching revisions in selection order. Publication keeps every selected ID and its own provenance.
- TASK-48131 shares `radar_analysis._verified_cards` between current and historical reads. Reports and exports supply accessible item and job pairs from `radar_passages` and recheck coordinates against the authorized source.
- TASK-48132 centralizes coverage in `radar_collection.coverage_by_source`. The saved profile determines the expected providers. Read and briefing generation project the same result. Query text and raw provider errors stay out of coverage diagnostics.
- TASK-48133 binds immutable publication objects and read-only metadata to one dated page in `Research_Interop/radar.py`. The saved check still verifies the page shape, bounds, continuation and current authority. Only the original cursor fields reach SQLite.

#### [Closure audit fixes](../superpowers/qa/2026-12-21-research-radar-closure-audit.md#recovery-and-analysis-verification)

- TASK-48166 shares `radar_collection._read_window` between collection and coverage. The existing claim stages a page-one window for each unreadable receipt with no completion bound. Other providers keep their own progress. The next authorized check resumes that window. `radar_trends.record_day` keeps the recovery day marked as backfill.
- TASK-48167 uses `radar_history.notices_for` to filter batches before job admission and reservation. The worker rechecks before dispatch and at completion. A definitively unsent request releases its reservation. A blocked response after dispatch consumes its attempt and ends as cancelled.
- TASK-48170 uses `radar_analysis.cards_with_notices` to supply both card eligibility and warnings in the briefing and Library read transactions. Each call uses its own result. Publication, report reopening and export still revalidate current evidence.

#### [Integration audit fixes](../superpowers/qa/2026-12-21-research-radar-integration-audit.md#verification-for-tasks-48211-through-48213)

- TASK-48211 and TASK-48212 separate the exclusive `reserved` lease from a paid `running` attempt. Inside recovery admission, `AnalysisQueue._begin` checks the current source, input, notices, route, UTC day and daily totals in the same write transaction that charges the lease. That transaction ends before provider I/O. Unsent cleanup matches only its own reserved lease. Expiry returns unpaid work to pending and keeps charges for ambiguous running work.
- TASK-48213 uses `SubscriptionsDB.artifact_read_snapshot` in `radar_review.papers_for`. One read covers the entire selection, including verified passages, supplier versions and notices. Library retrieval runs after the snapshot closes. Display, pair decisions and note acceptance still require fresh evidence.

#### [Calendar, pair and History fixes](../superpowers/qa/2026-12-21-research-radar-integration-audit.md#verification-for-tasks-48210-48214-and-48215)

- TASK-48210 uses the same frozen UTC time and profile for cursor validation at load and commit. Coverage checks the same rules. A one-day clock rollback pauses the affected provider. Unsafe dates enter the existing isolated page-one recovery. The original claim, activation checks and trend backfill rules still apply.
- TASK-48214 resolves distinct pair members in batches of at most 12 per source inside one read snapshot. `radar_review.paper_batch` omits unavailable items so unrelated pairs survive. Interactive `papers_for` still requires a full selection. The review dialog uses the current Textual worker to distinguish a periodic read from an explicit request. A foreground action can replace a periodic check and must validate its own evidence. A second press cannot replace a running foreground action. `radar_pairs.current_pairs` reuses the stored decision only when the freshly computed fingerprint matches.
- TASK-48215 reads publication history, current warnings and card, historical results and discovery details under one `artifact_read_snapshot`. The snapshot ends before the dialog opens. No results are shared across openings.

## Poll → items → briefing (dataflow)

1. **Schedule**: the scheduler loop reads `WatchlistProjection.list_jobs()`; **Sources → Next check** uses the last check (creation time for an unchecked feed) plus `check_frequency` seconds. This is the subscription clock. The separate Watchlist clock attempts text from stored items without forcing a fetch.
2. **Claim**: `launch_run` inserts a `queued` row into `local_watchlist_runs`; the partial unique index (`uq_local_watchlist_runs_active_source`) makes a concurrent duplicate return the existing winner, which then waits on `wait_for_terminal_run` instead of executing — the unique index **is** the single-flight claim.
3. **Fetch**: feeds parsed by `FeedMonitor` with ETag/Last-Modified; `url`/`url_list`/`sitemap` checked per-URL by `URLMonitor` (content hash vs `url_snapshots`, change classification, dispositions `changed/unchanged/withheld/baseline/rebaselined/error/skipped`); per-URL error isolation means one dead URL cannot fail its siblings; a per-(subscription,url) in-flight guard prevents double-reporting.
4. **Filter & persist**: run filters + content-alert rules; kept items upsert into `subscription_items` (FTS-indexed by trigger, status `new/reviewed/ingested/ignored/error`); health recorded (`consecutive_failures` → auto-pause at threshold); a run where every URL errored is stamped `failed` so auto-pause parity holds.
5. **Briefing** (manual Generate or scheduled cadence): claim (`uq_briefings_generating_watchlist` + in-process registry) → `select_briefing_items` (watermark window; featured items never dropped while auto items remain; 7-day floor for the first briefing) → one `chat_api_call` via the briefing prompt → citations extracted and cross-checked → `briefings` row completed with `body_markdown` and the `covers_through_item_id` watermark. An empty selection skips the provider. Scheduled completions attempt a Keep into ChaChaNotes and a policy-gated notification. [Library Reports](artifacts.md#daily-reports-the-read-model-adr-323) reads the results across lists.

## Run producers

Three producers write `local_watchlist_runs`: scheduled checks (the handler routes through `launch_run`/`execute_run` so scheduled runs look identical to manual ones), manual "Check now" (the operation coordinator's supervised batch receipts), and batch accept (1–50 sources). Startup reconcile fails pre-boundary `queued/running` rows as interrupted so the claims can't stay wedged.

## Search boundary (the FTS-with-LIKE fallback)

Item search uses FTS5 only when the `_docsize` shadow coverage probe says the index is complete; on `sqlite3.OperationalError` (missing table or FTS5 compiled out) it falls back to AND-of-terms / OR-across-columns LIKE with escaped wildcards — "the search box must never raise into the reader". One search mode is pinned per page so counts, high-water marks, and rows agree. Delete triggers are membership-guarded so pre-migration rows get indexed on next update instead of raising "malformed"; a startup backfill worker tops the index up.

The Reader captures the initial count and high-water together and selects page
IDs before projecting preview text. A global chronological first page can use
the existing date index because its read transaction has already pinned the
same WAL snapshot. Explicit high-water and continuation requests apply their
saved bounds to the page selection.

## Reader detail work

Article activation admits an exclusive screen-owned worker in the wc_item_detail
group and immediately releases the screen message queue. The worker fetches only
the selected body's detail, then checks selection generation, committed snapshot
identity/generation, page, runtime backend, active section and screen attachment
under the existing presentation lock. Section, backend and page intents and
unmount retire its generation, including away/back transitions. An obsolete
completion cannot mutate the shared row, publish error feedback or mark it read,
even when its underlying DB thread finishes after cancellation.

A current completion hydrates the existing shared row before one ContentPane.item
publication and the normal mark-read action. Missing detail preserves any existing
body; a current fetch failure keeps the established error feedback and retry path.
List projections and cached immutable pages remain narrow and structurally shared.
These are screen-local publication rules under ADR-011/033/042 (TASK-36900).

## Rule editor view state

`RulesPane.watch_rules` updates table rows and empty guidance in place, preserving
mounted form controls, focus, cursor and selection during list publication.
The original edit row is independent of the currently selected table row.
`RuleFormVisibilityChanged` carries raw Name, Condition, Threshold, Severity and
Enabled values (including unparsed threshold text) to
`WatchlistsCollectionsScreen.handle_rule_form_visibility_changed`.
The screen's existing `_rule_form_*` view state re-seeds a newly constructed Rules
pane on section/region return; it remains ephemeral under ADR-033. Save and Cancel
retire the draft, while a rejected empty Name leaves it open. Only explicit Save
uses the existing rule mutation path; list refresh and section navigation never
save a draft.

Reader j/k and next-unread navigation use the article list selection intent while a detail read is pending; article publication and read-status mutation still wait for the current hydrated result. The displayed page bounds navigation, including list boundaries.

## First briefing setup

`UI/Watchlists_Modules/briefing_setup.py` binds a guide to the local database
and a saved Watchlist ID. Section 6 displays **Briefings** and keeps the
`artifacts` route. The screen restores the matching guide after a detour to
Read, Runs or Settings. Leaving setup drops transient state and keeps
committed memberships. The guide uses the regular preview and generation
path and shares the explicit schedule editor with Briefings. Quiet completion
requires a successful check with no pending refresh targets. The preview measures an overdue
check against the source's own polling interval.

The screen consumes a pending form request when Sources mounts.
`source_creation.py` handles inline Watchlist creation and filing the source
while the form retains the draft. Checkbox and
keyboard selection use source IDs across filtering and sorting. After bulk
creation the screen reads all pages before publishing the checked IDs and
counts. A failed refresh can retry the read without repeating the writes.

## Briefing readiness and recovery

- `Subscriptions/briefing_readiness.py` combines member health with
  `select_briefing_items` in a read-only preview. The reader gets bounded
  titles and the selected IDs. Disabled and automatically paused sources
  both count as paused. The app passes a transient `BriefingReview` through
  the operation coordinator. Execution compares the selected IDs, mode,
  preset and resolved route before calling the provider. A changed review
  ends the accepted receipt without advancing coverage.
  `SubscriptionsDB` checks membership at claim and schedule writes. Removing
  every member suspends projection and preserves the cadence and history.
  Both the projection and the job handler require at least one member whose
  latest check succeeded. A stale job cannot record a quiet attempt while
  all the members are unchecked or failing.
- `inspect_briefing_provider` resolves the saved or preset pair and checks
  provider readiness. Console's provider identity supplies the handler key.
  `resolve_demo_consent` supplies the same target to Library Reports and the
  Watchlists banner. The service checks the confirmed target again inside
  the seed lock. Reuse checks the approved source IDs and mode before fetching
  and again when selecting items. For a new list, the schedule stays off
  until all initial checks finish. The interval and first generation claim
  commit together. If every fetch fails, only the interval is saved.
- The reader separates selected text from the newest attempt. Explicit reload
  skips reconciliation writes and never starts generation. A missed receipt
  retains its original ID for recovery. `briefing_outcomes.py` provides safe
  notices. Scheduled completion refreshes the matching open local reader even
  when notifications are disabled.
- The later of `last_attempt_at` and `last_completed_at` anchors the rolling
  interval. `last_written_at` includes only complete rows. Empty rows remain
  part of the existing completion
  projection and never trigger a cast. The handler requests a fresh queue
  projection when a stale dispatch precedes the next eligible slot, including
  after a manual run or a resume on the next local day.

## Briefing schedules

[ADR-407](../../backlog/decisions/407-watchlist-briefing-clocks-and-activation.md)
defines one opt-in schedule per local Watchlist. Subscriptions v4 executes
`DB/migrations/subscriptions_v3_to_v4_briefing_clock.sql` in the version
transaction. Existing interval seconds and Off settings survive. Off clears
timing while retaining selections, history and source monitoring. Keep a
pre-upgrade backup for rollback to an older app. There is no down migration.

- The `watchlists` row stores either `briefing_cadence_seconds` or
  `briefing_local_time`, `briefing_timezone` and UTC `briefing_activated_at`.
  Both choices absent means Off. `briefing_last_claimed_date` records an
  admitted fixed occurrence. `briefing_schedule_revision` guards edits and
  invalidates stale queue entries.
- `Scheduling/services/briefing_clock.py` derives the mode from the timing
  fields and resolves a civil minute through both UTC round trips. The IANA
  zone stays pinned. Python uses packaged `tzdata` if system zone data is
  unavailable. A missing zone blocks that schedule. A fold uses its first
  instant, a gap advances within the date and a skipped date has no slot.
  `briefing_projection.py` shares eligibility between the editor, Console
  and scheduler. Rolling jobs use UTC elapsed time. Fixed jobs require a
  slot after activation and can catch up only on the current local date.
- The queue carries a `BriefingTask` with the existing `briefing:<id>` key,
  revision and due local date for fixed jobs. `briefing_handler.py` checks
  admission and reprojects after dispatch or resume. Through the briefing
  service, `SubscriptionsDB.accept_briefing` rechecks eligibility, revision,
  membership and preset under `BEGIN IMMEDIATE`. Only a winning generating
  row consumes the date in that transaction. A competing manual run defers
  the claim. Empty, interrupted and failed winners retain the consumed date.
- `briefing_schedule_dialog.py` reviews a draft before submitting it through
  the local command service. The writer rechecks the reviewed state before
  saving. The approved Console command accepts `daily_local`, `time_of_day`
  and `timezone` together, or an interval or Off. External MCP stays read-only.
  Receipts distinguish stored timing, scheduler acknowledgement and readiness.
- `UI/Screens/scheduling/briefing_summary.py` pages through scheduled lists
  and passes a local ID and revision to Briefings. The reader validates the loaded scope before
  selecting the latest written text. A stale target returns to selection.
  Source monitoring has separate controls. Pausing a shared source rechecks
  affected memberships under the write lock after confirmation.

## Boundaries

- Scheduling owns **when**; `LocalWatchlistsService` owns **what a run is**; `SubscriptionsDB` owns all durable state — handlers are stateless apart from the briefing handler's in-flight task set.
- `Subscriptions/scrapers/` (reddit/youtube/github/hackernews/…) is registered but has **no importers** — legacy/dead; the eight types in the DB CHECK are the real vocabulary. Likewise `Constants.SUBSCRIPTION_TYPES` / `SUBSCRIPTION_UPDATE_FREQUENCIES` have zero consumers — cadence is raw seconds in `check_frequency`.
- Local vs server sources split at `watchlist_scope_service.py`; some server flows declare local run-execution unsupported.
- `Subscriptions/SUB-Arch.md` self-declares as historical; only its "what actually runs" banner is current.

## Config keys (`[scheduling]`)

`watchlist_checks_enabled` (default true — the sole executor gate; there is no legacy scheduler behind it), `watchlist_checks_shadow` (default false — fetch-and-discard diagnostics; cannot probe sitemap/api, reports `shadow_unsupported`; ignores cadence, so leaving it on means no real checks run), `briefing_schedules_enabled` (default true; each Watchlist opts into one daily time or rolling interval), `handler_timeout_seconds` (300). Per-subscription columns act as config: `check_frequency`, `change_threshold`, `ignore_selectors`, `auto_pause_threshold`, extraction settings, `etag`/`last_modified`.

## Failure behaviors

| Case | Behavior |
| --- | --- |
| Claim race | Loser gets the winner's receipt and waits |
| Cancellation mid-run | Terminal failure recorded, then re-raised (deliberately not shielded); a second cancel at shutdown can leave a visible, re-runnable `running` row |
| All-URL error run | Run fails so auto-pause can trigger; entirely-skipped guard runs bypass health accounting |
| Briefing crash | Claim registry + zombie sweep bounded by a captured max row id (never fails rows this process just created) |
| Shadow mode | Fetches and discards; never writes `last_checked` |

#### Pre-landing review

- TASK-48216 adds v11 indexes (`subscriptions_v10_to_v11_radar_indexes.sql`) on every Radar foreign key that a reader item or work deletion probes. `radar_collection.collect` reads up to `PAGES_PER_CHECK` pages per provider and `Window.narrow` halves a window whose total keeps moving. `mark_attempted` closes a due interval even when a check makes no request.
- TASK-48960 carries `Window.skip_invalid` into the next window after a skipped record, and `_EXISTING_ITEM` fixes the join order so a collected record reads its work's aliases instead of the watch's whole history. `authorize` turns the runtime policy's `PolicyDeniedError` into the `PermissionError` that `execute_run` handles as a denied check.
- `radar_analysis` disables transport retries inside one charged attempt, gives reasoning models a larger reserved reply and stops a source after `UNUSABLE_LIMIT` malformed replies in a row. `radar_history.notices_for` matches notices by paper across watches. `radar_briefing.with_warning` applies current warnings to kept, cast and tool copies.
- The Radar steps make an old Subscriptions backup cross up to nine migrations. Recovery validation (`Backup_Recovery/sqlite_validation.py::_check`) scans all rows of the source and of the result (once more after an embedded ChaChaNotes merge), not of each step between, and still checks the catalog, stamp and domain at each intermediate step. Each check gets a fresh step budget scaled to the file size. All checks share one CPU deadline.

## Governing decisions and docs

ADR-018 (`018-watchlists-tui-screen.md`, superseded in IA by 042), ADR-019 (`019-watchlist-scheduler-migration.md` — the handler is the sole executor; the old scheduler/briefing-aggregation stack was deleted), ADR-042 (`042-watchlists-reader-first-ia.md`), ADR-307 (OPML mapping), ADR-323 (`323-daily-reports-surface-and-demo-seeding.md`). Specs: `Docs/superpowers/specs/2026-07-30-watchlists-briefings-design.md`, `2026-08-05-watchlists-reader-first-design.md`, `2026-08-01-kept-briefings-design.md`, `2026-07-29-watchlists-noise-not-volume-design.md`. See the [Watchlists guide](../User_Guide/watchlists.md) and [quickstart](../User_Guide/watchlists-quickstart.md). See [scheduling-workflows.md](./scheduling-workflows.md) for the loop that drives these handlers.

## Verified gotchas

1. The DB CHECK on `subscriptions.type` is the authoritative type list — not `Constants.SUBSCRIPTION_TYPES`.
2. The unique indexes are the claims: don't add a code-level lock on top; the winner-receipt path is the designed behavior.
3. `subscription_stats`/`get_subscription_health` have no readers; the Runs pane reads `local_watchlist_runs`.
4. Failure recording deliberately avoids double-counting `consecutive_failures` when a run row already exists.
5. Shadow mode ignores cadence — leaving it enabled silently disables real checking.
