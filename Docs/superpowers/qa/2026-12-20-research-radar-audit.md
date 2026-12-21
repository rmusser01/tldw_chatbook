# Research Radar implementation audit

After TASK-48006 through TASK-48025, see the [final audit against the dedicated server branch](2026-12-20-research-radar-final-audit.md) for the remaining issues and reproduction steps.

20 December 2026 · Local working tree based on `9eaa21f958` · Phases 1–3

**The reading and review flows work, but a complete run can still conceal missing papers.** Address authority, publication identity and misleading completeness before relying on unattended monitoring. Then protect derived evidence and review judgments. The 19 original tasks remain closed. This audit adds 20 follow-ups with 60 acceptance criteria.

| Priority | Where to start | Follow-ups |
| --- | --- | --- |
| High | Stop requests after detachment and prove restore behavior | [48006](#task-48006), [48023](#task-48023) |
| High | Preserve distinct works and detect unreliable provider coverage | [48007](#task-48007), [48008](#task-48008), [48009](#task-48009), [48010](#task-48010) |
| High | Surface gaps and corrections, and avoid unsupported comparisons | [48015](#task-48015), [48016](#task-48016), [48020](#task-48020) |
| Medium | Recover stalled windows and preserve discovery context | [48011](#task-48011), [48012](#task-48012), [48013](#task-48013), [48014](#task-48014), [48017](#task-48017) |
| Medium | Explain queue progress and keep derived evidence current | [48018](#task-48018), [48019](#task-48019), [48021](#task-48021), [48022](#task-48022) |
| Medium | Close verification gaps | [48024](#task-48024), [48025](#task-48025) |

## Verification after TASK-48006 through TASK-48010

The findings below describe the original audit. The first five fixes now cover final detachment, legacy arXiv IDs, conflict review, invalid provider metadata and page consistency. [User workflow](../../User_Guide/watchlists.md#follow-papers-with-research-radar) · [Implementation](../../Architecture/subscriptions-watchlists.md#local-research-radar) · [Regression cases](../../../Tests/Subscriptions/test_radar_audit.py)

The targeted run passed 275 tests. The two additional offline compatibility checks used the sibling `tldw_server` checkout at `204a13724d` and its `arxiv_success.xml` and `arxiv_empty.xml` gateway fixtures. The successful example retained both the derived preprint key and the explicit journal DOI. No server deployment or outbound requests were required. The local suite runs independently of that checkout.

```sh
.venv/bin/python -m pytest -q Tests/Subscriptions/test_radar_audit.py \
  Tests/Subscriptions/test_watchlist_bundle_service.py \
  Tests/Subscriptions/test_radar_phase2.py \
  Tests/Subscriptions/test_radar_collection.py \
  Tests/Watchlists/test_radar_dialog.py \
  Tests/DB/test_radar.py \
  Tests/Research/test_radar_preview.py \
  Tests/Research/test_academic_providers.py \
  Tests/Subscriptions/test_briefing_service.py \
  Tests/Subscriptions/test_radar_review.py \
  Tests/UI/test_design_token_governance.py \
  Tests/Scheduling/test_watchlist_scheduling_end_to_end.py \
  Tests/UI/test_watchlists_run_detail.py::test_clicking_a_run_row_fills_run_detail_items_and_logs \
  Tests/UI/test_watchlists_run_detail.py::test_keyboard_selection_fills_run_detail_items_and_logs \
  Tests/Subscriptions/test_radar_insights.py \
  Tests/Subscriptions/test_watchlist_feed_api_in_flight_guard.py \
  Tests/Subscriptions/test_briefing_selection.py \
  Tests/Subscriptions/test_watchlist_failure.py::test_failed_radar_run_retains_only_known_providers_and_validated_coverage \
  Tests/Subscriptions/test_source_authority_boundary.py -n 4 --tb=short
```

## Verification after TASK-48011 through TASK-48015

[Window and receipt tests](../../../Tests/Subscriptions/test_radar_windows.py) exercise restart, duplicate alerts, backoff, delayed deposits, saved match evidence, transactional copy failure, scheduled warnings and late items. [Keyboard tests](../../../Tests/Watchlists/test_radar_dialog.py) cover copy, cancellation, preview invalidation, later edits and returning to the selected paper from its original run.

The sibling `tldw_server` checkout at `204a13724d` accepted `7200` and `Thu, 10 Dec 2026 02:00:00 GMT` and rejected `private`, `-2` and `1.5` in `_valid_discovery_retry_after`. The local fixtures exercise these same cases without a runtime dependency on the server or a live provider.

Across targeted runs, all 353 distinct cases passed. This covers the previous command plus the suites below. The first combined run passed 308 cases and stopped 30 Reports tests during configuration setup. The Reports module now uses the repository's `bootstrap_profile` marker with per-app temporary databases. All 31 Reports tests passed on rerun, including the new rendered receipt check. The final window, collection and source authority run passed all 31 cases, including the added migration and cooldown tests.

```sh
.venv/bin/python -m pytest -q Tests/Subscriptions/test_radar_windows.py \
  Tests/Scheduling/test_briefing_handler.py Tests/UI/test_artifacts_screen_reports.py \
  Tests/Watchlists/test_watchlists_artifacts_pane.py::test_failed_and_empty_briefings_explain_themselves \
  -n 4 --tb=short
```

Ruff formatting passed. The Reports screen's 15 lint findings and Bandit's medium-severity XML parser warning in `academic_providers.py` also occur on the same statements in HEAD. No new findings or dependency changes were introduced.

## Verification after TASK-48016 through TASK-48020

[ADR-419](../../../backlog/decisions/419-radar-evidence-revisions.md) covers these changes. The [regression fixtures](../../../Tests/Subscriptions/test_radar_revisions.py) use SQLite and controlled providers, clocks and model responses. They check corrections outside selection, in-flight retraction, later versions, duplicate revision events, stale jobs, admission limits, retries, net throughput and conservative pair review. [Database fixtures](../../../Tests/DB/test_radar.py) exercise v9 through normal opening and recovery. [Reports fixtures](../../../Tests/UI/test_artifacts_screen_reports.py) verify the visible warning while the stored original remains intact.

In an offline comparison, the sibling `tldw_server` checkout at `204a13724d` returned `doi:10.1234/x` from `Research/discovery/identity.py::build_fingerprint` for both an old and a new abstract. Chatbook retains that work identity and compares retrieved content separately. The server's `Research/synthesizer.py` identifies markers in notes. Chatbook evaluates only the two selected local cards and stores decisions locally. Existing collection, model reservations and briefing delivery remain under their current owners.

The combined run passed 440 of 444 cases and raised a file descriptor growth warning on one worker. The four failures involved bootstrap admission, Textual teardown and a missing-file notification timeout. All four passed together on a serial rerun. The focused audit and revision run passed 36 cases. A final serial group passed 43 tests, including the four earlier failures, native and recovery migrations, evidence revisions, queue behavior and review controls. The file descriptor warning did not recur there. Its cause in the parallel run remains unisolated. Formatting and diff checks passed. Comparing against HEAD found no added Ruff or medium-or-higher Bandit findings.

The following checks extend the two sets above.

```sh
.venv/bin/python -m pytest -q Tests/Subscriptions/test_radar_revisions.py \
  Tests/DB/test_subscriptions_db.py Tests/DB/test_subscriptions_briefing_clock_migration.py \
  Tests/DB/test_subscriptions_db_briefing_provenance_migration.py \
  Tests/DB/test_subscriptions_db_agent_read_only.py \
  Tests/Backup_Recovery/test_operational_owners.py::test_subscriptions_complete_audio_requires_exact_profile_payload \
  Tests/Watchlists/test_watchlists_artifacts_pane.py::test_generate_records_a_complete_briefing_and_renders_its_body \
  Tests/Watchlists/test_watchlists_artifacts_pane.py::test_the_briefings_list_read_runs_off_the_event_loop_thread \
  -n 4 --tb=short
```

## Verification after TASK-48021 through TASK-48025

The [release record](2026-12-20-research-radar-release.md) gives the fixture command, call counts, observed timings, assumed rates, and verification boundaries. The original findings below remain a record of the pre-fix state.

- TASK-48021 uses reviewed vocabulary and current human judgments for selective append. The [review tests](../../../Tests/Subscriptions/test_radar_review.py) include dismissal after preview and keyboard selection after discard.
- TASK-48022 keeps versioned card coordinates in Subscriptions v10. [Report reopening](../../../Tests/Subscriptions/test_radar_revisions.py) checks two merged papers, an invented claim, an edited abstract, lost membership and a deleted source.
- TASK-48023 reproduced unapproved calls to recording providers, then verified that the [restore fixture](../../../Tests/Backup_Recovery/test_activation_radar.py) recorded none until both local reviews. The [operator guide](../../User_Guide/watchlists.md#resume-after-recovery) covers reactivation.
- TASK-48024 exposed a clipped Sources button and an unreachable Feed Items pane. The [keyboard journeys](../../../Tests/Watchlists/test_radar_dialog.py) use the application stylesheet with an ordinary RSS feed and Radar watch at 80×24 and 120×38.
- TASK-48025 measured two cold workflows. Both passed the duplicate and authorization checks. The enabled run resolved all four displayed quotations.

## Scope and evidence

The baseline is the [design requirements](../specs/2026-12-20-research-radar-design.md#first-release), [later increments](../specs/2026-12-20-research-radar-design.md#later-increments), [release criteria](../specs/2026-12-20-research-radar-design.md#release-evidence-and-backlog) and [ADR-418](../../../backlog/decisions/418-research-radar-source-ownership.md). The original audit table describes the pre-implementation state. Later implementation notes explain design choices without closing unmet requirements. Line numbers refer to the audited working tree, which includes uncommitted files.

- **11 reproduced findings** came from controlled local examples. Twelve diagnostic cases exercised real SQLite storage, scripted provider results, a recording chat dispatcher, local workspace owners and a controlled clock. Some cases exercise multiple findings. The observations below describe what happened. The diagnostic cases were temporary and are separate from the regression count.
- **Six design or code gaps** are visible in the implementation. Three more findings need verification. In particular, a missing restore test does not establish that restoration caused a request.
- **193 existing tests passed** in 100.18 seconds. The run covered the original four audit files, Radar services, migrations, scheduling, briefing publication, UI journeys and design tokens. No live API, paid model, server deployment or full repository sweep was used.
- The three dated providers, seven documented interactive-only adapters, local lexical comparison, append-only notes, in-app scheduling and absence of automatic full-text downloads are intentional limits. This audit does not require adding DOAJ, cloud comparison, an independent scheduler or automatic note edits. The ranking fixture's 7/10 seeded result and 6/10 keyword baseline do not establish live recall.

### Traceability to completed work

| Phase | Original tasks | Verified behavior | Remaining work |
| --- | --- | --- | --- |
| 1 | 47559, 47562–47563 | Explicit preview, revisioned profiles, DOI aliases and conflict storage | [48007](#task-48007), [48008](#task-48008), [48010](#task-48010), [48013](#task-48013), [48017](#task-48017) |
| 1 | 47564–47565 | Shared claims, manual and scheduled collection, rollback and replay | [48006](#task-48006), [48009](#task-48009), [48011](#task-48011), [48023](#task-48023) |
| 1 | 47566–47567 | Local query handoff, confirm, edit, pause, per-provider receipts | [48012](#task-48012), [48013](#task-48013), [48014](#task-48014), [48024](#task-48024) |
| 1 | 47568 | Mixed digest selection, independent watermarks and source item links | [48015](#task-48015), [48016](#task-48016), [48022](#task-48022) |
| 2 | 47569–47571 | OpenAlex identity choices, capability matrix, explicit editorial history | [48007](#task-48007), [48012](#task-48012), [48016](#task-48016), [48017](#task-48017) |
| 2 | 47572–47573 | Leases, reservations, prompt hashes, exact quotation checks | [48006](#task-48006), [48018](#task-48018), [48019](#task-48019), [48022](#task-48022), [48023](#task-48023) |
| 2 | 47574–47576 | Optional local ranking, reversible feedback, equal-period trends with coverage checks | [48008](#task-48008), [48010](#task-48010), [48024](#task-48024), [48025](#task-48025) affect confidence in inputs and release evidence |
| 3 | 47577 | Explicit named workspace selection, revalidation and transient excerpts | [48021](#task-48021), [48024](#task-48024) concern downstream use and verification |
| 3 | 47578 | Ordered paper pairs, human confirmation and dismissal, invalidation on notices | [48016](#task-48016), [48020](#task-48020) |
| 3 | 47579 | Selective append, version checks, replay markers and correction warnings | [48021](#task-48021), [48024](#task-48024) |

### Repeat the regression run

From the repository root, run the following targeted command.

```sh
.venv/bin/python -m pytest -q Tests/Subscriptions/test_radar_phase2.py \
  Tests/Subscriptions/test_radar_collection.py \
  Tests/Watchlists/test_radar_dialog.py \
  Tests/DB/test_radar.py \
  Tests/Research/test_radar_preview.py \
  Tests/Research/test_academic_providers.py \
  Tests/Subscriptions/test_briefing_service.py \
  Tests/Subscriptions/test_radar_review.py \
  Tests/UI/test_design_token_governance.py \
  Tests/Scheduling/test_watchlist_scheduling_end_to_end.py \
  Tests/UI/test_watchlists_run_detail.py::test_clicking_a_run_row_fills_run_detail_items_and_logs \
  Tests/UI/test_watchlists_run_detail.py::test_keyboard_selection_fills_run_detail_items_and_logs \
  Tests/Subscriptions/test_radar_insights.py \
  Tests/Subscriptions/test_watchlist_feed_api_in_flight_guard.py \
  Tests/Subscriptions/test_briefing_selection.py --tb=short -n 3
```

### Reproduce the diagnostic cases

Use the file-backed [collection fixture](../../../Tests/Subscriptions/test_radar_collection.py), [card and workspace fixtures](../../../Tests/Subscriptions/test_radar_review.py) and [queue fixtures](../../../Tests/Subscriptions/test_radar_phase2.py). Use separate databases for each case. Replace provider calls with scripted pages and chat with a recording fake.

| Input and action | Observed outcome |
| --- | --- |
| Remove the only membership with `remove_source`, then launch a check. Separately enable analysis with one pending paper, detach and call `step`. | Two provider calls, one new reader item. The separate queue made one chat call. No real data was sent. |
| Collect `hep-th/9901001v1` and `hep-th/9901002v1` using the adapter's derived DOIs on consecutive days. | Two observations shared the truncated DOI and reader item 1. |
| Reuse two provider IDs with DOI `10.1234/a` followed by `10.1234/b`. | Two conflicts, a completed run, `incomplete=False` and a complete Read state. |
| Return one valid arXiv item and an OpenAlex item whose abstract is a list at the provider-page boundary. | Run failed and neither reader item committed. This tests a malformed adapter payload, not live provider behavior. |
| Return one record with a zero total. Separately return the same ID on pages one and two at limit one, total two. | Both paths marked complete. The latter had just one observation. |
| Give `_window` a provider-error state at page 1001, then advance ten days. | Same page and frozen dates. This shows the retry behavior, not an actual provider expiry. |
| Rate-limit both providers on the first check, then generate a digest. | Read said incomplete. The empty briefing had no body or error and zero chat calls. |
| Add a correction to a paper with a ready finding, then call `annotate` and `finalize` on that paper. | The finding remained in prompt evidence. The deterministic report section did not mention the correction. |
| Enqueue three papers, complete one, then change that paper's abstract and step again. | Two pending, one completion/hour, 120-minute ETA. After the controlled evidence change the old job stayed done and no current card was available. |
| Use “40” for sample, “randomized trial” for method, adult sleep and child practice questions, then opposite recall directions. | A contradiction candidate was proposed. The fixture tests insufficient context, not a medical conclusion. |
| Compare one paper separately with an allowed note and media item, using the same target note. | Different comparison excerpts produced identical draft text. |

## Findings and backlog

Each finding links to the new task and the inspected source. The task contains the expected behavior and regression criteria. The order below follows the phase of the primary fix. IDs are independent of execution order.

### Phase 1

#### TASK-48006

[Stop unattended requests after the final watch membership is removed](../../../backlog/tasks/task-48006%20-%20Research-Radar---Stop-unattended-requests-after-the-final-watch-membership-is-removed.md) · **High** · Reproduced

After removing the sole membership, a manual run called both scripted providers and wrote a reader item. An enabled queue dispatched one fake chat call after detachment. ADR-418 requires a live membership before requests.

[radar_collection.py lines 94–114,251–264,315–353](../../../tldw_chatbook/Subscriptions/radar_collection.py#L94) · [radar_analysis.py lines 151–160,192–206,293–329](../../../tldw_chatbook/Subscriptions/radar_analysis.py#L151)

#### TASK-48007

[Keep legacy arXiv identifiers distinct from journal DOIs](../../../backlog/tasks/task-48007%20-%20Research-Radar---Keep-legacy-arXiv-identifiers-distinct-from-journal-DOIs.md) · **High** · Reproduced

The arXiv DOI helper returned 10.48550/arxiv.hep-th for both hep-th/9901001v1 and hep-th/9901002v1. Two scripted checks associated both records with item 1.

[academic_providers.py lines 62,164–170,263–296](../../../tldw_chatbook/Research_Interop/academic_providers.py#L62) · [research_radar.py lines 164–204](../../../tldw_chatbook/DB/research_radar.py#L164)

#### TASK-48008

[Expose conflicting publication identifiers in Runs and Read](../../../backlog/tasks/task-48008%20-%20Research-Radar---Expose-conflicting-publication-identifiers-in-Runs-and-Read.md) · **High** · Reproduced

Two providers changed DOI for stable record IDs. The database recorded two conflicts while the run completed, incomplete was false and Read said complete. There is no Radar conflict reader.

[research_radar.py lines 164–176](../../../tldw_chatbook/DB/research_radar.py#L164) · [radar_collection.py lines 210–215,294–311](../../../tldw_chatbook/Subscriptions/radar_collection.py#L210)

#### TASK-48009

[Isolate malformed provider metadata from healthy pages](../../../backlog/tasks/task-48009%20-%20Research-Radar---Isolate-malformed-provider-metadata-from-healthy-pages.md) · **High** · Reproduced

A scripted OpenAlex record with a list-valued abstract and a valid arXiv sibling produced a failed run with zero reader items. Identity validation alone did not protect the shared transaction.

[radar_collection.py lines 142–184,251–292,319–340](../../../tldw_chatbook/Subscriptions/radar_collection.py#L142) · [radar.py lines 137–155](../../../tldw_chatbook/Research_Interop/radar.py#L137)

#### TASK-48010

[Require consistent page evidence before declaring coverage complete](../../../backlog/tasks/task-48010%20-%20Research-Radar---Require-consistent-page-evidence-before-declaring-coverage-complete.md) · **High** · Reproduced

A result count of zero with one record was called complete. With page size one and total two, two consecutive pages containing the same record also produced complete coverage and one observation.

[radar.py lines 137–159](../../../tldw_chatbook/Research_Interop/radar.py#L137) · [radar_collection.py lines 265–294](../../../tldw_chatbook/Subscriptions/radar_collection.py#L265) · [radar_trends.py lines 22–46](../../../tldw_chatbook/Subscriptions/radar_trends.py#L22)

#### TASK-48011

[Recover expired continuations and honor provider retry timing](../../../backlog/tasks/task-48011%20-%20Research-Radar---Recover-expired-continuations-and-honor-provider-retry-timing.md) · **Medium** · Code gap

An errored window at page 1001 remained at page 1001 ten days later. A fixed 15-minute rate-limit delay and ordinary cadence are the only visible retry choices. There is no distinct expired-continuation path.

[radar_collection.py lines 28–47,117–127,265–284,315–352](../../../tldw_chatbook/Subscriptions/radar_collection.py#L28) · [academic_providers.py lines 123–162](../../../tldw_chatbook/Research_Interop/academic_providers.py#L123)

#### TASK-48012

[Make overlap and provider date semantics explicit per watch](../../../backlog/tasks/task-48012%20-%20Research-Radar---Make-overlap-and-provider-date-semantics-explicit-per-watch.md) · **Medium** · Design gap

Overlap is fixed at one day. Adapters filter on submission or publication date. The spec calls for configurable overlap and a preference for supported update-time windows. Older corrections can be missed.

[radar_collection.py lines 117–127,391–402](../../../tldw_chatbook/Subscriptions/radar_collection.py#L117) · [academic_providers.py lines 204–213,593–596,701–706](../../../tldw_chatbook/Research_Interop/academic_providers.py#L204) · [radar.py lines 46–63](../../../tldw_chatbook/Research_Interop/radar.py#L46)

#### TASK-48013

[Preserve match reasons from preview through Read and Reports](../../../backlog/tasks/task-48013%20-%20Research-Radar---Preserve-match-reasons-from-preview-through-Read-and-Reports.md) · **Medium** · Design gap

Preview lists counts and example titles. Reader metadata retains the query but lacks the historical local predicates that passed. The briefing evidence note reconstructs a query label, and Read points to Runs in text.

[radar_dialog.py lines 419–448](../../../tldw_chatbook/UI/Watchlists_Modules/radar_dialog.py#L419) · [radar_collection.py lines 189–211,436–444](../../../tldw_chatbook/Subscriptions/radar_collection.py#L189) · [radar_briefing.py lines 30–50,81–85](../../../tldw_chatbook/Subscriptions/radar_briefing.py#L30)

#### TASK-48014

[Offer an independent copy when editing a shared radar](../../../backlog/tasks/task-48014%20-%20Research-Radar---Offer-an-independent-copy-when-editing-a-shared-radar.md) · **Medium** · Design gap

The editor warns that changes affect every linked list but offers only save, pause and cancel. The first-release design also offers independent settings.

[radar_dialog.py lines 230–265,450–499](../../../tldw_chatbook/UI/Watchlists_Modules/radar_dialog.py#L230) · [radar_collection.py lines 52–80](../../../tldw_chatbook/Subscriptions/radar_collection.py#L52)

#### TASK-48015

[Keep coverage warnings on empty briefing receipts](../../../backlog/tasks/task-48015%20-%20Research-Radar---Keep-coverage-warnings-on-empty-briefing-receipts.md) · **High** · Reproduced

After both providers were rate limited, Read showed incomplete but the briefing returned empty with no body or error and zero model calls. The early return drops coverage when there are no selected rows.

[radar_briefing.py lines 15–31](../../../tldw_chatbook/Subscriptions/radar_briefing.py#L15) · [briefing_service.py lines 807–828,1037–1059](../../../tldw_chatbook/Subscriptions/briefing_service.py#L807)

#### TASK-48023

[Verify restored Radar profiles require fresh execution authority](../../../backlog/tasks/task-48023%20-%20Research-Radar---Verify-restored-Radar-profiles-require-fresh-execution-authority.md) · **High** · Verification gap

ADR-418 says restoration alone grants no permission to send a query. Recovery fixtures preserve enabled settings. The audit found no end-to-end proof that a restored live profile cannot resume requests solely from restored flags. No post-restore egress was observed or attempted.

[recovery_operations.py lines 1075–1095,1886–1925](../../../tldw_chatbook/DB/recovery_operations.py#L1075) · [radar_collection.py lines 83–114](../../../tldw_chatbook/Subscriptions/radar_collection.py#L83) · [radar_analysis.py lines 177–207](../../../tldw_chatbook/Subscriptions/radar_analysis.py#L177) · [app_service_wiring.py lines 3564–3576](../../../tldw_chatbook/app_service_wiring.py#L3564)

#### TASK-48024

[Verify narrow-terminal Radar journeys and focus recovery](../../../backlog/tasks/task-48024%20-%20Research-Radar---Verify-narrow-terminal-Radar-journeys-and-focus-recovery.md) · **Medium** · Verification gap

The current creation, identity, exploration and review pilots use widths of 100 to 120 columns. Standalone modal coverage does not prove the complete narrow-terminal journey with the application stylesheet.

[radar_dialog.py lines 245–271](../../../tldw_chatbook/UI/Watchlists_Modules/radar_dialog.py#L245) · [radar_review_dialog.py lines 25–82](../../../tldw_chatbook/UI/Watchlists_Modules/radar_review_dialog.py#L25) · [radar_explore.py lines 42–91](../../../tldw_chatbook/UI/Watchlists_Modules/radar_explore.py#L42)

### Phase 2

#### TASK-48016

[Carry corrections and retractions into paper evidence and briefings](../../../backlog/tasks/task-48016%20-%20Research-Radar---Carry-corrections-and-retractions-into-paper-evidence-and-briefings.md) · **High** · Reproduced

After a correction was recorded, briefing annotation still included the original finding and finalization produced no correction warning. The pair and synthesis paths check notices, but the ordinary card-to-briefing path does not.

[radar_briefing.py lines 54–108](../../../tldw_chatbook/Subscriptions/radar_briefing.py#L54) · [briefing_service.py lines 830–853](../../../tldw_chatbook/Subscriptions/briefing_service.py#L830) · [radar_history.py lines 111–133](../../../tldw_chatbook/Subscriptions/radar_history.py#L111) · [radar_review.py lines 55–93](../../../tldw_chatbook/Subscriptions/radar_review.py#L55)

#### TASK-48017

[Distinguish substantive publication changes from metadata cleanup](../../../backlog/tasks/task-48017%20-%20Research-Radar---Distinguish-substantive-publication-changes-from-metadata-cleanup.md) · **Medium** · Code gap

Observation conflicts only fill a missing item link. The reader hash represents work ID and version. A revised abstract behind the same provider ID, DOI and version has no separate evidence fingerprint. arXiv versions are parsed but unversioned updates are lost.

[research_radar.py lines 148–213](../../../tldw_chatbook/DB/research_radar.py#L148) · [radar_collection.py lines 164–184,214–248](../../../tldw_chatbook/Subscriptions/radar_collection.py#L164) · [subscriptions_v4_to_v5_research_radar.sql lines 23–36](../../../tldw_chatbook/DB/migrations/subscriptions_v4_to_v5_research_radar.sql#L23)

#### TASK-48018

[Make analysis discovery respect changed evidence and prompt revisions](../../../backlog/tasks/task-48018%20-%20Research-Radar---Make-analysis-discovery-respect-changed-evidence-and-prompt-revisions.md) · **Medium** · Reproduced

After a completed job, changing the bounded abstract removed the ready card. Discovery still saw a done job for the same item, route and model. The item had no current card or replacement job. This was a controlled input-change probe, not a live update.

[radar_analysis.py lines 49–77,151–171,216–237](../../../tldw_chatbook/Subscriptions/radar_analysis.py#L49) · [radar_details.py lines 16–32,119–134](../../../tldw_chatbook/UI/Watchlists_Modules/radar_details.py#L16)

#### TASK-48019

[Report analysis backlog and drain time using net throughput](../../../backlog/tasks/task-48019%20-%20Research-Radar---Report-analysis-backlog-and-drain-time-using-net-throughput.md) · **Medium** · Reproduced

Three new jobs and one completion in an hour yielded two pending and a 120-minute drain estimate. The estimate divides by completions without subtracting arrivals. Discovery admits at most 50 jobs per batch.

[radar_analysis.py lines 151–160,338–371](../../../tldw_chatbook/Subscriptions/radar_analysis.py#L151) · [radar_details.py lines 196–216](../../../tldw_chatbook/UI/Watchlists_Modules/radar_details.py#L196)

#### TASK-48022

[Retain passage and version links through Reports](../../../backlog/tasks/task-48022%20-%20Research-Radar---Retain-passage-and-version-links-through-Reports.md) · **Medium** · Design gap

Ready cards put offsets into the model prompt. Deterministic report evidence retains query, item ID and broad scope, without binding an extracted claim to its original passage and input version. A selected item ID alone cannot verify a claim.

[radar_briefing.py lines 54–108](../../../tldw_chatbook/Subscriptions/radar_briefing.py#L54) · [briefing_service.py lines 173–195,830–885](../../../tldw_chatbook/Subscriptions/briefing_service.py#L173) · [radar_cards.py lines 73–95](../../../tldw_chatbook/Subscriptions/radar_cards.py#L73)

#### TASK-48025

[Publish reproducible Radar release measurements](../../../backlog/tasks/task-48025%20-%20Research-Radar---Publish-reproducible-Radar-release-measurements.md) · **Medium** · Verification gap

The design includes a frozen ranking evaluation and individual replay and cost checks. The remaining release measures lack a repeatable end-to-end report with denominators and elapsed time.

[radar_analysis.py lines 211–268](../../../tldw_chatbook/Subscriptions/radar_analysis.py#L211) · [radar_collection.py lines 251–313](../../../tldw_chatbook/Subscriptions/radar_collection.py#L251) · [radar_cards.py lines 43–95](../../../tldw_chatbook/Subscriptions/radar_cards.py#L43)

### Phase 3

#### TASK-48020

[Require population evidence before suggesting a contradiction or replication](../../../backlog/tasks/task-48020%20-%20Research-Radar---Require-population-evidence-before-suggesting-a-contradiction-or-replication.md) · **High** · Reproduced

Two synthetic cards each said 40 for sample and randomized trial for method. Their questions referred to adults versus children and different interventions. Opposite recall directions produced a contradiction candidate. An equal sample size is insufficient population evidence.

[radar_pairs.py lines 24–59](../../../tldw_chatbook/Subscriptions/radar_pairs.py#L24) · [radar_cards.py lines 11–23](../../../tldw_chatbook/Subscriptions/radar_cards.py#L11) · [radar_review_dialog.py lines 88–95](../../../tldw_chatbook/UI/Watchlists_Modules/radar_review_dialog.py#L88)

#### TASK-48021

[Make synthesis reflect reviewed evidence and confirmed annotations](../../../backlog/tasks/task-48021%20-%20Research-Radar---Make-synthesis-reflect-reviewed-evidence-and-confirmed-annotations.md) · **Medium** · Reproduced

Comparing the same paper against different note and media excerpts yielded different comparison text but identical draft additions. The generator consumes paper fields and a generic question. It has no input for reviewed judgments or corpus-specific gaps.

[radar_review.py lines 100–167](../../../tldw_chatbook/Subscriptions/radar_review.py#L100) · [radar_synthesis.py lines 57–94,110–153](../../../tldw_chatbook/Subscriptions/radar_synthesis.py#L57) · [radar_pairs.py lines 110–161](../../../tldw_chatbook/Subscriptions/radar_pairs.py#L110)
