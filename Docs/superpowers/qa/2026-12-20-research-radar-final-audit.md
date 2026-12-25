# Research Radar final implementation audit

20 December 2026 · Chatbook working tree based on `9eaa21f958` · Original server review at `a3489a55ab9` · Contract v1 at `58c5dfc6344`

The original findings describe the pre-fix implementation. See verification for [the first five fixes](#verification-after-the-first-five-fixes) and [the remaining seven](#verification-after-the-remaining-seven-fixes).

The original review found **11 behavior gaps and one coordination gap** after three phases and 20 earlier fixes. The [first audit](2026-12-20-research-radar-audit.md) and [release measurements](2026-12-20-research-radar-release.md) remain historical evidence.

## Verification after the first five fixes

| Task | Evidence |
| --- | --- |
| [48083](#task-48083) | [Real recovery ledger](../../../Tests/Backup_Recovery/test_activation_radar.py) with a previously briefed paper, revision, retraction and feed. Denial preserves the watermark. The [selection race](../../../Tests/Subscriptions/test_radar_final_audit.py) removes a profile from another connection. |
| [48084](#task-48084) | Filtered OpenAlex retractions and Crossref corrections, including missing DOI, replay, excluded text, conflicting aliases and isolation between watches. |
| [48085](#task-48085) | Literal model lines, legacy bodies and bound quotes. [Reports export](../../../Tests/UI/test_artifacts_screen_reports.py) revokes membership between the preview and the save callback. |
| [48086](#task-48086) | Equal text in either provider order, richer abstracts, authorization of changed inputs and a late DOI merge where the queued title comes from a different record. |
| [48094](#task-48094) | Local comparison and [draft review](../../../Tests/Subscriptions/test_radar_review.py) exercise current evidence, changed classification rules and manual decisions. |

The [local regression cases](../../../Tests/Subscriptions/test_radar_final_audit.py) run without a server dependency. I also ran seven examples through `core/Watchlists/academic_cards.py::verify` in the dedicated server worktree at `2317a9a0b4a`. The verifier rejected the cropped negation, control-group qualifier, numerical limit and question. It accepted both complete sentences and a repeated sentence with an explicit offset. Chatbook lacks an occurrence index and conservatively abstains on the repeated sentence. The verifier was unchanged through `df5c9a7b829`. The server's ranking implementation has since landed on that branch. No server runtime, scheduler or database code was copied.

The final focused run passed **26 tests** with no warnings. Run it from the Chatbook root with the development environment installed.

```sh
.venv/bin/python -m pytest -q --tb=short \
  Tests/Subscriptions/test_radar_final_audit.py Tests/Backup_Recovery/test_activation_radar.py \
  Tests/UI/test_artifacts_screen_reports.py::test_radar_export_rechecks_passages_after_preview \
  Tests/Subscriptions/test_radar_insights.py::test_card_rechecks_input_and_briefing_reads_available_passages \
  Tests/Subscriptions/test_radar_windows.py::test_empty_mixed_receipt_reopens_notifies_and_keeps_late_items \
  Tests/Subscriptions/test_radar_release.py \
  Tests/Subscriptions/test_briefing_service.py::test_llm_failure_is_honest_and_loses_nothing
```

Additional, overlapping controls included 31 review and revision tests, 11 export and design checks and a 63-test briefing rerun. The briefing rerun warned about file descriptor growth of 206 against a threshold of 200. One concurrent test run reported `bootstrap_creation_unsettled` while opening a connection for alert evaluation. The affected supplier case passed alone and in the final run. The project Ruff gate, formatting of 13 Python files, targeted Bandit scan at medium severity and confidence, and whitespace checks passed. No live service or paid model was used.

## Verification after the remaining seven fixes

[Offline recovery cases](../../../Tests/Subscriptions/test_radar_recovery.py) use the local Watchlists service and SQLite. The initial run reproduced all ten failing cases. These checks now cover version drift across restarts, replay from the last valid date, real provider parsing with stubbed transport, per-source alerts across shared lists, unchanged paid inputs and closed historical periods. The [contract tests](../../../Tests/Subscriptions/test_radar_contract.py) also exercise missing capabilities and unexpected differences.

The broader targeted run passed **207 of 208** tests. The sole failure, `test_revisions_require_reapproval_and_keep_exact_job_keys`, used bare text to represent successful model responses. The revised fixture supplies schema-valid JSON and still checks preservation of each previous result across input and prompt changes. It passed in both follow-up runs. The final recovery, revision, identity and preview rerun passed **70 tests**. The overlapping keyboard, preview, approval, contract and design checks passed **34 tests**. These counts overlap. The broader run included all local Radar subscription tests, both release modes, the Watchlists dialogs, recovery, briefing integration, database and academic provider tests.

Reproduce the two follow-up runs from the Chatbook root.

```sh
.venv/bin/python -m pytest -q Tests/Subscriptions/test_radar_{contract,recovery,revisions}.py \
  Tests/DB/test_radar.py Tests/Research/test_radar_preview.py
.venv/bin/python -m pytest -q Tests/Watchlists/test_radar_dialog.py::test_keyboard_review_create_pause_and_read \
  Tests/Subscriptions/test_radar_revisions.py::test_revisions_require_reapproval_and_keep_exact_job_keys \
  Tests/Subscriptions/test_radar_recovery.py::test_dated_preview_matches_saved_validation_and_isolates_siblings \
  Tests/Subscriptions/test_radar_contract.py Tests/UI/test_design_token_governance.py
```

Ruff lint and formatting passed for 16 files. The repository Ruff gate and whitespace check passed. The high-severity Bandit scan passed. At medium severity the wider scan reported three unchanged sites, two static SQL concatenations in `DB/research_radar.py` with bound inputs and the existing ElementTree parser in `Research_Interop/academic_providers.py`. No dependencies, schema, external jobs or paid calls were added.

For the revision lookup, SQLite initially scanned an entire source's retrievals. With 1,000 synthetic aliases and 30 receipts each, the initial join took 11.2 ms per change over 20 lookups. Selecting aliases first let SQLite use the existing source, provider and record key and reduced the same lookup to 0.25 ms. This measurement covers the lookup only.

## Offline contract v1

[Shared inputs and expected outcomes](../../../Tests/Subscriptions/fixtures/research_radar_contract_v1.json) reference the dedicated `codex/research-radar-phase1` checkout of `tldw_server` at `58c5dfc6344b371fec84745339685b35d8676d5a`. Chatbook can run its checks alone. For the optional comparison use a trusted local checkout with its server dependencies installed. From the Chatbook root, substitute the two explicit paths below. The script imports code from the selected checkout. It needs no live API, credentials, provider calls or server process.

```sh
.venv/bin/python -m pytest -q Tests/Subscriptions/test_radar_contract.py
/path/to/server-venv/bin/python scripts/compare_research_radar_contract.py --server-root /path/to/tldw_server
```

The [comparator](../../../scripts/compare_research_radar_contract.py) prints the reference and checkout revisions and returns nonzero for missing capabilities or unexpected outcomes. The revision identifies HEAD. Use a clean copy of the three compared modules for reproducibility. They matched HEAD in this run. The script checks behavior on the selected checkout even when its revision differs. Review new differences before updating the fixture.

**19 examples, six expected differences, zero failures** at both `cc7194c27e7` and `58c5dfc6344`. The latter added the gated publication comparison. The first run used the earlier revision as its reference.

| Shared input | Chatbook owner and rule | Server comparison under `tldw_Server_API/app/core/` |
| --- | --- | --- |
| 11 DOI forms | `Research_Interop/radar.Publication` and `academic_providers._clean_doi` remove resolver query and fragment before decoding. Preserve bare suffix punctuation and escaped data, including escaped percent signs across repeated validation. Strip punctuation outside explicit angle brackets. | `Research/discovery/identity.normalize_doi` removes terminal punctuation and splits decoded delimiters. Cases 6, 7, 9, 10 and 11 distinguish punctuation, citation wrappers, escaped delimiters and nested escapes. |
| Four arXiv pairs | `Research_Interop/radar.page_key` and `Subscriptions/radar_collection._check_window` require distinct base works across frozen pages. Observation versions remain separate. | `Research/discovery/monitoring._record_fingerprint` agrees for modern, legacy, case-varied and distinct IDs. Server monitoring also requires explicit versioned input. |
| Four findings | `Subscriptions/radar_pairs._intact_finding` checks whole, unambiguous abstract passages before proposing comparisons. | `Watchlists/academic_cards.verify` rejects cropped sentences and accepts an intact passage. Case 4 supplies an explicit server offset for repeated text. Chatbook abstains because local extraction supplies only a substring. |

The server's existing controls include `tests/fixtures/research_discovery_gateway_adapters/{arxiv_success.xml,crossref_empty.json}`, `tests/Research/test_research_discovery_identity.py`, `test_radar_pages.py`, `test_radar_passages.py` and `tests/Watchlists/test_radar_{cards,delivery,ranking,trends}.py` under `tldw_Server_API/`. The comparator calls the three server owners directly. The only shared artifacts are offline examples. Preserve each implementation's authority over identity, local data and access checks.

## Scope and priorities

| [Original design](../specs/2026-12-20-research-radar-design.md) | Current implementation and earlier fixes | Audit findings addressed |
| --- | --- | --- |
| Phase 1 · 47559, 47562–47563, 47566 | Local preview, editable shared profiles, aliases and conflict review, including 48007–48009 and 48013 | [DOI identity](#task-48088), [preview validity](#task-48089) |
| Phase 1 · 47564–47565, 47567 | Shared claim, collection, continuation, retry and coverage under 48006, 48010–48012 and 48014–48015 | [Repeated works](#task-48087) |
| Phase 1 · 47568 | Separate briefings, list watermarks, evidence annotations and recovery admission under 48015, 48022–48023 | [Event-only approval](#task-48083), [imitated evidence](#task-48085) |
| Phase 2 · 47569–47571 | Identifier filters, dated Crossref, aliases, notices and revision receipts under 48016–48017 | [Filtered notices](#task-48084), [supplying record](#task-48086), [duplicate changes](#task-48090) |
| Phase 2 · 47572–47573 | Opt-in analysis, spending controls, reapproval, throughput and revalidated passages under 48018–48019 and 48022 | [Malformed results](#task-48091), [cropped context](#task-48094) |
| Phase 2 · 47574–47576 | Explained local ranking, feedback, exploration, coverage-aware periods and release fixtures | [Historical counts](#task-48092), [server comparison](#task-48093) |
| Phase 3 · 47577–47579 | Authorized local retrieval, reviewed pairs and selective, version-checked note additions under 48020–48021 | [Comparison validity](#task-48094) also depends on [current notices](#task-48084) and [correct inputs](#task-48086) |
| All phases · 48024–48025 | Prior keyboard journey and offline release evidence. Repeated the two release settings here | Extend coverage with the cases below. No new live UI or deployment claim |

The scope follows the design’s stated limits. Checks can only see returned records. Lexical retrieval is bounded to selected material. A candidate comparison still requires human review. The open-ended adapter roadmap, external full-text retrieval and a remote client would need separate product decisions.

## Server ownership and duplication

The sibling `tldw_server` at `204a13724d` and `tldw_server2/.worktrees/research-radar-phase1` share a Git origin. The latter holds the implementation checked for contract v1. At that revision `api/v1/endpoints/research_radar.py` defines the following gated routes under `/api/v1/watchlists/academic`. Paths in filenames below are relative to `tldw_Server_API/app/` unless prefixed by `Docs/`. Branch availability alone says nothing about rollout.

- `/preview`, `/monitors`, monitor detail, edit, archive and purge, `/matches`, match detail and retry, `/cards`, `/monitors/{monitor_id}/briefing` and `/monitors/{monitor_id}/trends`.
- `/matches/{match_id}/observations/{observation_id}` with `/explore`, `/inspect`, `/inspect/resolve`, `/citation-watch/preview` and `/citation-watch`.
- `/handoff`, `/ranking`, `/feedback` and `/feedback/reset`. These operations remain subject to server policy, separate feature switches and owner checks.

| Concern | Existing server owner | Chatbook boundary and reuse |
| --- | --- | --- |
| Monitoring | `api/v1/endpoints/research_radar.py`, `api/v1/schemas/research_radar_schemas.py`, `services/research_radar_monitors.py` | The gated `/api/v1/watchlists/academic` routes already handle preview, monitor lifecycle, matches and observations. A remote client should consume these operations. Local Watchlists continues to own subscriptions shared across lists and independent briefing clocks. |
| Discovery and durability | `core/Research/discovery/{identity,monitoring}.py`, `core/DB_Management/research_radar.py`, `core/Watchlists/academic_monitor.py` | Test common identifiers and repeat detection against the same inputs. Server confirmation, continuation tokens, per-Watchlist matches and baseline suppression differ from local progress and source alerts by design. Preserve local Crossref and provider capabilities. |
| Analysis and reports | `core/Watchlists/{academic_cards,academic_card_jobs,academic_delivery,academic_passages}.py` | Reuse verification examples. Server jobs, daily editions, card refresh and passage resolution belong to the server account. Chatbook owns its local leases, cost caps, watermark and receipt checks. |
| Exploration and review | `core/Watchlists/{academic_workspace,academic_handoff}.py`, passage and citation routes, `Docs/Runbooks/research_radar.md` | Server already offers explicit Media/Workspace handoff, optional Firecrawl exploration and confirmed one-hop watches. Local reference suggestions, transient Library comparisons and note diffs have different authorization and retention requirements. |
| Ranking | `core/Watchlists/academic_ranking.py`, server ADR-347 | The gated route uses per-membership feedback, title embeddings and a held-out check. Chatbook's `Subscriptions/radar_ranking.py` keeps source-scoped feedback and optional local ranking. Never transfer judgments implicitly. |
| Trends | `core/Watchlists/academic_trends.py`, `core/DB_Management/research_radar_trends.py` | Server ADR-348 remains proposed but the gated endpoint is implemented. It compares two publication periods across active topic monitors in a Watchlist. Chatbook's `Subscriptions/radar_trends.py` compares three discovery periods for one source and holds first-seen evidence fixed. |
| Privacy and delivery | Server ADRs 343–346, `Docs/Runbooks/research_radar.md` | A future remote client must use server-owned confirmation, baseline suppression, account permissions and daily delivery. Local sources can appear in multiple lists, include initial discoveries and use independent local briefing watermarks. Keep consent, budgets and credentials local. |

No Chatbook application references to `watchlists/academic`, `academic_monitor_id` or `radar_daily_v1` were found. A server delivery channel named Chatbook does not establish monitor integration. There is overlapping logic and measurable divergence, but no evidence here of Chatbook concurrently starting a second server monitor. The private pilot requires explicit enablement and a continuation key. Keep local consent and credentials separate. Avoid copying the server scheduler, storage or client API into the local pipeline.

ADR required: no

ADR path: [ADR-433](../../../backlog/decisions/433-research-radar-source-ownership.md), [ADR-419](../../../backlog/decisions/419-radar-evidence-revisions.md), [ADR-420](../../../backlog/decisions/420-radar-reviewed-evidence.md)

Reason: The fixes implement the existing decisions without changing storage, remote services or authorization boundaries.

## Findings

Each linked task contains three acceptance criteria. The named functions refer to the audited working tree. Use disposable databases, the [collection fixture](../../../Tests/Subscriptions/test_radar_collection.py) and scripted provider pages. For single-provider cases select OpenAlex with [configure](../../../Tests/Subscriptions/test_radar_windows.py). Use the shared `check` helper so real claims and persistence run.

### TASK-48083

High · [Gate revision and notice briefings after recovery](../../../backlog/tasks/task-48083%20-%20Research-Radar---Gate-revision-and-notice-briefings-after-recovery.md)

**Recovery review can be skipped for revisions.** Publish an original OpenAlex result, change only its abstract, collect again and confirm `radar_evidence.change_item = 2`. Back up this state. In the [restore test harness](../../../Tests/Backup_Recovery/test_activation_radar.py), restore the snapshot and approve only configuration for the current generation. Call `generate_briefing` with a recording mock returning `Revision [item 2]`. Observed `radar_execution.active(db) == False`, one chat call, status `complete`, zero attempted network calls. A separate deny-stub run counted zero calls to `radar_execution.invoke` and no Research evidence label.

[annotate](../../../tldw_chatbook/Subscriptions/radar_briefing.py#L267) marks direct observation IDs. The [dispatch decision](../../../tldw_chatbook/Subscriptions/briefing_service.py#L1124) relies on that marker. A revision is a separate reader item. Resolve Radar ownership for every selected event independently of annotation. Include notice-only and mixed selections as regression cases. The restore reproduction exercised a revision.

### TASK-48084

High · [Keep explicit notices for known papers when filters stop matching](../../../backlog/tasks/task-48084%20-%20Research-Radar---Keep-explicit-notices-for-known-papers-when-filters-stop-matching.md)

**A known paper can lose its retraction warning.** Require `memory`, ingest `Agent memory` as OpenAlex W1 with DOI `10.1234/x`, then return W1 with the same DOI, title `Withdrawn`, abstract `Study` and `retracted=True`. The run recorded `incomplete=False` and `notices_for(db, [1]) == {}`. [Collection](../../../tldw_chatbook/Subscriptions/radar_collection.py#L299) skips nonmatches before [notice processing](../../../tldw_chatbook/Subscriptions/radar_history.py#L57). Limit any exception to explicit, unambiguous links to existing in-scope papers. This case concerns a record the provider actually returned.

### TASK-48085

High · [Separate untrusted report prose from exact quotations](../../../backlog/tasks/task-48085%20-%20Research-Radar---Separate-untrusted-report-prose-from-exact-quotations.md)

**Generated Markdown can imitate verified evidence.** Use the [review fixture](../../../Tests/Subscriptions/test_radar_review.py) to seed a valid card in the briefing window. Return the exact heading `## Exact quotations · model-assigned fields` from the mock, followed by a selected item ID, `Findings · abstract [0,9)` and the invented quotation `Invented.`. Reopen via `report_with_warnings`. There were two identical headings. After replacing the source text, the genuine section warned that verification was unavailable while the imitation survived.

[finalize](../../../tldw_chatbook/Subscriptions/radar_briefing.py#L357) labels the initial narrative but preserves model Markdown. [Reports](../../../tldw_chatbook/Subscriptions/radar_briefing.py#L176) appends trusted sections later. This is a presentation and attribution failure. The invented passage did not acquire a valid stored evidence reference.

### TASK-48086

High · [Bind current paper text to the observation that supplied it](../../../backlog/tasks/task-48086%20-%20Research-Radar---Bind-current-paper-text-to-the-observation-that-supplied-it.md)

**Equal prior text confuses source ownership.** Give arXiv `2601.01234v1` and OpenAlex W1 the same derived DOI, title and abstract. Change only W1’s abstract to `Only OpenAlex says this.`. The first reader row then paired that text with `radar_discovery.provider=arxiv`, version 1 and the arXiv URL. In a separate run, arXiv supplied a title only and W1 supplied an abstract. The reader content stayed empty.

[record_evidence](../../../tldw_chatbook/Subscriptions/radar_history.py#L147) uses a previous content hash to infer ownership. [Analysis](../../../tldw_chatbook/Subscriptions/radar_analysis.py#L166) reads the resulting reader text. Keep discovery provenance and the exact supplier of current evidence independently identifiable.

### TASK-48094

High · [Reject cropped findings that change a comparison](../../../backlog/tasks/task-48094%20-%20Research-Radar---Reject-cropped-findings-that-change-a-comparison.md)

**A cropped negation creates a replication candidate.** Provide two distinct works with the same question `Does practice improve recall?`, method `Randomized trial` and sample `20 adult learners`. The first abstract says “We found no evidence that recall increased.” The second says “Recall increased.” Set the first model finding to the exact substring “recall increased.” and the second to its complete sentence.

[PaperCard.parse](../../../tldw_chatbook/Subscriptions/radar_cards.py#L44) accepted the substring at offset 97 in the combined abstract. [classify](../../../tldw_chatbook/Subscriptions/radar_pairs.py#L63) returned `replication`. Restoring the full sentence yielded `uncertain`. With matching offsets and version, the server's `academic_cards.verify` rejected the cropped finding as `unverified` and accepted the whole sentence. A human still has to confirm a candidate. Guard the comparison before prompting for that judgment and recheck older decisions under the revised rules.

### TASK-48087

High · [Detect repeated arXiv works across provider pages](../../../backlog/tasks/task-48087%20-%20Research-Radar---Detect-repeated-arXiv-works-across-provider-pages.md)

**One arXiv work can fill two slots.** Set limit 1 and total 2. Pass `2601.01234v1` and then `2601.01234v2` through [the same Window](../../../tldw_chatbook/Subscriptions/radar_collection.py#L265) as pages 1 and 2. Local results were `truncated` then `complete`. Server `monitoring._record_fingerprint` returned `85d5a24076233cb478b9d4c8` for both, which triggers its overlap check. This demonstrates a false completeness risk during page drift. Keep revisions distinct in history while requiring independent progress within the frozen search.

### TASK-48088

High · [Reconcile DOI resolver forms with server discovery](../../../backlog/tasks/task-48088%20-%20Research-Radar---Reconcile-DOI-resolver-forms-with-server-discovery.md)

**Resolver syntax changes work identity.** Compared [Publication.normalize_doi](../../../tldw_chatbook/DB/research_radar.py#L42) with server `core/Research/discovery/identity.py::normalize_doi`. The [local adapter](../../../tldw_chatbook/Research_Interop/academic_providers.py#L533) also strips some prefixes before publication validation.

| Supplied value | Local publication key | Server key |
| --- | --- | --- |
| `10.1234/x` | `10.1234/x` | `10.1234/x` |
| `https://doi.org/10.1234%2FX` | Rejected | `10.1234/x` |
| `https://doi.org/10.1234/X?ref=feed#section` | `10.1234/x?ref=feed#section` | `10.1234/x` |
| `doi:10.1234/x.` | `10.1234/x.` | `10.1234/x` |

Agree on resolver parsing and include legitimate punctuation in negative controls before touching existing aliases. The last example is ambiguous without citation context.

### TASK-48089

Medium · [Align preview and collection validation](../../../backlog/tasks/task-48089%20-%20Research-Radar---Align-preview-and-collection-validation.md)

**Preview promises a page the collector rejects.** Stub `search_openalex` with one item for W1 and `doi="invalid"`, total 1. [Preview](../../../tldw_chatbook/UI/Watchlists_Modules/radar_dialog.py) uses `fetch_page`, which returned `complete`. The saved check returned `invalid_record`. [checked_page](../../../tldw_chatbook/Research_Interop/radar.py#L160) checks shape and keys while [the collector](../../../tldw_chatbook/Subscriptions/radar_collection.py#L247) applies further publication and link validation. Exercise the same validation before displaying either outcome.

### TASK-48090

Medium · [Collapse duplicate revision alerts across provider titles](../../../backlog/tasks/task-48090%20-%20Research-Radar---Collapse-duplicate-revision-alerts-across-provider-titles.md)

**Identical abstract changes can generate two events.** In one watch, give arXiv and OpenAlex the same DOI with titles `Original title` and `Alternative title`. On the next check return `Changed evidence.` from both. The run added two items and [radar_evidence](../../../tldw_chatbook/Subscriptions/radar_history.py#L173) linked change items 2 and 3. The deduplication fingerprint includes each provider's title even though title cleanup alone is silent. Keep separate retrievals and one meaningful reader event.

### TASK-48091

Medium · [Expose malformed card responses and allow bounded recovery](../../../backlog/tasks/task-48091%20-%20Research-Radar---Expose-malformed-card-responses-and-allow-bounded-recovery.md)

**Invalid analysis counts as complete.** Enable the [fixture queue](../../../Tests/Subscriptions/test_radar_revisions.py) on one saved result, allow 5,000 tokens and USD 1, return `not JSON` and call `step()`. The job was `done` after one attempt. The summary reported one completion, zero failures. `ready_cards` returned an empty card. [finish](../../../tldw_chatbook/Subscriptions/radar_analysis.py#L332) accepts nonempty responses and [parse](../../../tldw_chatbook/Subscriptions/radar_cards.py#L44) converts parse errors to an empty card. Normal retry excludes completed rows. Server `academic_cards.verify` rejects invalid structure or zero verified claims. Local valid abstentions still need their own meaning.

### TASK-48092

Medium · [Keep historical discovery trends stable across revisions](../../../backlog/tasks/task-48092%20-%20Research-Radar---Keep-historical-discovery-trends-stable-across-revisions.md)

**A later revision changes a closed period.** On December 10 collect `First version.` and call [report](../../../tldw_chatbook/Subscriptions/radar_trends.py#L100) for topic `changed`, one-day periods ending December 10. Advance to December 11 and collect `Changed evidence.` for the same record. Rerun the original period. Counts moved from `(0, 0, 0)` to `(0, 0, 1)` while totals remained `(0, 0, 1)`. Small-sample suppression correctly withheld the growth label. The first-discovery query still uses mutable reader content for topic matching.

### TASK-48093

Medium · [Maintain shared Radar contract examples with tldw_server](../../../backlog/tasks/task-48093%20-%20Research-Radar---Maintain-shared-Radar-contract-examples-with-tldw-server.md)

**Maintain a repeatable cross-repository comparison.** The earlier gateway checks missed the dedicated monitor implementation. Start with the DOI table, page pair and sentence pair in this report. Existing server controls live in `tldw_Server_API/tests/Research/test_radar_pages.py`, `test_radar_passages.py` and `tests/Watchlists/test_radar_*.py`. Document which rules agree, intentional local differences and how to select the server revision explicitly. Keep the ordinary local suite independent. This task covers the reusable comparison and ownership documentation. The behavior fixes have separate tasks.

## Verification record

**22 Chatbook tests passed** in the targeted run. The offline release fixture produced two unique papers and zero replay duplicates in each model setting. With the mock models enabled, all four displayed passage references resolved. The original restore test blocked a direct paper selection as intended. The separate event-only case above explains why this positive control is insufficient.

```sh
.venv/bin/python -m pytest -q -s --tb=short \
  Tests/Subscriptions/test_radar_release.py \
  Tests/Subscriptions/test_radar_insights.py \
  Tests/Subscriptions/test_radar_review.py::test_draft_uses_selected_excerpts_and_only_current_confirmations \
  Tests/Subscriptions/test_radar_revisions.py \
  Tests/Backup_Recovery/test_activation_radar.py
```

**Five offline server controls passed** using the dedicated worktree, with project-wide fixtures disabled for this isolated comparison. Pytest warned about an unknown `plugins` config option. From that checkout with server dependencies active, run the following.

```sh
python -m pytest -q -p no:cacheprovider --noconftest -o addopts='' --asyncio-mode=auto \
  tldw_Server_API/tests/Research/test_radar_pages.py::test_overlapping_page_cannot_close_window \
  tldw_Server_API/tests/Research/test_radar_pages.py::test_shared_doi_survives_provider_replay \
  tldw_Server_API/tests/Research/test_radar_pages.py::test_distinct_observations_behind_merged_work \
  tldw_Server_API/tests/Research/test_radar_pages.py::test_arxiv_uses_submission_clock \
  tldw_Server_API/tests/Research/test_radar_passages.py::test_rank_local_by_distinct_question_terms_and_bound_quotes
```

The additional diagnostics were temporary observation probes, excluded from both passing counts. They used disposable SQLite data, scripted adapters and model callables. For the comparison with server card verification use Python 3.12, since its imported Media code uses `itertools.batched`. Use a 64-character lowercase hex version and matching zero-based, end-exclusive offsets in a `principal_finding` claim. The tests did not contact a live provider, send private data, start server workers or establish deployment compatibility.
