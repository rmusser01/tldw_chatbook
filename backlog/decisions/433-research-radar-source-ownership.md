# ADR-433 — Ownership of recurring academic searches

Renumbered: From ADR-418 to ADR-433 on 2026-12-25. The older Kanban ADR-418 (dated 2026-12-08) landed first and keeps the number; Radar's earlier commits still say ADR-418.

Status — Adopted for TASK-47559 and TASK-47562 through TASK-47576 on 2026-12-20. Later phases remain proposals.
[Design and task index](../../Docs/superpowers/specs/2026-12-20-research-radar-design.md)

## Context

A search can collapse provider duplicates and discard failed lanes. Recurring checks must distinguish a quiet day from missing coverage and retain identity across retries. One subscription may belong to multiple lists. A briefing can run independently of collection.

## Decision

- Represent a local academic search as an opt-in API subscription with a private radar_profiles row. Its opaque radar: identifier contains no query. Only an explicitly confirmed profile is activated. Reject generic dispatch. Watchlists owns editing and review per ADR-042. Reuse the source claim and schedule under ADR-019 and preserve the independent briefing clock under ADR-407. No extra daemon or Research run per tick.
- Research_Interop owns provider capabilities, policy checks and typed page outcomes. Preserve existing interactive results and the server boundary in ADRs 315 and 322. Local execution can contact approved external metadata providers. Never inherit server credentials or silently change authority.
- SubscriptionsDB owns revisioned profiles, progress, publication aliases, observations, item links and derived analysis state within one private local database. Keep decisions scoped to their source or profile. Existing Library and Notes owners retain copies explicitly saved there. Follow ADRs 029 and 208 for private storage and migrations.
- Commit observations, reader items and progress together. Preserve provider provenance across deduplication. Collection requires no model. Analysis is separately enabled, bounded and recoverable. Cross-library comparison requires explicit scope and provider disclosure. Generated suggestions cannot edit source material.

## Alternatives and consequences

A configured JSON feed is useful for simple endpoints but loses typed capabilities, partial failures and publication relationships. A standalone dashboard and scheduler duplicate claims, review state and delivery. A Research run per check couples monitoring to a different lifecycle and budget. The proposed integration adds schema and cleanup work but preserves a single reader and a single scheduler. App downtime can only be reported on return. Remote execution or independent uptime monitoring would require separate design approval.

## First increment

The v5 migration adds separate relations instead of rebuilding the subscriptions table and its foreign keys to widen the type constraint. The linked profile is authoritative for academic search. Generic API configuration must never interpret its identifier as an endpoint. Later execution must verify profile membership and local authority before every request. Restoring a database does not grant permission to send a query.

Use the provider and record ID together when no DOI exists. Only a previously DOI-less record can move to a different work when its DOI arrives. Store conflicts separately. Source-specific observations link to reader items, so consolidating publication identity preserves review state. Removing a source drops its observations and any unreferenced aliases and works.

## Recurring execution and coverage

Use the existing v5 progress cursor for typed provider-local JSON. Freeze inclusive UTC date bounds and read up to `PAGES_PER_CHECK` pages per outstanding provider per check. One page per check could never finish a busy window, because the provider total changes between daily checks (TASK-48216). A total that moves past page one also halves the remaining window. A record that stays malformed for `INVALID_CHECKS` checks is skipped and counted, and its window stays incomplete. Later windows skip it at once while the overlap still returns it (TASK-48426). Changing only the page size restarts the pages but keeps the completed dates. Bound catch-up to one lookback interval plus overlap. Never advance past a failed page. Label publication-date coverage as such, since indexing delays beyond the overlap remain possible. An explicit retry through Check now resumes outstanding providers. The ordinary subscription clock still governs automatic checks.

Authorize through the app's local research service before provider access. A stale revision or pause discards in-flight results. Keep the full selected briefing item list for provenance, but group prompt evidence by canonical work and version. This avoids a second store or independent schedule.

## Phase 2 · TASK-47569 through TASK-47576

Use reviewed OpenAlex identifiers for entity restrictions. Require support from every selected adapter. Keep the two existing default providers and offer dated Crossref pages by explicit selection. A bounded interactive search without verified date and continuation semantics stays out of automatic polling. Credentials resolve at execution and stay out of profiles and receipts.

SubscriptionsDB v6 adds source-owned DOI relationships and editorial events, analysis settings, leased jobs and budget reservations. Keep preprints, publications and notices distinct. Follow explicit links for history and warnings. Do not infer identity from a similar title. Preserve the original reader item and store changes separately. Keep the native upgrade and recovery catalog in lockstep.

Analysis is off by default. Explicit consent covers one local source and a specific configured provider/model. A shared source has one queue across lists. Reserve conservative input and output allowances and estimated USD before dispatch, including retries. Block unknown prices under a cost cap. Bound parallelism and attempts, reclaim expired leases and fence late results. Disabling cancels pending work and invalidates outstanding leases. Store generated text as untrusted local data, without tool access. A remote request already sent may still incur charges. Keeping analysis outside the collection transaction allows discovery to succeed during outages.

## Phase 2 · TASK-47573 through TASK-47576

Keep paper evidence bound to the exact model input and job key. Accept only exact passages for reported fields, with offsets and input scope. A text match locates a passage and cannot prove a model interpretation. Inferences and opportunities stay separate. Use the existing consent for titles and abstracts. The evidence boundary can accept explicitly permitted full text, but collection grants no such permission. Briefings consume ready passages without starting or waiting for analysis.

Use SubscriptionsDB v7 for private feedback, seed selections and daily coverage. Scope choices by source and reader item. Keep them separate from read state, briefing selection and every external request. Use deterministic local text scoring by default and optional local latent semantic indexing with existing optional packages. Avoid hosted embeddings because search history and judgments must stay local. Exclusions apply before scoring. Suggestions are previews and never edit a watch.

Count distinct works by first discovery within the watch. Record UTC day coverage atomically with provider cursors. Preserve gaps, search scope changes and backfill evidence. Three equal completed periods allow a change in growth rate to be distinguished from a single increase. Require at least five works per period and three prior topic hits for relative changes. Report paired topics separately. A lack of historical receipts cannot be treated as complete coverage.

## Phase 3 · TASK-47577 through TASK-47579

Follow [ADR-322](322-research-workspace-authority-and-screen-boundaries.md) for named Local workspace membership. Browse membership labels only. Require a separate affirmative comparison for the selected note and media identifiers. Use the existing local RAG chunker and an on-device lexical retrieval model over those excerpts. Disclose this route before reading bodies. A global vector index or a hosted model would expand the authority boundary. Do not fall through to either one. Keep Library excerpts transient. Check policy, owner identity, membership, content and publication state again before display or reuse. Clear stale results. A missing match in selected material cannot establish general novelty.

Keep paper-to-paper judgments separate from private Library comparisons. SubscriptionsDB v8 stores only explicitly opened pairs from one source, their evidence fingerprints and review choices. Different works are required. Directional matching is conservative and only proposes candidates. A changed passage or editorial notice invalidates its judgment. Render current labels locally at briefing publication for selected items only. Never add Library excerpts or human judgments to model prompts.

Use the versioned local Research note as the accepted synthesis and its history. Draft changes in memory. A user may explicitly append selected, cited paper additions and labeled hypotheses after reviewing the diff. Revalidate sources and the target version and retain the note's tags and provenance. Do not mirror private note text in SubscriptionsDB or write on refresh. Missing sources cannot erase accepted material. Corrections add a warning and withhold superseded findings.
