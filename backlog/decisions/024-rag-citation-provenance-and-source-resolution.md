# ADR-024: Adopt canonical RAG citation provenance and governed source resolution

Status: Accepted
Date: 2026-07-23
Related Task: TASK-553 — Canonical RAG citation provenance epic
Supersedes: N/A

## Decision

The native Local Files view may use transient `workspace_file` references for an explicitly requested answer. Each reference cites the relative path and line range of live-validated evidence in the selected binding. The view resolves the citation through the project index and the original source receipt. This view-scoped bundle does not enter the persisted Library or Console citation paths.

Chatbook will represent answer-level RAG provenance as one immutable, versioned
`CitationTrace` sealed at the terminal generation boundary. The trace records
retrieval runs, the exact evidence submitted to each provider request, bounded
answer and repair attempts, structural citation mappings, semantic trust
results when available, and policy state.

The sealed trace contains only non-sensitive opaque identities, marker
ordinals, stage relationships, validation results, and governed payload
references. Exact submitted text, source identity, title, lineage, locators,
content hashes, and retained non-final attempt bodies live in separately
governed payload records so revocation or secure purge can remove restricted
metadata and text without rewriting historical trace metadata.

Submitted and cited text will use authority-scoped `EvidenceSnapshot` records.
Current source access will use versioned `SourceLocatorEnvelope` values resolved
through a static allowlisted registry. Snapshot storage, source identity,
current resolution, native open, external open, comparison, and export are
separate policy capabilities.

Local traces will use database-backed, transactional persistence in the message
ownership boundary. Existing evidence bundles, citation validation metadata,
and sidecar records remain compatibility inputs and synthesize partial
`legacy_inferred` traces. New writes use only the canonical trace.

Citation provenance will be a message-owned adjunct for Sync v2 and will
synchronize only when the server advertises a compatible trace schema and
snapshot mode. `tldw_server` owns the optional versioned
`grounding_trace/v1` wire schema and producer semantics; Chatbook owns its
bounded internal adapter. Existing server document and citation arrays remain
supported as partial legacy provenance.

## Context

The existing citation implementation has useful but fragmented contracts:
`EvidenceReference`, `EvidenceBundle`, `CitationRef`, answer citation parsing,
Console staging state, widget validation metadata, and a JSON sidecar. These
objects do not establish one authoritative record of:

- which retrieval execution produced evidence
- which transformed text was actually submitted to the provider
- which answer attempt or repair cited it
- whether citation syntax, semantic support, and current-source state differ
- how provenance survives reload, artifacts, export, import, and sync

The sidecar rewrites a whole JSON document and is unsuitable for durable,
deduplicated snapshots or atomic message-plus-provenance persistence.

The reviewed `tldw_server` pipeline already distinguishes retrieved evidence,
derived evidence, chunk lineage, citation structure, claim verification, and
trust. It may rerun retrieval or repair an answer before the final response.
Therefore a client trace assembled before the terminal boundary can describe
evidence that did not produce the final answer.

Source navigation also crosses security boundaries. Historical traces can
contain local paths, URLs, server identities, or workspace-governed text.
Treating those values as executable metadata would enable path traversal, SSRF,
unsafe external opens, tenant leaks, and revoked-content disclosure.

A canonical ADR is required because the solution changes storage and migration,
data ownership, Sync v2 behavior, client/server service contracts, cross-module
interfaces, source navigation, and privacy and authorization policy.

## Alternatives Considered

| Option | Why rejected |
| --- | --- |
| Extend `EvidenceBundle`, validation dictionaries, UI state, sidecars, and exports independently | Preserves several competing sources of truth and cannot reliably model retries, prompt transformations, cache reuse, migration, or revocation. |
| Store only final citation markers and source IDs | Cannot prove which text was submitted, distinguish cited from merely supplied context, or preserve a historical answer after source changes. |
| Reconstruct complete provenance from existing server `documents` and citation arrays | Those arrays may omit prompt transformations, retries, and finalization history. Reconstructed traces must remain explicitly partial. |
| Use a full append-only provenance event ledger | Adds ordering, replay, compaction, retention, and sync machinery beyond what a single-user TUI needs. |
| Resolve arbitrary classes, paths, or URLs directly from trace metadata | Makes imported and historical data executable and bypasses authority, path-containment, URL, and SSRF policy. |
| Store all snapshots in the existing JSON sidecar | Whole-file rewrites, poor transactionality, unbounded growth, and weak garbage collection make it unsuitable. |
| Deduplicate snapshots globally | Identical text across tenants or governance domains could bypass revocation and confidentiality boundaries. |
| Automatically refresh sources during inspection or export | Makes historical viewing non-deterministic, adds latency, and can trigger unwanted network or source access. |
| Treat structurally valid markers as proof of support | Conflicts with the server trust contract and would mislabel related but non-supporting evidence as verified. |

## Consequences

- `CitationTrace` becomes the canonical answer-level provenance contract.
- Mutable trace construction remains request-scoped and seals exactly once.
- Retrieval runs, prompt evidence sets, and answer attempts remain distinct.
- The exact submitted snapshot is durable when policy allows; otherwise a
  server reference, ephemeral, or redacted record is used.
- Ephemeral and seal-time-redacted evidence cannot produce a persisted fully
  grounded trust state. Later revocation preserves the seal-time record but
  changes current access and produces an explicit warning.
- Completeness and active trust reduce deterministically from only the selected
  answer attempt and its final prompt set; non-final attempts are diagnostic.
- Content-addressed deduplication is limited to a compatible authority,
  confidentiality, tenant, and opaque revocation scope.
- Revocation or secure purge replaces governed content and metadata with a
  durable non-content tombstone that blocks cache, import, and sync
  resurrection.
- Structural validity, claim support, and current-source observations remain
  independent.
- Current-source observations use separate bounded mutable storage and never
  rewrite the sealed historical trace.
- Active message ownership is bound to a secret-scoped selected-answer body
  fingerprint. Editing, importing, replacing, or conflict-resolving different
  text invalidates the grounded association without deleting the historical
  trace.
- Local builders remain in memory until sealing. The message, trace, runs,
  governed payloads, references, tombstone checks, and owner link persist in
  one idempotent transaction.
- Cross-database artifact ownership uses a durable outbox and owner lease so
  crashes cannot orphan or prematurely collect provenance.
- Inline `[S#]` markers and a compact Sources footer expose provenance without
  rewriting the answer.
- Complete traces use `chatbook_s_v1` occurrence mappings with Unicode-codepoint
  offsets. Legacy numeric server markers remain unchanged and partial.
- Streaming answers remain provisional until validation and repair select the
  final body; successful repair visibly replaces the provisional body in the
  same message and retains the original governed attempt.
- The shared inspector uses Console's right rail, existing Library detail
  regions, or a narrow full-screen fallback rather than default modal flow.
- Current resolution is lazy and asynchronous; historical snapshots render
  first.
- Resolver capabilities are allowlisted and policy-derived. Imported locators
  are inert until explicitly validated and rebound.
- Personal deletion normally retains historical snapshots. Governed revocation
  and secure purge can redact or remove them.
- Snapshot revocation does not silently rewrite independently owned assistant
  messages; policies requiring derived-answer removal use an explicit wider
  secure purge or quarantine action.
- Local provenance moves from sidecar-only storage to versioned SQLite tables
  with an atomic sealed-aggregate transaction, bounded JSON, governed payload
  references, revocation tombstones, retention, artifact outbox reconciliation,
  and migration journaling.
- Citation snapshots are excluded from FTS and RAG indexing.
- Legacy records remain readable as partial traces and are not silently
  upgraded to complete provenance.
- Legacy free-form paths, URLs, and content references remain inert. Only a
  fresh allowlisted resolver lookup under current authority can produce a
  native locator.
- Sync provenance is disabled until a compatible server capability is
  advertised. The active Sync v2 server contract remains authoritative.
- Server RAG responses may add `grounding_trace` without removing existing
  response fields.
- The server publishes the wire schema and compatibility fixtures in a separate
  server task; Chatbook pins them in consumer tests. A client-only change cannot
  declare the complete server path delivered.
- A valid supported server trace takes precedence over legacy arrays. Unsupported
  or malformed traces may fall back only to validated partial legacy
  provenance; tenant or authority mismatches are rejected.
- Export is deterministic and policy-filtered. Source refresh is always an
  explicit separate action.
- Academic and bibliographic citations remain separate typed records.
- The resolver inventory includes all pinned server `DataSource` kinds,
  including `claims` and structured `sql`; SQL is snapshot-only and is never
  replayed or opened as a database path.
- Implementation requires an epic and atomic Backlog tasks split by contract,
  persistence, migration, pipeline stage, UI surface, resolver family,
  artifact/export/import/sync surface, and qualification gate; this is not a
  single-PR change.

## Rollback plan

- Disable new trace writes through a recovery switch while leaving supported
  stored traces readable.
- Do not down-migrate or drop provenance tables.
- Do not delete legacy sidecars automatically.
- If optional server `grounding_trace` handling is disabled, continue consuming
  existing document and citation arrays as partial provenance.
- If a resolver is disabled, retain snapshots and show current-source
  resolution as unavailable rather than falling back to unsafe native or URL
  behavior.
- If sync compatibility is withdrawn, keep local traces authoritative and sync
  messages without claiming remote provenance completeness.

## Links

- [Design spec](../../Docs/superpowers/specs/2026-07-23-rag-citation-provenance-design.md)
- [Prior citation carry-through design](../../Docs/superpowers/specs/2026-05-23-citation-snippet-carry-through-epic-design.md)
- [ADR-003: Settings Library/RAG defaults](003-settings-library-rag-defaults.md)
- [ADR-288: Invest in local RAG](288-invest-in-local-rag-mirroring-tldw-server.md)
- [ADR-008: Sync v2 M1 contract](008-sync-v2-client-m1-contract-alignment.md)
- [`tldw_server` reviewed revision](https://github.com/rmusser01/tldw_server/commit/d9c245ac14c40df855d1ab6cd19b3c137b16b47b)

## Amendment 2026-11-01: first-use key publication without SQLite custody (TASK33620.8)

Accepted under the parent integration rulings in Docs/superpowers/plans/2026-11-01-pr3323-backlog-integration.md. Extends the existing default-on/first-use/no-replacement contract and preserves ADR336/230 native ownership. Loading the original existing key remains valid with protected records; the no-protected-rows condition applies only to publication of a fresh key ID.

### Decision

1. Keep the existing secure OS-keyring adapter and exact 32-byte key validation. Key material stays only in secure keyring and process memory. First-use composition stays lazy. Existing records always refer to their original persisted key ID; no call provisions that ID after a failed load.
2. Split first-use into finite DB snapshot, key-only operation, finite DB publication. The snapshot captures the persisted identity and whether any fingerprint-bearing family exists. No operation-owned SQLite callback or connection stays live across the key-only wait. Use existing `run_owned_db_call` and its physical-retirement pattern only for the finite DB phases.
3. The repository retains at most one in-flight acquisition record: exact captured identity plus `concurrent.futures.Future` and `threading.Thread`. The key worker is a named daemon thread whose target receives only the provider, captured existing ID, optional fresh unpublished ID, and result future. It receives no repository, DB, app, screen, callback into those owners, or native lease. Its only completion effect is settling that future with a codec/key-ID/state result. A codec's existing redacted repr is preserved; no raw key bytes enter logs, files or argv.
4. The synchronous provider is physically uninterruptible. A caller cancelling its await does NOT cancel/retire that thread. Use a shielded async wrapper around the retained concurrent future so a departing waiter cannot cancel shared work. Cancellation propagates immediately from the key-wait phase; no DB publication is scheduled by a completion callback. A later live caller may await the same operation. Repository lifetime retains the exact thread/future until completion; completed work is not called retired until thread completion is observed. At application exit a still-blocked daemon key-only thread has no DB/UI/native resource to close and makes no late DB write. Report this limitation explicitly.
5. For a missing existing key, the worker may provision only a freshly generated, unpublished opaque ID, and only if its finite preflight found no fingerprint-bearing rows. This provision is outside SQLite. Existing-ID load and fresh-candidate provision both use the secure adapter. The worker returns the successfully loaded codec and its exact ID; it never publishes repository state.
6. A live uncancelled caller enters a short owned `transaction(immediate=True)`. Re-read the persisted identity and the fingerprint-bearing predicate under this lock. Adopt the candidate only if the full old identity is unchanged and no protected row now exists. Publish the new fingerprint_key_id by conditional UPDATE; change no profile/authority IDs. After commit publish identity and codec together under the repository's existing short `_key_lock`. No keyring operation or future wait occurs under `_key_lock` or a DB write transaction.
7. If rows appeared, do not adopt the new ID and do not overwrite/delete the old account. If another process already published an identity, retain the winner. Outside the transaction load the resulting original/winner key once, then perform a finite identity recheck before publishing the codec. If identity changes again, fail closed for this use and retry via the existing unexpected/unavailable readiness path on a later explicit use; do not spin/reprovision indefinitely.
8. An unused provisioned ID is an inert orphan, never referenced by DB records. Do not opportunistically delete it: completion/cancellation could be concurrent with successful publication. A crash before CAS can leave one orphan; a crash after CAS leaves a recoverable published key. Existing backup discovery follows only the DB's current citation key ID. This amendment deliberately accepts bounded-per-attempt inert keyring residue instead of adding a key garbage collector or risking deletion of a published key.
9. Existing transactional identity checks remain mandatory for all fingerprint-bearing writers. If B commits a protected row before A's CAS, A sees it and refuses. If A commits CAS first, B's stale identity check inside its write transaction rejects its prepared write. Two provisioners have distinct candidate IDs; only one CAS wins. No process-local lock is credited with cross-process safety.


The repair deliberately accepts inert unpublished keyring entries per interrupted attempt. No key garbage collector, generic lifecycle subsystem, new timeout, or key-only child-process IPC is introduced. The key-only daemon may outlive a cancelled waiter; physical cancellation of the OS keyring is not claimed. Finite DB work still drains its actual native outcome through cancellation, while cancelled UI work never publishes. Existing-key readiness is published as one identity/codec snapshot, never as separately visible mixed fields.

## Amendment 2026-11-06: a one-time answer for installs that kept the old shipped `false` (TASK-33620.8.3)

Owner decision 2026-10-30. First run writes the whole default config into a new profile's `config.toml`, so every profile set up between 2026-07-23 and the default change (TASK-33620.8) still carries `[rag_citations] canonical_writes_enabled = false` and kept records off after upgrading. Rewriting those files (the first `_CONFIG_MIGRATIONS` step) was rejected: it drops hand-written comments and cannot tell the old shipped value from a deliberate recovery-switch `false`. Instead, those installs are asked once.

### Decision

1. **Where the answer lives.** `citation_records_choice.json` beside the effective `config.toml` (`{"schema_version": 1, "answer": "keep" | "off", "answered_at": …}`), read and written only through the ADR-126 raw participant boundary as the settings-file owner `citations.records_choice` (settings backup group; config-location definition). The write is a temporary file published by replace. `config.toml` is never written for this.
2. **Precedence.** The recovery switch keeps its meaning except in one case. `true` or a missing key: on, and the answer is ignored. Exactly `false`: a saved **Keep** turns records on; **Don't keep**, no answer or an unreadable answer file leaves them off. Anything else (`"false"`, `0`, a malformed value or section): off, and never asked about. `CitationProvenanceRuntimePolicy.from_config()` applies this, so boot composition and Chatbook export/import agree; the answer file is read only when the value is exactly `false`.
3. **Who is asked.** A profile with exactly `false`, no answer file, and no citation record of its own (`rag_citation_traces` with origin `local` or `legacy_inferred`): a profile that has kept records had them on, so its `false` was set on purpose. An unreadable answer file is never a reason to ask. Eligibility is decided once per process, off the UI loop, by the runtime's two capture seams (staged and Automatic) after a capture sent evidence with no citation builder, for the turn's own session and only in the `writes_disabled` key state (a keyring problem is not a question).
4. **When.** After the reply that went out with Library evidence and no record, once count discovery has resolved that session's settled reply, and only while Console is the top screen; at most once per process. The question opens with no button focused (typing meant for the composer cannot answer it); Escape leaves it unanswered, so it returns after a restart. The command palette entry "Console: Citation records…" changes the answer later, or says what `config.toml` decides.
5. **Applying an answer.** The live repository's policy is replaced under its `_key_lock` (`set_canonical_writes_enabled`); every reader consults the policy at use, and a deferred key is acquired on first use as before. A failed save keeps the answer until Chatbook closes and says so, naming the palette entry for answering again after a restart (it does not promise to ask again: a reply recorded under an unsaved Keep makes the profile ineligible).

### Consequences

- A deliberate `false` written before the upgrade is indistinguishable from the shipped one; that profile is asked once (accepted by the owner).
- A profile on the new default that is turned off in `config.toml` before it ever keeps a citation record is also asked once; one that has kept records is not. Accepted by the owner 2026-11-12 (TASK-33620.8.3.1).
- Users who answered **Keep** turn records off from the palette entry, not by editing `config.toml` (whose value is already `false`): after a saved Keep, that exact `false` no longer acts as the recovery switch. Accepted by the owner 2026-11-12 (TASK-33620.8.3.1); the User Guide (Console, Context and RAG: Older installs) says to choose **Don't keep** from the palette entry instead.
