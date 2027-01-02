# Research workspace

This document describes the Research destination: the workspace screen (sources, grounded chat, studio), the LOCAL/SERVER authority split, the three-stage durable source-operation receipts, quick notes with owner proofs, and the separately-routed research **runs** engine.

## Route naming (read this first)

The shell destination id is `research`, but its **primary route is `research_workspace`** (the Sources/Chat/Studio screen). The literal route `research` is a *different* screen — the Runs surface (run/event/checkpoint/bundle observation). Palette aliases ("research workspace", "research runs", "deep research", "notebook") all sit under the one destination.

## Authoritative files

| Concern | File | Key symbols |
| --- | --- | --- |
| Workspace screen | `UI/Screens/research_workspace_screen.py` + `UI/Research_Workspace_Modules/` | `ResearchWorkspaceScreen` — panes `sources / chat / studio`; intake modal, source list/receipts/inspector, conflict modals |
| Runs screen | `UI/Screens/research_screen.py`, `UI/Research_Window.py`, `UI/Research_Modules/research_controller.py` | `ResearchWindow` run lifecycle operator UI; thin async controller over the scope service |
| Contracts | `Research_Workspace/contracts.py` | `WorkspaceDataSource` LOCAL/SERVER (server refs require a profile id; local refs may not carry identity), `SourceReadinessState` vocabulary, `ResearchWorkspacePort` Protocol, `require_capability` (fail-closed with reason codes), `MAX_RESEARCH_SELECTION_IDS = 10_100` |
| Surface state | `Research_Workspace/controller.py` | `ResearchWorkspaceController` — data-source selection, catalog staleness generations, capability gating, source attach/remove/reorder, canonical result validation |
| Authorities | `Research_Workspace/local_adapter.py`, `server_adapter.py` | `LocalResearchWorkspaceAdapter` (workspaces registry + notes scope + media reading scope), `ServerResearchWorkspaceAdapter` (server notes workspace service + context provider) |
| Source operations | `Research_Workspace/source_operations.py`, `source_operation_store.py`, `source_association.py`, `source_readiness.py` | the durable receipt contract (see below), the SQLite store (optimistic revisions, idempotency-key dedup), the association coordinator + scheduler, the readiness coordinator |
| Studio outputs | `Research_Workspace/studio_drafts.py`, `Workspaces/research_studio.py`, `UI/Research_Workspace_Modules/studio_editor.py` | Local excerpt generation, explicit save, conditional edits, removal and paged reads in WorkspaceDB |
| Quick notes | `Research_Workspace/quick_notes.py` | save requests with app-minted operation ids, receipt validation at the authority boundary, provenance-as-keywords encoding, conflict errors |
| Presentation | `Research_Workspace/overlay_store.py`, `paste_staging.py`, `layout_state.py`, `source_urls.py` | per-user overlay JSON (folders/annotations/pane prefs); private paste staging (2 MiB/artifact, 100 artifacts); pane layout; http/https-only URL admission |
| Runs engine | `Research_Interop/` | `LocalResearchService` (SQLite sessions/runs/events/artifacts/checkpoints; lease + fencing per ADR-070), `LocalResearchEngine` (phases planning→collecting→synthesizing→packaging; reuses the deep-search pipeline), `ResearchScopeService` (LOCAL\|SERVER routing on a single-worker executor to preserve read-check-write ordering), budget ledger, chat handoff |
| Persistence | `DB/Workspace_DB.py` (schema v18; source, Quick Note, and Copy receipts plus output membership metadata), `DB/ChaChaNotes_DB.py` (`research_quick_note_owner_proofs`, local-only) | see below |
| Wiring | `app_service_wiring.py`, `app.py`, `app_ingest_queue.py` | research service wiring; screen late-binding of both ports; held ingest dispatch/retry/reconcile helpers |

## Source admission (dataflow)

1. The intake modal produces a request (`url | file | paste | existing | catalog`). URLs are http/https only; `existing`/`catalog` attach immediately with an idempotency key.
2. Every other kind mints a durable `ResearchSourceOperation` receipt **before any ingest work** (operation id + idempotency key, both rejected if they contain secret/path shapes). Paste bytes stage privately first.
3. A durable ingest job is created with `research_source_operation_id` and `dispatch_held=True` — the generic Library queue selector never dispatches it (see [library-shell.md](./library-shell.md)).
4. The receipt advances CATALOG → in_progress with the job id (optimistic revision; races re-read and accept exact-authority matches).
5. Dispatch releases the hold: local origin tops up the parse pool; server origin submits to the server ingest API. A retry released from hold is atomically claimed as PARSING so it can never fall back to the generic selector.
6. On ingest completion the association coordinator validates the outcome (local needs a numeric media id; server needs a remote id), links membership (local) or saves the workspace source (server, with a derived stable source id and row-shape verification), and runs selection reconciliation — implicit selection means "all sources", and malformed state starts explicit-empty so repair can never widen retrieval.
7. The readiness coordinator requires exactly one readiness row matching the operation; any mismatch fails the stage with an identity error.
8. `complete` = all three stages (catalog → association → readiness) succeeded.

Startup reconciliation fans out three workers: held-job linking/dispatch, association/readiness resume, and a paste-staging sweep. Quick-note reconciliation claims receipts with lease tokens and reconciles against ChaChaNotes rows plus owner proofs (proof mismatches block permanently). Failures are isolated and logged by exception class only.

## Grounded Chat

`ResearchChatRegion` drives workspace-scoped conversations with the `research-chat`
topic. `LocalResearchChat` uses `ChatConversationService` and
`ChatPersistenceService` for messages, membership, usage, and citation traces.
The Local retrieval pipelines receive an allowlist of captured selected Media
IDs. `search_local` opts in to `media_passages=True`, so the media text search
(`RAG_Search/media_passages.py`) reads the question's content words and returns
bounded matching passages, one of each matching source first; every other caller of
the shared pipelines keeps the whole-query search. When a Chat question matches
nothing, `search_local` reads the start of each source and marks the rows as
`openings`. The provider gateway receives only accepted evidence, and
remote excerpt egress requires a matching fingerprint from
`ResearchEgressConsentService`. A question that holds a Studio output
(`question_from_sources`) requires it too, without any source. The same fingerprint
decides whether earlier messages that may repeat the sources go to a remote provider
as history. Each saved answer records `used_evidence`: it retrieved, or it was sent
an earlier message or a question that holds evidence. A question with a Studio output
is saved with the same field. `may_repeat_sources` reads it: an answer without the
field counts as evidence, a question without it does not. The overlay keeps the mark
with the draft (`chat_draft_from_sources`, written only while it is set).

A finished Local answer whose save failed stays in the per-app store in
`app_research_workspace.py`, next to unfinished Studio operations, until Retry or the
next question in that conversation saves it. It is dropped once its conversation is
deleted.

`ServerResearchChat` uses the workspace startup route, selected-Media RAG, and
server chat completion with an explicit workspace scope. It appends user and
assistant messages and citation context through the canonical APIs. The
device overlay keeps the draft, selected conversation ID, last Chat options
(`chat_preferences`, written once a workspace has any), consent fingerprints,
and bounded append receipts so context persistence can be retried without
duplicate messages. Its layout compare retries after a Chat-only write when the
committed pane and source organization fields still match.

## Automatic workspace exchange

[ADR-393](../../backlog/decisions/393-automatic-research-workspaces.md) extends the app's existing startup and minute timer. [Automatic Research](../../tldw_chatbook/Sync_Interop/automatic_research.py) checks the approved device, library identities and workspace feature set before dispatch and after preview. Each stage calls the same [native control](../../tldw_chatbook/Sync_Interop/reading_control.py) as Settings under the WorkspaceDB lock. The timer runs the separately selected Notes and Media owners before workspace metadata, source associations, conversations, Quick Note links and Studio. Rich Chat and file-enabled Studio each use one exchange. The next check can retry a missing reference or interrupted transfer. Conflicts still require manual review.

## Saved Chat messages

The [local history reader](../../tldw_chatbook/Research_Workspace/chat_history.py) pages live messages under the selected native workspace. `ResearchSavedMessagesSection` shows them read-only under Grounded Chat, so synced and Console conversations stay readable without becoming editable there. The screen clears the section on authority changes. **Link to Quick Note** adds the stable message ID to the open editor. When syncing links, both owners verify the same workspace, message and acknowledged conversation revision. [Chat owner](../../tldw_chatbook/Workspaces/research_chat_sync.py)

The history preview reads passive tool results and citation snapshots as plain text. It lists native attachment names without loading originals. A [recorded workspace citation](../../tldw_chatbook/Workspaces/research_chat_citations.py) resolves through acknowledged source associations and Media identities. It cannot grant access to a governed Console trace. The Chat details selection is separate from workspace Chat and from global Chat. [Setup](../Development/Owned-workspace-sync.md#include-research-chat-details)

## Portable Studio outputs

`ResearchSavedOutputsSection` lists the synced snapshots inside the Studio region, below the generated-output history. The two lists are separate stores: history refers to Chatbook, Study and Server owners, and a snapshot is a self-contained workspace record.

[ADR-413](../../backlog/decisions/413-research-studio-snapshot-sync.md) extends the workspace owner to saved snapshots. Generation reads selected, ready local previews through the controller. The editor binds a draft to that workspace and saves through `ResearchStudioStore` with version checks. An arriving snapshot has no generation, publishing or scheduling side effects. See [Studio exchange](server-sync.md#research-studio-artifacts).

[ADR-410](../../backlog/decisions/410-editable-studio-presentations.md) makes the saved JSON deck the workspace project. `new_project` supplies the first complete slide. A version-pinned `DeckProject` reads the fields and media index together. It edits title, text and notes without replacing layout or links, and renumbers slides on structural changes. The editor saves through the same conditional workspace write as `DeckMedia`. Card edits and slide edits have separate draft and discard controls.

[ADR-409](../../backlog/decisions/409-studio-linked-presentations.md) covers slide media. The Studio editor loads a saved deck in a worker. `Research_Workspace/studio_deck.py` pins reads and edits to the open workspace and version. Linking an image appends a placement. Linking audio replaces only that slide’s narration. Unlinking the last placement moves the bytes into the historical asset map. Each edit writes through the existing Studio store.

[ADR-412](../../backlog/decisions/412-studio-artifact-history.md) covers saved output history outside JSON projects. `ResearchStudioStore` stores prior passive snapshots in the workspace artifact JSON, returns the current output for ordinary reads and pins version previews and restores to the live card revision. `research_studio_sync.py` maps references for every version and binds the full record to the receipt. `research_studio_transfer.py` sends each distinct original once per card mutation, current first. WorkspaceDB retains bytes referenced by the current timeline or a pending upload. A conflict selects a complete timeline. Exports contain only the current output.

[ADR-391](../../backlog/decisions/391-studio-text-history.md) includes the remaining Studio text formats. Mind maps and data tables can preserve Mermaid source or tabular cell data separately from their rendered text. The version browser presents these as plain text. Local draft generation remains limited to the types in `Research_Workspace/studio_drafts.py`.

[ADR-389](../../backlog/decisions/389-studio-presentation-history.md) keeps earlier project states and their remaining media in the same file. `ResearchStudioStore._edit` verifies the pinned owner version, extends its history and commits the new descriptor and bytes together. `DeckProject.versions` numbers prior snapshots and the current project in order. Restore selects only the chosen snapshot and its referenced originals for a new conditional save. Sync uses `_write` directly and never increments history during download, retry or conflict review. Ordinary exports use `current_only=True` to exclude earlier content.

`Research_Workspace/studio_files.py` reads a user-specified regular file in the save worker. Import retains its validated basename and verified bytes. The editor exports the version the user opened to a chosen folder with exclusive creation. File paths never enter a Studio snapshot. [ADR-384](../../backlog/decisions/384-research-studio-files.md)

## Quick notes (write path)

Local saves hold a note-write lock, reconcile receipts first, then write through the notes scope with provenance encoded as base64 keywords. The receipt machine walks `pending → owner_committed → projection_committed` (+ `blocked`), each transition revision-checked and CHECK-floored. Owner proofs (64-hex) live in a **deliberately local-only** ChaChaNotes table with no sync/FTS/export triggers; legacy `research-receipt-proof:` keywords are filtered from visible tags forever. Stale optimistic updates raise a conflict error surfaced as a modal; a dirty editor on owner switch flushes first, with a recovery modal (retry/discard/cancel — cancel keeps the draft and blocks the switch).

WorkspaceDB v13 journals incoming Quick Note membership and metadata against the enrolled Notes and workspace identities. The Notes database owns the text. The server editor links its native workspace row to the canonical Note and exposes a versioned unlink. A stale request returns a conflict and leaves the link intact. [Workspace sync](../Development/Owned-workspace-sync.md#research-quick-notes)

On Ctrl+Q, the app's quit walk attempts the same Quick Note save. If there are
unsaved edits after the attempt, or an editor action is still pending, the
shared confirmation dialog focuses **Keep editing** and requires explicit
approval to discard the draft. Edits typed while the save is in flight remain
in the editor with the saved note's current version.

Local Quick Note deletion runs the canonical Notes write in a finite worker,
including during receipt recovery. It waits for the owner result before
cleaning up workspace memberships.

## Primary Studio

`ResearchStudioRegion` projects availability for Summary, Flashcards, Quiz,
Report, and Compare Sources from the selected workspace's capture of ready
Media sources and its processing route. Compare Sources requires two eligible
sources. `ResearchStudioGenerator` rechecks the captured sources and outbound
processing consent before using excerpts. Studio retains the captured route and
generation settings across a retry. The app holds the bounded attempts and known
Server speech jobs for each authority, so Retry survives a rebuilt screen. They
are not written to disk. Past the limit it drops operations that hold no result
and no job first. `confirm_research_quit` asks from any tab when a finished result
has no saved owner. `ResearchStudioService.pending` offers a finished result, then
a job Retry can reconnect to, then the latest unfinished run. When an owner raises
`StudioTargetChanged`, the service saves the result as a new output that follows the
edited one, or stands alone if that one is gone.

Provenance records the sources whose excerpts were sent, not the whole
selection. Data Tables and Slides record every submitted source because their
owners read it. The generator does not check sources again once the provider has
answered: a finished result is always saved. History and the check before a
provider call compare the catalog item and its version. They ignore the
association version, which a Server raises for every source when the selection or
order changes. A Server output that was cut off carries `research_truncated` in its
producer metadata.

Local Summary, Report, and Compare Sources save to Chatbooks. Flashcards and
Quiz save to the canonical Study deck/cards and Quiz/questions stores. A
workspace output membership carries bounded provenance and refers to the owner
ID. WorkspaceDB v17 adds the membership metadata column and v18 the Copy receipts. The saved-output
selector keys each item by its owner kind and ID. It can still inspect an output
after a source version changes and can remove a missing owner's Local link. An
unreadable TTS history is reported as unreadable, never as a missing owner.

Server text generation uses the selected server's chat completion route with
chat persistence disabled. The canonical workspace artifact stores the output,
its captured source versions, and citation markers. Editing and replacement
check the owner version and return the content to draft. Markdown export
requires explicit review acceptance and uses the exact accepted artifact version
returned by the server. Server Flashcards and Quiz use the
`research-study.v1` workspace contract. One transaction commits the native
Study deck or quiz, its entries, and bounded provenance keyed by the captured
operation. A retry can recover the same owner after a lost response. Older
servers leave these output cards unavailable. Native Study owns content edits
and deletion. Studio can create a separate new version.

Studio blocks workspace and authority changes while generation is active. Stop
ends generation, and Retry uses the original operation. Study handoffs select
the exact saved deck or quiz by ID even beyond the first list page. Server
Study also checks the active server profile, account, and workspace before
consuming the handoff. The Artifacts handoff reuses the Library's canonical
Chatbook selection.

### More outputs

The action registry projects readiness for the exact workspace, processing
route, and captured source versions. More outputs groups Study and analysis
controls without adding a second command for a primary card. Unsupported
owners show their recovery and the three Planned labels are static text.

Server Mind Map and Timeline save bounded Mermaid and chronological Markdown
as `mindmap` and `timeline` workspace artifacts. Studio retains the resolved
citation references. The same
review and exact-version export flow applies to both diagrams.

Executive Brief, Evidence-Bound Hypotheses, and Research Proposal Pack use
cited templates with required sections. Their identity stays in provenance
while Local Chatbooks and Server `report` artifacts own the content.

Server Data Tables owns Data Table, Literature Matrix, and Corpus Gap Finder.
The selected provider and model must pass the native Workspace admission.
That endpoint checks selected Media revisions and lets a retry recover the
same table reservation and Jobs receipt. Stop asks the native owner to cancel
the job. Once the owner confirms cancellation, Studio clears Retry and asks
for a new generation. The deployment currently needs
server-managed credentials and disabled usage quotas on this route. Studio
opens the published revision and exports CSV, JSON, or XLSX through Data Tables.

Server Slides uses the native structured Slides route and visual-style catalog
for one versioned Media item. Studio checks the source before
generation and exports the native Markdown, JSON, and Reveal.js ZIP. If a
launch response is lost, Studio asks the user to check Server Slides because
the generation endpoint has no replay receipt.

Audio Summary uses a cited script and the exact selected speech provider,
model, and voice. Local saves in TTS history and links the history ID. Server
saves through the Speech job owner and links its output artifact. Preview
voice synthesizes a fixed sample through the selected authority. Stop waiting
detaches Studio from a Server speech job and retry reconnects to a known job.
After a failed job, retry submits the same script as a new job.

Native table, presentation, and speech content is reopened through a saved
Workspace reference. Studio deletes supported Server Slides and Speech items
through their owners, then uses a version-checked update to retire the
Workspace reference. If the reference update fails, the missing-link action
can retry it. Data Tables deletion remains with its native Server owner. An item
whose native version moved on is shown as changed and its reference is kept.

Each Server owner is probed on its own. If Study cannot be read, history still
lists the other outputs with an unknown total. `list_outputs` then raises, so
Copy cannot treat the partial list as complete, and workspace search reports that
its results are incomplete.

## Workspace menu and search

Workspace creation, rename, archive, and restore call the selected owner.
Local duplication starts a workspace with the same description and destructive
Local management opens Settings. Templates create a workspace and put their
starter note into the existing Quick Notes editor as a draft.

The v5 device overlay stores the optional banner, pin, and last explicit
workspace visit alongside the existing pane preferences. Catalog data remains
authoritative for archive state. Search uses `/` and reads paginated names,
attached sources, notes, and native output titles in the selected catalog.
Prefixes `workspace:`, `source:`, `note:`, and `output:` narrow the owner
queries. Search results retain qualified owner IDs for reopening.

Export BibTeX reads verified Media metadata, uses stable keys per canonical
source, labels incomplete entries, and rechecks Local transfer policy before
writing the selected file. Collections opens its Library destination.

Local bundle import reviews the declared text entries before any writes.
It restores notes and artifacts through Notes and Chatbooks and associates
them with the imported workspace. Importing the same bundle again recovers
the same workspace and entry records. It keeps entries edited since, relinks an
artifact that an interrupted import left unlinked, and does not restore an entry
that was deleted or unlinked since. A removed artifact leaves no trace of its own,
so each linked one gets a row in `workspace_handoff_audit` (direction `import`,
entry key, Chatbook ID in `summary`). The bundle manifest names each artifact's
kind; an entry without one is read as a report. Export and import share one set of
size limits, so export refuses what import could not read.

Research Help is available from the header and the global F1 binding. Its
status view reads the selected workspace's intake and Copy receipts and the
mounted Chat and Studio state. It includes recent Runs when the native run
confirms its Workspace origin. Open in Console selects the exact Local
workspace, and Create agent task opens a blank Console chat there. Other
links open the existing owner destinations, including Settings for Local
workspace management. Server menu entries describe recovery when duplication,
version-checked deletion, or workspace bundles are unavailable.

## Copy, export, and sharing

The workspace Actions menu opens Copy for the selected Local or Server
workspace. The preview freezes the source, destination, owner revisions,
treatments, size estimate, and conflict choices. A repeat Server-to-Local Copy
finds every previous destination of an item in the qualified receipts and
refreshes the current version through its canonical owner. An item that an earlier
transfer saved but never finished is taken over instead of created again, also when
the user copies as new beside a finished copy. If it was edited since, it is a
conflict like any other. An item whose previous destinations are all gone is
preset to copy as new; the manifest names the removed one, which keeps its hash
apart from the finished transfer. Replacing an eligible Local
artifact requires a second confirmation. The owner checks that version before
writing. Copy currently has canonical transfer adapters for text artifacts in
both directions and Server notes into Local Notes. The preview reports other
owner types as blocked when their import contract is unavailable. Explicit
omissions produce a new preview for review before Copy can start. Copied text
appears in Studio history and Workspace output search with its Copy provenance.

WorkspaceDB records each item checkpoint and the Server migration receipt.
Stopping finishes the current checkpoint so a later attempt can recover
acknowledged owners. Before it touches an open Local item, `_settle` in
`copy_service.py` compares the receipt with the destination. The item is verified
at once if another transfer finished the copy saved here, or delivered a copy that
still exists of an item that had none at review. It is planned again if its saved
copy is gone. A verified item is final: a later attempt does not read its
destination again, and only repeats a missing Server acknowledgement. The manifest
also stores short item titles for display. They are outside the manifest hash and
are never sent to a Server. Copy history can reopen completed and terminal receipts
alongside retryable operations. Local Export uses the same outbound policy and writes
reviewed text plus a Markdown manifest into a ZIP at the chosen path. Copy and
export omit device-only content. Reference and metadata entries contribute no
document content to the export.

Server sharing uses the captured profile, account, and workspace. Share offers
team and organization access, clone permission, password and limit settings for
links, active access editing and revocation, and recipient preview, verification,
import, and clone. A private receipt retains the clone key and canonical Server
operation ID for the selected account. The dialog reads status from the owner
after reopening, including for an operation admitted before a share was revoked.
The Server replays a repeated key, so the key is replaced only when its operation
is terminal and the user confirms a new clone.
Copy to Server and Share opens the separate Share dialog after
the Server migration is finalized and Copy reports completion.

## Runs lifecycle

The Runs screen creates a run through the scope service; the local engine executes in one app-owned worker per run (group `research-engine-<run id>`), persisting progress/events/artifacts and a budget ledger, honoring pause/cancel **between phases**, and on completion optionally inserting an assistant message via the chat handoff (which never raises — failure degrades to a notification). Outputs land in the research DB and as chat messages — not as Library media or workspace quick notes. The server side declares session CRUD and filtered run lists unsupported; see the gotcha below about run deletion.

Studio can launch Deep Research from the current selected sources or a saved
text output. The launch retains the origin, selected source versions, normalized
question, and initiating references. Local Runs stores that context on the
native run. Server uses `research-workspace-runs.v1`, which commits the origin,
native run, and first phase intent together. Device overlay v4 retains recent
launches for navigation. Workspace launches leave Chat completion delivery unset.

The app, not the Runs window, owns that worker, so leaving Runs does not stop the
engine and a second start for a live run is refused. Runs reattaches by selecting
the still-executing run when nothing else is selected. Quit cancels the worker;
the engine releases its lease on the way out, and the run stays `running` until
the user resumes it.

Runs loads its list under one lock, and the newest request wins, so the source
chooser's initial event cannot displace a launch handoff. A handoff is released
for another visit only after an interruption or a retryable read failure
(`research_run_retryable`). A deleted or mismatched run is acknowledged.

The Runs detail can return to the verified Workspace. Chatbook compares the
native backend, run ID, launch identity, profile and account, and the saved
bundle before showing the Report preview. The preview writes a draft through
the same Studio owner after confirmation. Reopening a saved import resolves the
original owner. **Create new version** saves a separate Report with lineage to
the original. Older Server versions leave the launch control unavailable.

**Load Bundle** selects the stored report first when one exists. Both that
read and **Load Artifact** use the scope's keyword-only `mode`, `run_id`, and
`artifact_name` contract. The scope dispatches Local reads to its executor.

`ResearchWindow` owns the Runs selection, detail, action target, and loaded
bundle/artifact/event payload. Its native two-second interval refreshes only a
selected nonterminal Local run. A read captures the source and window selection
revision before awaiting the existing scope-service executor; it may publish
only while both remain current. Selecting another row, applying a selected-run
update, or switching sources advances that revision, including an away-and-back
transition to the same source/run. An accepted refresh updates progress without
resetting payload state. Terminal and Server selections keep their skip guards.
Switching sources clears selection and payload and immediately paints the empty
run detail, even when the new catalog is empty or unavailable; a later valid
selection paints its own detail. `ResearchController.get_run` retains its
fetched-result cache contract; that cache does not select the window or supply
the current action ID. Mounted regression coverage lives in
`Tests/UI/test_research_run_refresh_publication.py` (TASK-37267). These rules apply
to the separately routed **Runs** screen, not the Workspace source controller.

## Boundaries

- LOCAL and SERVER catalogs are never silently blended, synchronized, or substituted — identity rules are enforced in the contracts and in the receipts' SQL CHECKs.
- Every adapter action passes fail-closed `require_capability` (typed reason codes, recovery actions).
- Operation-store writes run off the UI loop with optimistic revisions; races raise typed conflicts.
- Research runs are a **different subsystem** from workspace sources (`Research_Interop/` vs `Research_Workspace/`) — and `Research_Interop/research_source_catalog.py` is the *academic discovery* catalog for the runs lane, not workspace sources.

## Failure behaviors

| Case | Behavior |
| --- | --- |
| Paste staging unavailable | Receipt fails at CATALOG with a staging reason; intake continues |
| Association failure | Catalog item persists; stage fails with user copy "Catalog item saved, but workspace association failed." |
| Server context changed mid-operation | Receipt fails `server_context_changed`; nothing silently re-targeted |
| Startup resume exception | Isolated per worker; logged by class; deferred, not fatal |
| Quick-note proof mismatch | Blocked permanently with a reason |
| Retry unavailable (job superseded/permanent) | Honest "retry unavailable" notice |

## Governing decisions

ADR-315 (`315-local-research-execution-engine.md`), ADR-070 (`070-research-run-lease-and-durability.md`), ADR-322 (`322-research-workspace-authority-and-screen-boundaries.md`, amends ADR-015/028). Specs: `Docs/superpowers/specs/2026-08-23-research-workspace-design.md`, `2026-08-18-durable-research-jobs-design.md` (+ the plan series under `Docs/superpowers/plans/`). Config: `research_db_path` for the runs DB.

## Verified gotchas

1. The route naming trap: destination `research` → route `research_workspace`; route `research` is the Runs screen.
2. **Server run-delete contradiction**: the scope contract declares server run deletion unsupported while the server service advertises `supports_run_delete = True` — flag before relying on either.
3. Local quick-note search scans bounded membership pages (no cross-database FTS join exists).
4. `release_dispatch_hold` auto-claims only *retries* as PARSING; first-time intake releases as QUEUED.
5. There is no watchlist tie-in anywhere in the research packages — don't assume one from the product copy.
6. The bulk-reader example (`Docs/Examples/agents/bulk-reader/`) is a Settings▸Agents delegation preset, not wired into this screen.
