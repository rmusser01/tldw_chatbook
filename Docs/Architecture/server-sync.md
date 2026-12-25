# Server sync and the tldw API client

This document describes the client side of the companion tldw server: the typed REST client and its safety semantics, the Sync v2 outbox machinery, the `sync_log` change feed (and why it is *not* the outbox), runtime identity and local↔server flips, and the repeatable LOCAL|SERVER scope-service pattern.

## The API client

`tldw_api/client.py::TLDWAPIClient` is a typed httpx client (roughly a thousand generated-feeling async methods over ~54 schema modules). The package `__init__` is a lazy facade, but importing the client itself still pulls the whole schema surface (~450 ms) — call sites defer the import for exactly this reason.

Callers of the former generic `request_product_sync` method should use `exchange_sync_library` for library metadata and the corresponding media, reading or blob method for transfers.

Native sync uses the public [ProductSyncAPI](../../tldw_chatbook/tldw_api/product_sync.py) methods on this client. Media originals, resumable uploads and retained Reading List copies have dedicated operations. The shared JSON exchange for personal libraries accepts only the method and path combinations in `_LIBRARY_OPERATIONS`. Extend that list and the [transport tests](../../Tests/Sync_Interop/test_product_sync_transport.py) together when adding a library route. Product owners still verify scope, versions and file digests before committing changes.

Safety semantics (verified):

- **Auth**: `token` → `X-API-KEY` (default mode); optional bearer mode. Because httpx does not strip `X-API-KEY` on cross-host redirects, redirects are refused outright (301/302/303/307/308; 304 deliberately excluded) — credentials are never forwarded.
- **Timeouts**: 300 s overall default (long reads are legitimate — uploads/transcription), with a 15 s connect ceiling because screens fetch during mount and a blackholed connect would freeze the app. NaN/negative rejected at construction.
- **Endpoint safety**: every request path passes an unsafe-endpoint check (query/fragment delimiters, `..` traversal).
- **Errors**: 401 → `AuthenticationError`; 422 → `APIRequestError` with field-joined detail; other non-2xx → `APIResponseError` (preferring structured `{detail: {code, message, retryable}}`); transport → `APIConnectionError`; 204/205 → `{}`.
- **No client-internal retry** — retry/idempotency belongs to callers (e.g., sync push idempotency keys).

Config: `[tldw_api] base_url` / `auth_token` in config.toml (shipped localhost placeholders); `build_runtime_api_client` accepts endpoint/token aliases and an auth mode; TLS trust resolves through the tls-trust helper. An empty endpoint raises.

## Settings recovery

[ADR-399](../../backlog/decisions/399-settings-sync-recovery.md) defines the [shared Settings entry](../../tldw_chatbook/UI/Settings_Modules/sync_recovery.py). Reading List, collections, prompts and Research reuse their own review and confirmation paths. Native Notes, Chat and Media use `ManualSyncControlService.review_native` under the existing per-family lock. The lock is released while a person compares the copies. Confirmation repeats the scope, history and owner checks against the displayed versions. The owner commits the decision with the receipt. A retained edit goes through ordinary conditional publication on the next exchange.

Notes remembers the held object in the existing first-link checkpoint. Chat uses its held cursor and receipt fingerprint. Media rechecks the current inventory head and local journal sequence, stages verified bytes for an incoming copy, or allocates a fresh mutation sequence to publish the local copy. A missing predecessor, frozen request or changed comparison cannot authorize an overwrite.

## Sync v2 (`Sync_Interop/`)

| File | Role |
| --- | --- |
| `server_sync_service.py` | policy-gated server transport (`sync.changes.{launch,observe}.server`), profile bootstrap (requires the *complete* organization domain group), v2 dry-run, personal-context link, recovery bundles; storage-admission leases per execution |
| `local_first_sync_service.py` | `sync_once` push+pull+apply; push chunking to the server-advertised batch size; per-envelope idempotency keys; partial-failure records and conflict reviews instead of aborting |
| `notes_organization_sync_service.py` | projects immutable ChaChaNotes organization intents (folders/keywords/collections) into the outbox |
| `notes_outbox_producer.py` | converts successful local writes into envelopes at mutation time |
| `chat_sync_source.py` | `CharactersRAGDBChatSyncSource`, the `ChatSyncIntentSource` over one `CharactersRAGDB`: committed-intent readers, restore enumerator and incoming Chat apply, all on the DB's own transaction (moved out of the DB, TASK-36949.4). It installs the DB-layer chat-record hashing port that tombstone writers call inside their write transaction |
| `sync_state_repository.py` | durable SQLite state (`tldw_chatbook_sync_state.db`): the `sync_v2_local_outbox` table, profile/mirror state |
| `manual_sync_control.py` | preview / run-once / organization adoption; reads `sync_log` heads as durable dependency ids |
| `runtime_policy/server_context.py`, `server_credentials.py` | active-server context + credential store (keyring-backed) |

The local-first transport pushes and pulls outbox envelopes. Chat's producer
can also reconcile exact committed `sync_log` intents when opening an existing
conversation. Both immediate publication and committed-intent reconciliation
exclude delegated transcript rows by their local origin, including delete
intents. Ordinary outgoing rows skip delegated ancestors in their parent hints.
v1 send/get-changes remain exposed only as transport wrappers.

Chat message projection checks the peer’s advertised support for protected
continuations and thinking before enqueue. Local-first Sync checks the current
profile again at dispatch using the dataset key. After a downgrade, incompatible
records and later edits of the same message remain queued in order. Unrelated
ordinary messages can still sync. Direct sends fail before push if they require
an unavailable capability. No private fields are added to routing metadata.

### Enrollment from Settings

The **Switch Source / Server** dialog can activate a server independently of
Manual Sync. Personal enrollment in the Default workspace requires a separate
opt-in that tells the user the server can read synced data. Chatbook checks
the server's advertised `server_trusted_v1` policy and readiness before
registering a device. It keeps any existing dataset's trust policy and records
successful enrollment under the server, authenticated principal, and active
workspace scope used by Settings.

The client reserves a device ID before registration and reuses it if enrollment
fails. The reservation carries no dataset or encryption approval. A legacy
Notes organization retry identity can guide verification of an existing
profile. Settings records its encryption policy only after the server confirms
the same device and dataset.

General enrollment reserves the account’s default personal home with an empty set of content domains. Each product selection is explicit. Adding a selection preserves the products already enabled for this installation. The operator can provision the independent deletion ledger on the reserved home before the first device selects Notes. [Profile enrollment](../../tldw_chatbook/Sync_Interop/manual_database_notes.py) · [Integration decision](../../backlog/decisions/401-converge-native-sync-schema-histories.md)

In Settings, **Preview manual sync** counts active Database Notes, Trash and pending Notes changes on this device without contacting the home. **Enable Notes sync** verifies the selected account’s shared personal dataset, native Notes owner and deletion service, then saves the Notes selection. **Sync Notes now** runs the first link or resumes the last checkpoint. Local Library edits from this installation join the next approved run.

[ADR-387](../../backlog/decisions/387-background-database-notes.md) adds per-device **Start automatic Notes sync** and **Stop automatic Notes sync**. The local profile stores a separate `automatic_database_notes` target digest. Changing it preserves enrollment revisions and cursors. The deferred [app timer](../../tldw_chatbook/app_startup.py) starts after the first paint and ticks every 60 seconds. The [worker](../../tldw_chatbook/app_manual_sync.py) checks permanent deletions independently, then offers the current native Notes control a pass. With no approval it skips Notes account resolution. It rechecks consent following the local preview. The manual and automatic paths serialize native runs and share admission, checkpoints, publication and conflict policy. Background status is kept in memory and displayed only for the matching target. [Timer qualification](../../Tests/Sync_Interop/test_automatic_database_notes_live.py) [Settings control](../../tldw_chatbook/Sync_Interop/manual_sync_control.py)

Each device enrolls with the same home and enables Notes separately. Settings binds its confirmation to the selected account, workspace and physical database. A blocked run shows its reason and keeps pending work. Chat retains its own enrollment state. **Prepare Notes organization** separately negotiates folders, keywords and their links on compatible homes.

### Personal Chat conversations and messages

Each Chatbook in the Default workspace can choose **Enable Chat sync** in Settings after enrolling with its home. **Sync Chat now** sends and receives saved conversations and messages. Chatbook can reopen a server conversation and continue its selected branch. The server's native Chat history can read and continue a conversation created in Chatbook. Plain message text, speaker, timestamps and parent message IDs travel with the message. Settings verifies that the server can capture its existing library before enabling the selection. [Settings exchange](../../tldw_chatbook/Sync_Interop/manual_chat.py) · [Paired qualification](../../Tests/Sync_Interop/test_settings_chat_companion.py)

[ADR-388](../../backlog/decisions/388-background-personal-chat.md) adds **Start automatic Chat sync** and **Stop automatic Chat sync** on each device. The enrollment stores an independent `automatic_chat` digest for the exact native selection. Adding attachments clears that approval in the same transaction. The app timer checks Chat even if Notes is disabled or its exchange fails. The [control service](../../tldw_chatbook/Sync_Interop/manual_sync_control.py) checks the current owner and grant after preview, skips busy ticks and serializes the native exchange with manual Chat actions. The [timed test](../../Tests/Sync_Interop/test_automatic_chat_live.py) uses an authenticated home and the Console store.

ChaChaNotes stores committed local changes, incoming receipts and pending Undo choices. Once a device sends a change, a retry uses the same request. Receipt verification detects a home whose sync journal was restored behind a previously accepted Chat change. Server recovery assumes its Chat database and sync journal are restored together. An ordinary Console Delete stays local while its Undo receipt is open. Undo restores that subtree and closing the receipt publishes the deletion. A duplicate ID, an in-place rewrite of an immutable message, or content that requires another portable owner can pause the affected chat. This includes attachments on a text-only selection, Canvas documents and named assistant or workspace references. Settings reports the hold and keeps independent chats moving. [Product owner](../../tldw_chatbook/Sync_Interop/chat_replica.py) · [Portability checks](../../tldw_chatbook/Sync_Interop/chat_capture.py)

### Chat attachments and Library Media files

[ADR-392](../../backlog/decisions/392-background-library-files.md) adds an independent `automatic_media` approval for the selected Media target. The scheduled worker checks Chat and Media separately. A Media lock serializes enrollment, manual transfers and recurring transfers. The [control](../../tldw_chatbook/Sync_Interop/manual_sync_control.py) rechecks the current account and grant after preview and calls the [native Media exchange](../../tldw_chatbook/Sync_Interop/manual_media.py). The [timed test](../../Tests/Sync_Interop/test_automatic_files_live.py) reads both attachment histories and managed originals through the native products, including after restart.

**Include Chat attachments** opts this installation into version 2 of `chat.message`. **Sync Chat now** exchanges named files and images in message order. Both peers verify the file length and SHA-256 before the message and its receipt commit. An attachment-only message keeps its parent and opens with its original bytes. The Console's **Attach original file** action keeps the original. Inserting a document's text into a prompt keeps the extracted text. Existing text-only selections continue to exchange supported messages. [Chat attachment owner](../../tldw_chatbook/Sync_Interop/chat_attachments.py) · [Two-product qualification](../../Tests/Sync_Interop/test_settings_binary_companion.py)

**Enable Media file sync** selects the installed Media database independently. **Sync Media files now** exchanges a managed original with its Library record. Chatbook acquires user-selected files during import. The home can acquire a native upload when it retains the original. A later replacement keeps the record ID, and another Chatbook can reopen its local copy offline. A legacy path or URL records provenance only. Affected items appear as missing originals until their owner supplies the file. The transfer uses bounded chunks, checks partial files before resuming, and verifies the complete digest before exposing the file. [Library owner](../../tldw_chatbook/Media/managed_originals.py) · [Media exchange](../../tldw_chatbook/Sync_Interop/media_originals.py) · [File ownership decision](../../backlog/decisions/378-native-chat-attachments-and-managed-media-originals.md)

### Personal Reading List

Settings binds bookmark sync to the local Collections store and an authenticated personal dataset. A second, per-device selection includes highlights, annotations, saved searches, scoped Note and Media references and explicitly kept archives. `Sync_Interop/reading_control.py` verifies those selections. `reading_exchange.py` transfers conditional writes and scans the home. The native Reading List owners commit the record and its receipt together. Review decisions check the observed local version and the current home head. [Reading List contract](../Development/Reading-List-sync.md)

[ADR-394](../../backlog/decisions/394-automatic-reading-list.md) adds the per-device `automatic_reading` approval. The app timer runs `Sync_Interop/automatic_reading.py` after independent Notes and Media checks. It reads content selection from the bound Collections database and verifies the approved scope again under the product lock. A pass runs either bookmarks alone or the content exchange with its own parent scan. Adding content pauses the bookmark grant until the user stops and restarts automatic sync.

### Editable personal collections

Settings enrolls named personal collections separately on each device. The native readers edit the same ordered documents used by the exchange. Both owners check the observed version before applying changes. A reviewed import in Library copies mixed v1 collections and preserves their original recovery data. [Personal collections guide](../Development/Personal-collections-sync.md)

[ADR-395](../../backlog/decisions/395-automatic-personal-collections.md) adds a separate `automatic_personal_collections` digest for an enrolled installation. The shared Collections worker in `Sync_Interop/automatic_reading.py` checks the native selection and profile again under the Collections lock. It runs the conditional personal collection exchange after Reading List even when Reading List is off. It never invokes legacy import or acquires the referenced items.

### Saved prompts and recipes

Settings binds `prompt_artifacts_v1` to the active Prompt Library file and personal home. Its native transaction records edits to the prompt or its keywords. The first exchange discovers existing rows on both sides and holds identity or naming conflicts for review. The server's native Prompts API and web Home library read the same SQLite rows. The wire preserves exact stored definition text, including the distinct server and Chatbook recipe formats. [Prompt Library guide](../Development/Prompt-Library-sync.md) · [Native replica](../../tldw_chatbook/Prompt_Management/prompt_sync.py)

[ADR-396](../../backlog/decisions/396-automatic-prompt-library.md) adds an independent `automatic_prompts` approval in the device profile. The worker checks the profile and the Prompt Library's native selection under the existing prompt lock before calling the ordinary exchange. It owns only its own thread's database connection and can run without a Collections store.

For each local or validated home page, [the exchange](../../tldw_chatbook/Sync_Interop/reading_exchange.py) asks `PromptSync.unchanged_page` which entries match the accepted native snapshot. The owner rechecks enrollment and compares the actual authored content, including keyword links and Trash evidence, in a short read transaction. Home replies must also match the receipt and head. The full inventory still detects missing records. Pending changes, reviews and uncertain matches keep their individual transactions. [ADR-398](../../backlog/decisions/398-unchanged-prompt-pages.md)

### Owned named workspaces

`owned_workspaces_v1` binds a device's selected WorkspaceDB to one authenticated personal home. The local registry and native server workspace store each map portable UUIDs to their own row IDs. Sync applies names, descriptions and archive state on the original row. Existing memberships and server grants keep pointing to it. Local Research reads the same registry as Settings. [Workspace sync](../Development/Owned-workspace-sync.md) · [Workspace ownership](../../backlog/decisions/400-owned-workspace-sync.md)

[ADR-393](../../backlog/decisions/393-automatic-research-workspaces.md) adds recurring exchange of the exact set of enrolled workspace features. The app checks the local grant on its existing timer. Expanding the selection clears the grant in the same transaction. See [dispatch order and native ownership](research-workspace.md#automatic-workspace-exchange).

[TASK-1602.30](../../backlog/tasks/task-1602.30%20-%20Keep-portable-sync-within-Chatbook-startup-budgets.md) keeps sync within the [startup budgets](../../backlog/decisions/097-boot-budget-ratchets.md). The app creates the shared Reading List control on first access. Pull and restore load the envelope applier when they have work. Workspace recovery reads the migration catalog when it needs the owner. The Console checks for a pending message Undo in the existing post-paint hook worker. This keeps the Undo decision available on restart without launching a second worker at mount.

[ADR-397](../../backlog/decisions/397-scoped-sync-profile-reads.md) bounds enrollment reader reuse to one background callback or worker operation. `SyncStateRepository.get_sync_v2_profile_state` still re-enters storage admission, checks the file identity and executes a fresh SELECT. Only the query-only connection is reused. The next check sees a concurrent commit. There is no open read transaction during network I/O. A different repository, a different thread or an independent application task uses its own connection. Writes always use the regular transaction path.

The [combined timer test](../../Tests/Sync_Interop/test_automatic_libraries_live.py) exercises all seven approvals on the same device and dataset. See [paired verification](../Development/Sync-portable-content.md#verifying-all-seven-automatic-selections-together) for setup, cross-library references and restart coverage.

### First link for populated Database Notes libraries

`ServerSyncService.run_notes_first_link` takes the attached `NotesPublication` for the local product database. A caller can set `max_pages=1`, release its handles, then call the service again with the same enrollment. The result includes the current phase, initial server frontier, applied cursor and any reason the run is held. A private same-ID comparison is available through `review_notes_first_link_collision`. Pass the displayed review ID, frontier and choice to commit it. [Service](../../tldw_chatbook/Sync_Interop/server_sync_service.py) · [Companion examples](../../Tests/Sync_Interop/test_notes_first_link_run_companion.py)

The v94 owner transaction records the local inventory position and edits made during the scan. The engine captures pre-enrollment server rows, pins the Notes journal frontier, applies it, then publishes eligible local-only Notes. A final inventory pass and replay include server edits made after the first frontier. Completion checks the counts of materialized Notes and Trash against the local product witnesses. A revoked device, a changed owner or a home awaiting deletion-ledger recovery stops the run. Edits from a process that cannot prove the enrolled credential stay local and place the affected row under review. [Checkpoint owner](../../tldw_chatbook/Notes/notes_first_link_store.py) · [Remote reader](../../tldw_chatbook/Sync_Interop/notes_first_link_remote.py)

Server Trash with retained content can restore into a new Chatbook. A previously unlinked Note already in local Trash stays there for review. Restoring it locally makes its current contents eligible for the next page.

If another device claims the same ID during upload, the home records the refused request in its conflict list. First link verifies that exact refusal and the accepted object history before offering the two copies for review. **Keep both** gives the local revisions a fresh wire identity. The home keeps the original refusal in its conflict list for its separate resolution workflow. [Collision review](../../tldw_chatbook/Notes/notes_collision_review.py)

### Permanent deletion for enrolled Database Notes

Library → Notes → Recently deleted requests a private preview of the selected Note from its home. The dialog includes the account, the enrolled devices, active and unsent copies, and the home's actual backup-retention statement. Confirming stores one decision in ChaChaNotes v95. A retry uses the same request key. The immutable deletion decision lives in the independently provisioned home ledger. The home reserves the original Note identity permanently. [Purge coordinator](../../tldw_chatbook/Sync_Interop/notes_purge_sync.py) · [User-facing progress](../../tldw_chatbook/Library/notes_purge_status.py)

Chatbook polls for deletions while running and checks for them before first-link content replay. An offline device keeps its last view until it reconnects. It then installs each deletion in the product owner, retires unpublished edits and cleans the local file-sync and search projections before acknowledging. A restored source reconciles the authenticated deletion feed before showing recovered Notes. A home restored to a point before an acknowledgement can ask the same device to acknowledge its saved receipt again. Trash shows each deletion's per-device progress. Its earlier and newer controls use the sequence on a saved receipt, which is available offline for the verified library. [Owner and receipts](../../tldw_chatbook/Notes/notes_purge_store.py) · [Restore admission](../../tldw_chatbook/Notes/notes_purge_restore.py) · [Companion verification](../../Tests/Sync_Interop/test_notes_delete_forever_companion.py)

The search service checks Notes returned from its cache, vector index and full-text queries against the product owner's restore state. Replacing a live database with an older SQLite snapshot therefore hides recovered Notes even if a cached search still contains their text. Other source types can still appear in the same search. [Search admission test](../../Tests/RAG_Search/test_notes_purge_admission.py)

### Approved Canvas extension, not yet activated

ADR-239 approves conversation-owned `canvas.document` and immutable
`canvas.revision` domains under `server_trusted_v1`: the authenticated home
server can read source. Canvas remains excluded from active exchange until
client storage/archive, source intents, durable inbox/lifecycle, complete
capability/byte negotiation and a pinned companion server pass the
[contract's delivery and conformance gates](../superpowers/specs/2026-10-17-canvas-server-sync-contract-design.md).
Design approval is not server compatibility. No rendering, browser selection,
runtime installation or execution capability is part of synchronization.

## `sync_log` is a ledger, not the outbox

SQL triggers in ChaChaNotes, Prompts, and the Media DB append `(entity, entity_id, operation, timestamp, client_id, version, payload)` rows on create/update/delete/undelete. Frontier-pruning triggers keep only the latest version per entity and purge on hard deletes — that trigger layer is the live retention mechanism. Verified consumers: manual-sync durable dependency ids, organization inventory deletions, targeted note purges, import-executor inserts, and the recovery/backup schema (which recreates the trigger set on restored DBs). There is no `Sync_Client` module anywhere — the name survives only in historical docs. Conflating `sync_log` with the Sync v2 outbox is the most likely documentation error in this area.

## Runtime identity and local↔server flips

`runtime_policy/` owns the app-wide mode:

- `RuntimeSourceState` (`active_source` local|server, server id/configured/reachability/auth + timestamps) persisted to a **profile-scoped** `runtime_policy.json` beside the active config (private-path atomic IO; a scratch profile cannot flip the default profile's mode).
- Reachability/auth observations older than a 5-minute freshness window normalize to `unknown`.
- `handle_runtime_backend_changed` is the flip entrypoint: validate → commit (revision-checked, owner-thread asserted) → invalidate the server context (or rebind config) → re-wire notes sync → re-activate collections authority → notify the active screen. A failed flip keeps the previous source active.
- Every screen snapshot (and the Console prompt-target projection) is keyed by `RuntimeIdentity`; incompatible identities **invalidate silently** — nothing is migrated across a flip.

## The scope-service pattern

Every domain repeats one contract (`Evaluations_Interop`, `Meetings_Interop` (server-only), `Subscriptions/watchlist_scope_service`, `Prompt_Management/prompt_scope_service`, `Notes/notes_scope_service`, `Media/media_reading_scope_service`, `Research_Interop`, `Sync_Interop`):

1. A `mode` parameter (local|server) normalizes and selects a service; the unavailable side raises "backend is unavailable".
2. Each call enforces a policy action id `<domain>.<action>.<mode>` against the runtime state (offline/unauthenticated server ⇒ `PolicyDeniedError`).
3. Both sides advertise typed unsupported-capability contracts (reason codes, user messages, affected actions) — e.g., local evaluations cannot deliver webhooks; the server has no session CRUD for research runs; **automatic local/server mirroring is intentionally not enabled** (the sync scope advertises `sync_engine_missing`; only transport + manual/local-first flows exist).
4. Server services hold a client provider and build lazily — server wiring degrades to "unavailable" rather than raising at startup; a failed server health check is never cached as capabilities.

### A server prompt fetch (dataflow)

1. A controller reaches `app.prompt_scope_service` (built with a lazy server service only when a server binding is configured).
2. `mode="server"` selects the server service; policy `prompts.list.server` evaluates the runtime state.
3. The service builds/caches `TLDWAPIClient` from `[tldw_api]`, calls `list_prompts` → `_request("GET", "/api/v1/prompts")` with the endpoint check, redirect refusal, and shared error mapping.
4. Records normalize into the domain shape (backend-tagged); capabilities come from a health projection.

## Failure behaviors

| Case | Behavior |
| --- | --- |
| Server offline / unauthenticated | Policy denial before any request; capabilities degrade, never cached as failures |
| Envelope push partial failure | Per-envelope failure records + conflict reviews; batch continues |
| Profile bootstrap with a partial domain group | Raises — adoption requires the complete group |
| Flip failure | Previous source stays active + warning |
| Redirect response | Refused (credentials never forwarded) |

## Governing decisions

ADR-008 (`008-sync-v2-client-m1-contract-alignment.md`), ADR-059 (notes folder import/sync ownership), ADR-073 (`073-notes-sync-round-trip-and-interoperability-constraints.md`), ADR-102 (personal context authority/sync/encryption), ADR-005 (server readiness / local RAG mirroring). Specs: `2026-05-26-chatbook-sync-v2-completion-roadmap-design.md`, `2026-06-12-sync-v2-client-m1-conformance-design.md`, `2026-07-31-application-sync-runtime-provider-design.md` (under `Docs/superpowers/specs/`). `Docs/Development/Sync-v2-client.md` is historical. (A sync-log-retention ADR existed historically but is not present on this branch — the trigger layer is the retention mechanism.)

## Verified gotchas

1. The client import is expensive (~450 ms) despite the lazy package facade — defer importing `TLDWAPIClient` at call sites.
2. The 300 s overall timeout is per-operation by design; the connect cap is the freeze guard. Don't "fix" the default.
3. `runtime_policy.json` is profile-scoped, not global.
4. Snapshot invalidation on flips is silent — screens must rebuild state, not expect migration.
5. `ServerResearchService.supports_run_delete = True` contradicts the research scope contract (see [research-workspace.md](./research-workspace.md)).

The Research source exchange stores a conditional revision for the complete ordered membership list of one enrolled workspace. The Media owner resolves each admitted target while the WorkspaceDB transaction installs the associations, source order, selection and receipt. A missing target holds the whole list. Retry and independent-edit review reuse the personal library exchange. [Local owner](../../tldw_chatbook/Workspaces/research_source_sync.py) · [Paired tests](../../Tests/Sync_Interop/test_research_workspace_sources_live.py)

The Research Quick Notes exchange uses the same enrolled workspace identity and separately enrolled Notes database. Each workspace carries explicit Note IDs, ordinary tags and resolved source or message references. The local receipt records the metadata transition across the two owner databases. Native server rows link to canonical text, and the Notes deletion ledger fences legacy promotion after backup restore. [Quick Notes owner](../../tldw_chatbook/Workspaces/research_quick_note_sync.py) · [Two-way exchange test](../../Tests/Sync_Interop/test_workspace_quick_notes_live.py)

Research workspace Chat has a separate device selection under the owned workspace enrollment. ChaChaNotes v99 stores the original workspace mapping, immutable message identities, conditional revisions, retry requests and reviews. Conversation and message writes commit with their receipt. A later scan repairs the workspace registry membership if needed. Ordinary Chat skips unclaimed scoped rows. Quick Notes require a live target and an acknowledged graph on the same device. [Decision](../../backlog/decisions/400-owned-workspace-sync.md) · [Paired tests](../../Tests/Sync_Interop/test_research_chat_live.py)

ChaChaNotes v100 adds passive message details and pending file bytes. `research_workspace_chat_details_v2` requires a second device selection. The same conditional graph remains at v1 for text-only revisions. Enrolled peers use v2 when messages have file descriptors, completed tool history or source-linked citation snapshots. Each file is bound to the workspace, thread, message, position and digest. Verified originals, passive details and the Chat receipt commit in one transaction. [Transfer](../../tldw_chatbook/Sync_Interop/research_chat_details.py) · [Native installation](../../tldw_chatbook/Workspaces/research_chat_details.py)

### Research Studio artifacts

WorkspaceDB v14 adds the saved outputs, separate device consent, pending writes, receipts and review records. The Settings control pins the same personal home and workspace enrollment under the WorkspaceDB recovery lock. `Workspaces/research_studio_sync.py` applies one complete snapshot and its receipt together. Each snapshot has its own UUID, independent of titles or the native artifact ID. A retry reuses its staged intent. A missing parent, conflicting edit or divergent home history cannot silently rebind an output.

`Sync_Interop/research_studio_contract.py` bounds the passive fields and structured items. `Workspaces/research_studio_sources.py` uses current acknowledged source membership and Media pairs for lineage, coverage and question references. A removal carries no text. The original identity remains retired when the user saves an independent copy. [ADR-413](../../backlog/decisions/413-research-studio-snapshot-sync.md) · [Settings and recovery](../Development/Owned-workspace-sync.md#research-studio-artifacts)

[ADR-384](../../backlog/decisions/384-research-studio-files.md) adds WorkspaceDB v15 and a separate file selection under the same parent and Studio binding. `Sync_Interop/research_studio_transfer.py` sends or retrieves 512 KiB chunks outside the local transaction. File snapshots use version 2. Text stays at version 1. WorkspaceDB keeps the file classification through removal so a text-only scan cannot publish a file deletion. It stores parts by identity and digest for the current and pending revisions, checks bytes before installation, and prunes superseded parts. The same bounded part layout supports detached validation. [Setup and formats](../Development/Owned-workspace-sync.md#research-studio-files)

[ADR-409](../../backlog/decisions/409-studio-linked-presentations.md) keeps linked Studio JSON slides and all their media in one file revision. `Sync_Interop/research_studio_deck.py` checks each digest, signature and placement before installation. The deck references each embedded original by SHA-256. The server resolves owner-specific output IDs before export. Missing or unreferenced media invalidates the whole snapshot. [Paired exchange](../../Tests/Sync_Interop/test_research_studio_deck_live.py)

[Editable presentations](../../backlog/decisions/410-editable-studio-presentations.md) reuse the same Studio identity, selection and file revision. The workspace owns the deck once saved. Its first edit replaces the pinned export on the workspace card while retaining the independent Slides history. [Version history](../../backlog/decisions/389-studio-presentation-history.md) travels inside that file. A conflict concerns the complete revision, including slide sequence, media and earlier versions. [Project exchange and conflict test](../../Tests/Sync_Interop/test_research_studio_project_live.py)
