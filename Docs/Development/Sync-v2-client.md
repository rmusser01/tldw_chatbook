# Sync-v2 client runtime

This page covers Database Notes, Notes organization, personal Chat and managed Library files. General enrollment reserves the personal home. Settings asks for each product separately. The same home can exchange Reading List bookmarks [automatically or on demand](Reading-List-sync.md#automatic-reading-list-sync) and, with a second selection on each device, annotations, Note and Media links, saved searches and explicitly kept files. Editable personal collections and their ordered memberships have an independent selection. [Database Notes ownership](../../backlog/decisions/377-production-sync-owner-transactions.md) · [Notes organization](../../backlog/decisions/105-portable-notes-organization-and-agent-lessons.md) · [Reading List](Reading-List-sync.md) · [Personal collections](Personal-collections-sync.md)

## Enable Database Notes from Settings

1. In the Default workspace, use **Switch Source / Server** to select the home, authenticate and enroll the device for personal sync.
2. In Settings, **Preview manual sync** shows the local Notes, Trash and pending counts. **Enable Notes sync** confirms the selected home and checks that it supports the Notes adapter, first-link inventory and the independent deletion service. The first transfer requires a separate action.
3. Choose **Start automatic Notes sync** on each participating device or use **Sync Notes now** for one run. On a large first link, automatic sync continues at the next check. For manual sync, run again when Settings reports more work. Each device resumes its own checkpoint. Open or edit Database Notes under **Local → Library → Notes**. Repeat enrollment and activation on another device using the same account and home.

Automatic sync is off by default. While Chatbook is open it checks after startup and once per minute in Server mode, including when the local queue is empty. It uses the enrolled Default workspace, Notes owner and account. Time spent in Local mode leaves edits pending. An overlapping tick is skipped. **Stop automatic Notes sync** leaves manual sync available. [Decision](../../backlog/decisions/387-background-database-notes.md) · [Timed paired verification](../../Tests/Sync_Interop/test_automatic_database_notes_live.py)

Ordinary Trash and restore are captured in Local. For an enrolled Note, select the Server and open **Library → Notes → Recently deleted** for the cross-device permanent-deletion confirmation. The connected view shows verified Notes belonging to the selected home. A local edit can queue while the home is unreachable when the installation still holds its enrolled identity. Returning to Server and running sync publishes that change. [Settings and both native products](../../Tests/Sync_Interop/test_settings_database_notes_companion.py)

Inventory and capture request the optional `retired_through_server_cursor` with `include_retired_cursor=true`. The normal cursor still names an envelope that can be pulled. When deletion removes that envelope, Chatbook checks the home’s retired sequence, its own deletion acknowledgment and every surviving local receipt before resuming. It preserves the position already delivered. A new device reads the surviving history. A home missing evidence for an older deletion reports an older checkpoint to any device that previously saw more. [First-link checks](../../tldw_chatbook/Sync_Interop/notes_first_link.py)

## Enable personal Chat

In the Default workspace, activate the enrolled server and choose **Enable Chat sync**. Use **Sync Chat now** for one run or **Start automatic Chat sync** on each participating installation. Chatbook exchanges saved conversations and messages after startup and every minute in Server mode while open. It checks even when only the server has changed. Each run advances bounded work. A busy tick is skipped. Console deletions wait for the Undo decision and in-progress replies wait for completion. Review holds retain both histories.

**Stop automatic Chat sync** leaves the manual selection intact. The [recurring approval](../../backlog/decisions/388-background-personal-chat.md) covers only the current personal Chat selection. Including attachments later stops automatic Chat sync until you explicitly start it again. [Timed verification](../../Tests/Sync_Interop/test_automatic_chat_live.py)

## Enable Chat and Library files

Each device needs a compatible home with managed storage and blob transfer enabled. The Chat and Media choices are independent. The app checks each approved library after startup and every minute in Server mode in the Default workspace, including when only the server changed. **Stop automatic Media sync** leaves manual transfers and Chat unchanged. An active transfer can finish. [File consent](../../backlog/decisions/392-background-library-files.md) · [Paired file test](../../Tests/Sync_Interop/test_automatic_files_live.py)

In the Default workspace, enroll each Chatbook with the same personal home. In Settings choose **Include Chat attachments**, then **Start automatic Chat sync** for recurring transfers or **Sync Chat now** for a single exchange. This also enables Chat on a newly linked device. On a device that already syncs text, the file selection lets previously held attachment messages travel on the next run. Attachment-only messages keep their saved order, filenames, types and bytes. A saved message can carry up to 16 originals totaling 32 MiB, with a 5 MiB limit per image. The home can also impose a lower blob quota.

Choose **Enable Media file sync**, then **Start automatic Media sync** for recurring transfers or **Sync Media files now** for a single exchange. Import a local file in Chatbook or keep the original on a server upload. The receiving Library opens the verified file even after the source path goes away. A historical URL or path with no managed original appears as incomplete. Named workspaces, Canvas assets and user-edited Media derivatives have separate ownership requirements. [Managed file contract](../../backlog/decisions/378-native-chat-attachments-and-managed-media-originals.md)

Both features use the server-trusted personal dataset and durable M2 blob storage. Enable `SYNC_V2_ENABLE_BLOB_TRANSFER` and configure `SYNC_V2_BLOB_STORE_PATH` on the companion. Chat attachment sync also uses signed pull tokens and needs a persistent `SYNC_V2_PULL_TOKEN_SIGNING_SECRET`. Settings negotiates the advertised Chat and Media capabilities for the enrolled device. Software that only supports metadata can continue to use its existing domains. [Live home fixture and Settings checks](../../Tests/Sync_Interop/test_settings_binary_companion.py)

Check the server's per-file limit before syncing large originals. The tested server revision `6150f4bc86` falls back to 1 MiB when `SYNC_V2_MAX_BLOB_BYTES` is unset. A file that the server can import locally can still exceed this transfer limit in either direction. Set the limit in bytes to suit the home and its storage budget. The [two-device stress test](Sync-portable-content.md#multi-device-stress-tests) uses `SYNC_V2_MAX_BLOB_BYTES=16777216` on its disposable server. Changing the chunk size alone leaves the per-file limit unchanged.

On PostgreSQL, run the companion Media schema migration with the schema-owner role before enabling Media files. The application can then use its ordinary restricted role. To recover the home, restore the matching product databases, retained originals and Sync blob store together. [File ownership](../../backlog/decisions/378-native-chat-attachments-and-managed-media-originals.md)

## Notes organization is one capability

Chatbook consumes these six schema-v1 domains as one indivisible group, in this
order:

1. `notes.keyword`
2. `notes.keyword_link`
3. `notes.keyword_collection`
4. `notes.keyword_collection_link`
5. `notes.folder`
6. `notes.folder_link`

The server must advertise adapter version 1 for the complete group and enroll
the group with its `notes.note` and `chat.conversation` dependencies. Chatbook
refuses a partial advertisement, partial enrollment, a response for another
device, or any encryption policy other than `server_trusted_v1`. It never
claims readiness for a subset.

`notes.note` is not changed by this feature. Organization envelopes refer to
the existing note and conversation identities instead of embedding content.

## Identity and validation

Local database primary keys remain device-local. Every keyword, collection,
and folder instead receives a stable canonical UUIDv4 `sync_id`; migration
does not derive that ID from a mutable name, path, or local integer. Two
devices can therefore materialize one portable object under different local
primary keys.

Relationship IDs are deterministic hashes of canonical JSON containing the
domain, ordered identity members, and schema version. Incoming links are
recomputed before materialization. Payload validation is strict: unknown
fields, invalid UUIDs, invalid hierarchy references, invalid names, and link
IDs that do not match their members fail closed.

Portable name uniqueness uses the server's case-fold rules. The existing local
folder UI may apply stricter normalization; an unrepresentable local collision
becomes a review item rather than an implicit merge.

## Enrollment and legacy adoption

The first manual sync for an eligible local-first server profile advances a
durable state machine:

1. Persist a device-local bootstrap identity before contacting the server.
2. Bootstrap or resume the complete server dataset.
3. Pull and apply the complete organization history before any local publish.
4. Present content-free adoption reviews for same-name or same-path objects
   whose identities differ.
5. Inventory adopted legacy organization in bounded, restartable phases.
6. Declare the group ready only when server state, local state, inventory, and
   reviews are all complete.

Bootstrap, pull, review, and inventory checkpoints live in the Notes database.
An interruption resumes from the last committed object rather than rebuilding
the inventory from a newer snapshot. `merge`, `rename_local`, and `keep_local`
are explicit adoption choices. `keep_local` remains unpublished for later
mutations as well as for the initial inventory.

Adoption review is available with Manual Sync in **Settings**. While a review
is open, or while the server is still initializing, Manual Sync reports a
blocked or conflict state and does not drain organization intents. Resolve the
review and run Manual Sync again to resume enrollment.

## Dependency behavior

Keyword links can target an enrolled note or conversation. Folder links target
an enrolled note. A relationship whose content dependency is absent is kept
local and reviewable; it is not published with a dangling reference. The
inventory checkpoint retains this result so a restart does not forget why the
relationship was skipped.

Incoming envelopes are applied in dependency order. Missing resources,
hierarchy cycles, case-fold collisions, and missing content dependencies are
reported as bounded conflicts instead of being guessed or partially applied.

## Local mutation and publication recovery

A Notes organization mutation and its immutable intent commit in one
ChaChaNotes transaction. The intent contains its domain, object identity,
operation, payload, routing metadata, source version, causal predecessor, and
optimistic base. A separate dispatcher copies the intent to the general
Sync-v2 outbox because the Notes database and SyncState database are separate
SQLite owners.

There is deliberately no claimed cross-database transaction. Recovery is
idempotent at each boundary:

- a crash before outbox copy leaves the Notes intent pending;
- a crash after copy reuses `intent_id` as `client_envelope_id` and does not
  enqueue a duplicate;
- a crash after a server acknowledgement replays the durable receipt and marks
  the Notes intent acknowledged;
- only an `applied` acknowledgement advances the portable owner head and
  unblocks its causal successor;
- `superseded` is terminal for that envelope but does not invent a server head
  or release a successor whose complete base is unknown.

Pending intents for one object publish in insertion order. A successor is held
until its predecessor has an accepted cursor, revision, and hash; the dispatcher
never publishes a partial optimistic base. Restore intent is recorded with the
owner mutation rather than inferred later.

## Folder deletion, restore, and suppression

Deleting a folder emits a tombstone only for the explicitly deleted folder.
Descendant folders and memberships remain active portable objects, although
the local tree hides them beneath the deleted ancestor. Restoring the ancestor
uses explicit restore intent and makes the dormant descendants and memberships
effective again without recreating them.

Effective folder membership is:

```text
(active manual membership UNION active source-managed membership)
MINUS portable suppressions
```

Removing one provenance does not tombstone the portable link while another
active provenance still makes it effective. A source-managed unlink emits a
link tombstone only when the effective union becomes empty. Portable
suppression is synchronized, but source-owner provenance remains local.

## Filesystem boundary

Portable Notes organization carries logical names, hierarchy, and membership
only. It never carries absolute or relative physical paths, file hashes,
watcher state, bindings, claims, recovery content, source-owner identifiers,
or filesystem authority. Lasting folder sync and Folder Files remain
device-private systems governed by ADR-059 and ADR-073.

## Operational checks

When Manual Sync does not advance, inspect its status in **Settings**:

- **initializing**: the server has not completed its bootstrap snapshot;
- **adoption review/conflict**: resolve the named content-free review;
- **dependency missing**: enroll or synchronize the referenced note or
  conversation before retrying;
- **failed**: retain the checkpoint and retry after the reported server or
  validation problem is fixed;
- **ready**: the complete six-domain group may publish and pull.

Do not repair these states by deleting checkpoints or rewriting object IDs.
Retry through Manual Sync so the client can resume its durable state. For
schema or integration verification, always use a disposable `HOME`, XDG
directories, config file, data directory, and database. A schema-bumping
checkout must never be launched against a real profile shared with an older
worktree.

## First link for Database Notes

The explicit service entry point accepts a selected Notes writer and resumes from the checkpoint in its product database. It fixes the initial server frontier to the accepted `notes.note` adapter v1 stream. A refused upload can have its own server sequence in the conflict list. The client verifies that refusal separately when reviewing a late same-ID collision. A blocked accepted mutation holds replay at the last safe cursor. [Server API companion test](../../Tests/Sync_Interop/test_notes_first_link_run_companion.py) · [Source ownership](../../backlog/decisions/377-production-sync-owner-transactions.md)

## Delete forever for enrolled Database Notes

Library → Notes → Recently deleted offers cross-device **Delete forever** for a Note with verified first-link ownership on a home advertising `features["notes.purge.v1"]` for that dataset. The single confirmation includes active copies and unsent edits. A lost connection after confirmation leaves a durable request for the next sync. A changed Note head, membership or retention statement needs a fresh review. Ordinary Trash and restore use the existing `notes.note` lifecycle.

The server's `notes_purge_device_proof_v1` compatibility flag lets a newly enrolling Chatbook register a public fingerprint. The secret stays in that installation's protected OS keyring outside the application backup. A device returning after deletion installs and acknowledges every outstanding barrier. A restored client enrolls a fresh device identity. Older devices without a registered proof require an upgrade and re-enrollment before a home can accept a cross-device deletion. The preview also checks that cleanup has verified ownership of the selected Note and its dependents. A refusal preserves the selection. [Deletion protocol client](../../tldw_chatbook/tldw_api/notes_purge.py) · [Device and owner reconciliation](../../tldw_chatbook/Sync_Interop/notes_purge_sync.py)

The home keeps a content-free deletion ledger outside its ordinary backups. A restored home must reconcile against that ledger before serving or accepting Notes. A missing or unverifiable ledger pauses Notes sync until an operator recovers it. A returning client applies the barriers before it exposes old content or publishes pending edits. The status distinguishes home acceptance, online and offline replica receipts, managed attachment cleanup, and backup retention.

Server TASK-15920, TASK-15931 and Chatbook TASK-1602.6 share the fixture corpus at companion commit `304fa674395895bf2796f62931169d6c36b11bf4`. In a server checkout containing that commit, run `git show 304fa67439:Docs/API/fixtures/notes-purge-v1.json`. The 52 cases and five HTTP examples cover confirmation, barriers, replica receipts and operator recovery. The companion storage implementation verifies an independently provisioned deletion ledger and detects when a restored home needs reconciliation. Client enforcement is implemented in TASK-1602.7. TASK-1602.8 tracks Notes-only Settings qualification. [Companion design](https://github.com/rmusser01/tldw_server/blob/304fa674395895bf2796f62931169d6c36b11bf4/Docs/Design/2026-12-01-notes-purge-v1.md) · [Shared conformance cases](https://github.com/rmusser01/tldw_server/blob/304fa674395895bf2796f62931169d6c36b11bf4/Docs/API/fixtures/notes-purge-v1.json)

The companion tests restore both ordinary home databases to their pre-deletion state, restore an older Chatbook database on a fresh replica and discard one successful commit reply. A mounted Library test confirms deletion using the runtime credential provider. It verifies that a linked Markdown file stays on disk and its file-sync binding is retired. After the last Trash row disappears, **Cross-device deletion status** in the Notes list opens the saved receipt. **Earlier deletion** and **Newer deletion** revisit individual receipts, including devices that still owe an acknowledgement. **Latest deletion** follows new decisions as they arrive. The saved receipt remains available offline, and the home supplies current device progress after reconnection. [Two-product tests](../../Tests/Sync_Interop/test_notes_delete_forever_companion.py) · [Restore and offline receipt tests](../../Tests/Sync_Interop/test_notes_purge_receipt_recovery.py)

## Contract references

- [ADR-105](../../backlog/decisions/105-portable-notes-organization-and-agent-lessons.md)
- [ADR-059](../../backlog/decisions/059-notes-folder-import-and-device-local-sync-ownership.md)
- [ADR-073](../../backlog/decisions/073-notes-sync-round-trip-and-interoperability-constraints.md)
- Client contract: `tldw_chatbook/Sync_Interop/notes_organization.py`
- Enrollment and dispatch: `tldw_chatbook/Sync_Interop/notes_organization_sync_service.py`
- Materialization: `tldw_chatbook/Notes/notes_organization_repository.py`
