# Editable personal collections in Chatbook and tldw_server

```text
ADR required: yes
ADR path: backlog/decisions/380-editable-personal-collections-and-reviewed-import.md
Reason: a separately enrolled data owner, durable import and cross-product editing need stable identities, version checks and an explicit recovery policy.
```

1. Add a native editable collection owner to the Chatbook Collections database with a versioned migration and detached-restore coverage. Commit accepted remote changes, retry receipts and import witnesses with the product rows. Leave v1 recovery data intact. Preview and confirm imports, including unknown targets and archived parents.
2. Add an authenticated personal collection resource on the home using the existing Collections database on SQLite and PostgreSQL. Expose ordinary CRUD, reversible archive/restore, and separately selected device readiness, scan and conditional writes. Product edits and exchange share the native object and revision.
3. Expose editing and reviewed import in Chatbook Library and editing in the server web client. Add the device selection, sync and conflict review in Settings. Keep Reading List and Media ingest enrollments independent.
4. Test edits and member reordering from both products, offline restart, concurrent edits, duplicate names, reviewed import and original legacy export. Exercise mounted controls, the authenticated server and both storage backends. Update the portable-content inventory with the achieved scope.

## Contract

Use `personal_collections_v1` with `/api/v1/sync/personal-collections/{readiness,enable,scan}` and `PUT /api/v1/sync/personal-collections/items/{id}`. Use the Reading List scope, item, head, mutation and page envelopes. The product selection is independent and pins the personal home, account, dataset, installation and Collections owner epoch. An accepted replay returns its original result. The local apply compares observed revisions before changing a native record.

The ordinary authenticated resource is `/api/v1/personal-collections`. Its collection envelope is `{id,revision,record}`. `POST` creates from `{record}`, `GET /{id}` opens it, and `PUT /{id}` replaces it using `{expected_revision,record}`. `GET` lists `{items,total}` with `limit` and `offset`. Per-collection records contain exactly `v`, `name`, `description`, `created_at`, `archived`, `members`. Each member contains exactly `id`, `source_type`, `title`, `created_at`, `target`. A target is null or `{domain,object}` with domain `notes.note`, `media.item`, `chat.conversation` or `reading.bookmark`. Object IDs are portable identifiers in the selected scope. A null reference retains its label and position. Unknown types stay inert. Members appear once each in array order. The explicit transfer ceiling is 10,000 members and 8 MiB of canonical UTF-8 JSON per collection. An unrepresentable legacy collection remains available in recovery.

The web editor supplies an optional `creation_id` when creating a draft so a retry can recover its original response. A client advances list offsets by the number of returned entries because the product reader also bounds each page by bytes.

## Qualification

The native and paired suites cover populated libraries, same-name collections, a first-link UUID collision, saved and lost replies, stale review decisions, legacy target admission and backup recovery. The mounted Chatbook controls exercise both enrollment and review. A live web editor opened and changed a Chatbook-authored collection and created another collection with a member. Both arrived in Chatbook. [Paired scenarios](../../../Tests/Sync_Interop/test_personal_collections_live.py) · [Detached restore](../../../Tests/Backup_Recovery/test_personal_collection_restore.py) · [User guide](../../Development/Personal-collections-sync.md)

In the final browser run, the home committed the new collection before its response was dropped. The browser retried with the same creation UUID. Chatbook received one collection, then verified the other collection's history before installing its browser edit. The SQLite restore scenario also covered a home that received two new edits after rollback. Its revision number exceeded the device's, but the two histories diverged and Settings kept the device's surviving text for review.
