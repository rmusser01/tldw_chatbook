# Reading List sync between Chatbook and tldw_server

## Using bookmark sync

With your home server active and personal Manual Sync enrolled in the Default workspace, open **Settings → Overview → Reading List bookmarks…**. Confirm **Enable Reading List bookmarks**. Open the control again and confirm **Sync Reading List bookmarks** to exchange new bookmarks and edits. Run it again after making changes or reconnecting an offline device.

The local collection is Chatbook’s **Library → Collections** with the local source selected. On the home, use the ordinary Reading List reader or `/api/v1/reading/items`. Selecting the server source in Library opens the home reader. A successful send or receive is committed to the corresponding product database and is visible on reopening the reader. The result reports sent, received and held bookmarks, plus counts of content that stays with its existing owner.

## Bookmark contract v1

The server advertises `reading_bookmarks_v1` for a server-trusted personal home. Each Chatbook device needs its own product selection. Enrollment pins the authenticated account, configured home, registered device, personal dataset, Collections owner epoch and local library. A changed binding pauses the exchange. General Manual Sync enrollment alone grants no bookmark transfer.

A portable object has a UUID and an opaque home revision called a head. Chatbook maps it to an authority-scoped capture ID. The home maps it to an owner-scoped `content_items` row of origin `reading`. The home retains its scan key across edits and retires the mapping when the row is removed. A reused numeric row ID represents a new object. Independent URL or identity collisions require review. A shared title creates no association.

A scan item has this form. A conditional write supplies the same complete record, the previously observed head (null on first creation) and a persistent mutation UUID.

```json
{
  "id": "a169ec92-89e7-4e34-8475-d679ff50ba80",
  "head": "sample-home-head",
  "record": {
    "url": "https://example.org/article?edition=1",
    "canonical_url": "https://example.org/article",
    "title": "Coastal survey",
    "summary": null,
    "note": "Check the second figure.\n\nKeep both references.",
    "status": "reading",
    "favorite": true,
    "tags": ["Maps", "Travel"],
    "published_at": null,
    "read_at": null,
    "created_at": "2026-12-10T09:00:00Z"
  }
}
```

| Bookmark fields | Meaning in both native libraries |
| --- | --- |
| `url`, `canonical_url` | Submitted HTTP(S) URL and native canonical URL. Receiving a bookmark never schedules a fetch. An unrepresentable canonical URL is held. |
| `title`, `summary`, `note` | Preserve nullable UTF-8 text, empty strings, line endings and whitespace. The note is the bookmark’s own annotation. |
| `status`, `favorite` | Saved, reading, read or archived, and a boolean favorite. Archiving is a reversible status edit. |
| `tags` | A set with exact display spelling. Sort by Unicode case fold. Hold an incoming spelling that would rename an existing tag shared with other items. |
| `created_at`, `published_at`, `read_at` | Preserve the supplied ISO timestamp text. Creation time is required. Each owner retains its own update clock. |

On first link, Chatbook scans local capture IDs, pushes frozen writes and scans the home in bounded pages. Later runs use the same scans. A lost response replays the same mutation. The home commits the native write with its receipt. Chatbook commits the native result and received head together. Edits after staging remain eligible for the next run. An independent edit, a conflicting first link, or an unavailable native representation holds that bookmark. Other bookmarks can proceed.

A retired home item has `record: null`. Its identity cannot be recreated by an enrolled device. A local or home hard deletion does not erase the other copy. Cross-device permanent deletion for Reading List needs its own explicit confirmation and recovery ledger. The Notes permanent-deletion decision applies to Notes.

## Richer Collections contract

The following records specify the next interoperable projection. The v1 bookmark endpoint accepts only the eleven bookmark fields above. Children carry a stable identity, their own revision, and a parent or target reference in the same personal dataset. Pushing or receiving a bookmark preserves richer fields already in that product. Chatbook reports local counts for highlights, linked Notes, saved searches, explicitly kept offline copies, Media associations, captures with readable content, legacy collections and memberships. The home reports unrepresentable bookmark rows, saved searches, highlights and note links visible to the scan.

| Content | Required behavior before enabling transfer |
| --- | --- |
| Highlights and annotations | Preserve quote, nullable note, color where available, anchor strategy, offsets and detached/stale state. Keep an unsupported native anchor for review. A mismatch against changed text keeps the quote detached. |
| Saved searches | Version the query language. Preserve name, string query, domain, status, favorite, tags, sorting and any additional predicates or ordering. Hold the definition intact if a peer cannot represent any clause. |
| Linked Notes | Preserve the relationship’s own identity and creation time. Resolve the target through the same dataset’s `notes.note` mapping. Keep a missing target pending, including across a restart. Never create an empty Note or resolve by title. |
| Media provenance | Bind the source to a mapped Media object and authority. Local numeric IDs and filesystem paths are scoped to their owners. A missing Media dependency stays pending. |
| Kept offline copies | Sync only a copy the user explicitly kept. Preserve its own identity, parent, media type, byte length and SHA-256. Stage bytes, verify size and digest, then install through the destination’s private offline store with its quota and lease. Display a pending descriptor until verification finishes. |
| Readable content | Extraction text, byline, HTML, provenance and server archive processing state remain with their originating store in v1. Future explicitly shared snapshots must be durable inert data. A bookmark URL does not authorize a new fetch, script execution or file lookup. |

Illustrative versioned child records below use aliases for object IDs. On the wire, references use mapped portable identities. The payload for the offline example is the three UTF-8 bytes `abc`.

```json
[
  {"v":1,"kind":"highlight","id":"h1","bookmark":"b1","quote":"coastal","note":null,"color":"yellow","anchor":{"strategy":"exact_offset","start":12,"end":19},"state":"detached"},
  {"v":1,"kind":"saved_search","id":"s1","name":"Unread maps","query":{"v":1,"text":"","status":"saved","favorite":true,"tags":["Maps"],"domain":"example.org","sort":"created_desc"}},
  {"v":1,"kind":"note_link","id":"l1","bookmark":"b1","target":{"domain":"notes.note","object":"n1"},"created_at":"2026-12-10T09:00:00Z"},
  {"v":1,"kind":"media_source","id":"m1","bookmark":"b1","target":{"domain":"media.item","object":"m2"}},
  {"v":1,"kind":"kept_copy","id":"f1","bookmark":"b1","media_type":"text/plain","size":3,"digest":"sha256:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"}
]
```

## Legacy named collections

Chatbook’s **Library → Collections → Legacy Collections data → Export complete JSON** produces `tldw-chatbook-legacy-collections`, version 1. One read transaction exports all parent and membership rows. Parents preserve ID, name, description and creation/update/deletion dates. Members preserve ID, parent ID, source type and ID, title and creation time. The archive orders parents by ID and children by parent and membership ID. The reader can reconstruct its display order from creation time and membership ID. The native schema has no editable position field.

The qualification fixture includes a soft-deleted collection, absent Media and Note targets, and an unknown source type. Keep those rows and their stored order recoverable. Importing an archive as bookmarks would discard the container identity and relationships. [Native archive fixture](../../Tests/Sync_Interop/fixtures/legacy_collections_export_v1.json)

## Verification and remaining delivery

The paired suite launches a disposable authenticated home over loopback and opens separate, file-backed Chatbook libraries. Set `TLDW_SYNC_SERVER_ROOT` and `TLDW_SYNC_SERVER_PYTHON` to the matching server checkout and interpreter, then run `python -m pytest Tests/Sync_Interop/test_reading_live_interop.py`. Its legacy export check can also run without a server. [Paired test](../../Tests/Sync_Interop/test_reading_live_interop.py)

Continue the rich-record implementation in Chatbook TASK-45613 and tldw_server TASK-16152. [Chatbook delivery checklist](../../backlog/tasks/task-45613%20-%20Sync-Reading-List-annotations-links-and-kept-copies.md)

The December 2 Notes, Chat and Media checkpoints are Chatbook `d94529278c` and server `91d086fceb`. To ship that work alongside Reading List on current dev, qualify both populated database histories and their detached backup restores. Chatbook’s ChaChaNotes versions 91–92 overlap. The two server histories also assign different schemas to SQLite versions 87–89 and PostgreSQL versions 93–95. Select migrations by the installed schema as well as the version. Test native open, staged restore and rollback against both histories, and verify that mixed catalogs are rejected before any writes.

On real SQLite fixtures, the December 2 Chatbook constructor advanced a dev database to version 97 while leaving `note_sync_replica_receipts` and `notes.conversation_id` absent. Conversely, dev accepted a checkpoint version 92 without its expected `console_tool_override_preferences` table. Detached restore refused the opposite history. On the server, dev accepted the checkpoint version 89 despite missing native structures, and the checkpoint rejected dev’s version 89 because its Notes first-create receipt schema was absent. The PostgreSQL overlap was identified in the migration declarations. These cases are distinct from the SQLite and PostgreSQL bookmark exchange tests.
