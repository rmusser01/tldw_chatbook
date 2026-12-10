# ADR-378 — Native Chat attachments and managed Library Media originals

Date: 2026-12-02

## Decision

An enrolled personal library can explicitly include files in Chat sync and independently enable Media originals in Settings. A previously selected text Chat library retains its selection until the user includes its files. Qualification requires reading the bytes back through the normal product owner on each side, including from an offline Chatbook after reopening its database.

An attachment-bearing `chat.message` uses adapter version 2. Its ordered descriptors identify the message's individual attachments and carry the display name, MIME type, byte length and SHA-256 digest. Existing plain messages keep their v1 representation. The Console keeps images and explicitly attached files with the saved message. Choosing to insert a document's text keeps the existing text-only behavior. Historical extracted text cannot identify a deleted original. Older peers hold unsupported attachments so they can be recovered later.

The Library Media owner binds a stable product record to an original acquired by a native file import or received from the enrolled home. Both products keep the original in their managed storage. Filenames are display metadata. A stored path, URL, extracted text, thumbnail or checksum alone cannot establish custody. A legacy external item without a managed file is reported as incomplete. Machine-local storage locations never travel on the wire. User-authored derivatives keep their own ownership and conflict rules.

The home admits uploads under the selected dataset, device, domain and parent. Both owners verify byte length and SHA-256 before publishing a reference or advancing applied progress. The M2 transport transfers bounded chunks, resumes verified progress and checks the complete digest. Identical content may share physical storage while each parent retains its own filename, order, MIME type and lifecycle. Removing a reference preserves every other live reference. Source changes interrupt the transfer before publication. Existing identity collisions and concurrent divergent replacements require review under ADR-377.

## Alternatives

Embedding file bytes in the existing text or Media metadata envelopes would force large uploads into ordinary record retries. Reopening an arbitrary saved source path would let an imported catalog entry select a file on the receiving machine. The existing upload service and the two native owners can exchange verified bytes without either behavior.

[Owner transactions and first link](377-production-sync-owner-transactions.md) · [Delivery and verification plan](../../Docs/superpowers/plans/2026-12-01-production-sync-ownership.md)
