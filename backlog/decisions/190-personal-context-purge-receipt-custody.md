# ADR-190: Separate purge-recovery receipt custody from deleted profile keys

Status: Accepted - requester approved on 2026-09-26; Stages 1 and 2 inline execution authorized
Date: 2026-09-26
Task: TASK-33000

## Context

[ADR-102](102-personal-context-profile-authority-sync-and-encryption.md) requires
encrypted Personal Context, a monotonic purge fence, and cleanup acknowledgments.
A receiving Chatbook device must authenticate a home-server barrier before
destruction, delete canonical and retained Sync content and their decrypting keys,
and acknowledge only after cleanup. These steps span SQLite owners and protected
secret storage; one atomic transaction cannot cover them all.

Interview drafts are a separate SQLite owner with independently protected session
keys. Profile-key deletion does not erase them. Likewise, canonical recovery and
rebaseline can replace keys after a database commit; a service-instance lock does
not serialize that custody with deletion. Startup and retained provider snapshots
need owner-wide admission, not just invalidation in one app instance.

A crash or lost ACK response after key deletion must not require recreating the
profile, retaining a content-decrypting key, or trusting an unauthenticated pending
destructive decision. The canonical profile bundle and dataset staging key cannot
serve as durable journal keys: retaining either could leave old ciphertext readable.

## Proposed Decision

Keep a narrowly scoped purge journal in the existing SyncState owner. Seal its
content-free receipt using independently generated material through a separately
addressed `ProfileKeyProtector`, under
`personal-context-purge-receipt-v1:<binding-sha256>`. The digest binds the resolved
canonical installation owner, server profile, authenticated principal, authority,
dataset, device, canonical profile and authenticated linked generation. The
local-removal generation counter is not that linked generation. This is
control-record custody, not a new profile or content-key hierarchy. No plaintext
key fallback or new dependency is allowed.

Keyring custody is reference-addressed. Passphrase custody must use a separate
private receipt file for each hashed reference, following the existing interview
protector-factory pattern. A different reference passed to the canonical
`PassphraseProfileKeyProtector` is NOT independent custody: that object always
addresses its one configured bundle file. Do not reuse that object or file for
receipts. Canonical keys and two independent receipt references must survive
deletion/restart tests in every order with the real passphrase backend. Existing
backend availability/private-path rules apply; failed custody blocks admission.

The sealed receipt contains only exact binding/identity metadata, generation,
delivered cursor, publication identity, canonical barrier digest, fixed ACK
parameters, cleanup phase, and bounded reason codes. Never retain profile bodies,
labels, outbox ciphertext, old profile keys, or old staging keys in this journal.
Associated data binds the journal version and exact binding. Use the existing
crypto primitives and canonical serialization rather than a new cipher format.

The journal also authenticates a content-free cleanup inventory: owner kind,
exact retained binding/session identifier, derived custody reference and deletion
confirmation. Commit the complete inventory under exclusive admission before any
owner loses its source rows or keys; until complete, destruction is forbidden.
Keep references for canonical, interview and all proven retained-binding keys
through recovery and terminal retention, never regenerate a missing target key.
Custodians validate reference derivation/ownership, not arbitrary journal paths.

Generate and durably protect receipt material only before the first journal
commit and before any destructive work. Recovery uses `load`, never
`load_or_create`. Missing/corrupt custody or an unauthenticatable existing journal
locks recovery and blocks ACK, profile creation, agent use, and writes; it does
not guess that cleanup completed. Discover pending AND terminal entries by local
installation DB path first, across all retained profiles/bindings before lazy or
standalone production bootstrap, without the selected server/account or network.
A caller-selected new/stale profile ID cannot hide an older fence; compare stored
profile identity to trusted canonical metadata. The durable registry
location is resolved before the app's SyncState fallback; an unavailable/missing
required registry is locked, not an empty in-memory proof of safety. Untrusted
index metadata can close admission, never authorize destruction. Authenticating
the sealed committed journal is mandatory at each destructive service boundary;
a caller-constructed receipt DTO or public SHA-256 digest is not authority.

Use a path-scoped lifecycle guard shared by instances and cooperating processes
through the existing portalocker dependency. Lock order is lifecycle admission,
then one owner's explicit `BEGIN IMMEDIATE` transaction; do not nest database
transactions or acquire the lifecycle guard from inside one. Hold shared custody
serialization through fence recheck and key activation/replacement/deletion,
including post-commit rebaseline and bootstrap recovery. No SQLite transaction
spans keyring or network I/O. Persist journal/fences before erasure; destination
fence reads and writes must be one explicit transaction, not merely a connection
context manager. Database guards prevent baseline Sync writers from inserting or
updating fenced profile content after cleanup.

Before each control journal/fence/phase transaction, set and check SQLite
`synchronous=FULL` outside a transaction; include canonical fence/destruction
commits. SyncState's current WAL/NORMAL policy is insufficient for this
irreversible boundary. A failed durability setting or commit blocks destruction
or phase advancement. Durable recovery must precede irreversible key deletion.

SQLite FULL does not make passphrase secret files durable. Publish bundles with
the existing checked private atomic-write primitive: file fsync, rename and
pinned-parent fsync. Check directory publication as well if newly created. After
unlinking canonical/draft content-key files, synchronize the verified parent
before confirming deletion or advancing keys_removed/ACK; a missing-file retry
still synchronizes it. Extend private unlink with opt-in parent synchronization
without changing unrelated callers. Unsupported/unverified durability or fsync
failure blocks receipt admission/destruction or leaves cleanup pending, never
silently downgrades to the current unlink-only behavior.

Retain control-only material with the terminal content-free fence after ACK. It
cannot decrypt canonical content or dataset staging artifacts. Its eventual
retirement must coincide with an explicitly designed retirement of that fence;
this receive-only milestone does not introduce profile recreation or ledger
expiry. Destroy all old content-decrypting keys before ACK. Preserve unrelated
account credentials and the shared device wrapping key.

Clean independent interview rows, cleanup-pending sessions, in-memory drafts and
session keys through their owner before ACK. New drafts bind installation/profile
and generation. Existing rows have no profile metadata; only authoritative
provenance may assign ownership. An ambiguous legacy draft blocks ACK for explicit
resolution, rather than being silently excluded or deleting another profile's
draft. All draft savers/readers and custody writers obey the same lifecycle fence.

Provider dispatch uses a captured owner/generation reference and a fresh
cross-process read lease at each actual root/retry/child/Console request, retained
through request/stream completion and transport closure on cancellation. Purge's
exclusive mutation guard drains already-admitted leases before journal/fence
admission and cleanup; a bounded acquisition timeout stays retry-required with no
ACK. Acquisition must not block the event loop. No exclusive mutation guard or
SQLite transaction is held over network awaits. Cached text alone cannot bypass
the lease, and already-sent provider context cannot be recalled.
The same admission contract covers adaptive interviews, whose synchronous
configured-model provider sends captured turns/records directly. Its request
carries owner/generation and uses a synchronous read lease in the existing
worker. Save/load fences do not protect egress. Release leases before tool work,
nested requests or profile mutations; no shared-to-exclusive lock upgrade.

## Alternatives Considered

- Retain the old dataset key: rejected because residual Sync ciphertext/WAL could
  remain readable, defeating the cleanup boundary.
- Trust plaintext pending receipts after content-key deletion: rejected because
  tampering could redirect cleanup or ACK, or falsely report completion.
- Sign receipts with the device wrapping RSA key: rejected for this milestone
  because it expands an unrelated unwrap-only service contract and couples
  recovery to shared device-key replacement.
- Add a new journal database or generic transaction coordinator: rejected because
  the existing SyncState transaction owner and idempotent owner cleanup suffice.
- Reuse the canonical passphrase protector with a new reference: rejected because
  references change authenticated data, not its single bundle-file address.
- Rely on a schema bump or per-service lock: rejected because baseline SyncState
  accepts newer versions and independent custody writers can run after cleanup.

## Consequences and Limits

Recovery is a monotonic, idempotent saga rather than a cross-database transaction.
No ACK is emitted until each content owner and key custodian confirms cleanup.
An ACK lost in transit is retried with the original delivered cursor and stable
idempotency identity, without needing to fetch or decrypt another barrier.

Local journal authentication detects tampering and accidental inconsistency; it
does not defeat an attacker who can roll back every database and protected secret
to a coherent historical snapshot. No Python-memory zeroization, erasure of
external backups, or recall of already-sent provider context is promised.
FULL ordering assumes the storage system honors synchronization; process/fault
injection evidence is not a claim of physical power-cut testing.

Post-journal Removed/Locked recovery needs no old content/integrity keys. Removal
BEFORE journal admission may have deleted the only barrier-integrity key. That
case remains attention-required, without ACK or automatic bootstrap/new-key
substitution. This milestone does not solve credential reauthorization. HTTP
authentication alone cannot replace the required barrier HMAC validation.

Migrations are forward-only. New code rejects unknown schemas, but changing its
check cannot change older binaries. Test database-level Sync guards using actual
baseline reopening and already-open owners. Rollout requires stopping/upgrading
old processes: their cached keys, in-memory content and unfenced provider sends
cannot be retroactively controlled by the new code or a schema version.

Normal Personal Context sync remains v0. Checking server deletion is an explicit
Settings action; startup may replay local fences but must not create new network
traffic. Delete-everywhere initiation remains outside this milestone.

## Validation and Rollout

Before runtime edits, the requester reviews this decision together with the
[implementation plan](../../Docs/superpowers/plans/2026-09-26-personal-context-purge-recovery.md).
Tests must cover corrupt/missing receipt custody, crashes at each owner/key
boundary, fabricated/uncommitted receipts, separate-connection fence races,
delayed key replacements, offline/direct bootstrap, draft session keys, duplicate
barriers, lost ACKs, retained provider blocks, canaries and unrelated-data
isolation. Raw purge validation must precede permissive model coercion, and its
pagination must accept the actual server fallback's unchanged/null next cursor
without changing ordinary Sync validation.
Include adaptive-interview held sends, passphrase file/directory synchronization
failure, and restart after another retained binding loses its source references.
Held-worker schedules must respect locks: pause before admission to prove stale
work is rejected after purge; pause inside admission to prove purge waits, then
release the worker before awaiting successful cleanup.

Actual authenticated HTTP interoperability against server revision `d47a545c4b`
is a required rollout gate. An unavailable-peer skip leaves it outstanding,
not satisfied. The server revision is local/unpushed; ordinary sync remains v0.
Requester accepted this corrected ADR and plan on 2026-09-26 and authorized
Stage 1 inline execution, then authorized Stage 2 by requesting continuation.
Recovery/rollout stages 3 and 4 remain unstarted;
acceptance is not evidence that runtime privacy guarantees have been implemented.
