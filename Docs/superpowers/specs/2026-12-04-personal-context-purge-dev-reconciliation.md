# Personal Context Purge on Current Dev

Status: Proposed for the combined storage and restore contract.
Task: TASK-33000.45.

ADR required: yes, for reconciliation of purge proof with installation
replacement and canonical key-account migration.
ADR path: `backlog/decisions/373-personal-context-purge-proof-across-storage-upgrades.md`.
ADR-102, ADR-126, ADR-190 and the approved 2026-11-10 backup key-custody
design govern the existing behavior.

## Stage 1. Establish the integration inputs

Chatbook dev is `c76059880306c0ef9fc755837405984f8267b7da`. The qualified
receive branch is `9133c3a00b`. The isolated merge started with 36 conflicts.
Server dev is `5fa43123456383e31e949d80b95891f5fa9b0a39`. Keep confirmed
server deletion and add the owner-approved, linked-device signed purge path
recorded on server TASK-13164 and ADR-121. Ordinary Sync traffic does not
authorize history erasure.

## Stage 2. Reconcile canonical and restore ownership

- Allocate a canonical schema version above both branches. Distinguish the
  two version-9 inputs by their verified catalogs. Current dev has
  `profile_meta.key_account`. The purge branch has a canonical fence and
  triggers. Its version 10 additionally has authenticated canonical custody.
  Reject unknown or ambiguous shapes. Preserve and validate the fence and
  custody for each supported forward migration.
- Start ordinary key operations from dev's authenticated named-account
  selection and set-if-absent creation. Hold purge admission across the
  identity check, key action and publication. Keep protected-store I/O
  outside SQLite transactions. A purge inventory must prove the exact
  loaded account and protector. Unknown or unsupported custody blocks
  erasure and ACK.
- Protect the fixed Sync registry from Backup & Restore replacement and
  rollback. Validate under the same installation exclusion used for purge.
  The initial continuation can refuse replacement of an owner that holds
  purge proof until the recovery owner can preserve and validate that proof
  in both directions. Keep an ordinary pre-purge restore available.
- Reconcile the exact catalog allowlists, restore validation, lifecycle
  registration, native dispatch, and Settings callers with these owner
  rules. Keep unrelated Notes and Chat behavior in the focused regressions.

## Stage 3. Verify both peers

Exercise real schema-8, both schema-9 and purge schema-10 inputs, a forged
key-account pointer, failed key deletion, and interrupted replacement and
rollback. A pending or completed fence must survive a same-installation
restore attempt. Rerun the retained-content and process-restart tests. Run
authenticated HTTP against a clean candidate descended from the pinned
server dev. Assert exact barrier identity, archived delivery, cleanup before
ACK, and stable retry after an acknowledged response is lost.

## Local verification

- The retained-content canary and process-restart module passed all eight cases.
- Current-dev schema, startup, and restore tests exercised authenticated key
  addresses, recovery of older writers, and refusal to overwrite a purge fence
  present only in SQLite WAL.
- The authenticated HTTP candidate used server commit
  `8bde8234d3720bb9d011217c185a8dd6a1b7f30f`. It requires a device signature on
  the exact barrier ACK before signed history retention can complete. The three
  real-peer cases cover active and archived delivery plus a lost ACK response.

This merge does not provision or repair an existing installation's missing purge
registry. An unproven key address, native keyring erasure without qualified
proof, or a restore that would overwrite a committed fence must fail closed.
