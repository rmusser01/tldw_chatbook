# ADR-435 Rollback is selected when it starts, not when its credentials are planned

Accepted 2026-12-25 for TASK-49005. Extends ADR-126.

## Context

A rollback of an interrupted Replace gives a saved password a new keyring entry
when the old entry has changed. It journals `rollback_credentials_planned` first and
writes the keyring second, so a crash never leaves an entry that no record names.

That plan row also ruled out Finish. With a keyring that can be read but not
written, the rollback stopped after its plan and Finish was refused with
`rollback_direction_selected`. The user had no way out until the keyring could be
written again, although no file had been moved back.

## Decision

`rollback_started` alone selects the rollback. It is journalled after every
planned credential has been written and read back, and before the first file moves
back. Until then the recovery screen, `recover_replacement` and the journal all
keep Finish open, whether or not part of the credentials was written. The journal
refuses `rollback_started` while a planned credential has no receipt.

- The plan is still journalled and flushed before the first keyring write.
- `rollback_credentials_planned` and `rollback_credential_applied` rows stay in the
  journal. A forward row is validated as if they were not there, so Finish continues
  exactly where publication stopped.
- A later rollback of the same operation, also the automatic one when Finish fails
  its last check, reuses the recorded plan and its entry names.
- Finish deletes no keyring entry. An entry that the abandoned rollback wrote
  stays, named by its plan row. Rollback already treats the entries that the restore
  itself created in the same way (`retained_credential_scopes`).

## Alternatives

- **Prove the keyring is writable before journalling.** Only a write proves that. A
  crash after it would leave an entry that no record names, unless the test write
  got its own journal row. The keyring can also lock between the test and the real
  write, so the dead end would remain.
- **Keep Finish open only while no value has been written.** This misses two
  passwords of which the second is refused, and a server password whose value is
  stored before its index is refused. The screen would also have to read the
  keyring to know what to offer.
- **Journal a withdrawal after a failed write.** This adds an event that every reader
  must know, and does nothing for a process that dies before it can write that row.

## Consequences

- Finish can leave an unused, recorded entry with a previous password, and the
  private copy that rollback prepared (`credential-candidate-*` beside the kept
  original). Nothing removes either of them.
- When a saved password that no plan covers yet changes after `rollback_started`, the
  rollback needs another plan and a writable keyring. Files may have moved back by
  then, so Finish stays closed. A password that already has its new entry can change
  again without effect.
- When the restore stopped before its own new entries were written, Finish needs a
  writable keyring too, and refuses an old entry that has changed since. With a
  keyring that cannot be written, both ways then stay closed. No file has been
  replaced at that point, and rollback works once the keyring can be written.
- An older version refuses a journal in which forward rows follow a credential plan
  (`journal_transition_invalid`). Such a journal exists only after Finish was chosen
  behind a stopped rollback, also when that Finish failed and rolled back.
  - While the operation is pending, the older version offers no recovery action, and
    its recovery screen lists no recovery copies.
  - After it has ended, the older version does not start with that profile at all. It
    reads the journal for the installation identity when it loads its configuration.
  - Nothing is changed, and this version still opens the profile. The guide warns
    about it. Any design that journals the plan before the write and then goes
    forward in the same journal has this effect.
