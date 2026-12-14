# ADR-401 — Converge native sync database histories

Accepted for the Chatbook and tldw_server integration branches on December 10, 2026. Renumbered from ADR-376 on 2026-12-14 to resolve collision with 376-writing-destination-and-two-mode-harness.md (2026-12-04).

## Context

The December 2 Notes, Chat and Media checkpoints and the December 10 development branches assigned different structures to the same database versions. A populated dev Chatbook database opened under the checkpoint advanced to 97 with missing tables. Dev opened a checkpoint 92 without its Console preferences. On the server, the native histories diverge at SQLite 87 and PostgreSQL 93. A numeric upgrade alone can serve incomplete data. [Observed cross-open and restore results](../docs/lessons-testing-evidence.md#two-installed-databases-carried-version-92-and-needed-different-migrations-task-45782-2026-12-10)

## Decision

Preserve the original histories and the Reading List branches. A combined release has a new version greater than both parents. Chatbook uses 98, server SQLite uses 92, and server PostgreSQL uses 98. The installed migration checks the version and the actual historical schema before changing it. For Chatbook native open and detached restore, the installed catalog determines the sequence of migration files. Recognize the existing supported SQLite construction variants, including the shared Subscriptions database. On PostgreSQL, validate the history with the database owner during migration and keep the serving role's existing permission limits.

Apply only the missing history. Use one transaction for the convergence, validate the result and publish the new version in that transaction. An unrecognized or mixed catalog fails closed. A retry after failure starts from the original version and data. A repeated open checks the supported current schema. User rows, receipt identities, scope, settings and child relationships keep their meaning. An external permanent-deletion ledger remains the authority for restoring enrolled Notes.

Keep the ordinary product readers, Settings confirmations and durable receipts from both branches. General enrollment reserves the canonical personal home with zero content domains. The home binds each subsequent product selection to the enrolled installation and its dataset. Enabling Reading List alone grants only bookmark exchange. The operator may provision the independent deletion ledger before the first Notes selection. Verify Notes, Chat and Media through their own enrolled product paths.

An existing home keeps the behavior of its original enrollment. For a new enrollment Chatbook negotiates the neutral reservation, including the earlier bookmark-only reservation on homes that advertise it. When neither is available, Settings requests a home upgrade before registering the device.

## Alternatives and evidence

Renumbering an old migration changes the meaning of a database already held by a user. Blindly replaying all SQL can replace valid triggers or cascade deletes. Rebuilding from an export cannot recover pending operations or established replica identities. Populated native opens, detached restores, interrupted upgrades and ordinary paired exchanges qualify this migration. [Migration file ownership](208-migration-sql-files-are-the-executed-source.md) · [Restore ownership](126-complete-local-backup-and-recovery.md) · [Integration plan](../../Docs/superpowers/plans/2026-12-10-sync-history-integration.md)
