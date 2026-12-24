# TASK-1602.27 — Seven-family recovery

ADR required: no
ADR path: N/A
Reason: Qualify existing policies from ADRs 378–382, 387–388, 392–398 and 414. Reassess if implementation needs a new contract.

1. Exercise the seven approved automatic families on two isolated installations with a real authenticated home. Check native records and the supported deletion or archive cycle, including simultaneous operations, Undo and competing changes.
2. Snapshot the disposable server with its process stopped. Preserve the independent Notes ledger and credentials outside that snapshot. Restore at the original URL after further changes, including confirmed permanent deletion, and check each device for regressions or explicit review.
3. Return the home to its current snapshot and verify bidirectional exchanges. Add targeted regressions for any exposed defects. Document evidence, operator requirements and limits.

## Regression plan

The paired run reproduced three defects within the existing contracts. Retain the owner transaction and receipt guarantees in [ADR-414](../../../backlog/decisions/414-production-sync-owner-transactions.md). Verify keyworded prompt Trash and Media rename on the server. For a Chat conversation first received without a creation time, use the accepted event time common to both replicas. Check that an explicit creation time still takes precedence and that a successor cannot change it. This is a projection bug fix with no schema, conflict rule or wire change.

## Scope and checks

[Run the four scenarios](../../Development/Sync-portable-content.md#seven-family-conflicts-and-cold-recovery) on an isolated SQLite home. Two file-backed Chatbook installations in one test process register distinct devices against one personal dataset. The tests enroll through the existing Settings helpers, call the seven production polling methods directly and verify the same grants at exit. All original records come from native server APIs. One extra poll lets each device observe a publication made after its own scan.

| Owner | Competing edit | Deletion and recovery |
| --- | --- | --- |
| Database Notes | Body | Trash and restore by version. A separate confirmed permanent deletion must survive rollback and reach the offline peer. |
| Chat | Conversation title | Concurrent conversation deletions. Undo a message deletion before publication, then publish a separate finalized deletion. Compare attachment bytes. |
| Media | Title | Move the original to Trash and restore it. Check stable server ID and file bytes. |
| Reading List | Bookmark title | Archive and return to saved. |
| Personal collections | Description | Archive and restore. |
| Prompt Library | Recipe details | Trash and restore a recipe with keywords. |
| Research | Workspace description | Archive and restore an owned workspace. |

The duplicate deletion test prepares the same seven operations on both devices before releasing their polls together. It checks visible state again after replay. Matching visible state can still require review of duplicate writes. The competing-edit test delays one device's deletes until the home has accepted the other device's edits. Neither device may silently lose its own changes.

For disaster recovery the fixture stops the server, snapshots its disposable data directory, then restarts it at the same URL. The separately provisioned Notes ledger and binding stay outside both snapshots. The test deliberately goes back to the earlier snapshot after the first device edits all seven records and confirms a permanent deletion while the second device is offline. Recovery uses the current snapshot retained by the operator. The test does not authorize automatic replacement of missing home history.

## Defects reproduced

- Server TASK-12464.15.1. Deleting a keyworded recipe raised a uniqueness error in the prompt change trigger. Separate insert and update statements keep the existing receipt transaction and avoid SQLite's forced abort inside an UPSERT update. The regression checks retry, stable identity and restored keywords.
- Server TASK-12464.17. Renaming an existing Media original passed obsolete arguments to the native index update. The regression checks the search terms, transcript, identity, and original bytes.
- Chatbook TASK-1602.27. The native server omitted creation time on the initial Chat envelope. The two devices used their respective local insertion times, 616 ms apart, and the receiver held a valid title change. First projection now prefers the explicit time and falls back to the shared server timestamp or receipt time. Existing conflicting timestamps still require review. No prior records are rewritten.

## Evidence on December 12, 2026

**Final combined run** — All four scenarios passed in 1,025.22 seconds (17 minutes 5 seconds) with no descriptor warning.

The paired server fixes are in local commits `be495f1e9c` and `580c5c6312` on the integration branch. The first successful rollback run took 233.70 seconds and the other three scenarios passed together in 482.96 seconds. The server returned 404 for the purged Note immediately after confirmation, after rollback and after recovery. It acknowledged both replicas following rollback. The combined repeat also checked each device ID in the server receipt for `owner_applied`. Both installations retained their newer content across all seven families. Prompt, collection and workspace reviews reported `restored_home` and cleared when the operator restored current history. The reverse edit from the second installation then reached the server and first installation.

The earlier duplicate-delete replay retained local Chat and Research review entries even with identical visible deletion or archive states. The offline conflict test checks the Notes conflict result, Chat and Media review messages and both copies in the four other review lists. It does not automatically decide which copy the user wants.

The first combined session triggered the test descriptor sentinel. Worker SQLite handles outlived the main thread's connection close. The fixture now closes idle Notes and Media handles after both installations shut down and requests the repository's Textual cleanup. Sampling the pytest process after the first scenario showed 137 descriptors before that change and 30 after. A repeat stopped during Quick Notes enrollment with `storage_admission_unavailable` under concurrent load. The cause of that transient refusal was not established. The subsequent run used a single pytest process with the same admission checks.

Focused checks passed for 102 Chatbook tests across the automatic controls and owners, 75 Chat replica, attachment and outbox tests, an additional invalid-time rollback regression and 11 SQLite server tests. Repository preflight, whitespace, Ruff lint and formatting of changed regions passed. Bandit found no new issues. The launcher has two existing low-severity warnings for fixed Git subprocess calls. Pytest assertions were excluded from test scans.

These tests use a disposable loopback home, two logical devices on one machine, and SQLite. They do not cover PostgreSQL, physical devices, a missing external ledger, all possible content subtypes or automatic reconstruction of lost server data. They do not restore Chat messages after the Undo window expires.
