# TASK-1602.26 — Multi-device sync stress tests

ADR required: no
ADR path: N/A
Reason: Exercise the existing owner and resume policies in ADRs 378, 381, 392, 396, 398 and 414 without changing contracts. Reassess before changing any boundary.

1. Use isolated Chatbook installations enrolled with distinct device IDs on one authenticated test home. Race conditional writes, check both conflicting values, review explicitly and verify independent edits.
2. Break upload and download after verified chunks and reopen offline. Confirm no partial publication. Reconnect and check actual transfer offsets, stable identities and byte digests.
3. Populate beyond the 50-item Media page with multi-megabyte originals and smaller files, then verify both directions and replay from native readers. Reproduce and repair any product failures. Record workload, checks and limitations.

## Workload

The [reproduction command](../../Development/Sync-portable-content.md#multi-device-stress-tests) uses a separate disposable tldw_server for each scenario. Both use revision `6150f4bc86`, single-user authentication, managed storage, real HTTP on loopback and the native SQLite owners. The two Chatbook installations in a scenario share a test process, with separate product databases, profile repositories and device registrations. On POSIX the harness uses the app's shared private SQLite validation helper.

### Concurrent edits

Both devices read a recipe created through the server API. A barrier at HTTP dispatch releases conditional updates to the same recipe from the same revision. Check for one successful write and one conflict. Both native editors must retain their own text. Verify both versions in the losing device's review, explicitly choose the home version in the test, then check three rounds of concurrent independent changes. Allow one extra poll per round for a device that read before its peer committed.

### Interruption, recovery and replay

The Media fixture uses 64 KiB chunks and a 16 MiB per-file limit. The server contributes a 4,370,000-byte text original. One installation imports an 8 MiB PCM recording and the other adds a 2 MiB recording offline. Remove selected input files after import so only the managed copy remains. Both WAV files include a 44-byte header in addition to the PCM data.

1. During concurrent automatic polls, interrupt the upload and download before chunk five. Verify no partial original is visible in the receiving library.
2. Reopen both devices and run their startup workers with HTTP disconnected. Keep the same device registrations. Restore connectivity and check every requested offset against the remaining byte range from 262,144 onwards.
3. Drop the successful reply for a third recording after the server commits. Verify the retry finishes without sending another chunk or creating another native record.
4. Add 251 distinct shorter recordings. Walk the two local libraries and the server using 40-row native reader pages. Match all titles, UUIDs and SHA-256 digests against the original inputs. Repeat after simultaneous idle polls and check for zero transfers.

The workload covers 255 files totaling 27,400,696 bytes. It exercises six 50-record sync pages in one incremental batch. The harness directly schedules production automatic polling callbacks for controlled races and uses the Textual startup worker for offline and reconnect passes. The faults are injected on the client transport. These checks do not simulate power loss, physical network performance, PostgreSQL, or sustained traffic from a fleet of users.

Policies follow [ADR-378](../../../backlog/decisions/378-native-chat-attachments-and-managed-media-originals.md), [ADR-381](../../../backlog/decisions/381-prompt-library-artifact-sync.md), [ADR-392](../../../backlog/decisions/392-background-library-files.md) and [ADR-396](../../../backlog/decisions/396-automatic-prompt-library.md).

## Results on December 12, 2026

Both scenarios passed against the paired checkout. The prompt race produced HTTP 200 and 409, retained the conflicting values until review and converged across all three subsequent edit rounds. The repeat ran in 53 seconds. The final Media test ran in 228 seconds including server startup and verification. Both directions resumed from byte 262,144. The lost-reply retry transferred no additional file chunks. Each library matched the original digest list before and after replay, and simultaneous quiet polls sent and received zero records. An independent read of both device databases found 255 matching UUID and server revision pairs, with 255 native changes on each side totaling 27,400,696 bytes.

The first Media attempt received HTTP 413 before the first chunk in each direction. This server revision falls back to 1 MiB per blob. The isolated test configuration sets 16 MiB and leaves production defaults unchanged. The smaller 104-file scenario passed. Increasing the library exceeded the initial test reader's 200-row bound. The final test walks each reader's reported total and rejects missing or repeated entries.

The 65 focused local tests covered Media ownership, transfer integrity, prompts, automatic controls, profile reads and the shared exchange. Repository preflight, Ruff, whitespace checks and Bandit with pytest assertions excluded passed. Formatting passed for the new module and the edited fixture region. The shared fixture contains pre-existing formatting differences elsewhere. No production code, dependencies, licenses or server files changed for this task.
