# Verify Media consent before starting automatic sync on multiple devices

TASK-1602.29 · December 12, 2026

ADR required: no
ADR path: N/A
Reason: preserve the owner and confirmation rules in backlog/decisions/378-native-chat-attachments-and-managed-media-originals.md and backlog/decisions/392-background-library-files.md. No new storage or consent policy.

1. Trace confirmation, server response, local selection and preview. Reproduce the failure boundaries with deterministic tests.
2. Prevent false success and require direct evidence of Media enrollment before requesting automatic sync. Preserve fail-closed account and storage checks.
3. Verify the two-device recovery scenarios and document results and unresolved limitations.

## Evidence and limitations

The earlier [Settings recovery run](2026-12-12-settings-sync-recovery.md) reached the automatic button with one Media enrollment request recorded across two devices. The preceding helper accepted a blocked result. That trace cannot distinguish a network interruption from an earlier eligibility or account failure.

The new regression tests reproduced four false success results and one premature attempt to start automatic sync. Three additional cases reproduced indistinguishable connection, quota and permission messages. Settings now requires the refreshed target to match the enrollment accepted by the home and saved on this device. The initial target identifies the library before approval, so it differs from the target including the saved selection. Neither target is displayed.

The live [interruption scenario](../../../Tests/Sync_Interop/test_automatic_files_live.py) passed against the authenticated loopback server. It blocked the outbound POST, then dropped a successful response after the home had selected the device. Neither attempt granted local consent or downloaded a file. Explicit retry selected the library with automatic sync off. After separate approval the automatic callback fetched the expected bytes.

## Concurrent capture on tldw_server

The first repeat accepted all four manual Media selections across two scenarios. The home-choice scenario passed. In the offline-choice scenario, two successful inventory reads were followed by two simultaneous capture requests for one original. One returned HTTP 200 and the other HTTP 500. One Chatbook therefore lacked the recording before any offline edits. This is a separate failure from the earlier missing enrollment.

Server TASK-12464.18 reproduced two interleavings against SQLite. An earlier writer could resume after the session had stopped accepting chunks, or it could find a missing staged chunk after the peer committed and cleaned up. The server now serializes native publication from session creation through completion using the existing platform file lock on the blob store. It uses 4,096 possible lock paths derived from owner, dataset and binding. Unrelated publications sharing a path can wait for each other. Neither the upload key nor the access and digest checks changed. The two regression cases check that both callers obtain the same blob and that different input bytes still fail verification.

All 103 targeted Chatbook regressions and 18 server tests passed. Two server PostgreSQL tests were deselected. Chatbook preflight, Ruff on touched modules or ranges, Bandit on changed production paths and whitespace checks passed.

Both authenticated scenarios passed on the patched server. Keeping local edits took 468.54 seconds and choosing the home copies through mounted Settings took 469.16 seconds. Both initial Media captures returned HTTP 200 on each home. Each test verified the conflict winner, subsequent edits from each installation and the Media and Chat bytes. Tests used the actual paired checkout with disposable SQLite homes and invoked production polling callbacks directly.

The server fix for concurrent Media publication is included in [tldw_server #4766](https://github.com/rmusser01/tldw_server/pull/4766).
