# Automatic Reading List sync — TASK-1602.20

ADR required: yes
ADR path: backlog/decisions/394-background-reading-list.md
Reason: Recurring Reading List transfers require separate device consent for bookmarks and the previously selected content scope.

1. Exercise grant isolation, delayed authorization changes, busy and failed runs, and cancellation before any transfer.
2. Integrate the existing owner, transport, worker and Settings dialog. Check approval on the authenticated home and keep manual enrollment, review and link resolution independent.
3. Use an authenticated disposable server to verify real timed transfers of populated bookmarks, annotations, linked Notes, searches and verified copies. Confirm restart and stop, run the related controls and update the guide.

## Reproduce the paired check

Point `TLDW_SYNC_SERVER_ROOT` and `TLDW_SYNC_SERVER_PYTHON` at the companion checkout and its interpreter. Run `python -m pytest -q Tests/Sync_Interop/test_automatic_reading_live.py`. The test starts an authenticated loopback server on a temporary port. It uses disposable databases and synthetic credentials.

- Enroll the device through Settings and start with bookmarks only. Select content and verify a saved search on each side remains private while bookmarks travel both ways.
- Stop and start the schedule with content selected. Verify each search through the other product. Add highlights with annotations, linked Notes and kept files to both libraries between timer events.
- Compare the Note identities and bodies and the original file bytes. Reopen the library to receive a server-only change. Stop Reading List sync and check that new bookmarks on each side stay private.
