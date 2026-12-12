# Background Library files — TASK-1602.19

ADR required: yes
ADR path: backlog/decisions/392-background-library-files.md
Reason: The device may exchange managed Media originals without per-run confirmation. Chat file consent retains ADR-388 scope.
1. Test separate device approvals, target changes, busy ticks, retry and cancel. Check how each native product validates file custody.
2. Extend the existing worker and Settings to schedule the enrolled Media library independently. Keep the existing Chat attachment selection and confirmation.
3. Verify ordered attachment content and managed originals through both product readers against an authenticated disposable server. Check restart, stopping, automatic and manual controls, then document the results.

## Verification

The [timed test](../../../Tests/Sync_Interop/test_automatic_files_live.py) passed against a private authenticated tldw_server using managed storage and 64 KiB chunks. Enabling attachment support cleared the text-only schedule. No content transferred on the unapproved tick. After approval, a Chatbook recording and saved attachments reached the server. Server attachments and a kept document reached Chatbook. The test compared the actual bytes, attachment order, filenames and MIME types. It replaced the recording, renamed the document, reopened the local databases and received server-only changes. Stopping Media left automatic Chat working. Stopping Chat held a later attachment locally.

To repeat, set `TLDW_SYNC_SERVER_ROOT` to the companion checkout and `TLDW_SYNC_SERVER_PYTHON` to its environment’s interpreter. Run `python -m pytest -q Tests/Sync_Interop/test_automatic_files_live.py` with loopback access. [Control tests](../../../Tests/Sync_Interop/test_automatic_media.py) cover identity changes, concurrent runs, stopping during preview and recovery. [ADR-392](../../../backlog/decisions/392-background-library-files.md) records file consent and ownership.
