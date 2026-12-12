# Background personal Chat — TASK-1602.18

ADR required: yes
ADR path: backlog/decisions/388-background-personal-chat.md
Reason: Recurring transfers of saved conversations need explicit approval for the enrolled Chat selection.
1. Exercise persistent consent, changed accounts and attachment selections, interrupted runs, Undo and independent Notes scheduling.
2. Share the existing app timer and local grant storage. Admit only one native Chat run at a time and add Settings controls with separate confirmation.
3. Use saved Console messages and the authenticated server Chat API to verify initial exchange, further messages, restart and stop. Check existing Chat, Notes and Settings behavior and document the controls.

## Verification

The [timed test](../../../Tests/Sync_Interop/test_automatic_chat_live.py) passed with a disposable authenticated tldw_server. It enabled Chat and the recurring selection through Settings and ran the application worker on its real one-minute timer with Settings closed. It exchanged existing histories, continued a server conversation in the Console store, received a new message from the home, updated titles in both directions, and preserved message IDs, text and reply links. Undo kept the other copy intact. Closing a second deletion removed the reply. A fresh Chatbook instance received a server-only change. After stopping, edits on each side stayed local.

Point `TLDW_SYNC_SERVER_ROOT` at the companion checkout and `TLDW_SYNC_SERVER_PYTHON` at its Python interpreter. With loopback access, run `python -m pytest -q Tests/Sync_Interop/test_automatic_chat_live.py`. The [control tests](../../../Tests/Sync_Interop/test_automatic_chat.py) cover consent, selection changes, busy runs and recovery. No server change is required. This verifies saved history. Reopen the conversation to read the latest saved branch if it was already on screen.

[ADR-388](../../../backlog/decisions/388-background-personal-chat.md) records why attachment selection invalidates the earlier recurring approval.
