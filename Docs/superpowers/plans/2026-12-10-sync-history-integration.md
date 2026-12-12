# Integrate the two native sync histories

```text
ADR required: yes
ADR path: backlog/decisions/376-converge-native-sync-schema-histories.md
Reason: existing installations share version numbers but hold different product data and sync receipts.
```

1. Preserve the verified Reading List and December 2 branches and build on current dev. Bring forward the product code, tests and user-facing instructions from the checkpoints with three-way reconciliation.
2. Upgrade both native Chatbook histories to 98 and make detached recovery use the same installed migration selection. Prove that known variants converge, populated rows survive and rejected or interrupted upgrades leave the candidate recoverable.
3. Upgrade server SQLite to 92 and PostgreSQL to 98 using historical schema evidence. Exercise native constructors, conversation scope epochs, workspace tool binding revisions, migration-owner and serving-role behavior on real disposable databases.
4. Reconcile the normal Settings, Console, server API and web readers. Preserve current feature behavior, separate per-product consent, Undo, original file bytes, and the external Notes deletion ledger. Run targeted real-pair Notes, Chat, attachments, Library originals and Reading List checks.
5. Record the exact branches, tests, remaining gaps and any inherited failures in the tasks and the handoff. Preserve the original checkpoints for reproduction.

[Chatbook decision](../../../backlog/decisions/376-converge-native-sync-schema-histories.md) · [Historical evidence](../../Development/Reading-List-sync.md)

## Integrated branches

Both repositories use the local branch `codex/sync-history-integration-20261210`. The verified development bases are Chatbook `2fc70869d4` and tldw_server `5dc32728de`. The original sync checkpoints remain available at Chatbook `d94529278c` and server `91d086fceb`. During integration, server dev shipped two more migrations for conversation scope and workspace tool bindings. The combined server schema advances past both of them.

Chatbook’s native open and detached restore use the same catalog decision for version 98. Server SQLite converges at 92 and PostgreSQL at 98. The PostgreSQL migration runs under its schema owner, and the restricted serving role reopens the result. On the product side, general enrollment reserves a home shared by explicitly selected products. A paired test upgrades a populated Chatbook v92 library, exchanges a bookmark first, then exchanges Notes with the same home. [Native open](../../../Tests/DB/test_chachanotes_history_convergence.py) · [Detached restore](../../../Tests/Backup_Recovery/test_chachanotes_history_restore.py) · [Files and shared home](../../../Tests/Sync_Interop/test_settings_binary_companion.py)

Reading List annotations, linked Notes and kept copies have their own delivery checklist. Full named Collections, prompts, workspaces and the other portable owners remain in the content inventory. [Reading List follow-up](../../../backlog/tasks/task-45613%20-%20Sync-Reading-List-annotations-links-and-kept-copies.md) · [Portable content](../../Development/Sync-portable-content.md)

All eight complete-profile backup cases passed after the rebase. A separate optional briefing-audio fixture configures a Research database it never initializes, so its default run reports `research.local missing_required`. Initializing that database in a disposable profile allowed capture, restore and playback of the saved audio after removal of the original WAV. [Complete-profile tests](../../../Tests/Backup_Recovery/test_complete_roundtrip.py) · [Optional briefing fixture](../../../Tests/Backup_Recovery/test_briefing_audio_restore.py)
