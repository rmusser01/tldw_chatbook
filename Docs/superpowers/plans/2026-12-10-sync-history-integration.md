# Integrate the two native sync histories

```text
ADR required: yes
ADR path: backlog/decisions/376-converge-native-sync-schema-histories.md
Reason: existing installations share version numbers but hold different product data and sync receipts.
```

1. Preserve the verified Reading List and December 2 branches and build on current dev. Bring forward the product code, tests and user-facing instructions from the checkpoints with three-way reconciliation.
2. Upgrade both native Chatbook histories to 98 and make detached recovery use the same installed migration selection. Prove that known variants converge, populated rows survive and rejected or interrupted upgrades leave the candidate recoverable.
3. Upgrade server SQLite to 90 and PostgreSQL to 96 using historical schema evidence. Exercise native constructors, migration-owner and serving-role behavior on real disposable databases.
4. Reconcile the normal Settings, Console, server API and web readers. Preserve current feature behavior, separate per-product consent, Undo, original file bytes, and the external Notes deletion ledger. Run targeted real-pair Notes, Chat, attachments, Library originals and Reading List checks.
5. Record the exact branches, tests, remaining gaps and any inherited failures in the tasks and the handoff. Preserve the original checkpoints for reproduction.

[Chatbook decision](../../../backlog/decisions/376-converge-native-sync-schema-histories.md) · [Historical evidence](../../Development/Reading-List-sync.md)
