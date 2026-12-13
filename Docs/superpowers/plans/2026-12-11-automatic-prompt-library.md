# TASK-1602.22 — [Automatic Prompt Library sync](../../../backlog/decisions/396-automatic-prompt-library.md)

ADR required: yes
ADR path: backlog/decisions/396-automatic-prompt-library.md
Reason: Recurring transfer of saved system text, user text and authored definitions needs separate device approval.

1. Test native enrollment, scoped start and offline stop, shared manual lock, recovery, stale confirmations and privacy of status messages.
2. Extend the existing application timer and Settings to use a separate Prompt Library approval. Use the manual owner and retire only the Prompt Library handles opened by the worker.
3. Verify both directions against an authenticated paired home with the real timer and native readers. Compare stored definitions, review, Trash and restore after reopening. Update documentation and run focused static and regression checks.
