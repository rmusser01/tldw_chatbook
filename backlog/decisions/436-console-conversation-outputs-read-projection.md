# ADR-436: Console conversation Outputs is a read projection over existing owners

Status: Accepted (owner approved the design 2026-12-25)
Date: 2026-12-22
Task: TASK-38935
Spec: [Conversation Outputs design](../../Docs/superpowers/specs/2026-12-22-conversation-outputs-design.md)
Extends: [ADR-172](172-library-artifacts-browse-and-navigation.md)
Preserves: [ADR-121](121-local-versioned-canvas-artifacts-and-browser-sandbox.md), [ADR-097](097-startup-import-and-lazy-screen-budget.md)

## Context

Images, videos, Canvases, changed files, notes and Chatbook artifacts produced in
a conversation have separate owners. Only some record the conversation, and two
record a message ID that does not survive a reload.

## Decision

1. The Console composes the list at read time from those owners. It stores no
   rows, copies no content, and makes no retention promise.
2. An item is listed only when its owner's own record ties it to the conversation.
   Nothing is inferred from titles, times or text.
3. The active branch decides visibility. A source reply that cannot be resolved is
   labelled unknown.
4. A failed read is shown as a failure for that source, never as empty.
5. Console note saves record their conversation as a `conversation:<id>` keyword,
   and note and Chatbook saves record the persisted message ID. The sync-owned
   `notes.conversation_id` and `message_id` columns are not written locally.

## Alternatives considered

| Option | Reason not chosen |
| --- | --- |
| A table of conversation outputs | A second source of truth that must be kept in step with six owners |
| Writing the notes link columns | They are part of the sync payload; a separate decision with server effects |
| Linking old notes by matching text | A wrong match would claim a false source |

## Consequences

No migration. Older notes without a link stay unlisted. Conversation keywords
become more common in the keyword list. TASK-42311 can add actions through the
same owners.
