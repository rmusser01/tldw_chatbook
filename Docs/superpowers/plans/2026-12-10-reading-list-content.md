# Exchange Reading List content through both native libraries

```text
ADR required: yes
ADR path: backlog/decisions/379-reading-list-content-sync.md
Reason: add native ownership, conditional child writes, scoped links and byte custody to the existing bookmark contract.
```

1. Extend the native Collections stores with a separately selected, epoch-bound child exchange. Test native capture, receipt replay, unknown definitions, missing targets, adoption and conflicting edits.
2. Extend explicitly kept archives with verified, quota-bound bidirectional byte transfer and ordinary native reads. Keep any older readable copy until its replacement is verified.
3. Add the content selection and review actions to Settings. Run the existing bookmark exchange before its children and keep bookmark-only installations compatible.
4. Exercise an authenticated home and two file-backed clients. Check writes from both native products, offline restart, edits on both sides, pending links, saved searches, exact bytes, quota and corruption. Check the server owner on SQLite and PostgreSQL. Record outcomes and remaining limits in both Backlog tasks.

[Content contract and examples](../../Development/Reading-List-sync.md) · [Chatbook decision](../../../backlog/decisions/379-reading-list-content-sync.md)
