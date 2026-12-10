# Two-way Prompt Library sync

```text
ADR required: yes
ADR path: backlog/decisions/381-prompt-library-artifact-sync.md
Reason: the products use different recipe formats and must agree on the native owner, identity, safe editing and conflict behavior across devices.
```

1. Bind the current Prompt Library artifact to its UUID in the native Chatbook and server databases. Preserve exact authored fields, both recipe dialects and active keyword membership. Exercise schema upgrades, ordinary edits, reversible deletion and transaction rollback.
2. Negotiate `prompt_artifacts_v1` for a separately enrolled device and authenticated personal home. Use the existing conditional exchange and ancestry check at `/api/v1/sync/prompts`. Keep both versions on first-link collisions, conflicting edits or divergent home histories. Offer a comparison in Settings. Preserve the exact pending mutation across restart and a lost response.
3. Verify both directions through the ordinary Prompt Library and Settings using a disposable authenticated home and file-backed Chatbook library. Read received artifacts after reopening the offline library. Cover source-appropriate recipe rendering or compatibility display, independent edits, stale decisions, deletion and restore. Update the user guide and portable-content inventory to describe the verified coverage.

[Decision](../../../backlog/decisions/381-prompt-library-artifact-sync.md) · [Implementation task](<../../../backlog/tasks/task-1602.15 - Sync-Prompt-Library-prompts-and-recipes.md>)

## Qualification on December 10, 2026

**Chatbook to tldw_server.** A disposable Chatbook published a plain prompt and a block recipe to an authenticated home. Chromium opened the block recipe in **Prompts → Home library**, read both text lanes and opened the stored definition. The paired tests compare the server's stored definition against the original formatted UTF-8 string, including its trailing newline.

**tldw_server to Chatbook.** Chromium changed the plain prompt's details and reopened it on the server. The next desktop exchange returned the edited details, the original user text and the unset system text. The paired tests also create a native server single-text recipe, reopen it in an offline Chatbook, and send a metadata edit back through the mounted Library editor. First-link name collisions, concurrent changes, recoverable Trash, historical restore and a lost write reply each have separate assertions. [Paired tests](../../../Tests/Sync_Interop/test_prompt_artifacts_live.py) · [User guide](../../Development/Prompt-Library-sync.md)

Server companion commit `48c725be98` passed 617 targeted native regressions. Its two-account PostgreSQL authentication test verifies that each account reaches its own native SQLite library. The companion decision is `tldw_server/Docs/ADR/159-native-prompt-library-exchange.md`.

The Chatbook checks included schema upgrades with populated Prompt collections, restore and retry after restart, mounted metadata edits and checks for a stale editor after a keyword-only change. A targeted backup run also verified that the current Collections schema preserves unresolved references when the target store is absent. [Native owner tests](../../../Tests/Prompts_DB/test_prompt_sync_owner.py) · [Library editor tests](../../../Tests/UI/test_library_prompts_canvas.py)
