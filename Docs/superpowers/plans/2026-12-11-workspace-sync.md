# Owned workspace delivery

ADR required: yes
ADR path: backlog/decisions/382-owned-workspace-sync.md
Reason: workspace identity, owner transactions and shared visibility cross two native libraries.

1. Reconcile the qualified personal libraries with current dev and retest the colliding schema histories.
2. Exchange named workspace metadata through separate personal consent. Persist a native identity map, conditional heads, review evidence and immutable retry receipts. Preserve ordinary lifecycle effects when installing an edit.
3. Exercise two populated Chatbook libraries and an authenticated server through native APIs. Inspect unrelated native IDs, archived records, divergent edits, retry, fresh offline reads and owner-versus-recipient visibility.
4. Qualify Research associations as separate capability increments. Exercise ordered sources with different Media and association IDs, explicit-empty selection, canonical Note links, independent workspace notes and workspace Chat. Each relationship must resolve an enrolled target and survive detach/relink without removing that target.

Paired tasks are TASK-1602.16 in Chatbook and TASK-12464.16 on the home server. The first capability claims named workspace metadata and lifecycle only.

TASK-1602.16.1 and TASK-12464.16.1 extend that exchange to ordered Research source membership and direct selection.

## Verification on December 11

Chatbook was based on dev `4d58c6e4b7` and the home server on dev `7b70e9f861`. The corresponding server commits are `8f90343c48` for the native workspace exchange and `27c0347d61` for keeping an unconfirmed browser edit available to retry.

- Two independently populated Chatbook installations and an authenticated home each started with the same native workspace ID. Settings exchanged all three workspaces, including rename, description, archive and restore. A reopened offline Research reader saw the agreed fields and identity. A lost write reply, concurrent revisions and a missing server workspace exercised replay and review. [Paired tests](../../../Tests/Sync_Interop/test_owned_workspaces_live.py)
- The owner's Chatbook edit reached the original server workspace through a live share. A second account kept its own same-ID record and existing access. The native server tests also ran on SQLite and PostgreSQL using its restricted runtime role. [Native ownership decision](../../../backlog/decisions/382-owned-workspace-sync.md)
- In Chromium, the server Workspaces manager opened a workspace created in Chatbook, renamed it, edited its description, and retained both values across reload. Clearing the description in that editor survived another reload and an offline Chatbook reopen. The manager's component tests also cover a server that cannot confirm a submitted description and a lost create reply.

## Research source verification

Two independently populated Chatbooks and an authenticated server exchanged workspace source lists through the Settings control. Tests resolved different native workspace, Media and membership IDs, checked manual order and subset selection, and reopened a device with both implicit-all and explicit-empty selections. A missing or trashed Media target held the list until the target returned. Removing associations on either product preserved the original Media bytes. The multi-account case checked the existing share, the recipient's independent same-ID workspace and access after revocation. [Paired Research tests](../../../Tests/Sync_Interop/test_research_workspace_sources_live.py)

Native SQLite and restricted-role PostgreSQL tests exercised conditional writes, replay, legacy selection migration and refusal of stale browser layout changes. Chatbook's file-backed owner tests also exercised rollback and independent-edit review. Workspace Quick Notes, conversation membership and studio artifacts remain separate increments. [Native Chatbook tests](../../../Tests/Workspaces/test_research_source_sync.py)

In Chromium, moving Granite below Basalt saved the change on the native server and in Chatbook. Chatbook then moved Quartz to the top, and a fresh browser open displayed Quartz, Granite, Basalt. Clearing Granite's checkbox preserved that order and left only Quartz and Basalt selected on the server. The browser transport tests cover the exact methods used to read the workspace, attach a source, save its layout and change its selection.

## Research Quick Notes delivery

TASK-1602.16.2 and TASK-12464.16.2 extend ADR-382 and the server's ADR-160. Use the existing personal Notes transport for content and the owned workspace exchange for explicit membership. Bind native server workspace notes and the browser's canonical Notes editor through the original workspace identity. Verify first link, edits from both products, restart, two workspaces sharing one Note, and unlink without deleting its canonical text. Check purge and concurrent edits in the owning stores before advertising the capability.

## Research Quick Notes verification

The live two-device check used the production Settings controls, a file-backed Notes library per installation and an authenticated home with an independent deletion ledger. Two pre-existing Notes with identical text kept distinct identities. The Research editors exchanged title, Unicode body and ordinary tag edits in both directions. A connected Chatbook removed one of two links using the observed server version. The library Note and second workspace survived, including on a newly enrolled device after restart. [Paired Quick Notes test](../../../Tests/Sync_Interop/test_workspace_quick_notes_live.py)

A restored server backup from before first link retained an independent same-text Note while suppressing the permanently deleted original. Adding a placement after a purge preview required fresh confirmation. Native PostgreSQL verification covered both a role able to verify the deletion inventory and a restricted role whose incomplete inventory keeps Quick Notes disabled. [Local recovery and conflict tests](../../../Tests/Workspaces/test_research_quick_note_sync.py)

In Chromium, Research opened a tagged Note created in Chatbook. A browser body edit reached the original Chatbook Note with its tag intact. Chatbook edited the same Note again, and Chromium displayed the new text after reload. Removing it in the browser removed the link on the next Chatbook sync and left the edited canonical Note in the server library. A separate browser run created, edited and reopened a new native Quick Note before removing its link.
