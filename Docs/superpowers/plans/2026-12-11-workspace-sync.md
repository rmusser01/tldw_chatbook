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

## Research workspace Chat delivery

TASK-1602.16.3 and TASK-12464.16.3 implement the next child exchange under ADR-382 and ADR-160. Test the native text graph, conditional receipts and provenance guards in isolation. Enroll through Settings, exchange existing threads, continue and edit them on the other product, and re-open linked Quick Notes. Verify conflicts, deletion and cross-workspace refusal with disposable libraries.

## Research workspace Chat verification

[Paired HTTP tests](../../../Tests/Sync_Interop/test_research_chat_live.py) used the enrolled Settings controls, native Console writes, two file-backed Chatbook installations and the authenticated home. The server and desktop first linked independently authored threads in the same workspace with different native workspace IDs. Both products edited a message created by the other. Each created a Quick Note referencing a message. The devices retained reply links and message IDs, excluded global history, reviewed competing edits and held references after deletion. A deliberately lost acknowledgment replayed the original write across restart. The second Chatbook sent a reply through the server to the reopened first installation.

[Chatbook owner tests](../../../Tests/Workspaces/test_research_chat_sync.py) also exercised open Undo, rollback and identity changes. The native server owner ran against SQLite and PostgreSQL. Browser component tests covered capturing the server message ID, saving a draft with deduplicated references and checking the acknowledgment. Workspace Chat attachments, tool calls and unsupported provenance remain outside this text exchange.

## Research Chat details delivery

ADR required: yes
ADR path: backlog/decisions/382-owned-workspace-sync.md
Reason: Extend the [owned workspace contract](../../../backlog/decisions/382-owned-workspace-sync.md) and server ADR-160 for separately enrolled message data.

TASK-1602.16.4 and TASK-12464.16.4 cover native attachment integrity and ordered transfer, passive completed tool history, workspace citation snapshots and their conditional installation. Verify text-only isolation, wrong targets, retry and authenticated edits in both directions with Quick Note references.

## Research Chat details verification

The [authenticated two-device test](../../../Tests/Sync_Interop/test_research_chat_details_live.py) first confirmed text-only enrollment left both populated threads untouched. After consent through Settings, the server and Chatbook exchanged PNGs and multi-chunk binary originals in opposite orders. Both native readers returned the expected bytes. A file request without the workspace scope failed. Identically titled Media records with different IDs resolved to the correct citation target, including a Chatbook edit to the server answer. A server edit reached the desktop thread and a Quick Note linked to both answers. A fresh installation downloaded both histories with successful and failed tool calls and no provider checkpoint. The following sync reported zero changes.

[Owner tests](../../../Tests/Workspaces/test_research_chat_details.py) cover interrupted file writes, retries after local edits, conflict review, stale slots, empty files and the detached v99 upgrade. Server SQLite and PostgreSQL tests also exercised native tool persistence, staging, original replacement, tenant isolation and replay. ADR-382 and ADR-160 retain the protected local trace boundary.

## Research Studio artifacts delivery

ADR required: yes
ADR path: backlog/decisions/383-research-studio-snapshot-sync.md
Reason: [ADR-383](../../../backlog/decisions/383-research-studio-snapshot-sync.md) qualifies the local owner of saved workspace snapshots and extends the server exchange in ADR-160.

TASK-1602.16.5 and TASK-12464.16.5 cover persisted Studio artifacts, on-device draft creation, independent enrollment, conditional transfer and review. Exercise both native owners, source mapping, structured question and answer data, edits and removal. Verify both directions with an authenticated home and a reopened Chatbook installation.

## Research Studio artifacts verification

The [authenticated paired test](../../../Tests/Sync_Interop/test_research_studio_live.py) passed with a fresh SQLite home. Chatbook generated and saved a summary, report, set of flashcards and quiz from selected local Media. The server started with four separate, completed examples in its native Studio client format, written through the workspace artifact API. No external model was called. The source had different membership and Media IDs on each side. Enable transferred nothing. Both readers then saw eight outputs, accepted opposite-side edits and preserved content and structured data on repeat sync. Server deletion and Chatbook removal left six outputs after an offline reopen.

The server web client's hydration and serialization functions read all eight stored snapshots and then displayed the same six after removals. The native web generation, persistence and mapping suites passed 61 checks. The exchange tests covered SQLite and constrained PostgreSQL roles, owner isolation, native history, retry rollback, reviewed outputs and independent restores. Chatbook checks covered compact and wide Studio layouts, stale edit protection, enrollment and conflict review, source references, v14 upgrades and detached recovery.

The migration guard now verifies the actual v98 and v99 Research Chat script dispatch in the installed-history bridge. The shared stylesheet check exposed a literal height in the preceding Collections editor. The equivalent existing fill token keeps its layout unchanged.

### Sync branch checks

* Verified page ordering without a temporary sort, source append, Media watermark, directional link lookups and the collection filter with no SQLite planner statistics. The directional checks cover separate probes. The combined Notes graph query can choose one index for the client prefix.
* Reviewed the diagnostic changes against the previous inventory and its earlier base. The new Studio warning records the exception class alone. The Notes, Console and manual sync warnings use fixed messages or exception types. Prompt warnings moved with their existing identifiers. The private kept-copy writer moved into the reservation helper. The existing attachment path candidate retains its legacy unreviewed classification.
* Reviewed post-await UI access in the editor, pane and workspace refresh workers. The modal and selection checks prevent publishing to a stale workspace. Settings button labels and review subjects come from fixed product strings. Attachment notifications escape filesystem paths.
* The earlier personal collection writers now use canonical millisecond UTC timestamps for new records. Validation still reads existing timestamps. The generated stylesheet uses the same fill dimension through the design token.

## Research Studio files

ADR required: yes
ADR path: backlog/decisions/384-research-studio-files.md
Reason: Separately enroll original file transfer and commit a verified copy with the Studio revision.

1. Prove bounded manifests and native reads for audio, video, slides and images. Verify owner and source mapping with targeted fixtures.
2. Exercise conditional transfer, consent, retries, removal and detached recovery in each product.
3. Use an authenticated disposable home and compare both native readers after edits and offline reopen. Run the affected repository checks.

### Studio file verification

[ADR-384](../../../backlog/decisions/384-research-studio-files.md) and the [paired file test](../../../Tests/Sync_Interop/test_research_studio_files_live.py) cover the separate selection. A disposable authenticated SQLite home and Chatbook began with four outputs each and different source and Media IDs. Text-only sync and file enablement left the two libraries separate. The first file exchange brought each to eight, including a WAV crossing a chunk boundary, a short MP4, a JSON deck and a PNG. Replacing each original from the opposite product preserved the bytes in both readers. A repeat left the versions unchanged. Removing one item from each side left the same six outputs after Chatbook reopened offline.

The server verification used both the authenticated native file endpoint and the original specialist stores. It registered a local WAV in generated audio storage, saved a versioned presentation and persisted the clip and image through the workspace output writer. No external generation services ran. The web client's native hydration and serialization functions reproduced the six remaining types and file hashes. This exposed the native job status `complete` in rows without body text or a completion timestamp. Regression tests now cover both video and images.

Chatbook checks exercised separate consent, revoked grants, interruption, stale revisions, independent edits, corruption, failed part writes, detached recovery and exclusive local export. The server checks exercised SQLite and PostgreSQL owner isolation, expired staging, conditional receipt rollback, identifier reuse and the web client's authenticated file handling. Scope checks now compare all three parent and device selections in the same fresh profile read at each transfer boundary.

## Linked Studio presentation media

ADR required: yes
ADR path: backlog/decisions/385-studio-linked-presentations.md
Reason: Preserve image and audio links within the existing file transfer and owner transaction.

1. Test strict linked deck validation, size limits and reuse of shared content. Retain existing deck behavior.
2. Resolve server-owned assets from exact slide versions, add Chatbook media editing and verify authenticated web reads.
3. Compare bytes and slide links after two-way exchange, replacements, repeated sync and offline reopen. Check invalid references and documentation.

### Linked deck verification

[ADR-385](../../../backlog/decisions/385-studio-linked-presentations.md) and the [paired test](../../../Tests/Sync_Interop/test_research_studio_deck_live.py) cover two distinct two-slide decks in an authenticated SQLite home. Chatbook linked a PNG to both slides and a WAV to the first. Server Slides referenced private saved outputs for an image on both slides and narration on the second. The first exchange preserved the original files, source links, image reuse and narration placement. Attempting to replace an uploaded deck with a private output handle returned HTTP 422 and left the earlier version readable.

The home replaced the Chatbook copy and Chatbook replaced the narration on the home copy. Repeating sync left both revisions unchanged. A fresh Chatbook session reopened the local workspace and read every linked file without a download. The web client decoded both resulting server records with a shared image, two different WAV digests and manual timing intact. This exposed a runtime that appends a UTF-8 charset to JSON blobs. The viewer now accepts that parameter. The separate Chrome playback check used a test transport and verified that navigating slides stops narration.

The mounted Chatbook editor tests cover immediate media edits, draft text, confirmation, exclusive offline export and stale versions. The server projection tests cover exact version selection, owner isolation, inline images, repeated references, inconsistent details, missing originals and plain deck compatibility.

## Editable workspace presentation projects

ADR required: yes
ADR path: backlog/decisions/386-editable-studio-presentations.md
Reason: Define workspace project ownership and atomic creation across editors. Extend the existing Studio files contract.
1. Verify creation, editing and slide order with retained media, including an exact-version generated card. Preserve separate Slides history.
2. Provide owner-scoped workspace editing and media changes in both products. Test optimistic locking, review and offline behavior.
3. Exchange real projects in both directions on an authenticated home, test retries and conflicts, update guides and run targeted quality checks.

### Editable presentation verification

[ADR-386](../../../backlog/decisions/386-editable-studio-presentations.md) and the [authenticated paired test](../../../Tests/Sync_Interop/test_research_studio_project_live.py) cover a project created in Chatbook, another created through the server workspace API and a card referencing a versioned Slides original. Each stayed on the original card as the receiving side edited slide text, order, notes or media. The test compared source associations, full file bytes and the separate Slides table and version history. All three projects reopened offline with the correct PNGs and WAVs.

A stale API write failed with HTTP 409. A subsequent independent edit on each replica retained both versions until the test made a review choice. Another sync confirmed convergence. Creation rollback tests checked that failed file installation leaves no card or first version on SQLite and PostgreSQL.

The mounted Chatbook tests exercised the 80×24 editor and draft protection. A separate service check ran the web editor’s store, codec and read/write functions with a test account and an HTTP adapter against another disposable authenticated home. It created a presentation, edited and reopened it, then edited a generated card. A final native read showed exactly two cards at revision two. The independent Slides original and history were unchanged. Mounted React tests exercised the controls with test transports.

## TASK-1602.16.9 — [Presentation history](../../../backlog/decisions/389-studio-presentation-history.md)

ADR required: yes
ADR path: backlog/decisions/389-studio-presentation-history.md
Reason: Retaining earlier workspace slides and media changes the portable project format and restore semantics.
1. Test and implement bounded whole-project history, validating all versions and retaining each media digest once. Preserve the separate Slides original.
2. Let the workspace owner browse versions and restore a selected deck as a conditional save from the Textual editor.
3. Verify multiple saves and restores between authenticated owners in both directions, review, repeat sync and offline access. Update guides and check touched code. See Docs/superpowers/plans/2026-12-11-workspace-sync.md.

### Presentation history verification

The [paired Studio test](../../../Tests/Sync_Interop/test_research_studio_project_live.py) saved multiple revisions between transfers. Chatbook restored the original presentation and narration from the generated card. An authenticated home write recovered the later workspace revision from that history. The test compared the entire file after each direction, checked stale writes, required review for competing edits, reopened the library offline and compared the separate Slides database and version rows before and after. The linked deck and file tests also exchanged replacements and checked the retained originals.

Two additional disposable-home checks exercised the web store, presentation codec and save service through a test HTTP adapter. Chatbook saved a two-slide project, linked an image and narration, then removed their slide. The web client restored version 3, edited speaker notes and removed the slide again before syncing. Chatbook restored version 6. The web client saw all eight versions, restored version 3 again and synced version 9 to Chatbook. Both originals matched and repeat sync left the version unchanged. The second run used a multilingual project title. Mounted React and Textual tests separately exercised the controls.

## TASK-1602.16.10 — [History for remaining Studio outputs](../../../backlog/decisions/390-studio-artifact-history.md)

ADR required: yes
ADR path: backlog/decisions/390-studio-artifact-history.md
Reason: A shared timeline for saved outputs needs explicit storage, file retention, validation and restore rules across both owners.
1. Add failing tests for multiple local saves, owner-pinned restore and review. Retain prior snapshots and their verified originals under the owner transaction.
2. Exchange bounded history and unique original chunks through Studio, including retries, source translation and whole-card conflict decisions. Keep JSON deck history intact.
3. Add owner history preview and conditional restore in the Textual editor. Verify paired exchanges and restores with an authenticated home, then update documentation and run focused quality checks. See Docs/superpowers/plans/2026-12-11-workspace-sync.md.

Verification for the [saved output history decision](../../../backlog/decisions/390-studio-artifact-history.md) used real Chatbook libraries and an authenticated disposable home. The text and file tests restored first versions from opposite sides, checked the intervening edits, then checked repeat sync and offline reopen. Exact original bytes survived replacement, including a multi-part WAV. The web service probe restored nine kinds and read back four versions after Chatbook restored each card again. The server owner tests covered SQLite and PostgreSQL. Some repeat runs under load timed out opening local SQLite helpers. Separate reruns exercised the affected operations with the original limits.

## TASK-1602.16.11 — [Complete saved text history](../../../backlog/decisions/391-studio-text-history.md)

ADR required: yes
ADR path: backlog/decisions/391-studio-text-history.md
Reason: Extend the portable saved-output contract to the remaining text formats.
1. Verify the Studio catalog and add failing coverage for all three families and rejected structures.
2. Extend the passive document contract and saved version controls without invoking a generator. Guard asynchronous refresh during Studio teardown.
3. Verify native history, authenticated exchange and both restore directions. See Docs/superpowers/plans/2026-12-11-workspace-sync.md.

Verification for [ADR-391](../../../backlog/decisions/391-studio-text-history.md) covered eight text types in two populated libraries, including source translation, Studio version history, restore and offline reopen. The extra authenticated web service probe restored mind maps, timelines and data tables from the web client, then restored each again from Chatbook and read four saved versions back from the server. The 93 focused checks passed, along with five mounted UI cases covering the three formats, delayed list teardown and linked-slide deletion.
