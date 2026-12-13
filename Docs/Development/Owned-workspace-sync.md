# Sync owned workspaces

On each Chatbook installation, activate your personal home server, switch to the Default workspace, and enroll the device in Manual Sync. In **Settings → Overview → Owned workspaces…**, choose **Enable owned workspaces**. Open the control again and choose **Sync owned workspaces**. Repeat the exchange after editing in either product or reconnecting a device, or [enable automatic sync](#automatic-research-sync).

The exchange carries each named workspace's name, description and archive state. Open a received workspace in **Settings → Workspaces** or **Research → Workspace → Local** in Chatbook, including while offline. Edit its name or description in Settings and choose **Save details**. On the server, open **Workspaces → Edit**, then **Save metadata**. Clearing the description in either editor clears it on the next exchange. When you edit a workspace you own and share, collaborators see changes through their existing server share. A workspace someone else shared with you stays in the server's **Shared with me** view.

Both libraries can already contain workspaces. Each gets its own portable identity even if another installation used the same native ID. If different workspaces need the same active name, rename one in its library and sync again. Open **Review workspace changes…** to compare edits made independently. Archive and restore retain the workspace identity and existing contents. A workspace that disappeared after server deletion is held for review so reconnecting a device cannot silently recreate it.

If a workspace is held because its metadata cannot be represented, edit the affected record in its own library and sync again. Existing records with an empty name, leading or trailing whitespace, embedded nulls, or more than 64 KiB of encoded metadata are held with their original contents intact.

## Automatic Research sync

1. In **Settings → Overview**, enable **Owned workspaces…** and each Research category you want on this device. The separate **Research Chat details…** and **Research Studio files…** selections include original files. Studio sync includes earlier versions.
2. Open **Automatic Research sync…**, review the categories and the home, and choose **Start**. Everyone with access to a workspace you own and share may see changes through their existing permissions.
3. For automatic transfer of new Media originals and Quick Note text, also enable automatic Media and Database Notes sync, respectively. Research sync handles the links. If the target is missing, sync its library first. Workspace Chat has its own selection and works independently of personal Chat.
4. With Chatbook open in Server mode on this home and the Default workspace active, checks run after startup and every minute. Edits made offline or in Local mode wait until you return. Reopen or refresh the workspace to see received changes.
5. Open **Automatic Research sync…** again to see the latest check from this session. Choose **Cancel** to keep it running or **Stop** to prevent further automatic exchanges. You can stop while the selected home is unreachable. An exchange already underway may finish. Manual sync stays available.

Adding a Research category switches automatic Research sync off. Start it again to approve the new selection. The next check retries interrupted or busy exchanges. Use the corresponding **Review** action for conflicting versions. A Quick Note that references a new message or source may need another check for its dependencies to arrive.

[Scheduling decision](../../backlog/decisions/393-automatic-research-workspaces.md) · [Two-way verification](../../Tests/Sync_Interop/test_automatic_research_live.py)

## Research sources

On each Chatbook installation, sync **Owned workspaces** and **Media files** with the same personal home. In the Default workspace, open **Settings → Overview → Research workspace sources…** and choose **Enable**. Open it again and choose **Sync** after adding, moving, removing, or selecting sources in Research. On the server, open the owned workspace in Research to see the results. For a returning Chatbook, run Media file sync before source sync so it can resolve the references.

The exchange carries membership, manual order, and direct selection. A workspace using all sources by default includes newly attached sources. An explicit selection, including an empty one, survives restart. Removing a source unlinks it and keeps the Media item in both libraries. Edits to an owned shared workspace are visible through the existing share.

Older servers stored a selected flag on each source. On upgrade, a workspace with any deselected source retains its explicit selection. An empty workspace or one with every source selected starts in implicit-all mode because those older records did not record how the selection was made.

The exchange supports up to 4,096 sources per workspace. If any target is missing, trashed, private to the device, or outside the enrolled Media library, that workspace's source list is held together. Resolve the target or unlink it in the originating workspace and sync again. **Review source changes…** compares independently edited lists. Source folders and annotations stay on the device. A workspace with a mixed Notes and Media retrieval scope needs that scope resolved before its direct source selection can travel.

Conversation membership and studio artifacts have separate owners. Folder paths, SSH bindings, tools and sharing permissions are configured by the installation or server that grants them. [Workspace ownership decision](../../backlog/decisions/382-owned-workspace-sync.md)

## Research workspace Chat

1. Activate the same personal home on each installation. From Default, enable and sync **Owned workspaces**.
2. Open **Settings → Overview → Research workspace Chat…**. Enable it, then choose the action again to exchange saved conversations. Each installation requires its own selection. Global Chat sync is independent.
3. Use **Research → Workspace → Local** to choose a saved message. In Studio, **Capture message** adds its reference to the current Quick Note. Save the Note, sync Database Notes for text, and run Research Quick Notes for links. On the server, **Save to Notes** links a saved message when the draft is saved in that workspace.

Each conversation travels with its title, state, messages, timestamps, reply links and soft deletions. An ordinary Console deletion waits for Undo to close. **Review workspace Chat changes…** compares competing edits. A missing workspace, changed identity or unsupported turn holds that history. Other conversations can still travel.

This selection covers text histories in workspaces you own, including shared workspaces. Existing server permissions determine who can read a conversation. Each conversation can contain up to 4,096 messages and 4 MiB of encoded metadata and text. The text selection holds conversations that require additional data.

### Include Research Chat details

1. From Default, enable **Settings → Overview → Research Chat details…** on each installation after enabling Research workspace Chat. Review what will be shared. Original files, tool arguments and results, and quoted passages can contain sensitive information.
2. For citations, sync Media and Research workspace sources first. Chatbook matches the acknowledged source and Media identities even when the two libraries use different numbers. A missing or changed source holds the conversation until it can be resolved.
3. Run **Research workspace Chat…** again. Once details are enabled, either Chat control exchanges the complete conversation. In **Research → Workspace → Local**, select a saved message for a plain-text preview of filenames, recorded calls, results and cited excerpts. Open it in Chat for the original attachments. Then sync Quick Notes to share message references.

Each message supports 16 ordered files, with up to 5 MiB per image and 32 MiB of originals across the conversation. Chatbook stages immutable originals for retries and verifies the returned files before installing a history. A concurrent edit requires review. A failed transfer cannot install a partial message or advance the local receipt.

Tool history records completed calls, including failed results. Sync never invokes a tool. Provider reasoning, credentials for replay, assistant settings, grants, local trajectory records and protected Console citation traces stay on the originating device. Unsupported details, unfinished calls and incomplete source references hold the affected history. [Wire validation](../../tldw_chatbook/Sync_Interop/research_chat_contract.py) · [Paired verification](../../Tests/Sync_Interop/test_research_chat_details_live.py)

## Research Studio artifacts

1. On each device enroll **Owned workspaces** with the same personal home and sync them. For outputs with sources, run Media file sync followed by Research workspace source sync.
2. From Default choose **Settings → Overview → Research Studio artifacts…** and enable that selection. Open the same control again to exchange completed outputs. Run it again after changes on either side.
3. Open **Research → Workspace → Local → Studio** in Chatbook and refresh the list, or reopen the original workspace on the server. Summary, report, source comparison, mind map, timeline, data table, flashcard and quiz snapshots include their rendered content and supported structured data. Generating a draft in Chatbook stays local until Save. Sync never schedules a learner or creates a second Study deck.
4. If both copies changed, use **Review Studio artifact changes…**. Compare the versions, choose one and sync again. Keeping a local edit after home removal creates a new copy. To edit a reviewed output, first reopen it as a draft on the server and sync again. Removing a saved item leaves the sources and separately published records alone.

The home must advertise `research_workspace_studio_v1`. The exchange checks workspace ownership, including workspaces the owner shares. It holds incomplete, redacted, unsupported or oversized snapshots and unresolved references. Verify source membership and Media sync before retrying. The 4 MiB limit applies to the complete encoded snapshot. Source text in saved outputs can be sensitive.

[Studio decision](../../backlog/decisions/383-research-studio-snapshot-sync.md) · [Paired test](../../Tests/Sync_Interop/test_research_studio_live.py)

## Research Studio files

On a home advertising `research_workspace_studio_files_v2`, enable **Research Studio artifacts…** first. Then choose **Settings → Overview → Research Studio files…** in Default. Enabling only records consent. The next Studio sync exchanges text and files together in owned workspaces, including those you share. Enable each device separately. File removal follows Studio removal. When both devices edit an output, **Review Studio file changes…** shows the versions including file names, sizes and digests. Choose a version and sync again.

| Output | Supported originals |
| --- | --- |
| Audio overview | WAV, MP3, AAC, M4A, FLAC, Ogg, Opus |
| Video overview | MP4, WebM |
| Presentation | PPTX without macros, PDF, structured Studio deck JSON |
| Generated image | PNG, JPEG, WebP |

Each saved version can reference one original up to 128 MiB. Studio deck JSON allows 4 MiB for structure and text. The complete encoded file including media must fit the same 128 MiB limit. Chatbook copies the original into WorkspaceDB and can save a copy to an existing local folder even while offline. Open received files only if you trust their source. The server resolves its stored audio and generated video and image outputs under the owner account. Native structured presentations export the referenced version as JSON with slide text, speaker notes, images and narration. The saved Studio rendering travels alongside it. Generator jobs, specialist IDs and external asset references stay with their owner.

### Saved versions and restore

[Browse and restore saved outputs](../User_Guide/research_workspace.md#saved-output-history) on both products. Upgrade both before syncing edits. All eight text types use the Studio artifact selection, including [mind maps, timelines and data tables](../../backlog/decisions/391-studio-text-history.md). Audio, video, generated images and file presentations use the Studio file selection. A conflict decision applies to the whole history, including earlier files. Save any copies you need from the other side before resolving it.

The current snapshot and up to 4,096 prior versions share the 4 MiB record limit. Distinct originals share a 256 MiB transfer budget per card. Identical bytes transfer once per exchange of that card. Save a separate output if the next version would exceed the limit. If a source, Media association or original is missing, recover that dependency before retrying sync. Removing a card sends a tombstone without prior content.

[Decision](../../backlog/decisions/390-studio-artifact-history.md) · [Text and Study verification](../../Tests/Sync_Interop/test_research_studio_live.py) · [Original file verification](../../Tests/Sync_Interop/test_research_studio_files_live.py)

### Editable projects

A Studio JSON presentation is [editable in both products](../User_Guide/research_workspace.md#editable-presentation-projects) under the existing file selection. The first workspace edit of a generated card takes its pinned slide version as the starting point. The project keeps the same card identity, source links and any separate card text. The server retains the original Slides record, its history and output library. The server allows changes to drafts only. Reopen a stale project before saving. Concurrent changes across devices go to review as whole presentations, including their media.

[Decision](../../backlog/decisions/386-editable-studio-presentations.md) · [Paired project verification](../../Tests/Sync_Interop/test_research_studio_project_live.py)

[Presentation history and restore](../User_Guide/research_workspace.md#presentation-version-history) shares the same Studio files enrollment, size limits and conflict decision. Upgrade both products before editing. A legacy JSON project starts at version 1. `history.versions` stores earlier deck structures in ascending order. Current assets stay in `assets`, and `history.assets` retains only older originals that no current slide uses. There is one verified copy per digest per file. The owner checks the card revision independently of the selected project version. A restore never rolls the card revision backward. [History decision](../../backlog/decisions/389-studio-presentation-history.md)

[Link media in Chatbook](../User_Guide/research_workspace.md#images-and-narration-on-individual-slides) or save a version with linked media in server Slides. Each slide can have up to ten PNG, JPEG, WebP or GIF images of up to 5 MiB each and one narration of up to 50 MiB in any audio overview format. The deck stores shared bytes once. A change transfers a complete new revision. Ensure both products support [linked decks](../../backlog/decisions/385-studio-linked-presentations.md) before syncing them.

Missing originals, inconsistent media links, unsupported formats and unresolved source links can prevent transfer of the affected item. Check the original and sync Media and workspace sources first. After a connection failure, run Studio sync again. A stale or incomplete file cannot replace a saved revision.

[File decision](../../backlog/decisions/384-research-studio-files.md) · [Paired file test](../../Tests/Sync_Interop/test_research_studio_files_live.py)

## Research Quick Notes

Enable and sync **Database Notes** and **Owned workspaces** with the same personal home on each Chatbook. In the Default workspace, open **Settings → Overview → Research Quick Notes…** and enable it. Run Database Notes sync for text and Quick Notes sync for workspace links and tags. When first linking populated libraries, run both controls again so each can see the Notes imported by the other.

Quick Notes require a home that can verify its independent Notes deletion ledger. PostgreSQL installations using a restricted role that cannot inspect deletion dependencies leave the exchange unavailable.

Existing Notes with identical text keep their own identities. A Note explicitly linked to two workspaces shares its title, body and ordinary tags. **Remove link** in a server workspace keeps the Note in the library and its other workspaces. Confirmed **Delete forever** in the Notes library applies to all enrolled replicas, including returning devices.

An unresolved source or message reference holds that workspace’s Quick Notes for review. Sync the relevant sources and Research workspace Chat first. A missing or deleted message cannot establish a link. The Note stays in the library. Open **Review Quick Note changes…** to inspect competing edits. Older browser Notes identified only by workspace-name tags remain searchable. Saving a Note in the selected owned workspace establishes an explicit link.
