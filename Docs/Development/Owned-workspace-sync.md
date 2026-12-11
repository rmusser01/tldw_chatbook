# Sync owned workspaces

On each Chatbook installation, activate your personal home server, switch to the Default workspace, and enroll the device in Manual Sync. In **Settings → Overview → Owned workspaces…**, choose **Enable owned workspaces**. Open the control again and choose **Sync owned workspaces**. Repeat the exchange after editing in either product or reconnecting a device.

The exchange carries each named workspace's name, description and archive state. Open a received workspace in **Settings → Workspaces** or **Research → Workspace → Local** in Chatbook, including while offline. Edit its name or description in Settings and choose **Save details**. On the server, open **Workspaces → Edit**, then **Save metadata**. Clearing the description in either editor clears it on the next exchange. When you edit a workspace you own and share, collaborators see changes through their existing server share. A workspace someone else shared with you stays in the server's **Shared with me** view.

Both libraries can already contain workspaces. Each gets its own portable identity even if another installation used the same native ID. If different workspaces need the same active name, rename one in its library and sync again. Open **Review workspace changes…** to compare edits made independently. Archive and restore retain the workspace identity and existing contents. A workspace that disappeared after server deletion is held for review so reconnecting a device cannot silently recreate it.

If a workspace is held because its metadata cannot be represented, edit the affected record in its own library and sync again. Existing records with an empty name, leading or trailing whitespace, embedded nulls, or more than 64 KiB of encoded metadata are held with their original contents intact.

## Research sources

On each Chatbook installation, sync **Owned workspaces** and **Media files** with the same personal home. In the Default workspace, open **Settings → Overview → Research workspace sources…** and choose **Enable**. Open it again and choose **Sync** after adding, moving, removing, or selecting sources in Research. On the server, open the owned workspace in Research to see the results. For a returning Chatbook, run Media file sync before source sync so it can resolve the references.

The exchange carries membership, manual order, and direct selection. A workspace using all sources by default includes newly attached sources. An explicit selection, including an empty one, survives restart. Removing a source unlinks it and keeps the Media item in both libraries. Edits to an owned shared workspace are visible through the existing share.

Older servers stored a selected flag on each source. On upgrade, a workspace with any deselected source retains its explicit selection. An empty workspace or one with every source selected starts in implicit-all mode because those older records did not record how the selection was made.

The exchange supports up to 4,096 sources per workspace. If any target is missing, trashed, private to the device, or outside the enrolled Media library, that workspace's source list is held together. Resolve the target or unlink it in the originating workspace and sync again. **Review source changes…** compares independently edited lists. Source folders and annotations stay on the device. A workspace with a mixed Notes and Media retrieval scope needs that scope resolved before its direct source selection can travel.

Conversation membership and studio artifacts have separate owners. Folder paths, SSH bindings, tools and sharing permissions are configured by the installation or server that grants them. [Workspace ownership decision](../../backlog/decisions/382-owned-workspace-sync.md)

## Research Quick Notes

Enable and sync **Database Notes** and **Owned workspaces** with the same personal home on each Chatbook. In the Default workspace, open **Settings → Overview → Research Quick Notes…** and enable it. Run Database Notes sync for text and Quick Notes sync for workspace links and tags. When first linking populated libraries, run both controls again so each can see the Notes imported by the other.

Quick Notes require a home that can verify its independent Notes deletion ledger. PostgreSQL installations using a restricted role that cannot inspect deletion dependencies leave the exchange unavailable.

Existing Notes with identical text keep their own identities. A Note explicitly linked to two workspaces shares its title, body and ordinary tags. **Remove link** in a server workspace keeps the Note in the library and its other workspaces. Confirmed **Delete forever** in the Notes library applies to all enrolled replicas, including returning devices.

An unresolved source or message reference holds that workspace’s Quick Notes for review. Sync the relevant sources first. Workspace Chat enrollment is still pending, so Notes with message references stay held. Open **Review Quick Note changes…** to inspect competing edits. Older browser Notes identified only by workspace-name tags remain searchable. Saving a Note in the selected owned workspace establishes an explicit link.
