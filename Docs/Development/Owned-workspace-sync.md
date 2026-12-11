# Sync owned workspaces

On each Chatbook installation, activate your personal home server, switch to the Default workspace, and enroll the device in Manual Sync. In **Settings → Overview → Owned workspaces…**, choose **Enable owned workspaces**. Open the control again and choose **Sync owned workspaces**. Repeat the exchange after editing in either product or reconnecting a device.

The exchange carries each named workspace's name, description and archive state. Open a received workspace in **Settings → Workspaces** or **Research → Workspace → Local** in Chatbook, including while offline. Edit its name or description in Settings and choose **Save details**. On the server, open **Workspaces → Edit**, then **Save metadata**. Clearing the description in either editor clears it on the next exchange. When you edit a workspace you own and share, collaborators see changes through their existing server share. A workspace someone else shared with you stays in the server's **Shared with me** view.

Both libraries can already contain workspaces. Each gets its own portable identity even if another installation used the same native ID. If different workspaces need the same active name, rename one in its library and sync again. Open **Review workspace changes…** to compare edits made independently. Archive and restore retain the workspace identity and existing contents. A workspace that disappeared after server deletion is held for review so reconnecting a device cannot silently recreate it.

If a workspace is held because its metadata cannot be represented, edit the affected record in its own library and sync again. Existing records with an empty name, leading or trailing whitespace, embedded nulls, or more than 64 KiB of encoded metadata are held with their original contents intact.

This selection covers workspace metadata. Research sources and their order, Quick Notes, conversation membership and studio artifacts have separate owners. Folder paths, SSH bindings, tools and sharing permissions are configured by the installation or server that grants them. [Workspace ownership decision](../../backlog/decisions/382-owned-workspace-sync.md)
