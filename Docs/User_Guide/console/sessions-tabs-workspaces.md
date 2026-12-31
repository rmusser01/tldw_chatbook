# Console sessions, tabs & workspaces — run several chats side by side and keep them organized

## What this page is for

The Console can hold many conversations at once: tabs run chats (and their
agents) in parallel, the conversation browser in the left rail finds and stars
past chats, and workspaces group related conversations into separate contexts.
Reach for this page when you want a second chat running while the first one
streams, when you need to dig up an old conversation, or when one "Default"
pile of chats stops being enough.

## Getting there

Open the Console screen (see [Console](../console.md) for navigation and the
layout tour). Everything on this page lives in two places:

- The **tab strip** — the row of tabs directly under the
  "Conversation" title above the transcript.
- The **"Console context"** rail on the left — its separate **Workspaces**,
  **Conversations**, **Character**, and **Details** sections. If the rail is
  collapsed, click the **Context ▸** handle at the left edge to open it when
  the viewport can retain a usable transcript.

## Layout tour

![Console tab strip with the fleet coach-mark](../images/console/tabs-coachmark.svg)

**Tab strip.** Each open chat is a tab. A tab's label starts out as
"Chat 2"-style and takes the text of the first message you send. Labels are
trimmed to about 19 characters — hover a tab to see the full title. Each tab
has a "✕" close button, and the strip always ends with a "New tab" button and
a "Temporary" button (a chat that is never saved locally and records no
traces). A temporary tab's label starts with ◌, and its status strip reads
**Temporary · not saved · traces off**; once you turn Capture On for it (This
conversation, or Next send until that send goes out) it reads **Temporary ·
not saved · capture on**, because its sends then pause to ask. Hovering the
tab ends with the same words. Activating that segment saves the chat, which
then follows your Capture setting — see
[Semantic trace capture](semantic-trace-capture.md).
Tabs that are running an agent show a marker glyph before the label:
● running, ◆ needs approval, ✓ finished, ✗ failed — the mark clears once you
visit that tab (see [Agent runs & tools](agent-runs-and-tools.md)).

The first time you open a second tab, a one-time coach-mark appears under the
strip: "Each tab runs its own agent — up to 3 in parallel (change in
Settings > Console Behavior)." Dismiss it with its "✕". The "3" is the
default limit — the banner shows whatever your configured limit is.

**Workspaces section** (left rail). Shows the active workspace on one compact
line, keeps **Switch**, **New**, and **RAG** together, and renders every
named workspace in a native Tree with its conversations as children. The
built-in Default workspace is intentionally absent from the Tree; **Switch**
is the route to it. **RAG** narrows retrieval to the active workspace's
items — see [Context & RAG](context-and-rag.md).

**Conversations section** (left rail). A separate **Filter visible titles**
box with **Clear**, a **New conversation** button, and a flat list containing
only Default-workspace and unassigned conversations. A conversation assigned
to a named workspace appears under that workspace in the Tree instead, never
in both places. Character conversations never appear in this list — they
belong to the Character section below (or to their workspace in the Tree,
when they were created inside one). Starred entries sort first inside their
one owner; starring is a property and action, not a duplicate Starred group.

Conversation rows use the same compact rhythm as workspace rows. Their right-hand
icon opens the action menu; focus a row and press `m` for the same menu. Escape
returns focus to that row. **Icon and colour…** lives in this menu beside
Favourite, status, rename, and other existing actions.

**Copy as ▸** exports the chat as Markdown. **Clean markdown** and **Full
transcript** copy it to the clipboard. **Save .md…** asks where to save the
Clean version; the path starts as a file named after the chat in
`~/Downloads`. Press Enter or **Save** to write the file, and a notification
names the file and the folder it went to (a bare file name is saved in the
folder the app was started from). Esc, **Cancel**, or a click outside the
prompt closes it without writing, and focus returns to the row you opened the
menu from — that chat's row even if the list reordered meanwhile, or the row
now in its place if the chat has left the list. If the file cannot be written — for example the folder is
read-only, or part of the path is a file — a notification names the path and
the problem, and the Console stays open.

Choose **Mark as unread** on a saved chat to keep a local reminder. It remains
unread while you stay in the chat, reopen its menu, or click its current row.
Leaving and explicitly reopening the chat clears the reminder after the chat
successfully appears. Automatic restoration and failed navigation do not clear
it. **Mark as read** clears it directly. These reminders do not acknowledge
background-run receipts and do not sync to another device.

The right-hand icon temporarily replaces the custom chat icon when attention is
needed: approval ✋, blocked ⛔, failed ✗, running ⟳, paused ⏸, stopped ⏹,
unread ✉, or new result ready ✓. A bell 🔔 means background activity ended but its
outcome is unavailable. Urgent states take precedence; the menu and tooltip
explain simultaneous states. The custom icon returns when overrides clear.
ASCII glyph mode uses explicit text such as `[approve]`, `[failed]`, and
`[unread]`. Collapsed workspaces and capped lists retain a hidden-attention
indicator. Unread labels in Ctrl+K do not change result membership or ordering.

**Character section** (left rail). Shows up to four local character cards or
unavailable-character groups, with up to five recent saved conversations in
the one expanded group. Its header names the current character and its chat
count. With no current character (a persona or generic chat) it names none:
"Character · none" while other characters' chats are listed, otherwise
"Character · No chats". If the current character's card is no longer
available (deleted, for example), it reads "Character · <name> · unavailable".
Only global and Default-scope character
conversations are listed and counted here: a character chat created inside a
named workspace stays under that workspace's node in the Tree — the same
one-owner rule the rest of the rail follows. Search returns at most eight
saved local character
conversations and never sends titles or transcript text to a network service.
Each search result keeps its title, character name, and Local/age metadata
on separate lines so the metadata remains readable in the narrow rail.
If you go to another chat while a character chat is still opening, you stay on
the chat you went to.
While a reply is running, the section checks saved character chats for
changes about once a second (a different open chat or character is picked up
at once), and it catches up as soon as the reply ends. When one of these
checks finds new or changed saved chats, the list usually updates in place
without first showing "Refreshing local character chats…". While the section
is collapsed, those checks still run but the hidden list is not redrawn;
expanding the section shows the latest result straight away. An open search
stays open through these checks, and through opening one of its results: the
text you typed is kept and the results are updated to match the saved chats.
Clear the box or press Escape to return to the list. **Retry** reloads
directly and shows "Refreshing local character chats…" while it works, or
"Searching local character chats…" when a Context search is active. A reload
that is interrupted before it finishes, or whose chat or data profile changes
while it reads, clears "Refreshing local character chats…", and the next check
loads the list again. An interrupted search shows "Could not search local
character chats" with **Retry** for the same query.
The first search in a profile builds a local search index. Results for the
last text you typed appear when that build finishes; until then the section
shows "Searching local character chats…". If Roleplay or another running copy
of the app is building the index, the section shows "Character chat search is
rebuilding" instead; press **Retry** once that build has finished.
When a Context search is active, **Continue search in Character chats** opens
that same validated query in Ctrl+K's complete local Character-chat results.
Enter or double-click opens an exact saved conversation in its Console tab;
single-click selects it. **View all N in Roleplay** opens that character's
complete saved history. A current card with no saved chats offers **Start in
Console**, while the overall empty state offers **Open Roleplay**. Chats whose
card was deleted or cannot be identified are never guessed open: use **Repair
in Library**, or **View all N in Library**, to resolve them. If opening a chat
or preparing its Library repair or details is interrupted, the section shows
the same "Could not …" line with **Retry** as when it fails; an interrupted
repair opens nothing in Library. Turning off
`show_character_avatar` hides only the image; these navigation controls remain.

**Details section** (left rail, collapsed by default). Status lines for
"Storage", "Sync", "Local file tools", "Server", and "ACP", plus a "Handoff" list.
On a local-only setup the server lines collapse into one line:
"Server features (sync, handoff, ACP): not configured. Chats stay local."

## Features & controls

### Tabs

| Control | What it does |
|---|---|
| "New tab" (strip or control bar) / Ctrl+T | Opens a fresh chat tab, with its own empty draft in the composer straight away |
| Click a tab | Switches to it at once, even while another tab's agent is running: the tab lights up and its own draft is in the composer before anything else repaints, and the composer keeps the keyboard, so you can type straight away. A second click on the active tab opens "Rename Chat Tab" |
| Middle-click a tab | Closes it, exactly like its "✕", without switching to it first |
| "✕" on a tab | Closes it at once when nothing would be lost — a saved, idle chat or a blank tab. Console's own rows (command output such as `/help` or `/doctor`, and error notices) are never counted as loss. If closing would discard something (unsaved messages, an unsent draft, pending attachments, an unsent turn waiting on the shelf, a live agent run, delegated sub-agents, queued prompts), a dialog naming the tab first shows only what closing would discard or cancel, including pending approvals, questions, chat-creation confirmations, skill confirmations and worktree-merge confirmations: "Close" closes the tab, "Stay" keeps it |
| Alt+1 … Alt+9 | Jumps straight to tab 1–9 |
| Marker glyph (● ◆ ✓ ✗) | That tab's agent-run status — clears when you visit the tab |

Once a tab starts closing, pending requests to create another chat are declined, and previously confirmed requests cannot start from that tab. A creation still in progress cannot open a new tab after its source closes.

Each tab keeps its own unsent draft: switch tabs mid-thought and the
half-typed message is still in the composer when you come back. Keys you
type straight after clicking a tab go into that tab's draft, even if the
click is still being handled, and never stay behind in the tab you were on
before you clicked. If you click two tabs in quick succession while the
Console is still busy switching, text typed after the first of those clicks
can land in either of the two tabs you clicked, even text typed after the
second click; it never stays in the tab you started from, it is never lost,
and each tab keeps its own draft. Clicking a tab, its "✕", "New tab" or
"Temporary" leaves the keyboard in the composer, so a letter typed next is
text, not a shortcut. A message is only ever sent to the tab on screen. If
you press Enter while the composer has not yet caught up with a switch,
nothing is sent: a "Still switching chats" notice appears and your draft
stays where it is. **Redirect** is stricter: it only uses the draft of the
chat whose run it corrects, and otherwise shows the same notice.

### "Switch Session" (Ctrl+K)

Ctrl+K is an operational switchboard for open Console agents and saved local
conversations. It opens immediately in **Active**, ordered as **Waiting for
you**, **Working**, **New results**, **Current**, then **Other open**. Each
result names both its state and destination; multiple signals for the same
conversation collapse into one row with a `+N` count rather than producing
duplicates.

Start typing to filter the safe session metadata shown in the switcher. Search
understands literal title text, `workspace:<name>`, and state filters including
`is:waiting`, `is:working`, `is:new`, `is:current`, `is:open`, `is:saved`,
`is:running`, `is:approval`, `is:queued`, `is:failed`, `is:finished`, and
`is:unavailable`. The phrases "needs attention", "waiting on me", and "new
results" are friendly aliases. Search never reads transcript bodies, creates
embeddings, or sends a network request.

Operational filters intentionally overlap: `running` and `queued` both route
to the complete **Working** group, while a resumed persisted conversation can
match both `saved` and `open`. This keeps a lifecycle detail from hiding an
otherwise relevant agent or destination.

When a nonblank Active search has no match, the switcher automatically widens
that search to local **History** and labels the widened scope. Press **Shift+F3** (or
choose a mode button) to cycle **Active**, **History**, and **Character chats**.
Active and History share one query. Character chats keeps its own Keyword query,
never widens a zero-match search, and searches local chats in the current Data
Profile only—no remote results, embeddings, or Meaning mode. Its rows show title,
character, state, and relative age; only the selected row's matching excerpt and
absolute update time appear in the fixed detail area. History and Character chats
load at most 50 rows per page. Previous/Next and the internal result scroll keep
the complete switcher within 35 terminal rows and retain four two-line results at
52×20.

Character Keyword queries accept up to 200 characters without control characters;
Active and History retain their separate 512-character limit. Context hands off
only a query accepted by the Character Keyword boundary.
The first Character chats search in a profile builds the local search index. The
switcher shows "Searching local chats…" until that build finishes, and you can keep
typing or press **Esc** meanwhile. "Keyword search rebuilding" means that Roleplay or
another running copy of the app is building the index; press **Refresh results** once
that build has finished.

In Active with a blank query, **Enter** opens the most recently used *other* tab, making
Ctrl+K then Enter a fast two-tab toggle. Once you type a query or use ↑/↓,
Enter opens the highlighted committed result; pointer activation follows the
same target. **F2** renames only a focused open-agent result—focus the row with
↓ first—and never falls back to an unrelated tab; it does nothing in Character
chats. Opening a Character chat keeps Ctrl+K mounted during cancellable
preflight, changes to a non-cancellable finishing state at commit, and closes
only after the exact conversation is visible. **Esc** or the always-visible
**Cancel** button closes without switching or marking anything seen; during
Character preflight it cancels the open, while a finishing commit must settle.

Unavailable Character rows offer **Open Library** for the exact local chat.
The switcher stays open while Library checks that exact local selection and pending
saves. Cancel stops that attempt without losing the query or highlighted row;
Finishing begins only after admission and cannot be cancelled. Transcript rendering
then continues in Library for the admitted conversation.
Library Back returns to Console Context Character where supported, with Console's
visible fallback at narrow widths. It does not restore the previous switcher visit;
a fresh Ctrl+K starts in Active.

Unseen successful results show a compact outcome notice at the exact
destination and are marked seen only after that notice visibly loads. Failed,
stuck, stopped, and cancelled results remain unseen until you choose **Mark
seen** in the destination notice. If a temporary session disappeared, Active
shows **Session unavailable** with its own receipt-keyed **Mark seen** action;
it never guesses another destination. If local activity receipts are
temporarily unavailable, the status is reported honestly while open agents and
History remain usable.

### Conversations (Default and unassigned)

| Control | What it does |
|---|---|
| "Filter visible titles" + "Clear" | Filters only Default and unassigned conversations, by **title**. Case is ignored for plain A–Z letters; for accented letters, type the case the title uses. The match count follows the same title rule; when more titles match than the list has room for, it reads "N matches. Showing K of N". It does not look inside messages: use **Search all chats…** or Ctrl+K for that. The box keeps your text, its case and the cursor while results update, so you can keep typing through a search. "Clear" empties it without changing Workspaces search |
| "New conversation" | Starts a fresh conversation |
| Conversation row | Click to open it in the Console |
| "☆" / "★" | Stars or unstars the conversation; starred rows sort first in this same list |

Conversation rows are grouped under **date headers** — Today, Yesterday,
This week, Older — computed from each chat's last activity, so a long list
reads chronologically at a glance. A header appears only when a chat in
that bucket is visible, and the headers stay in place while a search filter
is active (the list keeps its recency order under a filter, so the buckets
stay truthful). Because starred rows sort ahead of unstarred ones, a
starred older chat can pull its date bucket above newer unstarred chats —
the headers follow the list you see, not the calendar.

### Workspaces

**Default Persona.** The shared New Workspace dialog lets you create a workspace
Agent, choose a saved Persona, or select **None**. The Console's **Details →
Default Persona…** control and **Settings → Workspaces** edit the default for
future new conversations. Read and write memory requires explicit confirmation.
Choosing None stays cleared after restart; automatic setup does not recreate it.

New chats, temporary chats and the first chat opened in a workspace use its
available default once. An explicit Persona or None choice wins. Existing,
copied and moved conversations keep their assignment when the default changes.
If a saved default is unavailable, Chatbook reports it and starts with None.

| Control | What it does |
|---|---|
| "Switch" / Alt+W | Opens "Change Workspace" — "Switching changes Console context only; Library and Notes stay globally visible." Click a workspace to activate it; the active one is marked "(current)" and the built-in one is listed as "Default (everyday chats)" |
| "New" | Opens the "New Workspace" dialog — see below |
| "Rename" (in the switcher) | Opens "Rename Workspace" — edit the name, then "Save" |
| "Archive" (in the switcher) | Opens "Archive workspace?" — "Its conversations stay saved and remain visible in Library; the workspace disappears from the switcher and the Console browser." Confirm with "Archive" |
| "RAG" | Narrows retrieval to this workspace — see [Context & RAG](context-and-rag.md) |
| "Search workspaces" | Searches named workspace names and their associated conversation titles independently of Conversations search. The box keeps your text, its case and the cursor while results update, so you can keep typing through a search. Delete the query to clear it |
| Up/Down, Page Up/Page Down, Home/End | Navigates and pages the native Tree |
| "Load more…" / "Retry" | Loads the next bounded page for that workspace or retries a failed page without discarding settled children |
| "Star" / "Unstar" or `s` on a conversation leaf | Changes its starred property in place; starred leaves sort first inside that workspace |

The Tree deliberately separates the row you are inspecting from the Console
context that is already active:

| Interaction or state | What it means |
|---|---|
| Single-click a workspace or conversation | Selects the row without activating it. A collapsed workspace also expands so its children are visible; clicking an expanded workspace does not collapse it. |
| Double-click the selected workspace or conversation / Enter | Activates that workspace or opens that conversation. Both clicks must belong to the same stable row; a reflow cannot retarget the gesture. |
| Disclosure marker / Space / Left / Right | Toggles, collapses, expands, or moves through workspace branches without activating a different Console context. Collapsing a workspace that holds the selected row selects the workspace. |
| "Load more…" / "Retry" | Runs immediately; these action rows do not require a select-then-activate step. |
| `▌` selected, `●` active workspace, `›` active conversation | `▌` is the Tree row currently prepared for Enter or double-click. `●` and `›` identify the workspace and conversation that already own the Console session; selection alone does not move them. |
| Full-label help | Pointer hover describes the row under the pointer: the full label of a workspace, status or error row when its painted text is cut off, or a chat's title and any state its icon shows. The `m` menu key acts on the selected row, so only the selected chat's help offers it. If rows move under a still pointer, the help returns to the selected row until the pointer moves. With the Tree focused, F1 shows the complete selected label and the click, Enter, Space, Left, and Right grammar. |
| Settings > Console Behavior > Rail layout scope | **Global** is the default and keeps one arrangement across workspace switches. **Per workspace** restores and keeps each workspace's existing saved arrangement. |
| What the selected layout scope saves | Whether the Context and Inspect rails are open, direct section disclosures (including **More**), and explicit rail-open behavior markers. Compact responsive collapse may temporarily override the rendering without rewriting those choices. |
| What it does not save | Local or outer scroll positions, Workspaces search disclosure, Tree selection, pointer tooltip, and focus are transient. Switching layout scope neither deletes the inactive scope's records nor turns those transient states into preferences. |
| Pinned Inspect summary | `What happens if I send now?` stays above Inspect scrolling and reports six fixed rows: its heading plus **Where**, **Scope**, **Run**, **Sources**, and **Approvals**, all from the same Console snapshot. On a short terminal (the rail below sixteen rows, which includes 80x24) it shrinks to two rows — the heading and **Run**, which already rolls up the other four — so the scrolling body keeps room for a whole section. The heading says so: it reads `If I send now? · +4 more`. The four hidden facts stay complete in the block's tooltip and, with the block focused, in **F1**. While a turn is in flight, **Run** reads **Running** (or **Waiting for approval** while a card waits on you) and the Run section's **Provider** row stays **ready**; **Blocked** and "Provider setup needed" are reserved for a genuine provider or source problem, and the blocked row says what to fix. |
| Inspect **More** | Empty Tools, Approvals, and Artifacts groups stay under **More**. A nonzero, pending, blocked, available, or otherwise actionable group promotes into the main Inspect sequence; collapsing More never hides an actionable group. |

Workspaces search can reveal matching conversation results whose parent branch
was closed. Those temporary disclosure changes are discarded when the search
is cleared, restoring the exact disclosure state from before the search.

Context preserves complete reading bodies up to 15 rows for Model, Agent, and
Details; 20 for Workspaces and Conversations; and 35 for Character.
Longer sections scroll locally, while **▼ more sections — scroll** means to
scroll the outer rail to reach complete later sections. Inspector sections keep
their separate 20-row ceiling. Character art remains centered and complete with
its aspect ratio preserved: it only scales down to fit and is never stretched,
cropped, or enlarged merely to fill the 35-row body.

**The "New Workspace" dialog** is the same creation dialog Settings ▸
Workspaces and Library use. It opens with a **name** prefilled "Workspace N"
(edit or keep it), an optional **folder** field with a **Browse…** button
(opens a directory picker) and an **Add folder** button — each folder is
validated as you add it (must be a real, existing directory; not your home
folder or filesystem root; not this app's own data, configuration, or
credential directories — or a folder that contains or sits inside one; not
nested inside/around a folder already in the list) and rejections render
inline without closing the dialog. Folders bind
**read-only** (change that later in Settings ▸ Workspaces). A **"Switch to
this workspace"** checkbox, checked by default, controls whether Create also
activates the workspace; unchecking it creates the workspace without
switching Console to it. **Escape cancels the dialog — nothing is created.**
A name that collides with an existing workspace renders inline and keeps the
dialog open.

If a folder you add contains a `.SKILLS/` project skills folder, its row in
the list gains a "— contains N project skill(s)" annotation. After Create
finishes (the workspace is created either way), a separate import prompt
offers to bring those skills into your skill library — see
[Project skills](../library/skills.md#project-skills-skills) for the full
convention and what "trust-pending" means for an imported skill. Declining
here or at app startup is remembered per project, so you're not asked again
until the project's skill set changes.

The built-in Default workspace has no "Rename" or "Archive" buttons. If you
archive the workspace you are in, the Console switches back to Default.

Activating a workspace from Settings ▸ Workspaces or Library (its "Create
local workspace" flow, or "Set active") doesn't touch the Console screen
directly — but the next time you visit Console, it picks up the change and
switches its own session to match, the same as if you had switched with
Alt+W.

### Session project folders

Every live Console Chat starts with its own private temporary scratch space.
Creating or sending a Chat never asks for a folder. Relative local file-tool
paths use that scratch space, and closing then reopening a saved conversation
starts with a new empty scratch space. Scratch is removed with ordinary
best-effort deletion; it is not secure erase, and a hard process or OS crash
can leave unreferenced temporary residue that later Chatbook processes never
discover or attach.

A named Workspace may add explicit folder bindings to its Chat's private
scratch authority. Ordinary file tools use scratch when the Workspace has no
saved folders. Built-in file tools can use private scratch plus the
Workspace's live bound folders. Local `fs_*` and Git tools use private scratch
unless project instructions explicitly select one binding; that selected
binding then remains their single working root and keeps its read-only or
read-write guard. In plain chat both are off until you turn them on: the
local `fs_*` and Git tools come with **Full agent tools**, and each built-in
file tool has its own switch, under **Settings ▸ Tools & MCP ▸ Servers ▸
built-in row ▸ Tool gates** (see
[Agent runs and tools](agent-runs-and-tools.md#what-plain-chat-offers--the-light-tool-surface)).

Project instructions are local per-session state. A new session starts
enabled and asks you to choose when more than one eligible local-filesystem
binding exists; exactly one eligible binding may be selected. That binding is
both the instruction authority root and the working directory for local
`fs_*` and Git tools. Chatbook never searches global or personal
instruction files and never ascends above the selected root.

When project instructions are disabled or no project folder is selected, local
`fs_*` and Git tools return to this Chat's private scratch space. The legacy
`[console] workspace_root` setting remains available to non-Console callers;
it never grants a Console Chat access, and Console does not fall back to the
app's startup working directory. Bindings marked read-only expose only
read-capable tools. Folder names and instruction contents are not synchronized;
the local control fields stay with the local conversation record.

Whichever root is in effect, some paths inside it are still refused: your SSH,
GPG and cloud-provider credential directories, Chatbook's own `config.toml`,
its permission store, and its databases. A tool asking for one of those is
answered with "protected path", even when the root you chose contains it — so
a session rooted at your home directory cannot read `~/.ssh/id_rsa` or rewrite
the file that records which tools you approved.

#### Search other folders for this turn

In a named workspace with **Full agent tools**, ask the assistant to find a
file by name or contents. The workspace can start with no saved folders.
When Console asks where to search, add the folders you want to share using
the path field, **Browse…**, or a shortcut. Use Tab to move through the card
and the arrow keys to scroll through the full paths and model destination.

Choose **Allow search and read** to cover those folders and their subfolders
for this turn. The assistant can refine its search and read matching files
within that selection. A new folder needs its own review. If you deny an
expansion, the folders you already approved remain available for the turn.
Stopping the turn ends access. Excerpts and relative file paths can go to the
reviewed model and may be saved with chat history and enabled trace capture.
The search can report partial coverage when it reaches a work limit or
encounters unavailable files.

The assistant can also propose **Pin folder**. This separate review names
the folder and workspace and gives read-only access for future turns.
If the workspace has enabled Change Review, Console explains that saving the
pin can start preparing a local snapshot. Choose **Skip** to continue without
saving it. Manage saved pins in **Settings → Workspaces**.

#### Exclusions

A folder binding can also carry **exclusions**: exact paths inside that
folder that the agent cannot see at all. Excluding a path hides it from
every agent file tool — reads, writes, edits, stat, and directory listings
alike — and keeps it out of Git results, no matter whether the binding is
read-only or read-write. The agent is told the path is protected, in the
same words used for Chatbook's built-in protected paths, so it cannot tell
an exclusion from a system rule or learn that the file exists. Exclusions
are yours alone: in the Console files modal the entry stays visible with
an "[excluded]" badge, and you can un-exclude it at any time.

You can mark exclusions from two places:

| Surface | How |
|---|---|
| Settings ▸ Workspaces | Each folder binding row lists its exclusions with an "Unexclude" button each, plus an input labeled `path/to/exclude (relative to folder)` with an "Exclude" button to add one. |
| Console files modal | Select an entry in the bound folder's tree and press `x` to exclude it; press `x` again on a badged entry to un-exclude it. |

Paths are exact and binding-relative — `secrets`, `notes/private.md`, not
patterns like `*.key`. A path does not have to exist yet: you can exclude
`secrets/api-keys.env` before you ever create it, and it stays invisible
once it appears. Excluding a directory covers everything under it.

Timing within a running chat: an exclusion you add takes effect on the
agent's **next tool call**, even mid-run; removing one takes effect only
for **new runs**. In the files modal, un-excluding a path covered by
nested exclusions peels off the deepest layer first — if a parent
exclusion still covers it, the status says it is still excluded and you
can un-exclude again to remove that layer.

### Details

Open the "Details" header in the left rail to see where your chats live:
"Storage" (local database status), "Sync", "Local file tools", "Server", and "ACP"
lines (for example "Sync: Off", "Server: Not configured"), and a "Handoff"
list that reads "No handoff package is ready." until a handoff package
exists. If none of the server features are configured, the section shows the
single summary line quoted in the layout tour instead.

For Chats, the file row reads **Private scratch**. A named Workspace with live
folder bindings reads **Private scratch + N folders**. A missing binding is
reported separately instead of making the scratch status look unavailable.

## Common tasks

**Open a second tab and run both**

1. Press Ctrl+T (or click "New tab"). A "Chat 2" tab opens.
2. Send a message — the tab label takes your first message's text, and the
   reply runs independently of the other tab.
3. Switch back with Alt+1 (or click the first tab). A ● marker on the other
   tab means its run is still going; ✓ means it finished while you were away.

Each tab's private scratch is independent. A relative file created in one Chat
is absent from the other, even when both tabs resume the same saved
conversation.

**Rename a tab**

1. Click the tab to make it active (skip if it already is).
2. Click it again — "Rename Chat Tab" opens.
3. Type the new name and confirm.

**Find an old conversation**

1. Press Ctrl+K, press Shift+F3 for **History** (or type a title and let a zero-match
   Active search widen automatically), then press Enter to open the highlighted
   match — or,
2. For a named-workspace conversation, search in **Workspaces**, disclose its
   parent if needed, and select the conversation leaf.
3. For a Default or unassigned conversation, filter **Conversations** by its
   title and select its flat row. (To find it by something said in it, use
   **Search all chats…** instead.)

**Star a conversation**

1. Find it under its named workspace in the Tree, or in the flat
   **Conversations** list when it belongs to Default or no workspace.
2. Use **Star**/**Unstar** (or press `s` while its Tree leaf has the cursor),
   or click the flat row's "☆"/"★" control. The row stays in the same owner
   and moves within that owner's starred-first order.

**Create and switch to a new workspace**

1. In the **Workspaces** section, click "New" — the "New Workspace" dialog opens
   with a prefilled "Workspace N" name.
2. Optional: edit the name, and add a project folder (type a path or click
   "Browse…", then "Add folder") so agents have file access there.
3. Leave "Switch to this workspace" checked and click "Create" — the
   workspace is created and becomes active; new chats now land in it. A
   toast confirms the switch even if the Workspaces section is scrolled out of
   view.
4. To go back, press Alt+W (or click "Switch") and pick
   "Default (everyday chats)".

**Create a workspace without switching to it**

1. Click "New", fill in the dialog as above, and uncheck "Switch to this
   workspace" before pressing "Create".
2. The workspace is created (with any folders bound) but Console stays on
   its current workspace; a "Created \<name\>." toast confirms it.

**Cancel a workspace creation**

Press Escape (or click "Cancel") anywhere in the "New Workspace" dialog —
nothing is created, no matter what you had typed or added.

## Persistent Terminal sessions

The pinned **Context** rail includes a Terminal row, and the command palette
contains the same open action. This opens a dedicated user-only workspace for
up to four app-global sessions. **New**, **Rename**, **Focus**, **Close**,
cleanup **Retry**, and **Jump live** act on the retained session owner rather
than a particular conversation screen, so navigation and recomposition do not
restart or discard a running shell.

Terminal requires the shared saved raw-CLI unlock and its own per-launch arm.
It is a real host terminal, not a Workspace tool: the active Workspace or home
directory is only its starting directory and provides no confinement. See
[Persistent Terminal: user-only interactive PTY](agent-runs-and-tools.md#persistent-terminal-user-only-interactive-pty)
for authority, privacy, limits, key routing, cleanup, and platform support.

## Keyboard & commands

| Key | Action |
|---|---|
| Ctrl+T | New Console tab |
| Ctrl+K | Open the Active/History/Character chats switchboard |
| Ctrl+K, Enter | Toggle to the most recently used other open tab when the query is blank |
| Shift+F3 (in switcher) | Cycle Active/History/Character chats; Active and History share a query while Character chats keeps its own |
| F2 (focused open-agent result) | Rename that exact open tab |
| Alt+1 … Alt+9 | Jump to tab 1–9 |
| Alt+W | "Change Workspace" switcher |
| Alt+I | Open the Inspect rail and move focus into it; press again to close it. Works at every terminal width, including below 84 columns where the rail's handle is hidden |
| Tab / Shift+Tab | Move within the Console region you are already in — the composer's controls, the Context rail, the transcript, or the Inspect rail. Tab deliberately does **not** cross between them; **F6** / **Shift+F6** do, and **Alt+I** enters the Inspect rail directly |

Everything in the Inspect rail that Tab can land on shows where focus is
without relying on colour alone. Buttons — the rail header, section
chevrons, "Refresh", "Search Library", "Narrow…", **More** — take a solid
accent edge (`█`) down their left side; the collapsed rail's handle takes
the same edge on its right, where it has room. A focused row is wrapped in
corner brackets (`┌ … ┐`) instead, which is what tells "this row has focus"
apart from "the whole list has focus" — the scrolling body draws the `█`
edge alongside every one of its sections. The pinned send summary is drawn
in a full accent box.

## Related settings & docs

- **Settings > Console Behavior** → "Parallel agent runs" → "Max parallel
  agent runs" — the cap the coach-mark quotes (config key
  `[console] max_parallel_runs`, default 3).
- [Console overview](../console.md) — the full screen tour.
- [Agent runs & tools](agent-runs-and-tools.md) — what the ● ◆ ✓ ✗ markers
  mean in detail, approvals, and the run log.
- [Context & RAG](context-and-rag.md) — RAG scope and staged context.
- [Context & RAG: Project instructions](context-and-rag.md#project-instructions)
  — discovery, consent, status, budgets, and warnings.
- [Guide index](../index.md) — global keys and navigation.

## Quirks & troubleshooting

- On a fresh profile only Default exists, so workspace switching is
  unavailable — the "Switch" button is disabled and hover shows why
  ("Add another workspace before switching."). Click "New" first.
- Closing a tab asks for confirmation only when something would be lost;
  saved history always stays in Library, so a saved, idle chat closes at
  once.
- If a tab cannot be closed, it stays open and an error toast names it and
  gives the reason — for example `Couldn't close tab "Weekly notes": The
  close did not finish. Try again in a moment.` A Temporary chat with a
  pending turn cannot close until you finish or discard that turn. The dialog
  closes so you can resolve the pending work. A temporary cleanup failure offers
  a fresh dialog; another Close click is required to retry.
  When earlier Close cleanup needs recovery, the tab stays open
  and shows `Close cleanup needs recovery. Restart the app before closing this
  tab.` The confirmation flow ends instead of repeatedly asking to retry.
- If the tab closed but the Console could not finish updating afterwards, a
  warning says so (`Closed tab "Weekly notes", but the Console did not
  finish updating`). Should the closed tab still be drawn, clicking its "✕"
  clears it.
- Tab titles truncate at about 19 characters. Hover the tab for the full
  title.
- With more tabs than fit the strip's width, the strip scrolls horizontally
  instead of clipping its controls: the active tab scrolls into view
  automatically, and keyboard focus (or scrolling) reveals the trailing
  "New tab" and "Temporary" buttons.
- The coach-mark only goes away for good when you dismiss it with its "✕" —
  if you close the second tab without dismissing it, it can appear again the
  next time you open one.
- A brand-new conversation can't be starred until it has been sent or saved —
  the star's tooltip says "Send or save this conversation before starring."
- The Default workspace can't be renamed or archived.
- Chats never require a folder. Use a named Workspace only when local file
  tools need access outside private scratch.
- Launching the app from inside a project with a `.SKILLS/` folder can pop
  its own import prompt on startup, separately from anything workspace- or
  tab-related — see [Project skills](../library/skills.md#project-skills-skills).
  Turn it off with `[skills] project_skills_prompt_enabled = false`.

## Archive, find, review and resume a saved chat

In Console context → Conversations, choose **Archive this chat** to put an idle,
saved conversation away. Its messages, branches and workspace are preserved.
The receipt offers **Undo**, **View archived** and **Done**. A chat with a draft,
attachments, unsaved messages, or running/queued work must finish saving or have
that work resolved before it can be archived. An archived open tab remains
readable; restore it before sending again. If you leave Console while the archive
finishes, its completion notice points you to **Archived chats** for recovery.

1. Choose **Archived chats** in Console context, or open the session switcher
   and choose **Archived chats**. Library opens in its **Archived** scope.
2. Search the conversation title or saved message text. **Active**, **Archived**
   and **All** control which conversations are included; switching scope keeps
   the query. Workspace archival is shown separately beside each row.
3. Select the conversation to open its **Read** / **Info** reader. It is
   read-only. Use message navigation and **Find in complete transcript…**, then
   **Find previous** / **Find next**, to inspect the saved transcript.
4. Choose **Restore and resume** to continue the original conversation. If its
   workspace is archived, the confirmation explains that the whole workspace
   will be restored. If its name is in use, choose a replacement name.
5. Console opens the original conversation and saved branch. If already open,
   its existing tab and draft are reused. Type the next message in the composer.

Deleting an archived chat moves it to Trash; its archive flag does not hide it
from deleted-conversation recovery.

**Restore only** returns a chat to active history without switching Console.
**Use as source** adds the selected conversation as source context; use **Resume**
when you want to continue its own history.

If recovery stops after restoring the workspace, the error message identifies
what completed. Choose **Resume** again from Library to retry the remaining
conversation recovery; the restored workspace stays available.

For several conversations, enter **Select**, choose rows on the current page,
and use **Archive selected** or **Restore selected**. The receipt reports actual
changes and any skipped conversations. **Undo** reverses only successful changes;
if a conversation has changed since then, refresh and restore it explicitly.

The quick session switcher searches titles, workspaces and status. Choose
**Search all chats…** to carry that query into Library's full-text search.

## Recover an archived workspace

Open **Switch / Alt+W**, enable **Show archived**, and choose **Restore** or
**Restore as** beside the workspace. The same controls are in **Settings →
Workspaces**. Restoring does not activate the workspace; choose **Switch** when
ready. **Restore as** resolves a name reused by another active workspace.

Archiving a workspace hides the group from normal Console browsing. Its saved
conversations remain in Library, with the workspace marked archived. This is
separate from individually archiving a conversation.

Closing a tab removes the open session. Saved history stays in Library; the
close dialog identifies the tab by its position (Tab 1, Tab 2, and so on,
from left to right) and lists only the consequences that apply: unsaved
messages, drafts, attachments, unsent turns needing attention, live or queued work,
and pending human decisions.
The dialog keeps both actions visible when the terminal is short. Press Shift+Tab
from **Stay** to focus the scrollable consequences, then use arrows, Home or End
to read them. Tab returns to **Stay**. Resizing keeps the same controls and decision.
Closing denies pending tool approvals, cancels unanswered questions and declines
skill, chat-creation and worktree-merge confirmations, cancelling the owning work
without affecting other tabs. Declining chat creation creates no chat. Declining
a merge or discard confirmation performs neither action.

Quitting the app (**Ctrl+Q**, from any screen) closes every open tab, so it asks
the same question for all of them at once. **Quit Chatbook?** appears whenever
closing any open tab would lose something: it adds up the same counts the close
dialog shows for each tab, lists only the ones that are not zero, and names the
affected tabs by those same positions. Tab titles, draft and message text never
appear in the loss dialogs, even for renamed chats. It also reminds you that open tabs are not reopened the next time Chatbook starts;
saved chats stay in the Chats rail. **Stay** keeps every draft, Temporary chat,
staged attachment and unsent turn as it was. With nothing to lose, Ctrl+Q quits
without asking. Command output such as `/help` or `/doctor`, and error notices,
are not counted in either dialog and never make one appear on their own: a
saved chat holding only those rows closes and quits without a question once
its composer is empty. A command that ran, such as `/help`, takes its own
text out of the composer, so Ctrl+Q right after it quits without asking. A
refused or unknown command keeps its text for you to correct, and that text
counts as an unsent draft until you send or clear it (Ctrl+U).

## Assistant recovery choices

Ask an Allowed Console assistant to find saved local archives, or use the
result's **Preview** to inspect the original chat read-only. Chat archival and
workspace archival are separate states. The app offers these choices:

| Chat | Workspace | Confirmation and effect |
|---|---|---|
| Archived | Active or Default | Restore chat. |
| Archived | Archived | Restore chat only, or restore chat and workspace. Chat-only leaves the workspace archived; Open still requires workspace recovery. |
| Active | Archived | Restore workspace. Its other active chats become visible; individually archived chats stay archived. |
| Active | Active or Default | Already available. Open separately; no restoration write is needed. |

Restoration preserves the chat's original identity, messages, branches and
workspace membership. It leaves the current Chat, workspace and unsent draft
in place. **Open** is a separate explicit action that rechecks current state
and resumes the original saved branch; an existing open tab and its draft are
reused when possible. Restore does not send, activate a workspace, copy history
or restart an agent.

If another active workspace has reused the archived workspace's name,
**Restore as** collects a replacement. The final confirmation shows that name;
changing it requires fresh confirmation. A stale or rehomed result requires
**Refresh** instead of silently restoring a different target. Partial outcomes
identify the chat/workspace changes that actually completed and the remaining
action. There is no automatic rollback of a restored workspace.

See [assistant recovery](agent-runs-and-tools.md#find-and-restore-an-archived-chat-with-the-assistant)
for expiry and confirmation, [archive search scope and dates](context-and-rag.md#assistant-archive-recovery-and-library-scope),
and [ADR-166](../../../backlog/decisions/166-agent-assisted-archive-recovery.md).
