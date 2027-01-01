# Research Workspace

Research is Chatbook's workspace for collecting sources, asking grounded
questions, and taking Quick Notes. It opens separately from the durable
Research Runs operator.

## Open Research

- Press **F5** from anywhere to open Research Workspace.
- Choose **F5 Research** in the top navigation bar.
- Open **Ctrl+P** and choose **Tab Navigation: Switch to Research**.

Research has two real screen modes:

- **Workspace** opens the source workbench.
- **Runs** opens the existing Research Runs screen for run lifecycle,
  checkpoints, events, bundles, and artifacts.

Changing modes navigates between screens; it does not embed one in the other.
Saved or programmatic links to the existing `research` route continue to open
Runs.

## Choose the data authority

The pinned **Workspace data: Local | Server** selector chooses the owner for
the workspace catalog, sources, conversations, and notes. When that catalog
contains multiple workspaces, use the workspace picker beside **Manage
Workspaces**.

- **Local** uses this installation's Local Library, Local Notes, and Local
  workspace memberships.
- **Server** uses one qualified server profile, principal, and server workspace.

The two authorities are never blended. Selecting Server does not copy Server
Media or notes into Local databases. If the selected server is missing,
unreachable, unauthorized, or unsupported, Server remains selected and the
screen shows recovery. It does not fall back to Local.

The **Processing** status is separate. Local data ownership does not imply that
future inference will run on-device.

An enrolled **Owned workspaces** exchange lets Local Research open and rename the same named workspace you own on the home server. Open Settings to sync its name, description and archive state. [Sync owned workspaces](../Development/Owned-workspace-sync.md)

### Automatic sync

After enabling the workspace categories you want on this device, choose **Settings → Overview → Automatic Research sync… → Start**. This includes shared workspaces you own. Chatbook checks for edits on both sides after startup and every minute in Server mode from Default. Use automatic Database Notes for Quick Note text and automatic Media for library originals. Opening the same Research sync control shows the last check and lets you stop. [Setup, file choices and review](../Development/Owned-workspace-sync.md#automatic-research-sync)

The status beside the **Research Workspace** title shows **Loading**, **Ready**,
**No workspaces**, or **Unavailable** for the selected authority. When it shows
**Unavailable**, the line below the header explains what to do.

## Manage workspaces

Open **Actions** beside the workspace picker. These commands work in the
authority you selected:

- **New workspace** asks for a name and opens the new workspace.
- **Workspace templates…** offers **Literature Review**, **Interview Analysis**,
  and **Product Brief**. Chatbook creates the workspace and opens a matching
  plan as an unsaved Quick Note. Save the note to keep it.
- **Rename workspace** changes the name.
- **Duplicate workspace details** starts a new Local workspace with the same
  description. Sources, notes, and conversations are not copied. Server
  workspaces do not offer this.
- **Archive workspace** removes the workspace from the picker after you confirm.
  Choose **Archived workspaces** to restore it.
- **Delete in Settings…** opens Settings, where Local workspaces are deleted.
  Server workspaces can only be archived here.

These commands change this device only:

- **Recent workspaces** and **Pinned workspaces** list up to 25 workspaces and
  open the one you choose. **Pin workspace** and **Unpin workspace** control the
  pinned list.
- **Customize banner…** shows a line of text under the header of this workspace.
  Clear the text to remove the banner.
- **Split workspace…** chooses whether Sources and Studio are shown, and which
  one stays beside Chat when space is limited.

Chatbook saves your Chat and Quick Note drafts before it creates, renames,
archives, or opens a workspace. If a draft cannot be saved, it asks what to do.

## Search workspaces

Press **/** when you are not typing in a field, enter your text, and press
**Enter**. Search covers workspace names, source titles, notes, and Studio outputs
in every active workspace of the selected authority. Choose a result and select
**Open** to go to it.

Start with a prefix to search one kind of item:

| Prefix | Finds |
|---|---|
| `workspace:` | Workspace names |
| `source:` | Sources |
| `note:` | Quick Notes |
| `output:` | Studio outputs |

For example, `note: interview` searches only Quick Notes. **Previous** and
**Next** page through the results.

## Get help

Press **F1**, or choose **Help** in the workspace bar, for:

- **First-source tour**: the first steps, with a shortcut to **Add source**.
- **Keyboard shortcuts**: the keys that work on this screen.
- **Storage and operation status**: recent source, Copy, and Runs activity.
- Links to related screens such as Console, Library, Study, and Runs.

## Collapse Sources and Studio

Sources and Studio are independently collapsible around the central Grounded
Chat region. The visible labels are exact ASCII:

| Pane | Collapse | Reveal |
|---|---|---|
| Sources | **`<---`** | **`--->`** |
| Studio | **`--->`** | **`<---`** |

Each control has a full accessible action name. Focus moves to a surviving
reveal control after collapse and into the revealed pane after expansion.
Responsive collapse does not overwrite the stored wide-layout preference.

At medium widths, **Sources**, **Chat**, and **Studio** choose the active
companion layout. At narrow widths they switch the one visible pane.

## Sources

### Add sources

Choose **Add Sources** or use **Quick add URL**. The Add dialog always displays
the captured authority and offers five paths:

- **Import Files** in Local or **Upload** in Server: choose one file for one
  durable receipt.
- **Local Library** or **My Media**: search, page, select, and associate an
  existing canonical catalog item.
- **URL**: add one URL or a batch with one URL per line.
- **Paste**: add titled text through private managed staging.
- **Search Local** or **Search Server**: Local searches the Local Library. The
  Server web-search variant is visibly **Unavailable** because this client has
  no configured canonical web-search result owner; use **My Media** or add a
  result URL through URL intake.

Every intake first creates or reuses an item in the selected authority's
general catalog:

- Local: a normal Library Media item, followed by
  `WorkspaceMembership(role="source")`.
- Server: a normal Server Media item, followed by a server workspace-source
  row.

A completed Server receipt uses the media ID returned by that canonical My
Media result. Chatbook does not mirror the Server ID into Local Library media
or create a Local fallback record.

The qualified workspace target is saved before intake begins. Navigating to a
different workspace while work finishes cannot retarget it. A
`workspace:<name>` keyword may be added for search display, but that tag is not
membership and cannot grant ownership.

To exchange sources with your personal home, enable **Research workspace sources…** in Settings after syncing **Owned workspaces** and **Media files**. Membership, manual order and selection follow the owned workspace. A recipient reads the shared result through the existing server share. [Setup and recovery](../Development/Owned-workspace-sync.md#research-sources)

### Browse and organize

The Sources pane includes:

- Refresh and current-page text filtering.
- Advanced readiness, type, date, and direct-selection filters.
- Manual, title, and updated-time sorting.
- **Select all**, **Select visible**, **Clear**, and an exact selected count.
- **Preview visible selected** and **Remove visible selected** batch actions.
- Per-source Select/Deselect, details, device folders, Preview/annotate,
  reorder, and Remove controls.
- Previous/Next pagination.

**Move / Copy** remains visible but unavailable until a canonical transfer
owner is implemented. Unsupported owner fields such as URL, file size,
duration, or page count are not guessed.

Remove means **unlink this workspace association**. It also removes that
source from this workspace's selected retrieval scope, but it does not delete
the canonical Local Library or Server Media item. Catalog deletion remains a
separate owner-routed action.

### Selection and readiness

Desired source selection and effective retrieval readiness are different:

- Selection records what should ground future requests and persists even while
  a source is parsing or indexing.
- Readiness reports attached, parsing, indexing, FTS-ready, vector-ready,
  failed, unavailable, or stale.
- Hybrid is effective only when both FTS and vector paths are ready. Missing
  embeddings are labeled FTS-only, never Hybrid/vector ready.

Use **⟳** (Refresh) to re-read owner state. Failed receipt stages show a
stage-specific action such as **Retry Local/Server ingest**, **Retry workspace
link**, or **Retry readiness**. A catalog success is never rolled back because
association or readiness later fails.

### Receipts, folders, and annotations

Recent receipts independently show catalog, workspace-link, and readiness
outcomes. They remain available after the Add dialog closes and survive
restart. The list is bounded; the general Library operation history remains
the full catalog history.

Nested source folders and source annotations are **Device-only organization**.
They are stored in the private Research overlay keyed by the complete qualified
workspace identity. They are not filesystem roots, canonical memberships,
uploaded server records, shared content, or cross-device state.

## Workspace Chat

In **Local**, select a saved workspace message to preview it. Use **Previous messages**
and **More messages** to page through history. To reference the selected message
in a Note, open **Studio**, choose **Capture message**, and save the Note.

To sync text conversations with your home, first enable and sync **Owned workspaces**
from Default. Then enable **Settings → Overview → Research workspace Chat…**
and run it again to exchange messages.

To include original files, recorded tool calls and results, and cited passages,
enable **Research Chat details…** on each device. In shared workspaces you own,
other people may be able to read sensitive attachments and tool arguments.
Sync Media and workspace sources before conversations that cite them.
Run **Research workspace Chat…** again, then sync Quick Notes with message links.
Syncing history never runs a tool. Private Console traces stay local. [What syncs and how to review changes](../Development/Owned-workspace-sync.md#research-workspace-chat)

## Quick Notes

Quick Notes lives in Studio and supports:

- Load, New, search, Previous/Next, and a canonical note selector.
- Title, comma-separated tags, Markdown Edit/Preview, Save, and Delete.
- Capture selected-source provenance.
- Download as Markdown, Clear, and one-level Undo.

Local notes are normal Local Notes records plus a
`WorkspaceMembership(role="note")`. Server notes use the canonical server
workspace-notes API. Titles, bodies, tags, and provenance never enter the
device overlay or a parallel Research note store.

Updates use the owner's expected version. A stale save never overwrites
silently; choose **Reload**, **Copy as new**, or **Cancel**. Before authority,
workspace, or editor navigation, a non-empty dirty draft is saved to its exact
captured owner. If saving fails, navigation pauses with **Retry**, **Discard
editor changes**, and **Cancel**.

In a server workspace, **Remove link** removes the selected Note from that workspace.
The Note stays in the library and in any other workspace that links it. If someone
edited the Note after you opened it, reload it before confirming removal. Older
servers leave this action disabled. In a local workspace, **Delete** moves the
library Note to Trash.

To exchange Quick Notes, enable **Database Notes sync** and **Owned workspaces**
for the same home, then enable **Settings → Overview → Research Quick Notes…**.
Use the Notes sync control for titles and bodies and the Quick Notes control for
workspace links, tags and message references. [Setup and recovery](../Development/Owned-workspace-sync.md#research-quick-notes)

**Capture message** opens a new Quick Note from the current Grounded
Chat selection, with the saved message and source references attached.

## Grounded Chat

Choose a saved **Conversation** or use **New**. A conversation is created when
you send its first question, which becomes its title. **Older** appears when more
conversations are available and loads the next page. A long conversation opens at
its latest 100 messages; choose **Show earlier** to load those before them. The
composer retains its
draft when you leave the workspace and restores it when you return. If the draft
cannot be saved, for example because another window changed it, choose **Retry**
to keep yours, **Discard draft** to load the other one, or **Cancel** to stay. An
empty composer shows the other window's draft. **Clear draft**
empties the composer. **Stop** interrupts the active answer and saves any
partial text the provider has already returned. Stopping before the provider was
asked keeps your question in the composer.

- **Sources off** answers without retrieval.
- **Grounded** requires at least one selected ready source, and answers only when
  it has text from the sources to read.
- **Auto retrieval** uses ready sources when available and reports **Retrieved**
  or **Did not retrieve** with the saved answer.

Ask a full question. Local text search looks for its meaningful words and sends
the matching passages, wherever they are in the source. Every source that matches
supplies its best passage first; the rest follow by score. If no word of the
question occurs in the selected sources, as with "Summarize this", Chat sends the
opening text of each source instead, up to the number of **Results**, and the
status says so. If an answer read fewer sources than you selected, the status gives
both numbers. If the search itself fails, the status says that too.

Open **Retrieval options** to select FTS, Vector, or Hybrid, set result and score
limits, toggle reranking, and choose whether to record citations. In a
Local workspace the score threshold works with Vector only: FTS gives its matches
no score, and Hybrid scores them by rank, not by similarity. If a Vector search has
to fall back to FTS, the status says that the threshold was not used. If the
selected sources support only FTS, the answer status shows the requested and
effective retrieval modes. If Vector or Hybrid cannot search by meaning, for
example because embeddings are not installed, the status says why. The Server
searches sources with at most 20,000 characters of question.

Set the provider and model for the active owner. A Local workspace starts with
the app's default provider and model. Each workspace then keeps the provider,
model, mode, and retrieval options you last used in it. The processing route appears
in Chat status. Sending Local excerpts to a remote provider requires approval
for the displayed provider, endpoint class, and source handling. A question that
holds a Studio output, added with **Discuss in Grounded Chat**, needs the same
approval, also with **Sources off**. It keeps that mark when you edit it; use
**Clear draft** to start a question without it. Earlier questions of that kind,
answers that used your sources, and answers that could repeat either go only to a
provider you approved in that workspace; otherwise the status says that they were
left out. Text you type or paste yourself is not marked. An answer that does not record what it used, such as one synced from another
device, counts as one that did. Server
retrieval, inference, and history remain with the selected server.

If a provider is not ready, the status gives the reason, such as a llama.cpp
server that cannot be reached. If an answer stops at the provider's token limit,
the status says that it was cut off. A Local workspace also marks the saved
answer. Ask the model to continue. Local OpenAI models that use the Responses API,
and KoboldCpp, do not report the limit. If an answer fails, it names the cause,
such as a rejected API key. If a finished Local answer cannot be saved, **Retry**
saves it without asking the provider again. Your next question there saves it first
too, and is not sent while that fails. If you edited or deleted the question
meanwhile, the answer is added with the original question as a new turn. If you
deleted the conversation, the answer is dropped. You can leave Research and come back
first. The answer is kept only until you close the app, which asks first if one is
not saved yet.

Highlight a saved message to copy it, look up its citations, or open it in
Quick Notes. **Citations** lists each marker in the answer, such as [S1], with the
title of its source. Local Chat supports Edit, Delete, Undo, Branch, and Regenerate.
Regenerate creates a new Local branch from the saved question. If a Server
question was saved but its answer was interrupted, **Regenerate** answers it when
you reopen the conversation. Server Chat
supports editing saved questions and version-checked message deletion. Editing or
deleting an earlier message keeps your place in the conversation. When a
Local speech provider resolves, **Read aloud** asks you to confirm its processing
destination before it uses the selected message.

A prompt you sent to a named agent from Console is headed **Delegated to** and the
agent's name. It is not part of what the chat's model is sent, and it cannot be
edited or regenerated. **Save to Note** copies its text without a link to the message.

### Saved workspace messages

Open **Saved workspace messages** below the composer to read messages from
every Local conversation in this workspace, including synced ones and those
started in Console. The preview shows attachment names, recorded tool activity
and cited passages. **Link to Quick Note** adds the message to the note you
have open. Nothing here edits the conversation.

## Studio outputs

Choose a provider and model in Studio and select **Check processing route**.
**More outputs…** shows the actions available for the selected workspace and
sources. On Server, **Stop** asks Data Tables to cancel its generation job. If
the Server confirms cancellation, start a new generation from **More outputs…**.

Studio writes most outputs from excerpts, not from the full text of your
sources. The options show how many of the selected sources it can read. Raise
**Top K** in **Advanced options** to include more. Audio Summary includes up to
50 sources. The saved message says how many were used, and the output lists only
those. Data Tables and Slides are different: the Server reads the sources itself.

If an output reaches **Max output tokens**, Studio keeps it and marks it as
incomplete. Local OpenAI models that use the Responses API, and KoboldCpp, do not
report this, so check the end of a long output from them. Raise the limit and
generate again if text is missing.

If a generation stops or cannot be saved, choose **Retry output**. You can leave
Research and come back first. Studio does not repeat a provider request that
already finished. Unfinished operations are kept only until you close the app,
which asks first if a finished result is not saved yet, whichever tab is open. The
question names the result and its workspace. If
you start another output first, **Retry output** offers the unsaved one again
afterwards. Retry is not offered when it could not work, for example after a
failed Data Tables job or when the sources changed before the provider answered.
Start a new generation then.

**Output history** can add these notes:

- **Sources changed since generation**: a source was updated or removed after
  Studio read it. The output is kept. Clearing a source's checkbox does not count
  as a change.
- **Cut off at the Max output tokens limit**: a Server output is incomplete. A
  Local Audio Summary shows this only in the message when it is saved.
- **The owner could not be read** or **Some outputs could not be loaded**: the
  items may still exist. Try again before you remove anything.

If a table or presentation was edited on the Server, **Output actions** says that
it changed. Open it there. Studio does not offer to remove it.

**Regenerate and replace** starts with the title of the saved output, and with its
earlier options if you made it since opening the app. If the original was edited or
deleted before the result is saved, Studio saves the result as a new output and
says so. It never overwrites the edit. In a Local workspace the score threshold
works with Vector only, as in Chat. Deleting a Local Audio
Summary also deletes its script and audio.

## Deep Research

Deep Research runs a longer investigation in **Runs** and can bring its Report
back to your workspace.

1. Select at least one ready source.
2. In Studio, choose **Deep Research**. To start from a saved text output, choose
   **Launch Deep Research** on that output.
3. Enter the question and choose **Launch in Runs**.

Runs opens with the new run selected. A Local run starts at once. The run records
which versions of your selected sources it was launched from; it does not limit
its search to them.

A Local run continues while you use other screens. When you come back to Runs with
nothing selected, Chatbook shows the run that is still working. **Pause** and
**Cancel** take effect before the next phase. If you quit Chatbook, the run stops.
Select it in Runs and choose **Resume**: it starts again from the planning phase
and keeps what it has already spent of its limits.

When the run is complete, select it and choose **Return to Workspace**. Chatbook
opens the workspace the run came from and shows the Report. Choose **Save draft
Report** to add it to Studio. If you already saved it, choose **Open saved Report**
or **Create new version**.

If Runs says that a run is no longer available or belongs to a different
workspace launch, launch it again from the workspace. After a lost connection,
Chatbook tries to open the run again the next time you visit Runs.

## Copy and sharing

Open the workspace **Actions** menu and choose **Copy to Server**, **Copy to
Server and Share**, or **Copy to Local**. Copy can transfer supported text
artifacts in both directions and Server notes into Local Notes.

The preview lists every item by title and counts what will be copied, what is
unsupported and what is left out. Nothing is left out until you say so. Select
**Omit all unsupported items** to leave out everything Copy cannot transfer, or
choose **Omit from this Copy** on single items and select **Review Copy
choices**. Either way you see the updated preview before you can confirm. If this
app version cannot read a saved Server output, Copy stops and says how many it
would leave out.

**Copy to Server and Share** opens Sharing after the Server finalizes the Copy.

### Items you copied before

Copy to Local finds the items an earlier Copy already brought into the workspace
and asks what to do with each one:

- **Keep destination** leaves the existing item as it is and copies nothing.
- **Copy as new** makes another copy and leaves the existing item as it is.
- **Reference existing** copies nothing and records that the existing artifact is
  the copy. It works only while both have the same title and text.
- **Replace destination** writes the Server version over the existing artifact.
  Copy asks you to confirm this once more, and refuses if the artifact changed
  after the preview or is also in another workspace.
- **Omit** leaves the item out, and **Cancel Copy** blocks the whole Copy until
  you choose something else.

A note can only be kept, copied as new or omitted.

Select **Keep all existing items** to keep every item you have not chosen for
yet. Your other choices stay as they are. After single choices, select **Review
Copy choices**. Either way you see the updated preview before you can confirm.

If you deleted the earlier copy or removed it from the workspace, there is nothing
to choose: the preview sets that item to **Copy as new**.

### Finish a Copy that stopped

A Copy that stopped part way stays under **Actions → Copy receipts**. Open it
and select **Resume Copy** to finish the items that are left. Reviewing and
confirming the same Copy again also retries the items that failed. Neither makes
a second copy of an item that already reached the destination, also when a newer
Copy brought it there. Only an item you set to **Copy as new** is copied again.
Neither overwrites or waits for an item you have edited there. If you deleted an
item before its Copy was finished, Copy makes it again. If another window is still
running the Copy, wait two minutes and resume it.

### Export and import a bundle

On a Local workspace, **Actions → Export bundle** writes its notes and its
summaries, reports and source comparisons to a `.zip` file, with a readable list
of what is included, left out and unsupported. Device-only items stay out. A
bundle holds up to 1,023 notes and artifacts and 32 MiB of text. Export says so if
the workspace is larger.

**Actions → Import workspace bundle…** reads such a file into a new Local
workspace. If the import pauses, open the same bundle again to finish it; the
workspace already lists what was saved. Importing a bundle again never makes a
second workspace. It adds missing entries to the existing one, keeps the name that
workspace has, and leaves entries you changed as they are. Notes and artifacts you
removed stay removed. A message tells you how many entries were left alone.

**Actions → Export BibTeX…** saves a `.bib` bibliography of the workspace's
sources. Device-only sources are left out. Entries without an author or year are
marked as incomplete. A web address that contains a query, a fragment or a login
is left out because it may hold a private token.

### Share a Server workspace

On a Server workspace, open **Actions → Share**. Every change asks for
confirmation first. The list at the top switches between four pages:

- **Workspace access** gives a team or an organization access, by its ID. Choose
  what they may do and whether they may clone the workspace. **Refresh active
  shares** lists the current shares, so you can change or revoke one.
- **Share links** creates a link with an optional password, expiry and use limit.
  Copy the link when it appears, because it is shown only once. **Refresh active
  links** lists the links you can revoke.
- **Shared with me** lists workspaces others shared with this account. Preview
  one, or select **Review clone** to make your own copy on the Server. **Check
  clone status** shows its progress and, if it failed, the Server's reason and
  whether another try may work.
- **Import a link** takes a link or token from this Server. Preview it, verify its
  password if it has one, then import it to gain access.

Selecting **Review clone** again never starts a second clone while the first one
is unfinished or its result is unknown. Once a clone has finished or failed, it
asks whether you want a separate new one.

If a change went through but the list could not be refreshed, the message says
both. If the Server did not confirm a change, refresh the list before you repeat
it.

## Portable outputs

In **Research → Workspace → Local**, choose a named workspace and select the
sources to use. Open **Studio**, scroll to **Portable outputs** and choose **New output**. Choose Summary, Report, Source
comparison, Flashcards or Quiz. Paste your text or choose **Generate draft**.

Chatbook builds an extractive draft on this device from the first 20 selected,
ready sources. It reads up to 3,000 characters from each. Comparisons require at
least two sources. Study drafts turn words from the excerpts into practice
questions. Review the draft and choose **Save**. For quizzes and flashcards,
the rendered text and structured **Study data (JSON)** are edited separately.

To create a **Mind map**, **Timeline** or **Data table** here, enter a title
and paste the output text. A synced mind map or data table may also have
**Output data (JSON)**. Edit the Mermaid source or the table headers and rows
there separately from the text. Versions preserve both fields. Previews show
the saved source and cells as text. Separate Data Tables projects stay with
their original service.

Choose a saved output and **Open** to read or edit it offline. Use **Refresh**
after syncing. **Remove** takes an item out of Studio on linked devices after
the next exchange. Your sources, published decks and Study progress stay intact.

To exchange outputs with your personal home, sync **Owned workspaces** first.
For generated items, also sync **Media files** and **Research workspace sources**.
In Default, open **Settings → Overview → Research Studio artifacts…**. Enable it
on each device, then open it again and choose **Sync**. Changes to workspaces
you own and share may be visible to collaborators.
[Setup and conflict review](../Development/Owned-workspace-sync.md#research-studio-artifacts)

### Audio, video, presentations and generated images

In **Local → Studio → New output**, choose Audio overview, Video overview,
Presentation or Generated image. Enter a title and the absolute path to an
existing file. The text field can hold a script, transcript or description.
**Save** copies the file into the workspace. To export it later, open the
output, enter an existing folder and choose **Save a copy**. Chatbook keeps the
original name and refuses to overwrite another file. You can replace the
original by entering a new file path and choosing **Save**.

After enabling Studio artifacts, enable **Research Studio files…** on each
device that should exchange originals. Run **Sync** from either Studio control.
This includes workspaces you own and share. A text-only device keeps its
existing selection. Files can take up to 128 MiB each, plus room for edits,
pending transfers and backups. You can read or save a copy offline after sync.

[Supported formats and transfer limits](../Development/Owned-workspace-sync.md#research-studio-files)

### Saved output history

Open a saved card in **Local → Studio** and choose **Versions**. In the server
workspace, go to **Studio → Saved outputs** and choose **Version history** on
a draft you own. Pick a version to see its text, structured questions or
flashcards, and source details. For files, check the name, size and checksum.
[Editable JSON presentations](#presentation-version-history) use their own
slide history.

Choose **Restore…** and confirm in Chatbook, or **Restore version** in the web
workspace. Save or discard unsaved edits first. Restoring saves the selected
content, source links and original file on the same card. Later versions stay
available. If someone saved while you were browsing, reopen the card before
trying again. Published Study decks, quiz results and generator jobs stay as
they were.

Sync shares earlier content too, including drafts saved between syncs and
files you replaced. Each distinct save adds a version, starting with the first
available output after upgrade. You can restore offline in Chatbook and sync
when you reconnect. Enable **Research Studio files…** to exchange audio and
video overviews, generated images, PDF and PPTX. If both copies changed,
review the two histories before choosing which complete copy to keep.

### Editable presentation projects

In **Local → Studio → New output**, choose **Presentation**, enter a title
and leave the file path blank. Choose **Save** and open the new card. You
can also open a synced presentation or import a Studio JSON deck.

* **Edit slide** opens the project title, slide title, slide text and speaker
  notes. Choose **Save slide** to commit your changes. The card label and
  its accompanying text are separate fields in the outer editor.
* **Add slide** inserts a blank slide after the current one. **Move up**
  and **Move down** take the slide’s images, narration and timing with it.
  **Remove slide** asks you to confirm. A presentation needs at least one
  slide. These actions save immediately, even if you later cancel a card edit.
* In the server workspace, open **Studio → Saved outputs** and choose
  **New presentation** or **Edit presentation** on a draft. Make your
  changes, including image and narration links, then choose **Save presentation**.

A generated card opens the version it originally referenced. Editing that
card makes it an independent project in this workspace. The original in
Slides, its history and other cards stay unchanged. You can edit a synced
project offline in Chatbook. Run Studio sync when you reconnect.

If both sides edit before syncing, use **Review Studio file changes…**
in Settings. The choice applies to the whole presentation, including its
media and history. Save copies of the slides you need from each side before
choosing which project to keep.

### Presentation version history

Open a saved JSON presentation. In Chatbook choose **Versions** next to the
presentation type. In the server workspace choose **Edit presentation** on
a draft, then **Version history**. Select a version to check its slides,
speaker notes and linked media. The newest version appears first.

In Chatbook choose **Restore…** and confirm. In the web editor choose
**Restore version** for the selected number. The project returns to the
earlier title, slide order, text, notes, images, narration and timing. The
card label, accompanying text and source links stay as they are. To undo a
restore, select the version you were on and restore it again.

Each distinct save adds a version. Run Studio sync to share the history and
current version, including edits made offline between syncs. If the card
changed while you were viewing it, reopen it before restoring. History starts
with the first available workspace deck. It cannot reconstruct edits that
were already lost before this feature was enabled.

**Earlier versions retain removed text, images and recordings.** They travel
with the project, including in workspaces you own and share. **Save deck
copy** in Chatbook and the web download contain only the current slides
and their media. Use a new card for a PDF, PPTX or an independent copy.

The whole history shares the 4 MiB text and structure limit and 128 MiB file
limit. Repeated media counts once. If a save would exceed either limit,
your previous project stays intact. Save a copy and open it on a new card
to start a fresh history.

### Images and narration on individual slides

Open a saved **Studio deck JSON** presentation in **Local → Studio**. Choose
a slide by number or use **Previous** and **Next**. Enter an absolute path
in the image or narration field and choose **Link file**. Each image joins
the end of the slide’s image list. An audio file replaces that slide’s
narration. These changes save immediately. Save any title or text edits
separately. If you entered a replacement deck path, save or clear it first.

Select an image or recording to **Unlink** it from that slide. Other slides
keep their copies. To listen or view outside Chatbook, enter an existing
folder and choose **Save media copy**. Chatbook won't overwrite an existing
file. **Save deck copy** exports the current slides and their media.

Run Studio sync again after editing. The server’s Studio viewer displays
the images and plays narration on request. Changing slides stops playback.
Links travel inside the saved deck, so you can remove the original local
files after successfully saving. PDF and PPTX files transfer as whole files.

## Current limitations

- Use Chat for original attachments. **Saved workspace messages** previews filenames, recorded tool activity and cited passages.
- Generator jobs, HTML presentations and separate Slides projects stay in the originating product. Studio file sync carries the saved workspace project.
- Copy of source Media and cross-authority Move remain unavailable.
- Server web search availability appears beside the control.

## Related settings and screens

- **Settings ▸ Workspaces** remains the full Local workspace manager.
- [Library](library.md) owns global Local catalog browsing, ingestion, and
  editing.
- [Console](console.md) remains the live agent and tool surface.
- [ADR-322](../../backlog/decisions/322-research-workspace-authority-and-screen-boundaries.md)
  records the authority, canonical-owner, overlay, and unlink boundaries.
