# Research Workspace

Use Research to collect sources, take Quick Notes and save Studio outputs. It is a separate screen from the durable Research
Runs operator.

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

The pinned **Workspace data: Local | Server** selector chooses the complete
owner used by the workspace catalog, sources, notes, and every mutation on this
screen.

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

Use **Refresh** to re-read owner state. Failed receipt stages show a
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

## Saved Studio outputs

In **Research → Workspace → Local**, choose a named workspace and select the
sources to use. Open **Studio → New output**. Choose Summary, Report, Source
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

- The Workspace Chat pane previews saved messages, filenames, recorded tool activity and cited passages. Use Chat for original attachments and new messages.
- Generator jobs, HTML presentations and separate Slides projects stay in the originating product. Studio file sync carries the saved workspace project.
- Cross-authority Move/Copy is not implemented in this phase.
- Server web search availability appears beside the control.

## Related settings and screens

- **Settings ▸ Workspaces** remains the full Local workspace manager.
- [Library](library.md) owns global Local catalog browsing, ingestion, and
  editing.
- [Console](console.md) remains the live agent and tool surface.
- [ADR-322](../../backlog/decisions/322-research-workspace-authority-and-screen-boundaries.md)
  records the authority, canonical-owner, overlay, and unlink boundaries.
