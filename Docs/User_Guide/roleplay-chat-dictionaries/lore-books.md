# Lore books — world facts injected on keywords

At 40 rows or fewer, choose **Try a sample** to open the preview and
**Back to editor** to return. On taller terminals the preview stays
below the editor. Save settings and entries before testing changes.


## What this screen is for

A lore book (also called a world book) is a bundle of short facts about your
world — a city, a faction, a piece of history — that only reach the model when
they are relevant. Each entry carries keywords; before a reply is sent the
recent text is scanned for them, and every entry whose keywords appear is
injected into the prompt at the position you chose, in priority order, until
the book's token budget runs out. Reach for Lore when a character's background
is too big for one card, or when several conversations share a world.

## Getting there

Press **Ctrl+4** to open Roleplay, then click the **Lore**
chip in the mode strip (or press **l** — the mode keys on this screen are the
single letters **c / p / d / l**, active when focus is outside a text box).
The line above the rail
confirms it: "Lore — world facts injected on keywords." With no books saved
yet, the rail reads "No lore books yet - use New or Import to add one."

## Layout tour

![Lore entries and preview](../images/roleplay/lore-entries.svg)

- **Library rail** (left) — one row per book: its name and **on** or
  **off** (a book that is off has a muted name), with "3 entries" on a dim
  second line when the list is wide enough. Highlight a row and press
  **Space** to switch the book on or off without opening it; switching one
  off says "{name} turned off · space to undo". The search box filters by
  name only, and there is no sort or **Tag** button: the toolbar holds the
  search box and **+ New**. **Import…** sits on the rail's header row and
  **Duplicate** in the Inspector. A search that matches nothing says so
  ('No lore books match "x".') and lists the other kinds it does match.
- **Detail** (centre) — three tabs: **Entries**, **Settings**, and
  **Attachments**, plus a status line underneath that reports the result of
  whatever you just did.
- **Try it** (below the tabs) — a sample-text box and a
  **Run preview** button that shows which facts match your sample.
- **Inspector** (right) — for a lore selection it shows "Type: lore",
  "Console chat is for characters and personas.", and **Duplicate**,
  **Delete** and the Buddy controls; Console handoffs are a
  character/persona feature.

## Features & controls

### Entries tab

The table lists every entry with the columns **keys**, **content**,
**position**, **priority**, and **enabled**. Content is shortened to about
sixty characters. Disabled rows are dimmed and show "no" under **enabled**.
Clicking a row — or just moving the highlight onto it with the arrow keys —
loads it into the form below.

| Control | What it does |
|---|---|
| "Keys (comma-separated)" | The trigger words. Any one of them matching fires the entry. |
| Position | Where the text lands in the prompt: "Before character", "After character", "At start", or "At end". Defaults to "Before character". |
| "Priority" | 0–100. Higher priority survives the token budget first and is injected first. Values outside the range are pulled back into it. |
| "Entry enabled" switch | Off keeps the entry in the book but stops it firing. |
| "Case-sensitive" | Off by default — "Cairn" and "cairn" both match. |
| "Selective" | Requires a second keyword too: the entry fires only if a primary key **and** one of the secondary keys appear. Turning it off greys out the secondary keys box. |
| "Secondary keys (comma-separated)" | The second half of a "Selective" match. Ignored while "Selective" is off. |
| "Regex" | Treats every key as a pattern instead of plain text. |
| Content box | The text that gets injected. |
| "Add" / "Update" | Save a new entry, or overwrite the highlighted one. |
| "Delete" | Removes the highlighted entry. |
| "Move up" / "Move down" | Reorder entries; the order breaks ties between entries of equal priority. |

Two things to watch. **"Add" and "Update" need both the keys box and the
content box**: with either one empty, nothing is saved and the status line says
"Keys and content are required."
And with **"Regex"** on, patterns are checked before they are saved: capped at
500 characters ("Regex pattern is too long (max 500 characters)."), rejected
when malformed ("Invalid regex: …"), and rejected when they nest one repeat
inside another ("Regex pattern is too complex (nested quantifiers can hang
matching).").

### Settings tab

Holds the book-level fields: **Name**, a description box, **"Scan depth"**
(default 3 — how many recent messages the keyword scan looks back over),
**"Token budget"** (default 500 — the ceiling on everything this book
injects), a **"Recursive scanning"** switch (lets one entry's content trigger
another entry), and an **"Enabled"** switch for the whole book. **Save
settings** writes them; a blank name is refused with "A name is required."
**Export** writes the book out as JSON. Type anything non-numeric into "Scan
depth" or "Token budget" and it quietly reverts to 3 and 500 with no warning,
so re-open the tab to check what was actually saved.

If you change settings and then open another item, switch modes, leave
Roleplay or quit, choose **Stay** to keep editing, **Save and continue**
to apply changes first, or **Discard and continue** to return to the last
saved settings. A failed save keeps the draft open for retry. These choices
cover the settings form. They do not undo entry edits already saved.
The book's Enabled switch saves immediately.

### Attachments tab

For native Console, open **Link to chat…** and select a saved conversation
in the picker. **Unlink** removes just the selected conversation's link.
The list reads "No linked chats yet." until you link one. Check this list
before revising a book. All linked chats can use the new text on later
turns. Inclusion also depends on the book and entry being enabled, world
info being on, matching keywords, scan depth and available budget.

### Try it — injection preview

Type a line of sample dialogue, then click **Run preview** (or press
**Ctrl+Enter** while the preview pane has focus).

- The status line reads "Injected content shown below, grouped by position."
  when something fired, or "No entries fired - nothing was injected." when
  nothing did. An empty box gets "Type some sample text first."
- Below it, the injected text is grouped under the headings **Before
  character**, **At start**, **At end**, and **After character**.
- A diagnostics line summarises the run: "2 fired · 1 near-miss · 180/500
  tokens", with " · over budget" appended when the budget was blown.
- Then one row per fired entry (its keys, a snippet, its priority and token
  cost) and one dim row per near-miss explaining why it did not fire.

**Sample only · no chat history** means that the preview uses just your
sample text. A real conversation can match earlier turns within the book's
scan depth. Include an earlier keyword in the sample to check that case.

### Import and export

**Import…** (on the rail's header row) opens the one Import picker
described on the [parent page](../roleplay-chat-dictionaries.md); a lore
book lands in Lore whatever mode is showing. A lore book is a JSON file, and
files over 10 MB are refused before they are read ("{file} is larger than
10 MB; nothing was imported."). Three shapes are understood: this app's
own exports, the character-book array form found inside character cards,
and SillyTavern "World Info" files — including their "key",
"keysecondary", "caseSensitive" and "disable" field names and their
numbered positions. Bad files are rejected before anything is written,
naming the entry ("Entry 3 has no keys."). When the book is selected for you
(Lore showing or switched to, nothing unsaved in the way, including another
book's edited Settings) the toast reads
"Ashfall imported."; when it is not, the toast names where it went instead:
"Imported Ashfall · in Lore books". If the name is already taken the book is
imported under a new one, and either toast says so: "Ashfall 2 imported.
Renamed to avoid a name clash." Export lives on the Settings tab.

### Attaching a book to a character

In **World Books**, choose **Copy to card…** to store a snapshot.
Editing the source leaves the copy unchanged. To refresh the copy, choose
**Remove copy** and copy it again. Imported cards may already contain a book.
To use lore in native Console, link the book to each saved conversation.
A card copy by itself does not establish a chat link. See
[Characters and personas](characters-and-personas.md).

## Common tasks

### Create a world book and add its first entry
1. In Lore mode, click **+ New** (or press **Ctrl+N**) and press **Enter**
   on "Lore book". A book called "Untitled world book" appears — or
   "Untitled world book 2", "3", … if those names
   are taken — and the Settings tab opens with the name selected.
2. Type a real name and click **Save settings**.
3. Switch to the **Entries** tab, type your trigger words into "Keys
   (comma-separated)", write the fact in the content box, and click **Add**.

### Check that an entry actually fires
1. In the **Try it** box, type a sentence containing one of
   the entry's keywords.
2. Click **Run preview** (or press **Ctrl+Enter**).
3. Read the diagnostics line. A near-miss row tells you why it did not fire —
   usually a keyword that never appeared, or a missing secondary key.

### Make one entry win when the budget is tight
1. Highlight the entry in the table.
2. Set "Priority" higher than its rivals (0–100) and click **Update**.
3. Run the preview again — entries survive the budget in priority order, so
   the raised entry should move up the fired list.

### Attach a book to a conversation
1. Open the **Attachments** tab and click **Link to chat…**.
2. Find the conversation with "Search conversations…" and confirm with
   **Link**. The toast reads "Linked to chat."

### Import a SillyTavern world info file
1. Click **Import…** on the rail's header row.
2. Pick the JSON file in the Import picker (if it could also be a card or a
   chat dictionary, answer "Import {file} as:" with **Lore book**).
3. Open the new book's Entries tab and spot-check a few rows — positions and
   the disabled flag are translated on the way in.

## Keyboard & commands

| Key | Action |
|---|---|
| Ctrl+N | Open the **New** chooser on "Lore book" (Enter creates it) |
| Ctrl+F | Jump to the rail's search box |
| Space | Turn the highlighted book on or off (in the rail's list) |
| Ctrl+Enter | Run the injection preview (when the preview pane has focus) |

**Ctrl+S does not save here.** It only reaches the character and persona
editors; in Lore mode it does nothing, so use **Save settings** on the
Settings tab and **Add** / **Update** on the Entries tab. Entry text you
have not added is asked about before you leave the book, pick another entry, or
delete or move one; see [Leaving with unsaved edits](../roleplay-chat-dictionaries.md#leaving-with-unsaved-edits). Global navigation
keys live in the [guide index](../index.md); the mode letters are covered on
[Roleplay & Chat Dictionaries](../roleplay-chat-dictionaries.md).

## Related settings & docs

- [World & lore books](../../Features/World-Lore-Books-Documented.md) — the
  concepts and file-format deep dive: the entry model, the four positions,
  recursive scanning, token budgets, and SillyTavern compatibility are all
  accurate. **Its UI walkthrough is out of date** — it describes a retired tab
  and buttons ("Create World Book", "Load Selected") that no longer exist, and
  it predates the priority field, the "Regex" toggle, the injection preview,
  the Attachments tab, and the 10 MB import cap. Read it for the format; read
  this page for the screen.
- [Roleplay & Chat Dictionaries](../roleplay-chat-dictionaries.md) — the
  parent screen, its four modes, the rail and the Inspector.
- [Characters and personas](characters-and-personas.md) — the character side
  of the "World Books (copied into this character)" panel.

## Quirks & troubleshooting

- **A deleted book's name stays taken.** Deleting a world book removes it
  from every list, but its name is still reserved: creating or renaming a
  book to that name fails with "A lore book with that name already exists."
  for a record you can no longer see or restore. Pick a different name —
  and note this can even make **New** fail, since the automatic "Untitled
  world book N" names collide the same way (task-1650).
- **Nothing is ever "always on."** Every entry is keyword-triggered; there is
  no constant or always-injected entry type. To approximate one, give the
  entry a keyword that your world uses constantly.
- **Scan depth and token budget are per book, not per entry.** One noisy
  entry can eat the whole budget and starve the rest; the fix is priority,
  shorter content, or splitting the world across two books.
- **The preview does not see your chat history.** Previews scan only your sample text — a real reply
  scans the last few messages as well, up to "Scan depth".
- **Character copies are frozen.** A book attached to a character is a
  snapshot; edits to the source never reach it.
- **Blank keys or blank content make Add and Update silent no-ops.** If a
  click seems to have done nothing, check both boxes are filled.
- **Non-numeric depth or budget values vanish.** They fall back to 3 and 500
  without a message.
- **"Change failed: the lore book changed since it was loaded. Reselect and
  try again."** — the book was edited elsewhere. Click another book and click
  back to reload it, then redo the edit.

—
*Verified against dev @ 8b7fa5eb6 — 2026-07-31*
