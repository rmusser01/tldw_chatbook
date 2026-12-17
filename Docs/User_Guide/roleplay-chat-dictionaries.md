# Roleplay & Chat Dictionaries

## What this screen is for

This is the workshop for everything that shapes how a chat sounds and what
it knows: **characters** (who the AI plays), **personas** (assistant
profiles for roleplay and chat), **chat dictionaries** (text find/replace
rules applied to what gets sent), and **lore books** (world facts injected
when a keyword appears). One screen, four modes, one shared layout. Nothing
here talks to a model on its own — you author an item, then hand it to
Console. Reach for it before a roleplay session, or whenever a chat needs
background facts or wording rules it doesn't have yet.

The details live on three child pages:

- [Characters & personas](roleplay-chat-dictionaries/characters-and-personas.md) — character cards, persona profiles, their editors, avatars, and import/export.
- [Lore books](roleplay-chat-dictionaries/lore-books.md) — world books: entries, keywords, budgets, and attachments.
- [Chat dictionaries](roleplay-chat-dictionaries/chat-dictionaries.md) — find/replace rules, the substitution preview, versions, and what Console actually applies.

## Getting there

- Press **Ctrl+4** from anywhere, or click **⌃4 Roleplay** in the nav bar.
- **Ctrl+P** → "Tab Navigation: Switch to Roleplay & Chat Dictionaries".
  Four more palette
  entries land here too: "Character/Persona Management: Create New
  Character", "Character/Persona Management: Show All Characters",
  "Character/Persona Management: Open Character Tab", and "Quick Actions:
  New Character Chat".
- Old destination names still find it: typing **ccp**,
  **conversations_characters_prompts**, **characters**, or **roleplay**
  into the palette all route here.

## Layout tour

![Roleplay overview](images/roleplay/overview.svg)

Top to bottom:

- **Header** — one row: the title **Roleplay**, the kind you are browsing
  (**Characters**, **Personas**, **Dictionaries** or **Lore**) and, for now,
  "› \<name\>" for the selected item, with " · editing" while an editor is
  open. A long name ends in "…" ("..." with ASCII glyphs on); the kind is
  never cut. On the right, in words: **Unsaved changes** (**Unsaved** below
  100 columns) while any Roleplay draft is unsaved or still saving — an
  edited form, a staged avatar, open visual authoring; **Chat provider not
  ready · Settings ›** (**Chat not ready ›** where the header is tight) while
  no chat provider is ready, whatever the reason and whatever is selected
  (click it, or reach it with Tab and press Enter, to open Settings ›
  Providers & Models); and where your data lives:
  **Local**, or **Server: \<name\> · read-only**. The header never says
  "Ready".
- **Purpose line** — one line describing the active mode, with its item
  count after it ("Characters — who the AI plays · 3"). The description is
  that mode's chip tooltip, and the line changes every time you switch modes.
  When the Characters list could not load, the count reads "(?)", as the
  list's title does, rather than 0.
- **Kind:** — the chip strip. All four kinds are live; none is a
  placeholder. A focused chip is bold; only the chip of the kind you are
  browsing is underlined, and it shows focus in reverse video.

| Chip | Its tooltip (and the purpose line) |
|---|---|
| **Characters** | "Characters — who the AI plays." |
| **Personas** | "Personas — assistant profiles for roleplay and chat" |
| **Dictionaries** | "Dictionaries — text find/replace rules." |
| **Lore** | "Lore — world facts injected on keywords." |

Below the chips sit three panes:

- **Library** (left rail) — the searchable list of items in the current
  mode. Its header row reads **Library**, **Import…** and **<**; under it
  one toolbar row holds the search box and the list's controls (**Name**
  for the sort, **Tag**, **+ New**). Its top border names the kind and
  counts it ("Characters 349"). The **<** button collapses the rail to a
  slim **Library** handle; click the handle to bring it back.
- The **centre pane** — the detail view or editor for whatever you
  selected. On a fresh visit it opens on the first item in the list. In Characters and Personas
  modes it starts with a **Try a test chat (nothing saved)** toggle for
  trying the selection out without saving anything; in Dictionaries and
  Lore modes the equivalent is a **Try it** preview.
- **Inspector** (right rail) — what's selected, whether it validates, its
  saved conversations, and the actions that send it to Console. Its
  header's **>** button collapses it to an **Inspector** handle. Going back
  to the conversation list from a chat or a card opens it again.

Both rails start open, and focus starts on the Library's list. **F6** and
**Shift+F6** cycle focus through the panes (handle → Library → centre →
Inspector → handle): the Library lands on its list, the centre pane on an
open conversation transcript or the test chat, the Inspector on a
character's conversations (for any other selection, or with nothing
selected, on its collapse button). No F6 stop leaves the screen. **Tab**
and **Shift+Tab** move through the controls of this screen and never into
the nav bar.

From 74 to 97 columns the rails narrow and the centre keeps most of the
width, so all three panes still fit the screen; long names in the list
shorten in the middle to fit the narrow Library rail.

## Features & controls

### The Library rail

| Control | What it does | Shown in |
|---|---|---|
| **Search characters…** | Filters the list as you type (the placeholder names the kind and the **/** key that focuses the box, "Search characters… /", or reads just "Search… /" where the box is narrow). The box is one row, so focusing it never moves the list. In Characters mode it searches the whole library. Enter moves into the list at once and puts the cursor on the first match as soon as the search's results appear, however long a slow server takes. Until they appear, Enter on the list opens no old row: it remembers one open and opens the first match when the current results arrive (a server search shows an empty list until the server answers). Repeated Enter while waiting still opens it only once. An arrow key, click, new search, sort, tag, source or mode change, or leaving Roleplay cancels that pending open. A search that fails or finds nothing cancels it too. | every mode |
| **Name** (the sort) | Cycles the list order — Name → Recent edit → Recent add (plus Relevance while a Characters search is running). The button names the order in force; where the one-row toolbar is tight (a 160-column terminal) it uses a short form ("Edited", "Added", "Best", "Server"), and its tooltip always says it whole ("Sort: Recent edit. Click to change the order. (s)"). | Characters, Personas |
| **Tag** | Opens the "Filter by tag" picker. The active tag shows in the list's top border, not on the button. ("Filter characters by tag.") | **Characters only** |
| **+ New** | Opens the **New** chooser (below). ("Create something new: pick a kind and a starting point.") | every mode |
| **Import…** (header row) | Opens the one Import picker for every Roleplay file (below). Below about 100 columns the word "Library" gives it room. | every mode |

At 160 columns and wider the toolbar is one row; at 120 the controls take a
second row under the search box. Labels shorten before they wrap, and a
control is never cut.

**Duplicate** is in the Inspector, beside **Delete**: it copies the open
character, lore book or chat dictionary (there is none for personas). Once a
character's copy has started, it is still made if you switch to another
screen, and it is not opened. If you come back before it is made, the list
shows it only once it reloads (a search, a sort or a kind switch). If you quit
the app before it finishes, the copy may or may not have been made, so check
the list.

#### New…

**+ New** (or **Ctrl+N**) opens a small chooser titled **New**: "Character ·
Blank", "Character · From a concept" ("describe it, then generate the
card"), "Character · From a portrait (Actor Pack)", "Persona · Blank",
"Persona · From a portrait (Actor Pack)", "Lore book" and "Chat dictionary"
(both "created at once"). The current kind's Blank is highlighted, so
**+ New**, **Enter** is the old one-step create. Pick a row with the arrows
and **Enter**; **Escape** creates nothing. A row of another kind switches
to that kind first, asking about unsaved edits as a mode switch does. On a
server runtime the character rows and "Persona · From a portrait" are off,
and say why ("Server characters are read-only here.", "Portraits come from
local characters.").

#### Import…

**Import…** opens one picker titled "Import a card (PNG, WebP, JSON,
Markdown), lore book, chat dictionary, Actor Pack or Buddy". Its default
filter, **Roleplay files**, shows `.png`, `.webp`, `.json`,
`.tldw-actor-pack` and `.tldw-persona-vpack`; **Markdown** and **All Files**
are the other filters. It opens in the last folder you imported from. The
file decides where it goes, whatever kind is showing: a card becomes a
character, a world book a lore book, a dictionary a chat dictionary, an
Actor Pack or a Buddy archive goes through its own review. A JSON or
Markdown file that could be more than one kind asks **"Import {file} as:"**
(**Character card** / **Lore book** / **Chat dictionary**; Escape imports
nothing). Markdown rules without a `---@@@---` line ask too, with **Chat
dictionary** highlighted, since notes and READMEs have `key: value` lines
as well. Refusals name the file: "{file} is larger than 10 MB; nothing was
imported." (cards, lore books and dictionaries; packs keep their own
limits), "{file} is not a Roleplay file; nothing was imported.", "{file}
could not be imported: {reason}". A second Import while one runs says "An
import is already in progress." Activating a reviewed Actor Pack while a
backup or restore is running adds nothing and says "Backup or restore is
using this profile. Import again when it finishes."

If a persona Actor Pack import was interrupted and the app could not safely
finish or undo it (for example, a persona was edited before the next
start), that import stays recorded and blocks new persona Actor Pack
imports and persona Actor Pack creation. Personas then shows a notice just
below the line that names the current mode and its item count, above the
mode buttons, with one button, **Keep my current personas and clear the
interrupted import** (reach it with Tab, press Enter). It removes only the
stuck import record; every persona stays exactly as it is, and importing
and creating work again. An import or creation refused for this reason
says "An earlier persona Actor Pack import was interrupted. Choose "Keep my
current personas and clear the interrupted import" above, then try again."
and the notice appears if it was not already showing. During a backup or
restore the button changes nothing and says to try again when it finishes.

Import never asks about unsaved edits. When nothing is unsaved, Roleplay
still shows, and you have not done anything newer since you picked the
file, the new item opens in its own kind (the list switches to it).
"Newer" means a create, a kind switch, a selection, a cursor move, a
search, sort or tag change, or Escape clearing the search. Edited lore book
Settings that are not saved yet, or a Settings save still running, count as
unsaved here. Otherwise the open draft, your selection, the cursor and the
scroll position stay as they are and a toast names where it went: "Imported
Wren · in Lore books". If the list of that kind is showing, the new item
appears in it (with a search or tag on, only if it matches). Opening the new
item clears the list's search so the item shows. If you start a draft, pick a
row or leave Roleplay while the list reloads, the item is not opened and your
search and sort come back. A search, sort, tag or kind change you make in
that moment stays as you left it, and an import of another kind clears the
search as any kind switch does.

**Empty states.** A kind with nothing in it says so and names the way
out: "No characters yet - use New or Import to add one.", and the same for
personas, lore books and chat dictionaries. A search (or tag) that finds
nothing says what it searched instead:

```text
No characters match "kepler".
28 in total · esc clears the search
Also in:
 Lore books 1 ›
```

**Also in:** lists the other kinds the search matches (counted in the
background and hidden while a new search is still settling; a kind that
could not be counted is left out), or reads "Not
found in other kinds either.". Enter in the search box, or Enter or Down
on the empty list, moves to the first of them; **Enter** on it switches to
that kind with the search kept and the cursor on the first match (asking
about unsaved edits first, as any mode switch does); pressed again while
that kind loads, Enter opens its first match once it appears. **Escape**
on the list, or on an **Also in:** target, clears the search and the tag,
before it clears marks. In the search box, Escape clears them too while the
message shows; while the search lists matches, it moves to the list.

A kind switch blanks the old kind's rows at once; a slow list says
"Loading lore books…" after a quarter second, whether you clicked the
mode's chip, pressed its key or took an **Also in:** target, and the
screen keeps answering keys while the list loads. A list that could not load
says so ("Lore books could not be loaded.") with a **Retry** button. A
database error while reading characters counts as a list that could not
load, never as an empty library, and with nothing open the centre pane says
"Characters could not be loaded — use Retry to read the list again."

#### The list

Every item takes one line when the list is narrow (as at 120 columns) or a
kind holds more than 40 items. When the list is at least 40 cells wide and
the kind holds 40 or fewer, each item takes two lines, the second one dim:
a character's age, first tag and the start of its description ("3d ·
fantasy · Commands the…"), the first words of a persona's system prompt,
"250 entries" for a lore book, "150 rules" for a dictionary. Lore books and
dictionaries end their first line with **on** or **off**, and a book that
is off has a muted name. A name too long for the list is cut in the middle
("Highspire Gazette…om card) 2"); hover over it to read it whole.

The first columns are a gutter: **▸** marks the item open in the centre
pane and **✓** a marked item (">" and "[x]" with ASCII glyphs on).

There are no pages. The list scrolls through the whole library and loads
200 more rows as you near the end; **End** jumps to the last item and loads
the rest on the way, also when pressed while a search, sort or tag is still
loading its list. Moving the cursor or opening another item while those
rows load keeps the cursor where you put it. Personas lists every persona,
not only the newest 100.

Highlighting a row doesn't open it: press **Enter** or click. With the list
focused, **Space** turns the highlighted lore book or dictionary on or off
(turning one off says "{name} turned off · space to undo"; press **Space**
again to undo), and **s** cycles the sort in Characters and Personas. These
keys act on the list only, never on a focused button.

#### Counts in the border

The list's top border names the kind and its count: "Characters 349",
"Personas 114", "Lore books 3 · 2 on" and "Chat dictionaries 3 · 2 on"
(books add how many are on). While a search or a tag narrows the list it
reads "Characters 48 of 349", adding "· tag fantasy" for a tag. While a
kind's list loads, its name is followed by "(…)" ("Lore books (…)"); on a
server, Characters reads "Characters (…)" until the server first answers,
then "100+" until the total is known. A server search reads "Characters
12 of 340" against the full list's last count, or "12 of 100+" while that
count still read "100+"; a search that fills its page reads "100+ of 340".
Neither costs another server call, and a full list that later fails to
reload keeps its last count. With no full-list count from this server yet
(its first full-list read failed, say), a search reads just its own count:
"Characters 12", or "Characters 100+" for a full page. It does the same when
it found more than the full list's count, when a full search page meets that
count, or when the full list also read "100+". "(?)" means the list could
not load.

The bottom border gives the open item's place in the list, "#4 of 28". It
is blank while nothing is open, or while a search hides the open item.

#### Marks and the marks bar

To act on several items at once, mark them: press **m** on the highlighted
row, or click its ✓ column (the tooltip reads "Click to mark"). Do the same
again to unmark. A click anywhere else on a row opens the item and never
marks it.

While marks exist, the list's bottom row is the **marks bar**:
"✓ 3 marked · Export… · Delete… · Clear esc". Lore books and dictionaries
have no **Export…**. On a narrow list the bar drops words first, then whole
buttons, **Clear** before **Export**; at its narrowest it shows only
**Delete**, with the count in its tooltip.

Marks are kept per kind. They survive searching, sorting, tags and
switching to another kind and back. When a search or tag hides some of
them, the bar says so: "✓ 3 marked (2 hidden)". **Clear**, or **Escape**
while the list or the marks bar has focus, clears the current kind's marks
(while a search or tag is active, the first Escape clears that instead).
Leaving Roleplay clears them all: marks are never saved.

- **Export…** asks for a folder ("Export 3 items as JSON") and writes one
  JSON file per marked item.
- **Delete…** opens the delete dialog below, naming the marked items.

The Inspector's **Export JSON** and **Delete** act on the open item only,
whatever is marked.

#### Deleting

Every delete asks once, in the same dialog:

- The Inspector's **Delete** asks "Delete {name}? This cannot be undone
  here." (**Delete** / **Cancel**). Once confirmed, the delete finishes even
  if you switch to another screen first; a character or persona still says
  "Deleted.". If you quit the app mid-delete, no message is shown and the
  item may or may not be gone (a delete the local database has already
  started still completes), so check the list when you come back.
- The marks bar's **Delete…** is titled "Delete 3 marked" and asks "Delete
  these 3 characters? This cannot be undone here.", then lists up to five
  names and "and N more". Its confirm button reads **Delete 3 marked**.
  Once confirmed, every marked item is deleted or reported (a failed delete
  leaves the item and says so), even if you switch to another screen before
  the delete finishes. Quitting the app mid-delete stops it: the items not
  yet deleted stay.
- **Del** on the list deletes the marked items through the marks bar's
  dialog, or, with nothing marked, the highlighted one with the
  Inspector's question ("Delete {name}?"). Once confirmed, that one item is
  deleted like a marked one: it says "Deleted 1 character." (or persona,
  and so on), and leaving or quitting mid-delete works as for the marks.

**Cancel** has the focus, and **Escape** cancels. Focus then returns to
where it was: the button you pressed, or the list.

A delete finishes when the list has reloaded. For the marks bar's
**Delete…**, and for the Inspector's **Delete** of a character or
persona, the "Deleted" message comes after that. A **Delete** pressed
before a delete of any kind finishes starts nothing, asks nothing (not
even about unsaved edits) and says "A delete is still finishing.";
press it again once the first one is done.

### The Inspector

| Row | Shows |
|---|---|
| **Selected:** | The selected item's name, or "Selected: none". |
| **Type:** | "character", "persona", "dictionary", or "lore" — or "Type: -" with nothing selected. |
| **Validation:** | "Validation: OK", a list under "Validation errors:", or "Validation: editing..." while an editor is open. |
| **Conversations** | Saved chats for this item — "Loading conversations..." then the list, or "No saved conversations." If a chat can't be opened in Console, the list is refreshed and the chat's row is selected so you can try again. |
| **Readiness** | Whether the Console actions will work right now (see below). |

Which action buttons appear depends on what you selected:

| Selection | Send to Console draft | Chat now | Include assigned voice profile | Export JSON | Export PNG | Delete |
|---|---|---|---|---|---|---|
| Character | shown | shown | shown | shown | shown | shown |
| Persona | shown | shown | hidden | shown | hidden | shown |
| Dictionary | hidden | hidden | hidden | hidden | hidden | shown |
| Lore book | hidden | hidden | hidden | hidden | hidden | shown |
| Nothing selected | shown, disabled | shown, disabled | shown, disabled | shown, disabled | shown, disabled | shown, disabled |

**Include assigned voice profile** is a checkbox rather than a button: tick
it to carry a character's voice along with **Export JSON**. It only takes
effect once that character has a voice assigned — see
[Characters & personas](roleplay-chat-dictionaries/characters-and-personas.md).

The **Readiness** line is the single source of truth for why a Console
action won't fire:

- "Ready to chat in Console." — both actions will work.
- "Pick a character or persona to start chatting." — nothing is selected yet.
- "Console chat is for characters and personas." — a dictionary or lore
  book is selected; only characters and personas go to Console.
- "Save or discard your edits to chat in Console." — save (or discard) first.
- "Chat now and Send to Console draft blocked: \<reason\>" — something else
  closes both actions.
- "Chat now blocked: \<reason\>" — the selection is fine, but the chat
  provider the handoff would use isn't ready. **Send to Console draft**
  still works; **Chat now** doesn't. Send to Console draft only stages a
  draft the model does not see; to chat as the character or persona, use
  **Chat now** once the provider is ready. The header shows **Chat
  provider not ready · Settings ›** whenever that provider isn't ready,
  whatever is selected.

### Sending to Console

Both actions stage a card built from the item's full record (its name,
description, personality, scenario, and system prompt) — they don't send
anything by themselves.

- **Send to Console draft** stages it as context for your next message, with
  the suggested prompt "Use \<name\> to guide the next response." Console
  confirms with "Staged in Console." This stays available even when the
  provider isn't ready — you're only staging.
- **Chat now** opens Console on a fresh chat with the suggested prompt
  "Respond as \<name\>." and confirms with "Chat staged in Console." It
  refuses to run while the provider is unready.

A third route sits outside the Inspector: the centre pane's **Preview
conversation** has its own **Open in Console** button, which carries the
test exchange you just ran into a real session. See
[Characters & personas](roleplay-chat-dictionaries/characters-and-personas.md).

### Leaving with unsaved edits

Switching modes, changing selection, or cancelling an editor with unsaved
work (its **Cancel**, or Escape twice from one of its fields: the first
leaves the field for **Cancel**) first raises the **Unsaved Changes**
dialog, naming the item and asking whether to close it. **Keep Open**
returns you to the editor; **Close Without Saving** discards the edits and
continues (Escape is the same as Keep Open). Deleting an item with unsaved
edits shows two dialogs in a row — discard first, then the delete
confirmation.

Leaving Roleplay for another screen with unsaved work (a character or
Persona form, a staged avatar, or unsaved visuals) asks **Finish Roleplay
drafts before leaving**, naming what is unsaved: **Save and continue**,
**Discard and continue**, or **Stay** (Escape is Stay). **Ctrl+Q** asks
the same question before quitting. If a Roleplay save or reaction
generation is still running, Ctrl+Q first says "Waiting for Roleplay work
to finish before quitting" and carries on once that work is done. If a
save fails, **Some Roleplay drafts could not be saved** names what failed
and offers **Retry** or **Stay**, so neither leaving nor quitting drops a
draft that did not save. If a question Ctrl+Q raised closes before you
answer it, Chatbook stays open and says "Quit cancelled."

## Common tasks

1. **Switch kinds.** Click a chip in the **Kind:** strip, or press **c**
   (Characters), **p** (Personas), **d** (Dictionaries) or **l** (Lore)
   from the list, a kind chip or a pane handle. From the same places **[**
   and **]** step to the previous/next kind.
2. **Create something in the current mode.** Press **n** on the list (or
   **Ctrl+N** anywhere, or click **+ New** in the Library rail), then
   **Enter** on the highlighted Blank. The new item appears in the list and
   its editor opens in the centre pane; **Ctrl+S** saves the character or
   persona editor you are in, while dictionaries and lore books have their
   own Save button.
3. **Find an item.** Press **/** (or **Ctrl+F**) to jump into the search
   box and type. Press Enter to drop into the results list, then Enter
   again (or click) on a row to open it.
4. **Send a character to Console.** Select the character, check the
   Inspector reads "Ready to chat in Console.", then press **Send to Console
   draft** to stage it as context, or **Chat now** to open Console on a new
   chat as that character. Ctrl+Enter no longer sends to a Console draft:
   the staged card never reached the model. Use Chat now.
5. **Give the centre pane more room.** Click **<** in the Library header
   and **>** in the Inspector header. Click the **Library** or
   **Inspector** handle to bring either rail back.

## Keyboard & commands

> **Kind keys are the single letters c / p / d / l, not Ctrl+digits.**
> Ctrl+1 … Ctrl+0 always change *screens* now (they belong to the global
> nav layer), so on this screen the four kinds use plain letters. Letters
> act only from a list, a kind chip or a pane handle: a focused text box
> types them, and a focused button ignores them. From a field, press
> **Escape** in the search box (focus lands on the list; while a search
> matches nothing, the first Escape clears it in place and the next one
> moves to the list), **Shift+F6** to the Library's list (or **F6** until
> focus reaches it), or click a kind chip. An editor field's first Escape stops
> on the editor's **Cancel**, where the letters do nothing. The nav bar and
> **Ctrl+P** work here as everywhere.

Screen-level keys only — global keys live in the [guide index](index.md).
The footer names the keys that act where focus is, and **F1** lists them in
two groups, **Now** (for the focused list, field or button) and **Find and
move**, followed by the Escape ladder. The table below keeps F1's group
order (Enter and Escape, the **Now** keys, then **Find and move**); F1's
**Now** rows follow the footer and change with focus.

<!-- roleplay-keys:begin -->
| Key | Action |
|---|---|
| Enter | What the footer's **enter** names: open the highlighted item (the list), go to the list (the search box), switch kind (a kind chip), or press the focused button |
| Escape | One step back, never off the screen: leave a field (in the character or persona editor, for its **Cancel**; a search that matches nothing is cleared first), close a chat transcript, cancel an open editor, go from the centre pane or Inspector to the list; on the list, clear the search and tag, then the marks, then go to the kind strip |
| m | Mark or unmark the highlighted item (the list) |
| s | Cycle the sort (the list; Characters and Personas) |
| Space | Turn the highlighted lore book or dictionary on or off (the list) |
| Del | Delete the marked items, or the highlighted one when none is marked; the delete dialog asks first (the list; fn+Delete on a Mac keyboard) |
| n | Open the **New** chooser, from the list, a kind chip or a pane handle (server characters say they are read-only) |
| i | Open the **Import…** picker, from the list, a kind chip or a pane handle |
| Ctrl+S | Save, while focus is in the character or persona editor (it presses that editor's **Save**); anywhere else it saves nothing and says "ctrl+s: nothing to save here" |
| c / p / d / l | Switch to Characters / Personas / Dictionaries / Lore, from a list, a kind chip or a pane handle (a text box types the letter; a button ignores it) |
| [ / ] | Previous / next kind, from the same places |
| / | Search this kind: focus the Library's search box, opening the Library first if it is collapsed (from a list, a kind chip or a pane handle) |
| Ctrl+F | Search this kind from anywhere, a text box included; Enter there moves into the list and puts the cursor on the first match once the results appear |
| Ctrl+N | Open the **New** chooser from anywhere (the current kind's Blank is highlighted) |
| F6 / Shift+F6 | Next / previous pane: the Library lands on its list, the centre pane on an open transcript or the test chat, the Inspector on a character's conversations (elsewhere on its collapse button) |
| Tab / Shift+Tab | Next / previous control on this screen; never into the nav bar |
<!-- roleplay-keys:end -->

## Related settings & docs

- Child pages: [Characters & personas](roleplay-chat-dictionaries/characters-and-personas.md) · [Lore books](roleplay-chat-dictionaries/lore-books.md) · [Chat dictionaries](roleplay-chat-dictionaries/chat-dictionaries.md)
- Concept and format deep dives: [World & Lore Books](../Features/World-Lore-Books-Documented.md) · [Chat Dictionaries](../Features/ChatDictionaries-Documented.md) — the data
  model, matching rules, and file formats. Their UI walkthroughs describe
  a retired tab and no longer match this screen.
- Where the work lands: [Console ▸ Context & RAG](console/context-and-rag.md)
  shows which dictionaries and world books are in play on a live chat, and
  [Console ▸ Chat basics](console/chat-basics.md) covers sending itself.
- `config.toml`: this screen reads no section of its own. The only setting
  it reflects is your chat provider default — what the Readiness line and
  the header's **Chat provider not ready** chip report on.

## Quirks & troubleshooting

- **Pressing c / p / d / l (or [ / ]) typed a character instead of changing
  kind, or did nothing.** Those are plain characters, so any focused text
  box takes them first — including the name field of an item you just
  created — and on a focused button other than a kind chip or a pane
  handle they do nothing. Escape from an editor field stops on the
  editor's **Cancel**, a button, so the letters still do nothing there.
  Press **Shift+F6** to the Library's list (or **F6** until focus reaches
  it), or **Escape** in the search box (twice while a search matches
  nothing: the first clears it in place), or click a kind chip.
- **Ctrl+2 takes me to Console now, not Personas mode.** Intended — the
  Ctrl+digit row is the global screen navigator everywhere (Roleplay's
  modes moved to **c / p / d / l**).
- **+ New, Duplicate and Tag are greyed out in Characters mode.**
  You're on a server runtime, where characters are read-only, and the sort
  button reads "Server order" (the short form "Server" only where the
  one-row toolbar is tight, at a 160-column terminal). **Ctrl+N** does
  nothing there either: it opens no chooser and creates nothing (the same
  rule as + New; switch to Personas, Lore or Dictionaries to create those),
  and **n** says "Server characters are read-only here.".
  Import stays on, but a character card or a Buddy
  pack is refused ("Server characters are read-only here. {file} was not
  imported."); lore books, dictionaries and Actor Packs are not refused.
  Export, Edit, and Delete are disabled for the same reason. Switch to a
  local runtime to author characters.
- **The Inspector only offers Delete.** A dictionary or a lore book is
  selected; the Console and export actions apply to characters and
  personas only.
- **My collapsed rail came back.** Rail collapse lasts for the current
  visit — leaving the screen and returning gives you both rails open
  again.
- **My marks are gone.** Leaving Roleplay clears every mark, by design
  (marks are never saved, so a bulk delete never acts on rows you marked
  on an earlier visit). Switching kinds keeps them.
- **The Inspector's Delete ignored my marks.** It acts on the open item
  only. Use **Delete…** in the marks bar to delete the marked items.
- **Ctrl+S said "ctrl+s: nothing to save here".** It presses Save only
  while focus is inside the character or persona editor (outside its
  visual-identity and policy sections, which save themselves). Anywhere
  else it saves nothing and says so; "ctrl+s: no changes" means that
  editor's Save is off. Dictionaries and lore books save from their own
  Save buttons.
- **A mode chip looks "coming soon".** None are any more — all four modes
  are live. Prompts moved out to Library and is no longer a mode here.

—
*Verified against dev @ acaae68e9 + task-2725 deferred center views — 2026-08-07 (modes, selection, editor open/cancel exercised live)*
