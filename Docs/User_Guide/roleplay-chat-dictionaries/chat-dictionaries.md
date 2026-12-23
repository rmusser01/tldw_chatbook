# Chat dictionaries — find/replace rules applied to your message before it reaches the model

At 40 rows or fewer, choose **Try a sample** to open the preview and
**Back to editor** to return. On taller terminals the preview stays
below the editor. Save settings and entries before testing changes.


## What this screen is for

A chat dictionary is a named list of find/replace rules. Link it to a saved
conversation to expand shorthand in outgoing messages. For example, "Meridian"
can become "Meridian, the sunken clock-tower city". Only eligible matches
change the text. Copying a dictionary to a card saves a snapshot separately.

The mental model in one line: **your text goes in, the rewritten text goes to
the model, and your saved transcript keeps what you actually typed.** Only the
last message you sent is rewritten — earlier history, the system prompt and the
reply are untouched — and a message starting with a slash command is skipped.
For lore that is *injected* rather than substituted, see the parent
[Roleplay & Chat Dictionaries](../roleplay-chat-dictionaries.md) page.

## Getting there

Press **Ctrl+4** to open **Roleplay**, then click
**Dictionaries** in the "Modes:" strip — or press **d**, which picks that
mode while this screen is open (the mode keys are the single letters
**c / p / d / l**; a focused text box types the letter instead, so press
**Ctrl+F**, then **Enter** to return to the list). The descriptor above the rail reads
"Dictionaries — text find/replace rules."

The Library rail lists your dictionaries; before you have any it reads "No
chat dictionaries yet - use New or Import to add one." Each row shows the
name and **on** or **off**, with "{N} rules" on a dim second line when the
list is wide enough. Highlight a row and press **Space** to switch that
dictionary on or off without opening it; switching one off says "{name}
turned off · space to undo".

## Layout tour

![Dictionary entries and preview](../images/roleplay/dictionary-entries.svg)

- **Library rail** (left) — **Import…** on its header row, then the search
  box and **+ New**, then the dictionary rows. **Duplicate** is in the
  Inspector.
- **The detail pane** (centre) — five tabs: **Entries**, **Settings**,
  **Stats**, **Versions**, **Attachments**, over a status line reporting the
  outcome of whatever you just did.
- **Substitution preview** (below the tabs, this mode only) — a
  sample-text box, a **Run preview** button, the before/after result.
- **Inspector** (right) — for a dictionary it offers **Duplicate**, **Delete**
  and the Buddy controls, and its readiness line reads "Console chat is for
  characters and personas."
  You attach a dictionary from its own **Attachments** tab (or from Console)
  rather than from the Inspector.

## Features & controls

### The Entries tab

The table lists the rules in application order under the columns **pattern**,
**replacement**, **type**, **prob %**, **group** and **pri**; a switched-off
rule is dimmed and its pattern cell ends in "off". Click a row to load it into
the form below.

| Control | What it does |
|---|---|
| Pattern | The text to look for |
| Regex pattern (switch) | Off = literal text; on = a regular expression |
| Probability % | How often the rule fires, 0–100 (default 100) |
| Group | Optional group name; see below |
| Max repl. | How many matches in one message get replaced (default 1) |
| Entry enabled (switch) | Turns this one rule off without deleting it |
| Case-sensitive (literal keys) (switch) | Match capitalisation exactly — literal patterns only |
| Priority | Which rule wins inside a group (higher wins) |
| The large box | The replacement text |
| Add / Update / Delete / Move up / Move down | Add a rule, save the highlighted one, remove it, reorder it |

How the rules behave:

- **Literal vs regex.** A literal pattern matches whole words only, so "cat"
  does not fire inside "catalogue". With **Regex pattern** on you write an
  expression, or write the `/pattern/flags` form yourself with the flags `i`
  (ignore case), `m` (multi-line), `s` (dot matches newlines). Case-sensitivity
  applies to literal patterns only — for a regex use `/i`.
- **Probability** is a percentage roll per message: 100 always fires, 25 fires
  about a quarter of the time, 0 never fires. **Max repl.** caps replacements
  within one message, so "1" leaves later mentions alone.
- **Groups are mutually exclusive.** Give several rules the same group name and
  only one fires per message — the one with the highest **Priority**. Rules with
  no group all fire independently.

Editing is immediate: **Add**, **Update**, **Delete** and the move buttons write
straight to the dictionary. The line above the form shows problems first — "A
pattern is required (an empty pattern can never fire).", "Probability must be a
whole number 0-100.", "Max replacements must be a positive whole number.",
"Priority must be a whole number.", "Select an entry row first." Entry text you have not
added is asked about before you leave the dictionary, pick another rule, or
delete or move one; see
[Leaving with unsaved edits](../roleplay-chat-dictionaries.md#leaving-with-unsaved-edits).
If the list could not be reloaded after a change, the rows shown may no longer
match the stored ones. **Update**, **Delete** and the move buttons then change
nothing, and the line above the form reads "This list is out of date. Open the
dictionary again first."

### The advisory list under the entries

Below the buttons sits a list of findings about the rules you have written, each
reading like `[probability_zero] hello — Probability 0 means this entry can
never fire.` These **warn, they never block**. Click one to jump the table to
the rule it is about:

- "Pattern does not compile; the engine will treat it as a literal."
- "Case-sensitive is ignored for regex entries; use the /i flag instead."
- "Same pattern and type as an earlier entry; only one will usually fire."
- "Probability is not a number; the editor will display 100% until it is fixed."
- "Probability 0 means this entry can never fire."

### The Settings tab

**Name** and a description box; a strategy select (**sorted_evenly** — the
default, alphabetical by pattern; **character_lore_first**;
**global_lore_first**) setting the order rules are considered in when the budget
is tight; **Token budget** (default 1000), capping how much replacement text one
message may pull in; an **Enabled** switch for the whole dictionary; **Save
settings**, which answers "Saved." or "A name is required."; and **Export JSON**
/ **Export Markdown** under the note "Exports read the last saved state."

If you change settings and then open another item, switch modes, leave
Roleplay or quit, choose **Stay** to keep editing, **Save and continue**
to apply changes first, or **Discard and continue** to return to the last
saved settings. A failed save keeps the draft open for retry. These choices
cover the settings form. They do not undo entry edits already saved.

### Stats, Versions and Attachments

**Stats** summarises the loaded dictionary: "Entries: N", "Types — literal: N ·
regex: N · disabled: N", "Approx. replacement tokens: N", a "Priority:
min..max" line when any rule uses one, and "Dictionary enabled: yes/no".

**Versions** is the history, newest first, under **rev**, **action**, **name**
and **created** — a revision per settings save and per entry change. **View**
prints that revision's summary below the table; **Revert…** asks "Revert to
revision {n}? Current settings and entries are replaced." first (and says so if
entry text you have not added will be lost), and is itself
recorded as a revision. **Attachments** lists the conversations this dictionary
is live in ("No linked chats yet." until it is), with
**Link to chat…** and **Unlink**.

### Substitution preview

**Sample only** uses the selected dictionary's settings. Native Console
uses a 500-token budget and sorts entries evenly across the active set.
Check the fired and skipped entries and compare the sample budget before
relying on a result. A sample does not prove that a chat is linked.

Type a sample message into the box and press **Run preview** (or **Ctrl+Enter**
from that box): the pane shows your text before and after with the changed spans
marked, and the status line reads "No differences - no entry changed the
sample." or "Changed spans highlighted below." (until you pick a dictionary it
prompts "Select a dictionary to preview substitutions."). A summary then counts
"{fired} fired · {skipped} skipped · {used}/{budget} tokens" — plus "· over
budget" when the replacements did not fit — over one line per rule that fired
(`pattern → replacement · ×2 · 14 tok`), then the near-misses and why:

- "skipped: lost group scoring" — another rule in the same group won.
- "skipped: probability roll — re-running may differ" — the dice said no.
- "skipped: cooldown or delay" — a timed effect held it back.
- "skipped: token budget" — the budget ran out before this rule.
- "skipped: disabled" — the rule is switched off.
- "replacement failed — see logs" / "no replacement — text changed by an earlier entry"

### Importing and exporting

**Import…** in the rail opens the one Import picker (see the [parent
page](../roleplay-chat-dictionaries.md)); a dictionary lands in Dictionaries
whatever mode is showing. When it is selected for you (Dictionaries showing
or switched to, nothing unsaved in the way) the toast reads "Ship Talk
imported."; when it is not, the toast names where it went instead ("Imported
Ship Talk · in Chat dictionaries"). `.json` and `.md` files up to 10 MB are read
("{file} is larger than 10 MB; nothing was imported." above that; Markdown
is under the picker's **Markdown** filter), and a file that could also be a
card asks "Import {file} as:" first. So does a Markdown file without a
`---@@@---` line, with **Chat dictionary** highlighted: press Enter. A name already in use is imported
anyway as "{name} (imported)", announced as "Name in use - imported as
'…'."

**Export JSON** is the full backup. **Export Markdown** is lossy and says
so first: "Markdown keeps only pattern and replacement text. These fields
are DROPPED: regex/type, probability, group, max replacements, timed effects,
enabled, case-sensitivity, priority. Use JSON for a full backup." with
**Export anyway** / **Cancel**. Markdown *import* drops the same fields.

### Attaching a dictionary so it actually does something

For native Console, open **Attachments → Link to chat…** and choose a
saved conversation. **Unlink** removes that chat's link. Check the list
before you edit or revert the dictionary. All linked chats can pick up
the change on later turns. A disabled dictionary remains linked but cannot
rewrite messages.

On a character, **Dictionaries → Copy to card…** stores a snapshot.
**Remove copy** removes it from the card. Editing the original leaves
the snapshot unchanged. To refresh it, remove the copy and copy again.
Native Console collects dictionaries linked to the conversation. A same-name
card copy does not take over when you disable a linked dictionary.
For Console's own attachment controls, see
[Console ▸ Context & RAG](../console/context-and-rag.md).

## Common tasks

1. **Create a dictionary and add one rule.** Press **+ New** (or **Ctrl+N**)
   and **Enter** on "Chat dictionary"; you land on **Settings** with the
   name focused — type a name, press **Save
   settings**. On **Entries**, type the text to find into **Pattern**, the
   replacement into the large box, press **Add**.
2. **Check what it will do.** Type a sentence containing the pattern into the
   sample box, press **Run preview**; the after-text
   shows the change and the summary confirms "1 fired".
3. **Make a rule fire only sometimes.** Highlight it, set **Probability %** to
   e.g. `25`, press **Update**. Re-run the preview a few times — when it does
   not fire you will see "skipped: probability roll — re-running may differ".
4. **Turn one rule off without deleting it.** Highlight it, switch **Entry
   enabled** off, press **Update**; its row dims and ends in "off".
5. **Attach it to a conversation.** Open **Attachments**, press **Link to
   chat…**, search, select the row, press **Link**.
6. **Back it up.** On **Settings** press **Save settings**, then **Export
   JSON**; the status line reports where the file went.

## Keyboard & commands

| Key | Action |
|---|---|
| d | Switch to Dictionaries mode (while this screen is open, focus outside a text box) |
| Ctrl+N | Open the **New** chooser on "Chat dictionary" (Enter creates it) |
| Ctrl+F | Focus the rail's search box |
| Space | Turn the highlighted dictionary row on/off |
| Ctrl+Enter | Run the substitution preview (from the "Try it" box) |

**Ctrl+S does not save a dictionary.** Use **Save settings**; entry edits save
the moment you press **Add**, **Update**, **Delete** or a move button. Elsewhere
on this screen Ctrl+Enter is the attach-to-Console shortcut, a no-op for a
dictionary.

## Related settings & docs

- [Chat dictionaries — concepts & file format](../../Features/ChatDictionaries-Documented.md)
  — the deep dive on pattern matching, groups, timed effects, budgets and the
  Markdown file format. Two caveats: its UI walkthrough describes a retired tab,
  not this workbench; and the `[group]key: value|33` syntax it shows is **not**
  parsed by the current importer (Markdown import keeps pattern + replacement).
- [Characters & personas](characters-and-personas.md) — the "Dictionaries
  (copied into this character)" panel.
- [Console ▸ Context & RAG](../console/context-and-rag.md) — attaching,
  detaching and inspecting dictionaries from a live chat.
- [Roleplay & Chat Dictionaries](../roleplay-chat-dictionaries.md) — the
  screen's other three modes; [Guide index](../index.md) — global keys.
- `config.toml` `[ChatDictionaries]` — legacy keys (including
  `enable_chat_dictionaries` and `chat_dictionary_replacement_strategy`) that
  this path does **not** read: attached plus enabled is what decides whether a
  dictionary applies.

## Quirks & troubleshooting

- **A preview can fire rules a real send drops.** The preview uses the
  dictionary's own **Token budget** and strategy; the Console send path uses a
  fixed 500-token budget and `sorted_evenly`. If a rule fires in the preview but
  not for real, check the preview's token count against 500.
- **Timed effects have no editor fields.** Cooldown, delay and sticky survive
  JSON export/import and **Duplicate**, but nothing here sets them — the preview
  can still report "skipped: cooldown or delay" for an imported rule.
- **The entry list reloads after every change.** Rules are tracked by position,
  so adding, deleting or moving one refreshes the whole table and the row you
  were on may shift. Preview results below 100% probability are not repeatable
  either — by design; the skip reason says so.
- **Leaving the screen drops your dictionary selection** — re-select it when you
  come back (task-488).
- **Exports read the last saved state.** Press **Save settings** before
  exporting, or your latest Settings edits will not be in the file.
- **One dialog at a time.** While an import, export, attach or detach dialog is
  open, pressing another of those buttons does nothing.
- **"Save failed: the dictionary changed since it was loaded. Reselect and try
  again."** — something else changed it; re-select it and redo the edit.

—
*Verified against dev @ 8b7fa5eb6 — 2026-07-31*
