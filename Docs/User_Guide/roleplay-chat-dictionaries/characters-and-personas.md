# Characters & Personas — author who the AI plays

## What this screen is for

A **character** gives the AI a role, a scenario and an optional opening line.
A **persona** gives the AI reusable instructions. For example, make a
Copy editor persona to flag unsupported claims in your essays. Both belong
to the assistant. To change your own name, use **Your name in this chat**
in Console settings or set the default **Chat display name** in Settings.

## Getting there

Press **Ctrl+4** to open Roleplay. You can also search **Ctrl+P** for
“assistant profiles” and choose Roleplay. Select **Characters** or
**Personas**. Outside a text field, press **c** or **p** to switch.

## Layout tour

![Character editor](../images/roleplay/character-editor.svg)

Select an item in the Library list and press **Enter** to open it. The
open card has an **Edit** action. A character also has **Conversations**
for returning to earlier stories and two panels for copies of dictionaries
and world books. **+ New** and **Import…** are in the Library rail.

The card actions affect the open item even if you have marked other rows.
For bulk export or deletion, use the [marks bar](../roleplay-chat-dictionaries.md#marks-and-the-marks-bar).

## Included pixel-migu character and Buddy

For the complete setup, movement, voice, and troubleshooting workflow, see the
[Persona Buddy guide](../buddy.md).

![pixel-migu expression palette](../images/roleplay/pixel-migu-expressions.png)

A fresh local profile includes **pixel-migu** in both **Characters** and
**Personas**. No art import or image-generation setup is required.

- For character chat, select **pixel-migu** in Characters and choose **New chat**. Its avatar follows the idle, thinking, speaking, and error states.
  The Console reaction picker offers all 18 expressions, including happy,
  surprised, confused, wave, celebrate, and love.
- For the animated companion, select **pixel-migu** in Personas and choose
  **Use for Buddy** in the Inspector. Its animation pack includes listening,
  thinking, speaking, typing during tool work, approval, error, and offline
  states.

These are optional selections. Installing or upgrading does not replace your
current assistant or enable Buddy. Your edits, renamed entries, deleted entries,
and customized visual packs survive restarts. Character reactions and Buddy
animations use their respective existing controls; automatic sentiment-based
expression selection is not added by this bundle.

## Features & controls

### The character card

![Character card](../images/roleplay/character-card.svg)

Rows render as "Label: value" and appear only when filled in: **Name**
(falling back to "Unnamed Character"), **Description**, **Personality**,
**Scenario**, **First message** (the greeting the character opens with),
**System prompt**, **Post-history instructions** (text pushed in after the
conversation so far), **Creator**, and **Version** (defaulting to "1.0").
Three rows always show: **"Tags: none"** (or a comma-separated list),
**"Alternate greetings: N"**, and **"Avatar: none"** / **"Avatar: embedded"**;
the first alternate greeting, if any, is previewed underneath. **Edit** opens
the editor, and stays disabled until a saved character is loaded. Below the
rows sit the **Voice & Speech** block (next section) and, in Characters and
Personas modes, the **Test chat (not saved)** pane.

### Voice & Speech

This block appears on both the card and the editor. A picker chooses the
voice this character speaks with — its first option is **"Use global
default"**, meaning the app's normal text-to-speech voice — over four
buttons: **Preview** (hear it), **Create** (make a new voice profile),
**Edit**, and **Remove**. **Edit** reads **"Repair"** instead when the
assigned profile has gone missing.

On a character you have not saved yet the status line reads **"Save/reopen
before assigning."** — save first, reopen the character, then pick a voice.
You may also see **"Loading voice profiles…"** or, after profiles change
underneath you, **"Voice profiles changed; reselect to retry."**

### Try a test chat (Preview conversation)

In Characters and Personas modes the centre pane starts with a
**Test chat (not saved)** toggle — "Test the selected character
or persona in an ephemeral conversation; nothing is saved." Expand it to
try the character before committing to a real chat:

| Control | What it does |
|---|---|
| Provider line | Names the model that will answer, so you know what you are testing |
| **"Greeting:"** picker | Choose which greeting opens the test — handy once you have alternates |
| "Test message..." | Type the line you want to try |
| **Test Reply** | Sends it and shows the reply in the transcript above |
| **Reset** | Clears the test conversation |
| **Send to Console draft** | Stages the temporary test in a separate Console conversation |
| **Configure** | "Open Settings > Providers & Models to change which provider answers character chats." |

Nothing here is saved: closing the pane or leaving the screen discards the
test exchange.

### Editor — the generation toolbar

| Control | What it does |
|---|---|
| "Context: whole character" ⟷ "Context: field + description" | Click to flip. Tooltip: "How much of the character the model sees when generating a single field" |
| "Generate whole character…" | Opens the concept row. Tooltip: "Draft every empty field from a short concept" |
| Concept row | An input reading "One-line concept, e.g. a drowned-library archivist", plus **Draft** and **Cancel**. It belongs to one draft: starting another character ("Character · Blank" or "From a portrait") or opening one with **Edit** closes it and empties the input; "From a concept" opens it again, empty |
| Per-field **Generate** | Drafts that field alone; reads "Generating…" while it works |

Everything here drafts with the model Console is set to use, and there are two
behaviours worth keeping apart. A **per-field Generate** never writes into the
field: the text arrives in a preview panel titled "Generated {field} - review
before applying" (filling in as it streams) with **Accept**, **Regenerate**
and **Discard** — nothing touches your form until **Accept**.
**Draft** (whole character) writes straight into the form, but only into
fields that are *empty*, so filling a blank card never overwrites text you
already wrote; it reports "Filled N empty field(s)." or "Nothing was filled:
every generated field already has content." Failures read "Could not
generate: …".

### Editor — fields

Primary fields, in form order: **Name** (placeholder "Character name"),
**First message**, **Description**, **Personality**, **System prompt** — each
long one carrying its own **Generate**. **"Advanced ▸"** expands (to
"Advanced ▾") — collapsed every time you open the editor — and holds
**Scenario**, **Post-history instructions** and **Creator notes** (each with
**Generate**); **Creator**, **Version** (defaulting to "1.0") and **"Tags
(comma-separated)"**; and **Alternate greetings**, a real list rather than a
text box — type into the box, press **Add**, then select a row to **Update**,
**Delete**, **Move up** or **Move down**.

### Editor — avatar and expressions

The avatar row reads "Avatar: none" or "Avatar: embedded" ("Avatar:
generating…" while an image is being made), followed by **Upload**,
**✨ Generate** and **Remove**. **Upload** opens "Upload Character Avatar"
(filters for Image Files, PNG Files, JPEG Files, WEBP Files and GIF Files);
files must be **5 MB or smaller** and one of "PNG, JPG, JPEG, WEBP, or GIF",
or you get "Avatar image must be 5 MB or smaller." or "Unsupported avatar
image type…". On success: **"Avatar staged. Save the character to persist
it."** — nothing is stored until you press **Save**. **✨ Generate** needs a
Description first ("Add a description first.") and an image-generation backend
set up in Settings; without one, the toast names the setting to fix.

Below that sits a block headed **Expressions** with a "Style: …" readout and
four buttons — **Style…** (pick the image style), **✨ Generate all**, **Import
set…**, **Export set…** — over one row per expression state (*thinking*,
*speaking*, *error*), each with **Upload**, **✨ Generate** and **Clear**. Those
buttons stay disabled until the character has been saved once ("Save the
character to add expressions."), and exporting a set before saving is refused
too. **✨ Generate all** asks first — "This will overwrite the existing avatar
and/or expression images. Continue?" (**Generate all** / **Cancel**) — and
reports "{k}/{N} generated.".

### Editor — living portrait imports

Open **Living portrait** under a saved local character's artwork. Choose `idle`
for the active portrait, an operational expression (`thinking`, `speaking`,
`error`), or a saved pack expression key, then **Prepare saved artwork**. Save
changed portrait artwork or Apply reaction-artwork changes first. Prepare never
saves unrelated text edits. Server characters are read-only.

Select each of the six slots and **Import / replace…** a still PNG, JPEG or WebP:
`rest`, `small`, `open`, `blink_rest`, `blink_small`, `blink_open`. All images must
have matching dimensions. Each image is limited to 1,048,576 pixels and 4 MiB;
the complete normalized set is limited to 16 MiB. Animated images are refused.
Artwork made in an external image editor or service, including ChatGPT, uses this
same import workflow. Export six separate files with identical framing and dimensions;
for square images, 1024×1024 meets the pixel limit. Keep the originals when preparing
smaller copies. The app does not resize over-limit imports automatically.

**Clear slot** only changes the draft. Compare the source with the Console-sized
preview, cycle all six poses, inspect individual poses, or run **Idle + blink**
without generating images or playing speech. Review a 2×3 matrix: each mouth state
(closed, small, open) needs both open and closed eyes. Check matching mouth shapes
within each pair and consistent lighting, head position and background across all
six. Externally generated files can differ despite sharing a reference; replace any
inconsistent imported slot before Apply.

**Apply performance** publishes all six poses together. **Cancel draft** keeps the
applied artwork; **Remove applied** restores ordinary artwork. Changing the
character, profile or source invalidates the draft. Reopen and Prepare to inspect
the stored set. Performances stay in the local profile and its full backups;
character cards, Actor Packs, sync and server exports do not carry them.

### Editor — reusable eye and mouth regions

After **Prepare saved artwork**, choose **Edit regions…**. Mark the image-left eye,
image-right eye and mouth by clicking two opposite corners, or use the labeled
X/Y/Width/Height fields entirely by keyboard. Values are prepared-image pixels;
letterboxing is excluded and resizing the view leaves saved coordinates unchanged.
Each region must be at least 3×3 pixels, inside the base and separate from the others.
The source crop and feather mask help check the selected boundaries. The overview's
L/R/M markers identify the three regions.

Confirm **Base: open eyes, closed mouth**, then **Save regions**. If this condition is
false, use another saved base or ready-made imports. Regions are local preparation
settings, reused when the exact source is prepared again. Save does not activate new
artwork. Changing regions stops only the current draft sample and starts a new
rest-only draft; the applied performance stays active. An unchanged Save keeps its
revision and draft. Cancel in the region dialog discards only unsaved region edits.
Saved regions survive **Remove applied** and full-profile backup/restore; portable
character/Actor Pack/Chatbook exports and sync omit them.

### Editor — generate poses and hear a sample

After preparing saved artwork and **Save regions**, **Generate components (3)…**
offers three sequential image-edit requests to the configured reference-image backend:
eyelids, small mouth and open mouth. The confirmation names the provider, model/workflow,
destination, source and count. Charges may apply. No other provider or automatic paid
retry is selected. Ready-made imports remain available without a configured backend. If the saved source
cannot produce a reference within image limits, component generation and region
selection are unavailable; manual imports, Apply and Remove still work.

After confirmation, a fresh batch starts a rest-only draft and clears all prior draft
components. Successful responses contribute pixels only through the saved regions;
the source lighting and pixels outside those regions stay unchanged. The app assembles
both eye variants of every mouth state from shared finished components. All three
components are required before Apply or a speech sample. A failed/uncertain component
retains only successes from that batch; old slots cannot complete it.

Use the separate **Eyelids / Small mouth / Open mouth** selector and **Retry component
(1)…** for one explicit retry. Eyelids replaces the three blink poses; a mouth retry
replaces its open/closed-eye pair. Other frame bytes stay unchanged. A failed retry
keeps its previous valid candidate. An uncertain request may already have been charged.
Source/character/profile/regions or image-settings changes reject late results and
cancel remaining requests. Nothing activates before **Apply performance**.

**Review pairs…** opens a static 2×3 matrix: mouth columns closed/small/open and eye
rows open/closed. Choose an eye or mouth detail for common crops copied from the
original frame PNGs. Arrow keys or h/j/k/l pan while the image has focus; the labeled
numeric X/Y offsets allow precise navigation. Large regions use bounded crops instead
of a six-canvas montage. Terminal glyph colors are approximations; review data itself
uses original RGBA pixels. Close returns to the same draft with no generation, audio,
Save or Apply. Review has no mandatory acknowledgement checkbox. If another editor changes the saved
source or regions, the open review closes and clears its old artwork; Prepare again
to review the new state. A temporarily unavailable check closes the dialog while
retaining your draft.

Exact pairing does not guarantee convincing eyelids, lips or registration within a
patch. Inspect for seams and alignment; retry a component or adjust regions as needed.
Reopen and Prepare reuses matching regions and validated applied component provenance
without feathering it again. Successful manual Import/Clear drops component lineage;
ordinary six-frame Apply remains available, and generating components again starts
a fresh batch. Cancelled or invalid imports retain the prior candidate.

With six poses ready, **Play speech sample…** confirms the selected character's current
voice destination and says: “Hello. This is a portrait preview. Notice the pauses.”
The sample animates only this draft's preview and creates no chat message or automatic
speech preference. **Stop sample**, Cancel or leaving the source stops only that
sample. Missing TTS leaves imports, generation, offline review and Apply available.
Static or Reduce motion suppresses automatic preview movement; individual poses can
still be selected for review.

### Editor — saving and validation

The footer lists problems under **"Validation errors:"** — **"name:
required"** and **"image exceeds 5 MB"** both block **Save** (the offending
row is outlined in red), while **"greeting N is blank"** is only a *warning*
and never blocks the save.

**Save** names the saved character and leaves the editor open for further
changes. If you switch items while editing a draft, choose **Save and
continue**, **Discard and continue** or **Stay**. Press **Escape** in the
dialog to stay in the editor.

**Creating, duplicating, deleting.** Use **Ctrl+N** then **Enter** on
**Character · Blank** to start with the cursor in Name. **Duplicate** makes
a copy immediately. Check the new name before editing it. **Delete open
card** targets only the open character. For several items use **Delete N
marked** in the marks bar. Verify the listed names before confirming.
There is no undo on this screen.

### Importing and exporting a card

**Import…**, on the Library rail's header row, opens the one Import picker
(its filters and refusals are on the parent page); a card becomes a
character whatever mode is showing. What reads as a card: **PNG cards**
carrying the standard embedded card data (older and v3 flavours), **WebP
cards** carrying it in their EXIF comment, and **text cards** — `.json` and
`.md`, or `.yaml` and `.txt` under **All Files** — as raw JSON, as front
matter, or as a fenced JSON block; common exports from other apps are
converted on the way in. Other image types, and files with no Roleplay
shape, are refused before they are read in full ("{file} is not a Roleplay
file; nothing was imported."). A JSON or Markdown file that could also be a
lore book or a chat dictionary asks "Import {file} as:" first. A file that
parses but holds no card is refused with **"Import failed: the file did not
contain a valid character card."**; anything else that goes wrong gives one
deliberately plain message: **"Character import failed; verify the file and
retry."**

On success, when nothing is unsaved and you have not moved on since you
picked the file: **"Character imported."**, and the list jumps to the new
row (switching to Characters if another mode is showing); if the card
carried a lorebook the toast gains **" Lorebook '{name}' attached (N
entries)."** Otherwise the open draft and the list stay as they are and the
toast names where it went: "Imported Wren · in Characters". If that name
already existed you get **"Character already existed; selected it.
Re-importing does not update an existing character."** — delete the old
character first, or import under a different name.

If the card also carries a voice profile, importing can ask you two
questions: **"Imported voice profile conflict"** (Cancel / Reuse / Create
copy) when a profile of that name already exists, and **"Apply imported
voice?"** (Keep current / Apply voice) when the character you are importing
over already has one.

**Exporting.** The Inspector offers **Export JSON** (characters and personas)
and **Export PNG** (characters only), opening "Export as JSON" / "Export as
PNG" with the name pre-filled; the JSON export carries the avatar. A
checkbox, **"Include assigned voice profile"**, appears once the character
has a voice profile assigned; tick it to carry this character's voice with
the export. Results read "Exported to
the selected destination." or "Export failed. The selected item was not
written." Refusals: "Select a saved
item before exporting." and "PNG export is only available for characters.";
with unsaved edits both buttons are disabled, tooltipped "Save before using
this action; the selection has unsaved edits."

### Handing a character to Console

**New chat** opens a conversation with the saved character as the AI.
The character prompt can include description, personality, scenario,
system prompt, example dialogue and post-history instructions. The first
message can appear as a greeting. No user message is sent automatically.
If the provider is unavailable, configure it before starting the chat.
Use **Conversations** to resume an existing story instead. Changes saved to
the character are best tested in a new chat.

**Add to draft** keeps the current assistant. It appends an editable card
summary to your message. For characters the summary includes the name
and nonempty description, personality, scenario and system prompt. For
personas it includes the name, description and AI instructions. Console
takes at most 4,000 characters of the summary and marks partial excerpts.
Review the draft for private instructions and remove any unwanted text
before sending. An empty draft can also include a suggested message.
If no provider is ready, Console prompts you to set one up first. Finish
a pending slash or shell command before adding a summary. You can undo
the inserted text in the composer before sending.

### Dictionaries and World Books copied into a character

**Copy to card…** stores a snapshot. **Remove copy** removes that snapshot.
Later edits to the source do not update existing copies. To use a resource
in a native Console conversation, choose **Link to chat…** in the source
resource's Attachments tab and check that it is enabled. **Unlink** removes
the chat link. A copy on the card alone does not establish active context.
See [Chat dictionaries](chat-dictionaries.md) and [Lore books](lore-books.md).

### Personas

Choose **Personas** and **+ New**, then **Persona · Blank**. Enter a
required **AI name**, a short description and **Instructions for the AI**.
Put behavior such as “Ask before rewriting my sentences” in the instructions.
This field supplies the system prompt for a new persona chat. A persona
does not seed a greeting. Description helps identify the profile and can
be included when adding the profile to a draft.

A named workspace can supply a default persona. An explicit assistant
choice for a new chat takes precedence over that default. Resuming an
existing chat retains its own identity. Editing a workspace default does
not change a chat that has already started.

Persona profiles support JSON export. PNG card export and card duplication
are specific to characters. Import detects the kind of item in the file.

### Placeholders in your text

In trusted character and persona templates, `{{char}}`, `{{character}}`,
`{{persona}}` and `<CHAR>` use the assistant name. The aliases `{{user}}`,
`{{random_user}}` and `<USER>` use your chat display name. The Roleplay
preview can show “User” in place of that name. A card summary added to
your draft is ordinary editable text. Check placeholders before sending.

## Common tasks

1. **Write a character from a one-line concept.** Library rail **+ New** (or
   **Ctrl+N**) → **"Character · From a concept"** → type the concept, e.g. a
   drowned-library archivist → **Draft**. Read what landed in each field, fix
   what you dislike, **Save**.
2. **Add an alternate greeting.** **Edit** → **Advanced ▸** → type it into the
   box under "Alternate greetings" → **Add** → order it with **Move up** /
   **Move down** → **Save**.
3. **Give the character a picture.** **Edit** → **Upload** on the avatar row →
   pick a PNG/JPG/WEBP/GIF under 5 MB → **Save** (nothing is stored until you
   do). Or **✨ Generate**, once the Description is written.
4. **Import a character card.** **Import…** on the Library rail's header
   row → choose a PNG, WebP or JSON card. The new character is selected for
   you (unless you have unsaved edits or moved on meanwhile: then the toast
   says where it went); if a lorebook came with it, the toast says so.
5. **Start a chat with the character.** Open its card and choose **New chat**.
   If the provider is unavailable, use **Add to draft** to stage the summary.
6. **Make a persona.** **Personas** → **+ New** → **Persona · Blank** →
   **AI name** and **Instructions for the AI** → **Save**.

## Keyboard & commands

| Key | Action |
|---|---|
| Ctrl+N | Open the **New** chooser on the current mode's Blank (Enter creates it) |
| Ctrl+F | Jump to the Library rail's search box |
| Ctrl+S | Save — works in both the character editor and the persona editor |
| Escape | Cancel the open editor (the **Cancel** path, unsaved guard included) |
| Ctrl+Enter | Add the saved selection to the Console draft |
| c / p | Switch to the Characters / Personas mode — **only when focus is not in a text box** (in a text box they type the letter) |

**Ctrl+1 – Ctrl+4 always change screens here** — the mode keys are the single
letters above (and **d** / **l** reach Dictionaries / Lore). To leave, click a
nav label, press **Ctrl+P**, or use any Ctrl+digit chord.

## Related settings & docs

- [Roleplay & Chat Dictionaries](../roleplay-chat-dictionaries.md) — the
  parent screen: the Modes strip, the Library rail, the Inspector, and the
  unsaved-changes guard.
- [Chat dictionaries](chat-dictionaries.md) and [Lore books](lore-books.md) —
  the two things you can copy into a character;
  [Chat basics](../console/chat-basics.md) — where an attached or started
  character gets used;
  [World & lore books](../../Features/World-Lore-Books-Documented.md) — the
  lore format (its walkthrough describes a retired screen; concepts only).
- [Using OpenAI-compatible TTS servers ▸ Per-character
  voices](../openai-compatible-tts.md#per-character-voices) — how voice
  profiles are created (Speech Lab) and how a character's assigned voice
  ranks against the app-wide default.
- **There is no feature deep-dive for character cards.** Nothing else in the
  documentation covers the card format, the editor, or the import paths —
  this page is it.
- Guide index: [index](../index.md).

## Quirks & troubleshooting

- **Duplicate has no confirmation** — one click makes "{name} (copy)".
- **Re-importing does not update an existing character** — the import is
  skipped with "Character already existed; selected it." Delete the old one
  first, or rename before importing.
- **Card import failures are deliberately vague** — check the file is a
  PNG/WebP card with embedded data, or valid JSON/YAML. The refusals before
  that point do name the file and the reason (too large, not a Roleplay
  file).
- **Expression buttons need a saved character** ("Save the character to add
  expressions."); the avatar buttons do not.
- **Blank greetings warn but don't block** — the save goes through, and an
  empty greeting simply does nothing in a chat.
- **Connected to a server, the character actions go quiet.** + New, Tag,
  Duplicate, Edit, Export and Delete disable themselves (the Inspector's
  buttons say why in their tooltips), and **Ctrl+N** does nothing in
  Characters mode there: no chooser opens and nothing is created. Import stays on, but a character card or a Buddy
  pack is refused ("Server characters are read-only here. {file} was not
  imported."). Nothing is broken — those actions are local-only.
- **Alternate greetings are a list, not a text box** — several typed in at
  once become *one* greeting; press **Add** for each.

—
*Verified against dev @ 8b7fa5eb6 — 2026-07-31*
