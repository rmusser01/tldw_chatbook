# Console chat basics — sending, streaming, and working with messages

## What this screen is for

This page covers the Console's core chat loop: typing into the composer,
sending, watching a reply stream in, stopping it mid-generation, and acting
on individual messages (copy, speak, edit, fork, regenerate, save, rate,
delete, and more).
Jump to [Send your first message](#send-your-first-message) for the basic controls.
For the rest of the screen, see the [Console overview](../console.md).

## Getting there

Press **Ctrl+2**, click **⌃2 Console** in the nav bar, or use **Ctrl+P** →
"Tab Navigation: Switch to Console". Once a provider and model are
configured (the
[Console overview](../console.md) covers setup), the composer at the bottom
of the screen is ready — its placeholder reads "Ask, command, or paste
task...".

Only one window at a time can use Console for a profile. In a second window the
tab reads **Console is open in another window**. **Settings ▸ Agents** and chats
opened from Roleplay or Buddy need Console too, so they wait as well; the rest
keeps working there. The first window keeps Console until it closes, even while
it shows another tab. Close it, then choose **Retry**: Console opens with
whatever you had asked for, such as a chat you picked in the Library. If the tab
reads **Console could not open its storage** instead, the log names the reason:
for example, other users can change the profile folder.

## Layout tour

![Transcript with a selected assistant message and its action row](../images/console/action-row.svg)

- **Transcript** — the scrolling center pane. Each message shows a role label
  (User / Assistant / System / Tool) and the message body. A reply still in
  flight says so after its role label: "Generating…" until its first text
  arrives, then "Streaming…".
- **Selected message + action row** — clicking a message (or moving to it
  with j/k) selects it and shows a row of action buttons directly beneath
  it, plus a one-line guide that names the row's icon buttons in words —
  e.g. for an assistant reply: "Guide: j/k select · c Copy · 🔊 Speak ·
  e Edit · f Fork · r ♻ Regenerate · ---> Continue · Esc clear". The guide
  follows the row: a message without the 🔊 button does not list "Speak",
  and a message that cannot be forked drops "f Fork" and ends with
  "Fork unavailable — <reason>" instead. Lower-frequency actions are in the
  labelled **More…** menu, and image or video controls stay on their media
  card.
- **Composer** — the slim input bar near the bottom, floating one blank
  line clear of the status row above and the footer below. Its one-column
  left edge shows its state (muted at rest, green with a draft, thick blue
  focused), and the bar is exactly as tall as your draft. Left to right:
  the "Composer ▾" collapse button, the **Menu** button (Improve, Save draft,
  Prompts, Attach, Save as Chatbook, Generate Image/Caption, Impersonate), the draft area,
  and the Send / Dictate buttons. While a run is active, Send reads **Queue**
  and **Stop** appears at the right end of the row; at widths that leave the
  draft room (about 150 columns and up) **Redirect** sits just before it.
  Mic and Attach have their own page:
  [attachments, images & voice](attachments-images-voice.md).

### Character portrait sizing

The selected character's portrait scales up or down to fit the available
Character image area, keeping the whole image visible without stretching or
cropping. Space may remain beside or beneath the image when its proportions
differ from the area. The Character section grows with the terminal height and reserves space
for the name and controls. Resizing smaller fits the portrait back into the
reduced area. Click the portrait to open the larger image viewer.

### What the next send will cost

When there is something to send, Send reads **Send | $** (or **Queue | $**
mid-run). That suffix means an estimate is available; **hover Send** to read
it. The tooltip breaks out the estimated input tokens and cost, the reply-token
ceiling and its cost at the configured limit, and the provider/model plus the
date of the rates used. Attachments and media already in the conversation are
listed but not priced, and anything the app cannot work out honestly reads
"Next request: cost unavailable" rather than guessing.

The estimate is worked out when you hover, from the draft and conversation as
they are at that moment — so it is always the current number, and typing costs
nothing while the pointer is elsewhere. A blocked Send (setup incomplete, a run
in flight, an auto-wake turn delivering) shows the reason for the block instead
of a price.

### Recovering an interrupted response

After reopening a conversation, Console may show **Response delivery status is
unknown**. This means the previous request may have reached the provider without
a known outcome and needs a recovery decision; it does not mean a model is still
running. The composer says **Send blocked — resolve response recovery first**,
and the header, run chip and Inspector **Run** line read **Blocked**
(`Blocked — recovery needed`).

Every reply this device sends keeps a recovery record until it settles: a
normal send, and a **Regenerate**, **Edit & resend** or **Continue** reply. If
the app stops mid-reply, reopening the conversation offers recovery for it.
Retry of a Regenerate or Edit & resend sends exactly the request the action
sent. It never searches the Library, even in an **Automatic** Library chat,
because the action did not. It is offered only when the conversation's saved
messages rebuild that request exactly. They do not when prompt mix-ins, a
skill, a chat dictionary or world info changed the request, when you
regenerated a reply that continued an earlier one, or when you edited a message
in a chat that opened with a greeting. A Continue reply cannot be rebuilt
either. Those cards offer only **Discard**; Retry stays disabled and its
tooltip says why.

Some replies have no recovery record on this device: a conversation synced or
imported from another device, or a reply to a scheduled wake or a goal. The
card for such a reply cannot tell where the request came from, so it names no
device and offers no actions. It reads **Response was accepted but its
delivery wasn't confirmed. Send a new message to continue.**, or **Response
delivery status is unknown; it may have reached the provider. Send a new
message to continue.** when the request may already have gone out. The reply's
row in the transcript shows the card's first sentence. Sending a new message
is not blocked, and it replaces the card with the new turn.

If another running copy of the app is still writing the reply, the card reads
**This reply is still being written in another Console window.** **Retry** and
**Discard** are disabled, and the composer says
**Send blocked — another window is writing a reply** (hover Send for the full
sentence), so this window cannot send a duplicate request or discard the other
window's reply. When the other window finishes, the card clears within about a
second and the reply appears here. If that window closed or crashed instead,
the card offers recovery as above.

Use the recovery controls above the composer. **Retry anyway** may send a
duplicate request because the previous delivery cannot be confirmed. (If the
request was accepted but never sent, the card reads **Response accepted;
waiting for dispatch.** and offers **Retry response** instead.) The retry
button is disabled when the original request cannot be rebuilt exactly,
because a retry rebuilds it from the saved messages, and the card spells out
why on a line above its buttons. That is the case when the send used a
response prefill (a pinned one or a one-shot `/prefill`), a reasoning prefill,
prompt mix-ins,
staged Library evidence, an `@file` reference, or
context a hook added to the request, or when a skill, a chat dictionary or
world info changed your message on its way out. Discard it and **Resend** your
message instead, which uses the current settings.

Evidence an **Automatic** Library search found does not disable it. The request
is rebuilt from the saved messages; in an Automatic Library chat it searches the
Library again, so the evidence may differ. A message you sent with **Send once
without Library**, or one that is never searched for (it starts with `/` or `$`,
or has no text), is not searched for on a retry either.

With capture on, the retry is captured as a new run of your message: the trace
holds its request and reply, keeps the interrupted call as delivery unknown, and
captures your later messages as usual. If the trace cannot record the retry,
nothing is sent and a card stays; a notice reads "Not sent: trace capture
could not start. Choose Capture off for the next send, or turn Capture off for
this chat." After you reopen the chat or restart, a **Retry response** rebuilds
its request, and its card stays **Response accepted; waiting for dispatch.** with
**Retry response**: it changes to **Response delivery status is unknown** only
once its request goes out. A retry that stops before then (the trace refuses
it, or Chatbook quits first) leaves the card as it was, also when you reopen the
chat. So does a **Retry response** that sends the request Chatbook still holds
(below): refused by the trace, it says "Trace capture could not start. Retry,
Send without capture, or Cancel." and the card keeps **Retry response**. See
[what is captured](semantic-trace-capture.md).

A retry refused before anything is sent because its prompt mix-ins cannot be
saved or used, automatic compaction is paused, or its character changed while
it prepared also keeps its card, with Capture on or off, and says why, for
example "Mix-in attempt could not be saved; response was not sent."
Press it again once the cause is fixed, or **Discard**. The same holds when the
retry fails before its request reaches the provider (a folder binding that no
longer resolves, an internal error): the card stays and says why. A retry whose
request was already sent and then failed ends as a failed reply, with no card.
Pressing it again never helps a queued message whose trace record and reply
could not be saved: see [Semantic trace capture](semantic-trace-capture.md).

Under **Ask**, a turn with a recovery card can also stop at the chat's
compaction threshold, because the **Send without compacting** you chose for
the held message is gone: a restart forgets it, and a send whose dispatch
could not start in the same session has already spent it. A message accepted
over the threshold because its hold check could not run stops there too.
Nothing is sent, the card stays, and a line reads "Not sent: this chat
reached its compaction threshold. Run /compact or Compact now in Chat
settings ▸ Context and memory (Ctrl+O), then Retry response, or choose Send
without compacting." A new message is refused while the card is pending, so
the way on is from the card:

- Run `/compact`, then press **Retry response**: the reply is sent with the
  summary.
- **Send without compacting**, which the card then offers between the retry
  and **Discard**, sends the turn as it is, with no summary call. On a card
  whose delivery is unknown the line reads "… then Retry anyway, or choose
  Send anyway without compacting.", and that action may send a duplicate the
  same way **Retry anyway** does. The card keeps offering it until the turn's
  request reaches the provider, from the card or from a trace card's **Retry
  capture** or **Send without capture**. A press refused before then leaves
  it on the card, and so does one whose own start failed, since nothing was
  sent (that card may say delivery unknown and offer **Send anyway without
  compacting**). A card that comes back after the request may have gone out
  does not offer it. In a long captured chat whose oldest messages no longer
  fit, for example, the trace refuses the uncompacted request ("Not sent:
  trace capture could not start. …"); choose Capture off for the next send,
  then press **Send without compacting** again.
- **Discard** keeps your message; your next message meets the hold card.

While Chatbook still holds a request that was accepted but never sent (until
you close the chat or restart), **Retry response** stays enabled whatever the
message carried and sends exactly that request, without a new search. A queued
message, or a message an agent sent to start a chat, that stopped because its
trace record could not be saved is not held. Its reply is marked failed and
offers **Retry**; **Retry response** appears only if that failed reply could
not be saved either, and then rebuilds the request.
If Chatbook cannot check how the message was sent, the retry says
so and sends nothing; try it again. A retry that rebuilds the request is also
refused, with a message, if the provider is not ready, the provider destination
or the chat's Library access changed since the send, or the Automatic Library
search it repeats fails. A retry streams the reply into the same pending
response. Pressing **Retry anyway** or **Discard** disables both buttons at
once and shows "Retrying…" (or "Discarding…") until the outcome arrives.
**Discard** keeps your user message and settles the interrupted response
without replaying the request. A failed recovery leaves the available controls
usable so you can address the reported problem and try again or discard. The
log names the type of error and where in Chatbook it happened, without your
text. Once recovery settles, the composer clears this blocker. After
**Discard**, your user message offers **Resend** to ask again without forking,
including after you reopen the conversation — see [Resend a broken
turn](#resend-a-broken-turn).

### When a message doesn't fit the model

If compacting older turns cannot make a message fit the selected model,
Console refuses it before anything is sent or saved, and the message stays in
the composer. One system line names the model, what fills its window and the
setting that changes it, for example "Your message was not sent:
brand-new-model-x's 4,096-token context window (assumed) is used up by the
response reservation, Max tokens (4,096), and the safety margin, so compacting
older turns cannot make room. Lower Max tokens in Chat settings ▸ Model and
generation (Ctrl+O). This model's context window is assumed, not known; if it
is larger, set the real value in Settings ▸ Providers & Models (F4)." It says
"assumed" only when the window really is. Switching to a model with a
larger window (Alt+M) also works. [When a chat reaches its context
limit](context-and-rag.md#when-a-chat-reaches-its-context-limit) lists each
cause and its fix.

A message that was already accepted when it was refused (a queued prompt, for
example) gets a recovery card above the composer instead: "Not sent — this
message doesn't fit the selected model. Change a setting above, then Discard
and Resend the message." **Retry response** stays disabled: it would replay
the message exactly as it was accepted, with the same model and reply limit,
so it could only be refused again. Change the model (Alt+M) or the limit,
press **Discard**, then select your message and press **r** (Resend), which
sends it with the current settings.

### When a reply fails

A failed reply quotes the provider's own reason, prefixed with its name, and
says what to do: for example "Provider error from OpenRouter: authentication
failed. Status: 401. OpenRouter says: “API key expired.” Update the API key in Settings ▸ Providers & Models,
or run Ctrl+P ▸ Setup: Run setup wizard." That sentence is the whole System
row: it is not prefixed with "Agent run failed:". Advice follows only from
what the provider's answer established. A model the provider no longer
serves (a 404, or an explicit `model_not_found`) names **Alt+M: Switch
model**; any other 400 offers no model advice. When the provider refuses an
image (a 400, 413, 415 or 422 whose message is about the image) and the
conversation holds one, the row adds how to switch to a vision-capable model
or **/rewind** past the image. A 401 never gets either hint. Only the provider's one-line
message is shown, capped at 200 characters and with anything shaped like a
key hidden. A provider that stops sending mid-reply reads "no reply for 90 s
— the provider stopped sending. Retry, or wait longer by raising
chat_defaults.stream_stall_timeout_seconds in config.toml."
When OpenRouter, Groq, Mistral, Moonshot or Z.ai answers but chatbook cannot
read the reply, the row reads "Provider error from OpenRouter: the app could
not read the reply." with no status, and the run does not send it again on
its own: the same request would get the same reply. A fallback provider you
configured is still tried. A reply that was cut off before it finished, or
that arrived empty, is different: the run sends it again, as it does when a
provider is briefly unavailable.

### Collapsed rail labels

Collapsed Console rails use horizontal **Context ▸** and **◂ Inspect** handles
by default. If you prefer to save horizontal space, open **Settings > Console
Behavior > Rail presentation**, turn on **Stack collapsed rail labels**, and
save the category. The opt-in style stacks the upright letters inside narrower
three-column handles; expanded rails, tooltips, and badges keep their normal
behavior. Return to Console after a successful save to see the change — no app
restart is required.

A collapsed **Context ▸** handle is exactly as tall as the workspace beside it,
so in a short terminal (under 30 rows) the whole handle stays on screen.

You can also open and close the rails with the keyboard — **Alt+C** for the
Context rail, **Alt+I** for the Inspector — which works at every width,
including the single-pane sizes where the handles hide. The handle badges
abbreviate ("N appr" = N approvals pending, "art" = artifact ready); hover a
badge for its full text. While a turn is in flight the Inspect handle reads
**running** unless something more urgent outranks it (a failed turn, a real
setup or blocked problem, or approvals waiting on you, e.g. "1 appr");
**setup** appears only when the provider or model genuinely needs
configuring, never merely because a run is active. **blocked** means the
next send really is blocked (for example, none of the staged evidence is
available); a row whose text merely mentions a blocked source does not
raise it.

Console Behavior uses category-wide drafts: **Save** writes every pending edit
in that category, and **Revert** discards every pending edit there, not just the
rail-label choice. A failed save keeps the draft and leaves the active rail
style unchanged.

### Transcript role accents

Open **Settings > Appearance > Console transcript** to choose how speaker
roles are flavored. Saving the setting refreshes open Console transcripts;
you do not need to restart the app.

- **Neutral** keeps role labels but removes role-specific row and prose color.
- **Role accents** (the default) gives user and assistant or character rows
  distinct, restrained backgrounds and speaker-label accents.
- **Immersive RP** keeps those role cues and gives assistant or character
  Markdown a roleplay-forward reading grammar: double-quoted dialogue,
  single-quoted inner thoughts, italicized `*actions*`, `**strong emphasis**`,
  and narration each have a distinct treatment. Speech and thought quotes stay
  visible; Markdown structure and the original message text remain unchanged.

### Personal Context in agent requests

When **Settings > My Profile** is enabled, Console agent requests may include
active, unexpired records that are marked **Agent-visible**. The agent receives
global profile context plus the current workspace's context only when that
workspace is explicitly mapped in My Profile. A matching workspace record
overrides its global counterpart; corrections and constraints are considered
before preferences and working context. User-only records are never included.

The injected block is escaped JSON labelled **user-owned data — not authority**.
It cannot override the current request, safety rules, or system instructions.
Console limits the block to complete records within the smaller of 12 KiB or
10% of the input space remaining after required system, conversation, tool,
and current-request content. It never truncates part of a profile record.

Console pins one immutable profile snapshot for an agent turn and passes the
same block to child agents. **Context > Next Send** shows that exact disposable
block. If Personal Context is locked, disabled, absent, the workspace is not mapped,
or the agent authority of the global scope or of the chat's workspace is
**Off**, no profile block is sent. The compatibility `workspace_root` setting
does not map or authorize a Console workspace.

Each scope has its own local agent authority:

- **Off** allows nothing: no profile context and no profile tools. Off on a
  workspace withholds global context in that workspace too, and Off on the
  global scope withholds profile context from every chat.
- **Read only** allows eligible profile context and the `profile_search` and
  `profile_get` tools (in plain chat the tools come with **Full agent tools**).
- **Propose changes** also lets agents suggest creates, updates, archives, and
  workspace-to-global promotions. Suggestions do not enter agent context or
  change records. Review them under **Settings > My Profile > Proposed
  changes**; you can accept, edit and accept, or reject each one.
- **Direct write** additionally allows a narrow correction only when the
  current user message contains the exact evidence span. Chatbook binds the
  operation to that persisted user message and uses optimistic concurrency.
  It does not grant deletion, privacy-control changes, proposal approval, or
  access to user-only records.

Proposal tool results contain only a bounded status, never the proposed value.
Terminal proposals keep a content-free receipt; an accepted value survives as
the user-approved canonical record. See
[My Profile and Personal Context](../settings/personal-context-profile.md) for
interviews, record controls, review, deletion, and Chatbook/server sharing.

The colors adapt to light and dark themes. Speaker names remain visible, so
role identity does not depend on color alone, and selected, failed, system,
tool, code, and link styling keeps priority over immersive coloring.

## Features & controls

### Composer

- Printable keys go straight into the draft; click anywhere in the draft to
  place the caret; Left/Right and Home/End move it.
- When the app starts on the Console, you can type as soon as it appears.
  For up to a couple of seconds after that first frame, the nav bar's Home
  button still holds focus, but letters typed then land in the draft, in
  order, and the caret moves there with the first one. Keys still go to an
  open dialog, to the setup card while it is showing, and to a text field,
  the transcript or the Terminal when you put focus there yourself.
- Typing also reaches the draft from a control that has no use for the key:
  a letter typed on a status-strip segment, a rail or header button or a tab
  moves focus to the draft and lands there (Space still presses a focused
  button). A letter typed in an open menu (a message's **More…** menu, the
  text-selection menu, a conversation or workspace row menu) closes the menu
  and lands in the draft the same way. While the composer is collapsed,
  such keys are not typed anywhere. While focus is elsewhere the draft area
  says **Esc to type**, unless that would push the draft onto another row
  or the focused Terminal is capturing input (Escape belongs to the terminal).
- **Enter sends or queues.** During an accepted agent turn, **Send** becomes
  **Queue** and Enter adds the exact text draft after that turn. For a newline
  inside the draft use **Ctrl+J** (works in
  any terminal) or **Shift+Enter** (only in terminals that deliver it).
- The draft area grows from one row up to eight as your text wraps, and
  shrinks back as the draft empties; drafts taller than eight rows window
  with a leading "... " and follow the caret.
- **Up** on the draft's first row (and **Down** on its last) steps
  through this app's past prompts, most recent first; on middle rows they
  move the caret between wrapped lines. Your unsent draft waits below the
  newest one. If you edit a past prompt, or clear it and type something else,
  your text stays in that prompt's place until you send. While you type, a dim ghost
  completion of the most recent matching past prompt may appear after the
  caret — press **Right** at the end of the draft to accept it.
- **The slash-command popup leads with what you use.** Typing `/` opens the
  completion popup; within whatever you've typed so far, the commands and
  skills you use most often are offered first (ties stay alphabetical). The
  counts come only from this app's local prompt history — dispatched
  commands and `$skill` mentions you've sent before — and never leave the
  machine. With no history yet the popup keeps its default order, and
  filtering works exactly as before: ranking reorders the filtered list, it
  never adds or drops rows.
- **Ctrl+C** clears the draft while the composer owns the cursor. If you first
  use **Ctrl+A** to select the whole draft, **Ctrl+C** copies it instead.
  **Ctrl+U** also clears the draft; **Ctrl+Z** restores an accidental clear;
  **Ctrl+W** deletes the word left of the caret.
- **PageUp / PageDown** scroll the transcript — the composer never uses
  paging keys.
- **Tab** moves from the draft onto the composer's buttons (Composer ▾, Menu,
  Send or Queue, Dictate, Redirect, Stop). A focused button owns its keys:
  **Enter** or **Space** presses it — Enter on **Menu** opens the Composer
  actions menu with its first item focused. Any other character you type
  moves focus back to the draft and lands there, as does a paste; editing
  keys such as Backspace leave the draft alone until it has focus again
  (type, press **Esc**, or click the draft). Only the draft shows a caret,
  so a focused button is the one focus mark on screen.
  Pressing **Send**, **Queue**, **Redirect**, **Stop** or **✕** puts focus
  back in the draft, ready for your next message, and clicking any composer
  button with the mouse presses it without taking focus from the draft.
- The Composer menu and its menu-only actions are also in the command palette
  (**Ctrl+P**): **Console: Open composer menu**, **Attach file…**, **Save as
  Chatbook**, **Impersonate**, and **Improve current draft…**. An entry the
  menu would disable says why instead of running.
- **"Composer ▾"** collapses the composer to a one-row strip for more
  transcript space. The strip reads "Composer hidden", joined with " · " to
  whichever of "Generating", "Draft retained", "Attachment retained",
  "Queued N", or "Paused N" apply. Queued prompt text is never shown while
  collapsed. Click **"Expand ▴"** (or
  press **Esc**) to restore it; the caret returns to your draft.

### Saving drafts to the Draft Shelf

With a nonblank unsent message, open **Menu** and choose **Save draft to
shelf…**, or run **Console: Save draft to shelf…** from the command palette.
Choose **Save and keep** to leave the composer unchanged, or **Save and clear**
to clear only the exact revision that was saved. If you edit the composer or
switch sessions while the save is finishing, the newer text is kept. Saving a
draft never sends it and does not call the configured model.

Open **Prompts** and switch the source to **Draft Shelf** to
search or page through saved drafts. The search field keeps keyboard focus:
type to filter, use **Up/Down** to highlight a result, and press **Enter** to
open it. A draft can be edited, inserted at the current composer caret without
replacing the surrounding text, or saved as a first-class local Prompt in
**Library > Prompts**. Promotion may assign one existing local collection and
always keeps the shelf copy. Deleting requires two deliberate presses and is
permanent.

The Draft Shelf is device-local and holds 100 entries. At 100 of 100, new
saves are blocked until you delete one; the app never silently evicts an older
draft. Shelf entries do not sync, export, or appear as Library Prompts until
you explicitly promote them.

### Chat mix-ins

Open **Menu > Prompts**, then **Mix-ins** in the existing Prompt Workbench.
The Prompts entry reports the number enabled, including unavailable enabled
choices. Browse, edit and Improve remain in the same Workbench.

Add a Library mix-in, then use its checkbox, **Move up/down**, **Inspect / Edit**
or **Remove**. Before entries run before your current message; After entries run
after it. Disabled entries keep their position, and Library sorting does not
change this order. Removing a choice does not delete the Library record. New
chats start with no choices. Close or Escape keeps choice changes; Library edits
have their own Save and discard confirmation. **Retry saving choices** appears
only when live choices have not been saved.

**Preview next send** shows the current definitions and the same composed preview
as Context > Next send. It does not save choices or mark definitions used.
Updated Library definitions apply to future sends. Placement edits move to the
end of their new group. Unavailable disabled choices do not block sending;
enabled unavailable choices must be disabled, removed or recovered. The current
Server source cannot enable mix-ins because it lacks coherent revision reads.

Used instructions are retained with the attempt. Select its turn in the
Conversation Inspector to inspect original mix-ins even after Library changes
or deletion. **Retry with original mix-ins** uses that captured set; an original
empty set keeps the **Retry** label. When the original is unavailable,
**Regenerate with current mix-ins** is explicit about using current choices.
Mix-ins do not alter the stored user message or the System prompt.

### Improving the current draft

With a nonblank unsent message, open **Menu** and choose **Improve current
draft…** to enter the Prompt Workbench directly. **Analyze and user review
(Recommended)** receives initial keyboard focus; no provider request starts
until you choose an improvement path. The workbench captures the current
Console provider and model. **Let the improver read the current System prompt**
is optional analysis context only; it never changes the session. When the
session has no current System prompt, the choice is unavailable and the
workbench analyzes only the unsent message. **Build a reusable prompt** opens
the Recipe path without making a model request. Choose **Outcome-first** for a
guided format, **Saved Recipe** to reuse a format from **Library > Prompts**, or
**Blank** to start with empty System and User lanes. Outcome-first begins with
Goal, Context and evidence, Constraints, and Output; **Show 5 optional blocks**
reveals Role, Personality, Collaboration style, Success criteria, and Stop
rules without discarding edits. If model improvement is unavailable, use
**Configure provider / model** from the same surface. Choose **Prompts** instead when you want a saved Prompt or Recipe; that destination
remains available when the composer is empty.
Choosing **Replace draft automatically** returns to the composer with a
**Draft improved** row. Use **Undo** to restore the exact original draft, or
**Review changes** to compare the original and replacement before keeping or
restoring it. These recovery actions expire when you edit or send the draft,
or switch its session context.

In the structured Prompt/Recipe editor, **Apply** is the primary action and
keeps **User** on and **System** off by default. **Save…** contains only the
persistence choices valid for the current source and working copy: save as a
new Prompt, save as a reusable Recipe, or update the original when guarded
version updates are supported. Use `Ctrl+Enter` for Apply or `Ctrl+S` to open
the Save menu; every choice is keyboard operable. **Replace this session's
System prompt** is an independent, off-by-default Apply choice. System content
changes only when that choice is selected and you activate **Apply** in the
active session; it is separate from the earlier analysis-context permission.
After saving a Recipe, use **Open Library** in the confirmation to jump directly
to that first-class Recipe in **Library > Prompts**, where it can be renamed,
edited, versioned, and reused in Console. Select **Include current text as
starter content** when the Recipe should retain example or starter text as well
as its block format.

### Large pastes

Pasting more than 50 characters (configurable) collapses the paste into a
single token reading "Pasted text | N characters | Ctrl+E expand". A text file
you insert becomes a token too. A `/prompt` or Library prompt insert of at most
6 lines and 400 characters lands as plain text (still as a paste, never a
command; one final line break does not count as a line); a longer one keeps the
ordinary paste rule: a token above the threshold, never when collapsing is off.
A file's token shows its name, for example
"📄 notes.md · 4 KB | Ctrl+E expand". Nothing collapses inside a raw CLI command
(see Raw CLI user commands below).

**Enter always sends** the draft, every token in full, wherever the caret is
and whatever a token is showing: paste then Enter, a question then a paste, a
question typed in front of a paste, a `/prompt` insert or an inserted file each
send on one Enter. Enter never expands a token. To expand one from the
keyboard, press **Ctrl+E**: it puts the full text of the token right before or
right after the caret in place at once. With no token beside the caret, Ctrl+E
expands the nearest one, so paste, type a question, Ctrl+E works too. A paste
that starts or ends with a line break draws that break outside its token;
Ctrl+E reaches it all the same. **Ctrl+Z** right after an expand puts the
collapsed token back and keeps everything you typed. Some editors' built-in
terminals keep Ctrl+E for themselves (VS Code on Windows and Linux opens Quick
Open with it); there, click the token instead.
Clicking a token still expands it: the first click asks "Expand pasted text (N
characters)? Ctrl+E: yes · Esc: no" (a file's question names the file) and puts
the caret right after that token, and a second click or Ctrl+E puts the full
text in place. Esc, or moving the caret off the token, answers no and puts the
collapsed token back. Enter while the question shows sends the draft, the
token in full. The **Send** button always sends too. Whatever the display
state, **the full pasted text is always what sends** — collapsing is purely
visual. While the draft contains a paste token, slash-command parsing is
skipped and the draft sends as plain text. The collapse behavior is set by
`collapse_large_pastes` and `paste_collapse_threshold` under `[console]` in
config.toml, also editable in **Settings > Console Behavior**.

### Raw CLI user commands — full host authority

Raw CLI is an expert-only escape hatch that runs one shell command directly as
the OS user who launched Chatbook. It is **not a sandbox**, is **not confined to
the current Chat or Workspace**, and can read, change, or delete any file that
OS user can reach, use the network and credentialed clients, start processes,
or exhaust machine resources.

It has two separate gates:

1. In **Settings > Privacy & Security**, enable **Allow raw CLI host access**,
   accept the danger confirmation, and save. This writes
   `raw_cli_permitted = true` under `[console]` in `config.toml`; the default is
   `false`.
2. Arm it for this launch: press **Arm raw CLI** there, or choose **Arm…** in
   the composer (see below), and accept the second confirmation. That
   confirmation also says that while raw CLI is armed, models get the
   host-shell tool `shell_exec` when local tools are on. A model must ask
   before it runs a command: you can run it once, allow shell commands for
   that Console session, or deny. Arming exists only in process memory. Every Chatbook launch starts
   unarmed even when the saved unlock remains on; locking, disarming, or
   leaving the app cancels active raw commands with bounded best-effort
   cleanup.

To run a command, physically type the exact prefix `! ` (exclamation mark,
space), then type or paste the command body and send. Pasting the prefix cannot
select raw mode; this prevents a pasted prompt from silently turning into host
execution. A physically typed prefix may be followed by pasted command text.
Text you paste or a file you insert after the prefix is never collapsed into
a token, so the whole command is on screen before Enter or **Run** starts it.
The command body has a 16 KiB UTF-8 limit. An insertion that exceeds it is
refused with a notice; your existing draft is kept and nothing is truncated.
Start with `\! ` to send an ordinary chat message beginning with literal `! `;
it is sent without the backslash and leaves the composer like any message.
When raw mode is recognized, the composer turns red and its status names the
raw CLI state before you send:

- **RAW CLI · HOST ACCESS**: armed. The primary action reads **Run**.
- **RAW CLI · NOT ARMED**: unlocked but not armed for this launch. The primary
  action reads **Arm…**. Enter, **Arm…** and the Workbench's send open the arm
  confirmation, with **Cancel** focused. Confirming arms raw CLI for this
  launch and leaves the command in the composer; press Enter (or **Run**) again
  to run it. Cancelling changes nothing.
- **RAW CLI · LOCKED**: the saved unlock is off. The primary action reads
  **Locked**; unlock raw CLI in Settings first.

Enter, **Run** and the Workbench's send all take an armed command out of the
composer. If Console refuses it (raw CLI locked, for example), the exact draft
comes back once, however many times you press Enter.
If you have entered more text while a refusal is pending, both drafts are kept
together as ordinary chat text. The restored command does not grant raw CLI
authority to that newer input. To run a reviewed command, start an empty draft,
physically type `! `, then reinsert the reviewed command body.

Console raw commands use automatic shell selection. The shared executor
supports **Bash**, **PowerShell**, and **CMD**, invokes them with fixed
profile-disabled arguments, and never uses shell interpolation around the
command. Stdin is closed (`DEVNULL`), commands are limited to 16 KiB, and the
hard timeout is 300 seconds. Stdout and stderr stream separately into one Tool
row; use that row's **Stop** control for a long command. Stop, timeout, disarm,
and shutdown try to terminate the owned POSIX process group or Windows Job
Object, but deliberately detached descendants may survive, so the result says
whether cleanup was proven.

The child starts from an empty environment populated only with a small set of
shell-essential variables. That reduces accidental environment-secret
inheritance; it does **not** remove the command's OS authority or stop it from
reading credential files, config files, keychains through installed clients,
or other user data. Command text and bounded output are saved locally in a
`local_command` run and a private Chatbook run log so the Tool marker can return
after restart. They are excluded from model/provider history, token and cost
accounting, agent/fleet state, and model-facing run-log search, slice, and
statistics tools.

### Sending, streaming, and stopping

- Enter, the **Send** button and the Workbench's send all send the draft the
  same way. Your message appears in the transcript at once,
  marked **Sending…**, while Console prepares the turn: the header reads
  **Running**, the tab shows **●**, the status row shows **Run: Sending…** and
  Send reads **Sending...** (its strip: "Queue opens once this turn is
  accepted"). The draft stays in the composer until Console takes the turn,
  then clears; while it stays, the composer keeps its height, so text the
  strip narrows is cut to its row rather than wrapped. A **Sending…** row
  keeps its mark until the reply's row (or a notice) appears beneath it, so
  the two arrive together. If the turn is refused before that, the
  **Sending…** row disappears and the draft is kept (wrapped to its full
  height again), or offered back on the shelf as `Not sent: <reason>` with
  **Restore**.
  Slash commands, typed `! ` commands, Enter during a run (which queues) and
  a send behind a **Blocked** turn (which is refused) skip this step.
- Console stays responsive while it prepares the turn. Enter sends exactly
  what the composer held when you pressed it; anything you type afterwards
  stays in the composer for your next message. A spoken "Console, send."
  works the same way: it sends what the composer held when the send started,
  and text you type while it starts stays for your next message instead of
  stopping the send. An Enter on an empty composer
  sends nothing but a staged image, even if you start typing right after it.
  Pressing Enter again while the first message is being prepared never sends
  it twice. A bare second Enter (nothing new typed, or the same image still
  staged) counts only when the first send asks for one, as "Unknown command …
  Press Enter again to send as text" does; after a send, a refusal or a hook
  review it does nothing, so a refusal is not shown twice. If you typed more
  while the first message was still in the composer, Console says "Not sent:
  your previous message is still being sent." and keeps your text there to
  send in a moment; when that message is in another tab, the notice names the
  tab. A new message typed after the first one has left the composer, then
  Enter, is handled once the first send finishes, the way any Enter is at
  that moment (during a reply it queues), unless something else (a spoken
  "Console, send.") has sent that text by then: nothing you typed is sent
  twice. Clearing the composer after you press Enter does not cancel that
  Enter: it still sends what it captured. If you change the message itself
  while it is being sent (not just add to its end), it is still sent as it
  was when you pressed Enter; when the composer still holds it, Console keeps
  your changed text and says "Your message was sent, but the composer still
  shows it …", so you do not send it again by accident. If you cleared or
  replaced it, nothing is said: what is there is your next message. An Enter
  is only ever sent in the tab where you pressed it. If
  you switch tabs, the turn is still sent from its own tab (or, in the first
  instant after Enter, stopped with a notice and its draft kept there), and
  the sent text leaves that tab's draft; anything you typed after it stays.
  Switching away and straight back while it is being sent does not bring it
  back either.
- The reply row then appears. Until its first text arrives, the label after
  "Assistant" reads "Generating…" with the time waited, for example
  "Generating… · 4s". After 15 seconds with no text it reads "Waiting for a
  reply · 15s"; a local model adds "model may be loading". Replies stream by
  default for every provider, cloud and local: the text appears as it
  arrives, the label reads "Streaming…", and the label goes away when the
  reply completes.
- **Turning streaming off.** Streaming is on unless you turn it off. The
  shipped `[chat_defaults] streaming = true` applies to every provider and
  overrides any `streaming` value under `[api_settings.<provider>]`. A
  `config.toml` written by an older version streams too, unless its
  `[chat_defaults]` sets `streaming` or only the older `enable_streaming`
  key. Turn it off for:
  - **one chat**: in Chat settings set **Streaming** to **Off** and press
    **Apply to this chat**;
  - **one model**: set **Streaming** to **Off** and press **Save as model
    default**, in Chat settings or in Switch model (**Alt+M**), or set it
    in **Settings ▸ Providers & Models ▸ Model defaults**;
  - **one provider**: add `streaming = false` under
    `[console.provider_defaults.<provider>]` in `config.toml` (for example
    `[console.provider_defaults.custom]`);
  - **every chat**: set **Streaming** to **Off** in **Settings ▸ Console
    Behavior** and save.

  The model and provider settings take priority over the setting for every
  chat. A chat you reopen keeps the Streaming value saved with it, so one
  saved with Streaming Off (for example a cloud chat started before streaming
  became the default) stays Off until you set **Streaming** to **On** in Chat
  settings and press **Apply to this chat**. A self-hosted server (llama.cpp,
  vLLM, Ollama and the other local providers) or a Custom OpenAI-compatible
  endpoint (the Custom and Custom 2 slots, or a named endpoint of the
  OpenAI-compatible family made with **New endpoint…**) that refuses a
  streamed request with a client error such as HTTP 400, or answers one with
  no text, is asked once more without streaming on its own, and the reply
  appears all at once. Each such reply costs one refused request first, so
  turn streaming off for that model or provider to skip it. Every Custom
  endpoint counts as self-hosted here, even one pointed at a paid hosted
  service: that service gets the second request too, and after a stream
  that arrived empty both requests may be billed. A named endpoint whose
  server ignores streaming and sends a streamed request's whole answer at
  once is asked again as well, so that answer is generated twice and both
  may be billed. A cloud provider is not
  asked again: when it refuses a streamed request before any text, the
  System row quotes the provider's own error message where it sent one and
  adds how to turn streaming off. A streamed rate limit (429) or server
  error (5xx) reads the same as one without streaming: its status and the
  provider's own reason where it sent one. With
  streaming off, the reply appears all at once when the provider finishes,
  and the label shows the time waited until then.
- While a run is active a **Stop** button (warning-tinted, "Stop this tab's
  run.") appears at the right end of the composer row, after Dictate and
  Redirect; the collapsed composer strip gets its own Stop. The keyboard
  routes stop the same run: **Ctrl+G** (advertised in the footer only while a
  run is active), **Tab** to Stop then **Enter** or **Space**, `/stop`, or
  **Ctrl+P → Console: Stop this tab's run**. Stopping keeps the text that
  has already streamed in, marks the reply "Stopped", and adds a System row:
  "Response stopped by user." A reply that is not streaming has no text
  until it completes, so stopping it keeps none.
  If the chat database refuses to save the stopped reply, a message you sent
  shows its recovery card. A retried reply, or one the app started itself,
  keeps its text on screen, and a System row says "The stopped reply could not
  be saved yet. Your next message tries again." Closing the tab saves it too,
  if the database takes it by then. If you quit first, the text is lost. If the
  reply was changed elsewhere in the meantime, the chat shows that version and
  says so. If it was deleted elsewhere, the chat says that too; close and
  reopen the chat to go on.
- **Redirect** shows beside Stop only where the row has room for it whole;
  at narrower widths use `/redirect <correction>` or **Ctrl+P → Console:
  Redirect this tab's run** (both take the correction from the composer the
  same way the button does).
- A reply that errors out is marked "Failed", and its action row is a
  single **Try** button that retries it.
- If you scroll up during or after a run, a pill docks at the bottom of the
  transcript so you can jump back: "▼ streaming below — jump to latest",
  "▼ stopped — jump to latest", "▼ reply ready — jump to latest", or
  "▼ checking citations below — jump to latest".
- Assistant replies render markdown (headings, bold, code, italics); your
  own messages — and System/Tool rows — stay exactly as you typed them.

### Model thinking disclosures

Console adds a **Thinking** activity only when the selected provider adapter
reports evidence for that turn. A model being capable of reasoning is not
evidence by itself, so an ordinary answer with no adapter event gets no
Thinking row. This surface reports provider output; it does not promise access
to hidden chain-of-thought.

- Displayable evidence can be expanded to read the exact bounded text reported
  by the adapter. Proprietary evidence is text-free and appears as
  **Thinking · unavailable**; expanding it shows exactly
  `Proprietary thinking obfuscated - not available`.
- Select a displayable Thinking row and press **e** to edit its text in place.
  The answer, block identity, provenance, and replay encoding stay intact.
  Blank edits are rejected, and text containing `<think>`/`</think>` tags is
  rejected for start-anchored blocks so replay serialization stays safe.
  Edited thinking stays replay-eligible under the same replay policy.
  Proprietary (**unavailable**) rows cannot be edited, and editing the answer
  itself still clears the turn's thinking.
- A new live disclosure opens when its first evidence arrives, then
  auto-collapses once at the first visible answer or tool event. If neither
  occurs, the terminal state is the fallback boundary. Expanding or collapsing
  it manually cancels that pending automatic transition. Reopened conversation
  history starts collapsed.
- Stopped and failed replies retain only evidence that actually arrived. They
  do not synthesize a completed thought. A no-event turn remains without a
  Thinking row.
- **Settings > Console Behavior > Show model thinking** is on by default.
  Turning it off hides both displayable and unavailable rows immediately; it
  does not disable capture, saved history, compatible replay, or token
  accounting.

For local models, **Settings > Console Behavior > Reasoning history** refines a
conversation's **Auto** replay policy. **Automatic** is the default: reviewed
server templates select either the current exchange (including its tool calls)
or all available compatible thinking. An unrecognized or unavailable template
uses the server default. You can choose **Current exchange**, **All available**,
or **Off**, globally or for the active endpoint and model (under **Reasoning
replay override**). A target override can be cleared with **Use default**. These choices never erase saved thinking. **All available** includes compatible
fields in the request; the server template can still omit older reasoning. For
example, Gemma 4 can preserve older tool-call thinking while omitting older final
answer thinking.

Conversation **Include** explicitly requests all compatible thinking; **Exclude**
disables optional replay. Provider-required continuation remains **Required**.
Settings shows the last detected template policy after a send. llama.cpp reports
native tool support through its template capabilities; for vLLM or Ollama, enable
the separate server native-tool option only when that endpoint is configured for
native tool calls. The option is remembered for that endpoint and model. Gemma
needs the native protocol to retain thinking across tool rounds: legacy fenced
tool results appear to its template as new user messages and may discard even
the active round's reasoning. The original trace remains available for review.

If a persistent conversation backend cannot round-trip the adapter's resolved
thinking format, Console refuses the send before contacting the provider and
asks you to upgrade the backend. The draft remains available to retry, and no
synthetic assistant reply is saved.

### Prompt queue

After the current turn is accepted, **Send** changes to **Queue**. Each Console
tab can hold up to 10 text-only follow-up prompts. The one-row shelf at the
top of the control deck (above the status row) shows `Queue N/10`, whether it is draining or paused, a safe preview
of the next prompt, and **Manage** plus a state-specific action such as
**Pause**, **Resume**, **Retry**, **Resume next**, **Review**, or **Try again**.

- **Sending...** and then **Preparing...** mean the turn has not crossed the
  accepted boundary yet;
  the draft stays in the composer and the strip beside the button reads
  "Queue opens once this turn is accepted". Once the turn is accepted, an
  empty draft reads "Type to queue". A regenerate or continue never opens the
  queue, so from the moment one starts (provider validation included) the
  strip reads "Wait for the current run to finish" instead.
- **Queue full** preserves the draft and asks you to manage the existing 10;
  the strip reads "Queue full — manage it to make room".
- Neither is a provider problem: these queue messages never say "finish
  provider setup" and never open the setup wizard. That wording, and its link
  to setup, appear only when the provider or model genuinely needs
  configuring.
- Attachments and staged evidence are never captured by a queued text turn.
  Remove them or wait and send the complete message normally.
- Recognized slash commands still run immediately and are never queued.
- Queued prompts are sent one after another, in order, for as long as each
  turn succeeds. **Pause** takes effect once the turn in progress finishes;
  it never cuts that turn short. Until then the shelf reads `Pausing` and the
  button reads **Keep draining**, which cancels the pause.
- **Manage** opens a modal pinned to this tab. Prompts are numbered from 1
  and the queue's state is written at the top, for example
  `Queue 2/10 · Draining`. You can edit, move, remove, or clear waiting prompts; a prompt
  marked **Starting...** is already locked. Remove and Clear ask for
  confirmation. Only the prompt actively opened for editing has its full body
  loaded. Actions that do not apply to the current state are hidden, and a
  disabled action explains why when you hover it.
- Saving a setting while a reply is running does not stop that reply or the
  queue. The running reply keeps the model, agent mode and tools it started
  with. A prompt already queued keeps the model and agent mode it was queued
  with, and reads the tool gates when it starts. Prompts you send or queue
  after the save use the new settings, and so does the model choice for a
  sub-agent the reply starts later. Locking the raw shell and turning off
  external folder access apply at once, even to a running reply; to stop it
  from using any other tool, stop the reply with **Ctrl+G**. This does not
  cover a `! ` command you typed: saving a setting while one runs can block new
  prompts until you restart the app.
- Moving where Chatbook keeps its data during an agent reply is different. If
  you change the user name, a database path, the model cache, the vector store,
  or the folder for agent files or skill script output, that reply can no longer
  use its tools, and new and queued prompts are refused until you restart the
  app.
- A failed turn pauses the queue and the shelf names it, for example
  `Turn failed: "Summarize the draft"`. **Retry** (or **Retry failed** in
  Manage) runs that turn again and then keeps draining; **Resume next** in
  Manage leaves it as it is and sends the next prompt. A stopped turn shows
  `Turn stopped` with **Resume next**; Manage also offers **Retry stopped**
  when the stopped reply is the latest one. A queue you paused, or one
  paused without a failed turn behind it, shows `Paused` with **Resume**. A
  prompt that could not start shows `Start refused` with **Try again**.
  Context changes require **Review** followed by **Use current** before
  draining resumes. An edit, a delete, a compaction, or a failed **Retry
  stopped** all change the conversation. After such a change, **Resume**,
  **Resume next**, **Try again**, and **Retry** (or **Retry failed** and
  **Retry stopped** in Manage) send nothing: a notice says the conversation
  has changed, and the shelf switches to `Context changed` with **Review**.
  A pending response's **Retry response**, **Retry anyway**, and **Discard**
  sit on its recovery card above the composer, never on the shelf. Any of
  them still settles that response, but the prompts waiting behind it stop
  at the same review. **Use current** then sends the next waiting prompt; it
  does not re-run the failed or stopped turn.
- A message Console refused to send stays on the shelf with the reason, for
  example `Not sent: This conversation is archived…`. **Restore** puts it back
  in the composer; **Discard** drops it. Restore never replaces other text in
  the composer: send or clear that text first.
- While a stopped send still waits on its card, Console refuses your next
  message with the notice "Last send is blocked; resolve it first. Use the
  buttons on its card." Behind a **Trace capture blocked** card that message
  moves to the shelf as `Not sent: Last send is blocked; resolve it first`.
  Behind any other card, when the shelf already shows an unsent message, or
  when you kept typing after pressing Enter, it stays in the composer. Once the card is settled, sending works again.
- If a message cannot be saved to the conversation before it goes out,
  Console sends nothing. A card in the transcript reads **Send could not be
  saved; your message was not sent** ("Impact: The provider was not
  contacted."), the header reads **Blocked** and the status row
  **Run: Blocked — send not saved**; the message is also on the shelf as
  `Not sent: Couldn't save the prepared turn…`. **Retry send** tries to save
  and send it again; **Cancel send** or the shelf's **Restore** puts it back in
  the composer, and **Discard** drops it. Any of them ends the failed send, so
  the next message in that conversation goes through. The failure is never
  shown as provider setup, and the chat is not counted as a live run when you
  quit. If you pressed Stop while the message was being saved, on the first
  try or on **Retry send** (the command palette's **Console: Stop this tab's
  run**; the composer's Stop is not offered then), and the save failed, Stop
  wins instead: nothing is sent, no card or shelf entry
  offers it again, and the message and its attachments are back in the
  composer.

Queue text is process-memory-only until its turn is accepted. It is not saved
to conversation history, prompt history, screen snapshots, or the database.

### Selecting a message and its actions

Click a message, or press **j**/**k** (down/up also work) to move the
selection through the transcript. **Enter** shows the selected message's
actions; **Tab**/**Shift+Tab** cycle through the row, **Enter** activates
the focused action, and **Esc** clears the selection. Four shortcuts act
on the selected message directly: **c** Copy, **e** Edit, **f** Fork, and
**r** Regenerate — or, on a row that shows **Retry** or **Resend** in that
slot, that action.

While the transcript has keyboard focus its single letters are commands,
and the footer says so: it leads with "Transcript keys · Esc to type",
then **j/k** select, **Y** trace and **U** review reports. **Y** opens Trace
and **U** opens retained review reports for the chat only from the transcript;
from anywhere else a typed **y** or **u** is just a letter, in
your draft (or in the text field or Terminal that has focus). **Esc** clears
one thing at a time — an open message menu or text selection first, then
the selected message — and once there
is nothing left to clear it returns you to the composer, so the next thing
you type lands in your draft.
While a reply is still generating, the regular row actions are disabled with
the tooltip "Wait for response to finish before using message actions."
**More… ▸ Copy all** remains available for its current response trace.

In a long chat Console draws only the part of the transcript around what you
are reading, and loads more as you scroll. When a message is selected for
you that is far outside that part, or has more than a few screens of
messages coming back below it — the first message an **Undo** restores,
say — the transcript jumps to it: the message is drawn at the top, with
the messages after it below, and the rest load as you scroll (**End** goes
to the newest). When such a jump, or an **Undo** of fewer messages, brings
back more than a screen of messages below the selected one, they are drawn
a screen at a time: the scrollbar's thumb shrinks as each screen arrives,
and Console keeps responding meanwhile. If you were following the newest
message, the view returns to it once they are all drawn, unless you
scrolled in the meantime.

The stable direct row is **Copy**, **Speak/Stop** when available, **Edit**,
text-response **< / >** controls when applicable, **Fork**,
**Regenerate/Retry/Resend** when applicable, **Continue** when applicable, and
**More…**. The menu contains **Copy all** for assistant responses,
**Save as…**, **Helpful**, **Not helpful**,
**Delete**, and — on a finished assistant reply — the three note actions
**Capture as note**, **Summarize up to** (here as note) and **Save
transcript** (up to here as note), when those actions are available; the
diagnostic **View original** also appears there when an original attempt can
be shown safely. Long labels stay on one row and end with an ellipsis when
needed, so their identifying words remain visible even while focused.
In a short terminal the menu scrolls; **↑/↓** bring the focused action into
view, including after resizing.

| Action | What it does | Where it appears |
|---|---|---|
| Copy | Copies the message body to the clipboard. | All messages |
| 🔊 / ⏹ | Speaks the reply aloud; playback starts automatically, and while it plays the button becomes ⏹ to stop ("Stopped speaking."). The reply's header then says **Playing** and has its own ⏹, which works without selecting the reply. Text-to-speech provider setup lives in Settings. | Completed assistant replies |
| Edit | Opens the "Edit Message" editor; editing one of your own messages can also fork and resend — see [branching & rewind](branching-and-rewind.md). On a selected displayable **Thinking** row, **e** opens the "Edit Thinking" editor for that block's text — see [model thinking disclosures](#model-thinking-disclosures). | All messages |
| < > | Step between regenerated variants — see [branching & rewind](branching-and-rewind.md). | Messages with variants |
| Fork | Opens a focused naming dialog, then creates a new independent chat containing the active conversation path through this message, inclusive. Press **f** for the same action — see [branching & rewind](branching-and-rewind.md). | Stable User and Assistant messages |
| ♻ | Regenerate — fork another assistant variant for this turn; the old answer is kept, not overwritten — see [branching & rewind](branching-and-rewind.md). | Assistant replies |
| ---> | Continue — extend the selected message with more generated text. A question whose send was refused is left out of the request, and cannot be continued itself: send it again instead. | All messages |
| Retry | Retry a failed reply. | Failed assistant replies |
| Resend | Re-runs a broken turn in place — see [Resend a broken turn](#resend-a-broken-turn). It takes the ♻ slot, and Continue is not offered on that row. | Your last message, only when its turn is broken |
| More… | Opens the captured message's **Save as…**, **Helpful**, **Not helpful**, **Delete** and note actions. Delete removes the message plus every later message under it, so it first asks on the message's own row and offers **Undo** afterwards — see [Delete a message and its follow-ups](#delete-a-message-and-its-follow-ups). | User and Assistant messages with an available overflow action |
| Capture as note | Saves this one reply into Library ▸ Notes: the note is titled with the reply's first line of text (a leading code fence or heading mark is dropped), holds the reply verbatim, and is tagged `console`, `conversation:<id>` and `message:<id>` so it records where it came from. Nothing is sent to a model. | Finished assistant replies (disabled in a temporary chat) |
| View / Save Image | Cycle how an inline image renders / save the message's images to disk. These controls live on the image card — see [attachments, images & voice](attachments-images-voice.md). | Messages with images |
| Play / Save copy | Play a generated video or save its ephemeral bytes. These controls live on the video card. | Generated videos while their bytes remain available |

## Common tasks

### Send your first message

1. Open **Console** with **Ctrl+2**. If you see **Get started**, follow the highlighted action to connect a provider and pick a model. [First-run setup](../First_Run_Setup.md)
2. Type a question in the message box at the bottom. **Enter** sends it. **Ctrl+J** starts a new line in the same draft. You can also click **Send**.
3. Read the reply in the transcript. In a regular chat, the first message gives the conversation its initial title. To return to it, open **Ctrl+K**, select **History**, and search by title. [Sessions, tabs and workspaces](sessions-tabs-workspaces.md)

### Stop a reply mid-stream
1. While the reply shows "Streaming…", click **Stop** (the right end of the
   composer row) or press **Ctrl+G**.
2. The partial reply stays, marked "Stopped", and a System row reads
   "Response stopped by user." Send again to keep the conversation going.
   If you stopped it before any text arrived, select your message and use
   **Resend** to ask again.

### Copy a reply
1. Click the reply, or move to it with j/k.
2. Press **c** or click **Copy** — toast: "Copied message to clipboard."

For the complete retained response trace, choose **More… ▸ Copy all**. It
includes thinking, tool arguments and full retained results even when those
sections are collapsed. A text selection also offers **Copy all messages** for
the entire current chat's active branch and **Select full message** for the
whole current body. **Create Note** and **Create+Go to Note** save the full
selection without the prompt quote limit. See [text selection & feedback](text-selection-and-feedback.md)
for the scopes, note actions, and terminal clipboard limits.

### Retry a failed reply
1. Select the reply marked "Failed".
2. Click **Retry** or press **r** — the reply is retried in place.

If Chatbook cannot save the new reply, for example because its database is
busy, the reply is marked "Failed" again and a line below it says why. Its text
stays on screen, but may be missing after a restart. You can retry it again or
send your next message.

### Resend a broken turn
When a send fails or gets stuck, select your own message and click
**Resend** (or press **r**). Resend appears only on your **last** message,
and only when its turn is broken:

- the send was refused before it was accepted (for example, the provider was
  not ready);
- it has no reply;
- its reply failed during this session; or
- its reply is empty and was stopped, discarded, or restored as
  "Response failed." after a restart.

A turn that already holds work is not broken, because Resend would throw that
work away:

- a reply with text that you stopped (use **Continue**);
- a reply with text that was restored as failed after a restart (use
  **Continue**);
- text from an earlier reply, for example after **Continue**;
- any tool output, even when the reply failed (a failed reply keeps its own
  **Retry**).

Use **Retry** on a failed reply, or **Edit**, instead.
Resend is not offered while a run is live in the tab (use **Stop** first)
or while a response-recovery card is unresolved (the card's own **Retry
anyway** / **Discard** decide that case).

Resend re-runs the same turn in place. It never forks, creates a sibling, or
copies your message: the failed or empty reply and the failure or stop rows
after it are cleared, and the new reply appears directly under the same
message. A failed reply is retried on the same row. A message that was
refused before it was accepted is sent again with its own text and
attachments as exactly one message; if your composer still holds that same
text, it is cleared, and the shelf's "Unsent turn" copy is used up, so
nothing is left to send twice. If your composer holds different text, or
files you attached after the refusal, Resend asks you to send or clear them
first instead of overwriting them or sending them along.

Every gate a normal send applies still applies — provider readiness, the
image (vision) check for attached images, and skill checks. A backup pause
refuses Resend before anything is cleared. A refused Resend shows the same
message a refused send would, and the turn keeps offering **Resend**. The same
goes for a Resend that cannot clear the broken reply, for example because the
database is busy: nothing is removed, and you can press **Resend** again.

### Delete a message and its follow-ups
Delete removes the selected message **and every later message under it**,
including later turns on other branches. It always asks first, on the message
itself, and offers Undo afterwards.

1. Select the message, click **More…**, then choose **Delete**. Nothing is
   removed yet: the message's own action row turns into **Delete N messages**
   and **Cancel**, and the line beneath it states the scope — for example
   "Delete this message and 7 later messages?", with "(2 on other branches)"
   added when some of them sit on branches you can't see. Focus moves to
   **Cancel**. The Inspector's Selected Message section repeats the question,
   but you never need it open.
2. Click **Delete N messages** to confirm. **Cancel**, **Esc**, or selecting
   another message clears the confirmation and removes nothing. If the
   messages under it change before you confirm (a new turn arrives under it,
   say), Delete asks again with the new count rather than removing more than
   you saw.
3. A receipt opens straight away. While the delete is being saved it reads
   **Deleting N messages…**; with thousands of messages that can take a
   moment, and the rest of Chatbook keeps responding while it saves
   (redrawing the transcript afterwards can still pause it briefly).
   A save can't be stopped once it starts, so until it finishes **Esc**
   doesn't close the receipt and **Ctrl+Q** says the delete is still being
   saved (press it again to be asked whether to quit anyway). **Quit
   anyway** still gives the save a few seconds to finish before Chatbook
   closes; either way the delete is saved in full or not at all, never
   halfway.
4. Once saved, the receipt reads **Deleted N messages**. **Undo** (focused)
   puts exactly those messages back where they were and returns the
   conversation to the branch you were on; while it works the receipt reads
   **Restoring N messages…** (**Esc** and **Ctrl+Q** wait for it as they do
   for the delete), and it closes when they are back, with the first
   restored message selected. They stay
   restored after you close and reopen the chat. **Done** or **Esc** keeps
   the delete, and from then on it can't be undone in the app. If Undo can't
   finish (the database is busy, say), the messages stay deleted and the
   receipt offers Undo again so you can retry; if something changed them
   after the delete, Undo is refused and the delete stands.

**Conversations saved before branching.** Older versions of Chatbook saved
each message on its own, without a link to the message before it. Console
reads such a conversation as one chain in saved order, so "later messages"
means every message saved after the one you delete. Rows the transcript never
shows, such as a tool result or an empty message saved between them, are
deleted with them, so they leave search and exports too. They are not part of
the count, and Undo puts them back with the rest.

A new first message in such a conversation stays its own branch beside the
old one: an **Edit & resend** of the first message, or a prompt sent after
rewinding to before it, typed or spoken in a voice exchange. Console marks it
when it is saved. Two cases carry no mark, and Console reads them as more
later messages of the old chain:

- a first-message edit or before-first prompt saved by an older version of
  Chatbook, which had no mark to write;
- a copy that arrived without the mark: the mark is kept only in this
  device's saved copy, so sync from another device, export and import, or a
  rewrite by an older version drops it.

Such a branch shows after the older messages, and Delete on one of those
older messages counts it and removes it too. Undo puts it back. Nothing in
the saved conversation tells it apart from an older message whose reply came
later through **Resend**, so Console does not guess.

### Capture a reply into a note
1. Select the assistant reply, click **More…**, then choose
   **Capture as note**.
2. A "Saved to Notes" receipt appears. Click **Open note** to land in the
   Library ▸ Notes editor on that note, or **Stay in Console** to keep
   going — either way the note is already saved (toast: "Saved answer as
   Note.").

The note's title is the reply's first line of text (a leading code fence or
heading mark is dropped), its body is the reply verbatim,
and its keywords are `console`, `conversation:<id>` and `message:<id>` — so
the note says which conversation and which message it came from. This is the
return leg of Library ▸ Notes' **Use in Console**.

### Save a reply as a Note (choosing the destination)
1. Select the assistant reply, click **More…**, then choose **Save as…**.
2. Choose **Note** — toast: "Saved message as Note." It appears in
   Library ▸ Notes. This route titles the note after the CONVERSATION
   ("Console message — \<chat\> (date)"); for a note titled by what the
   reply says, use **Capture as note** above.

Every note saved from Console carries the `conversation:<id>` keyword of its
saved chat. Notes made from one message, or from the chat up to a message,
also carry `message:<id>` once that message is saved; notes made from selected
text or a side answer record the chat only. The Inspector's
[Outputs](context-and-rag.md#outputs-what-this-chat-produced) section uses these
keywords to list the notes a chat produced.

### Fork a chat from a message
1. Select a stable User or Assistant message and press **f**, or click
   **Fork**.
2. Type a replacement name, or press **Enter** immediately to accept the
   selected default.
3. The fork opens in its own Console tab. The original stays open and
   unchanged; see [branching & rewind](branching-and-rewind.md) for the exact
   boundary and copied-state rules.

## Keyboard & commands

Composer:

| Key | Action |
|---|---|
| Enter | Send now or queue after an accepted turn, whatever the caret is on; it never expands a collapsed token (see Large pastes) |
| Ctrl+E | Expand the collapsed paste, file or `/prompt` token beside the caret, or the nearest one |
| Ctrl+J | Insert a newline (works in any terminal) |
| Shift+Enter | Insert a newline (where the terminal delivers it) |
| Ctrl+A | Select the whole draft |
| Ctrl+C | Clear the draft; copy it instead when the full selection is active |
| Ctrl+U | Clear the draft |
| Ctrl+Z | Undo the last edit, including a cleared draft |
| Ctrl+W | Delete the word left of the caret |
| Home / End | Move the caret to the start / end of the draft |
| Up / Down | Recall past prompts on the draft's first/last row; move the caret between wrapped rows otherwise |
| Right (at the end of the draft) | Accept the dim ghost-text suggestion |
| PageUp / PageDown | Scroll the transcript |
| Esc | Expand a collapsed composer / return focus to the draft |

Transcript:

| Key | Action |
|---|---|
| j / k (or down / up) | Select the next / previous message |
| Enter | Show the selected message's actions; activate a focused action |
| Tab / Shift+Tab | Cycle through the action row |
| c / e / f / r | Copy / Edit / Fork chat / Regenerate the selected message (r runs Retry or Resend when the row shows it instead) |
| y | Open Trace for this chat |
| u | Open retained review reports for this chat |
| Esc | Clear the selection; with nothing selected, return to the composer |

A live Trace opens on its newest events, with the selection on the last row,
and follows new events while you are at the bottom of its ledger (its state
line reads "LIVE · FOLLOWING"). If you move the selection or search while a
long Trace is still loading, the ledger is drawn at once and LOADING clears;
after moving the selection it opens on the row you picked. Scroll up and it
pauses at once ("PAUSED · f resume"), even while an update is being drawn: new
events keep arriving below, and the rows you are reading stay where they are,
including the oldest rows of a long Trace. Once a paused ledger shows 1,000
events, new events wait instead of redrawing it ("PAUSED · new events waiting
· f resume"), and an export still includes them. Press **f** to jump to the
newest events and follow again: the ledger goes back to its newest 500 events,
and the selection moves to the newest row if its row is no longer shown.
Scrolling back to the bottom also follows again, and shows waiting events the
way **f** does.

## Related settings & docs

### Exchange capture privacy

Provider exchanges use **Safe** capture by default. The Conversation
Inspector and live Trace use `c` for scoped future controls; F4 **Console
Behavior** controls the global On/Off and Safe/Full default. Next-send Full is
one-shot and expires when consumed. Capture Off preserves dormant Full choices
and warns before they resume. Imported Trace stays read-only.

Full can include ordinary semantic text such as Anthropic system/messages/tools,
injected AGENTS/workspace instructions, RAG, and tool arguments/results. It
structurally excludes credential fields, but ordinary text may itself contain
secrets. The 64 MiB capture and 16 MiB blob bounds limit size; compression is
not encryption. Use the per-call governed export profiles, and remember that a
logical purge cannot promise removal from SQLite WAL/free pages, snapshots,
prior exports, or backups. See [Context, RAG, and exchange capture](context-and-rag.md#safe-and-full-exchange-capture).

- `[appearance].console_transcript_style` in config.toml: `neutral`,
  `role_accents` (default), or `immersive_rp` — also editable in
  **Settings > Appearance > Console transcript**.
- `[console]` in config.toml: `stack_collapsed_rail_labels` (default `false`),
  `collapse_large_pastes` (default `true`), and `paste_collapse_threshold`
  (default `50` characters) — also editable in **Settings > Console
  Behavior**.
- [Console overview](../console.md) — layout, setup, session settings, help.
- [Branching & rewind](branching-and-rewind.md) — how **Fork chat**, ♻, and
  the < > variant arrows differ, and their ownership rules.
- [Attachments, images & voice](attachments-images-voice.md) — the 📎
  indicator, the Attach and Mic buttons, and image messages.
- [Guide index](../index.md) — global navigation keys.

## Quirks & troubleshooting

- **History recall is per-app, not per-session** — Up/Down on the
  draft's boundary rows and the ghost-text suggestions draw on prompts
  accepted in this app, newest first, regardless of which session sent
  them. Each session still keeps its own unsent draft when you switch
  away and back.
- **A Temporary chat's prompts stay in that chat** — Up/Down and the
  ghost text there also offer what you sent in it, but those prompts are
  never written to disk, no other chat offers them, and they are gone when
  the chat closes. If you save the chat, the prompts you send after that join
  the shared history; earlier ones stay in that open chat only.
- **Actions wait for the stream** — every per-message action is disabled
  while a reply is generating. Stop the run first if you need to act on a
  message immediately.
- **Regenerate goes deeper than this page** — ♻ never overwrites the old
  answer; it creates a variant you can step back to with < >. Details and
  known limitations live in [branching & rewind](branching-and-rewind.md).
- **A "Failed" reply's message reports one status, the real one.** The
  detail text names the HTTP status the provider actually returned — it no
  longer pairs that with a mismatched generic status elsewhere in the same
  message.
- **A request Chatbook stops before sending says so.** If a turn has nothing
  the provider can accept (for example, an Anthropic or Cohere request with no
  user message), the failure says the app could not build the request, that
  it was not sent, and which field failed the check (`messages`). It does not
  report a provider HTTP error, because the provider never saw the request.

## Native reasoning prefill

Open **Context → Reasoning prefill**, or type `/reasoning-prefill`, to edit
user-authored input at a native reasoning boundary. This is separate from
`/prefill <text>`, which still prepares the answer prefix; `/prefill reasoning…`
is ordinary literal answer-prefix text.

**Next send** and **Pinned to this chat** have independent multiline text,
Enabled, Save, and Clear controls. Save keeps the editor open and preserves the
other draft. Disable retains text. Clearing or disabling Next send reveals an
enabled pin. A reserved Next send belongs to its accepted turn; editing it does
not alter that turn. Completion consumes its captured revision, while failure
retains recovery ownership. Retry a failed response to reuse its captured input,
or delete the failed response and choose **Done** to release it. **Undo**
restores the response with its retry input intact. Automatic follow-ups
start without the original reasoning prefill.

If you reopen the chat after a failure, the original input may be gone.
In that case Retry and Resend stop before changing the conversation.
Regenerate with your current settings or discard the failed response.
Use explicit discard when delivery is unknown.
**Regenerate** and **Edit & resend** use the current enabled pin
and leave **Next send** for your next new message. Resuming or discarding an
interrupted tool run retires its original input. A newer Next send stays armed.

If a pin edit overlaps the first save of a chat, wait for that save to finish,
then review and save the draft again. A failed or stale save keeps both drafts.
After a pin write fails, new sends and queue entries wait for recovery, even
if you tried to clear or disable the pin. Choose **Refresh / review** to
check the saved state, then **Save** to apply your draft. Close or
Escape guards either unsaved section. An unreadable or unknown stored pin is
preserved until **Reset unreadable pin** is explicitly chosen.

Context summaries show source, enabled/reserved state, length, and compatibility
without text excerpts. The Inspector's **Context** tab shows exact input under
**User-authored reasoning prefill**. Its total input token count is an estimate;
when runtime inputs cannot be determined, it says the estimate is unavailable.
The disposable body is omitted from Context JSON and Copy/Save exports. Next-send
values last only for this session. Pins stay with the saved conversation and
its lossless export. Console does not currently publish pin edits to Sync.

**Unsupported** and **Unverified** active input block sending; edit, disable,
or change model without losing your text. Tools, answer prefill, and thinking
mode must be supported together. Only an exact reviewed local llama.cpp deployment
is currently qualified. Other targets and answer-prefix coexistence stay gated.
To use reasoning prefill with an agent, enable native tool calls.
The server must support native tools too. For saved llama.cpp tool runs,
disable managed plugins or turn off reasoning prefill. Console cannot save
both in the same recovery checkpoint. If storage lacks the required version,
upgrade it or use a temporary chat.
See the [qualification inventory](../../../backlog/docs/console-native-reasoning-prefill-qualification.md)
for tested settings and limits.
