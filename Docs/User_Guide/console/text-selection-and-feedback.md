# Text selection & feedback — copy, quote, ask, and review agent output

## What this is for

Pick out a phrase, a stack trace, or a chunk of a diff in the transcript and
do something with *just that part*. Drag-select any text and a small menu
appears with actions to **copy it to the clipboard**, **bring it into the conversation**
(quote it, or ask about it in a throwaway side chat that never touches your
history), and — when the text came from the agent — **review it** the way
you'd review a pull request, with Request changes / LGTM / Comment.

Reach for it when a reply is mostly right but one paragraph isn't, when you
want a term explained without derailing the main thread, or when you're
supervising an agent run and want your verdict on a specific step recorded.

## Getting there

For a question about the current conversation, open the composer's **Menu ▸ Ask a side question…**. You can do this while a reply streams and while your next draft is in the composer.

To ask about a specific passage, start with a **mouse drag across transcript text**: press and hold on the
first character, drag to the last, and release. The selection highlights
and the menu opens just below where you released. For keyboard selection,
select a message with **j/k**, press **s**, adjust the selection, then press
**Enter** to open the same menu.

Two settings feed the side chat (**Settings ▸ Console**, "Side chat model"
and "Side chat prompt template") — see [Console](../console.md) for the
screen itself.

## Layout tour

The menu is a small vertical stack of buttons anchored at your release
point. Which buttons appear depends on what you selected:

| Button | When it appears |
|---|---|
| **Copy selection** | Always |
| **Copy all** | Assistant responses and their thinking/tool activities |
| **Copy all messages** | Any selection in the current chat |
| **Select full message** | User or assistant message body |
| **Add to chat** | When the selection can be quoted into the composer |
| **More Details** | Always |
| **Ask in Side Chat** | Always |
| **Create Note** | Any selection; disabled in temporary chats |
| **Create+Go to Note** | Same as Create Note |
| **Request changes** | Only for agent output (assistant replies, tool markers, diff rows) |
| **LGTM** | Same as above |
| **Comment** | Same as above |

If the menu would run off the bottom of the screen it flips to sit entirely
*above* the selected row, so your highlight stays visible.
When the transcript is too short to show every action at once, the menu
scrolls within it; **↑/↓** bring the focused action into view. The full menu
returns when you make more space available.

The first button takes focus on open: **↑/↓** cycle, **Enter** activates,
**Esc** closes and returns focus wherever it was before.

## Features & controls

### Copy selection

Copies the highlighted text to the clipboard, closes the menu, and returns
focus to where it was before the menu opened. Your composer draft and
whole-message selection stay unchanged. This is the first menu action, so
pressing **Enter** after opening the menu activates it.

Copy selection preserves whitespace and copies the full selection without
the 4000-character quote limit. Markdown selections use the selected source
text; diff selections copy the highlighted whole diff lines.

Copying uses the terminal's clipboard support (OSC 52), the same as the
whole-message Copy button. The notification confirms the request was sent;
it cannot confirm that your terminal accepted it. If the clipboard stays
empty, use your terminal's native selection and Copy action. In GNOME
Terminal, hold **Shift while dragging**, then press **Ctrl+Shift+C**. Pressing
Ctrl+Shift+C after an ordinary Chatbook drag does not copy Chatbook's selection.

### Copy all and Copy all messages

**Copy all** copies the enclosing assistant response as readable Markdown:
displayable thinking, tool calls and arguments, retained full results, file
changes, and the answer. Collapsed sections are included. You can also choose
**Copy all** from an assistant response's **More…** menu, including while the
response is running or after it stops or fails.

**Copy all messages** copies the current chat's entire active branch, including
user messages, earlier offscreen history, and every assistant trace. Other
branches and other chats are excluded. Both actions preserve your draft.
If the active branch changes while the selection menu is open, reopen the
selection before copying; an old menu will refuse the replacement branch.

The trace includes only data the chat retained. Missing historical arguments
or results and proprietary thinking are marked unavailable; existing truncated
previews stay visibly truncated. A running response is labelled an incomplete
snapshot. System prompts, private provider continuation data, and attachment
bytes are excluded; attachment names remain readable.

These actions impose no character cap. The notification reports the payload
sent to the terminal, whose clipboard support may reject large OSC 52 requests.
It cannot confirm clipboard delivery. A later in-app Copy action takes priority
over a trace that is still being formatted.

### Select full message

Start with a small selection in a user or assistant message, then choose
**Select full message**. The entire body is selected, including offscreen text;
the menu stays open with **Copy selection** focused. You can copy it immediately
or choose either note action. A shortened selection preview shows the full
character count and does not shorten the copied or saved content.

This selects the message body. Use **Copy all** to include the response's
thinking and tool activities. Full-message capture preserves the body's source
Markdown even when Markdown rendering is disabled; status labels, citations
and attachment labels are excluded. Ordinary drag selection still copies the
highlighted rendered text in that mode.

### Add to chat

Inserts the selection into the composer as a `>`-quoted block, leaving your
cursor after it so you can type your question. Your existing draft is never
replaced.

### More Details

Opens the side chat and **immediately sends** a prompt about the selection —
no typing needed. The prompt comes from the "Side chat prompt template"
setting, where `{selection}` marks where the selected text goes (if you omit
the placeholder, the selection is appended to the end).

### Ask in Side Chat

Opens the same modal but **waits for you**: the quote is shown read-only and
you type whatever you want to ask about it.

Both entry points take a snapshot of recent user and assistant text on the
current conversation branch when you open the side chat. It captures up to
16 recent messages and 16,000 characters. Finished and stopped replies are
included. Failed replies are left out. So is a reply at the start of the
captured history when its question did not fit or was left out, for example
because it had an attachment. A very long message is shortened. The side
model’s input budget can reduce this further. The modal reports how much
history it could use. Your unsent draft stays in the composer. The main reply
can keep streaming while you ask.

The side chat uses the session model or the **Side chat model** configured in
Settings. Parent history is included only when the Console can verify that
the side model uses the same provider and endpoint. Your question and any text you explicitly selected still
go to the side model. **Stop** stops the side reply. **Retry** uses the same
question and snapshot.

Choose **Create Note** to save the answer, **Create+Go to Note** to save and
open it in Library, or **Add to parent draft** to append it after anything
you have already typed. Review the draft and send it when ready. A stopped
or failed answer with text is labeled partial. Closing the side chat discards
the exchange unless you chose a retention action.

### Ask a second model for advice

1. Open **Ask a side question…** or **Ask in Side Chat**. If you have saved
   models, the picker above the question lists **Advisor** options from
   `[providers]` and named custom endpoints. Choose a provider and model.
2. Enter your question and choose **Review**. Check the destination, question,
   selected text and included parent messages. A different provider or endpoint
   gets only your question and any text you selected. **Stop** cancels the
   review before your question is sent.
3. Choose **Ask advisor** to send the question. If the connection fails, some
   providers resend it automatically under their own retry setting, and the
   receipt may not count the failed attempt. The advisor can give advice only.
   It cannot run tools, edit files, approve actions or change the main model.

The answer shows a consultation number for this side chat, the provider and
model, reported input and output tokens, and an estimated cost in USD when
pricing is known. Missing usage or unknown prices do not mean the call was free.
The picker returns to the normal side chat after the consultation. **Retry**
reviews the original question and advisor again. If a server cannot stream an
answer, the modal offers a new request without streaming. Review it before
sending again, since the first call may have incurred a charge. If the advisor
is unavailable, choose another one explicitly. **More Details** always uses
the normal side chat.

### Create Note and Create+Go to Note

Saves the selection straight into your notes. The note's title is the
selection's first line (capped at 48 characters); its body is the full
selection plus a provenance line naming the conversation and date. A toast
confirms with the title. Both actions preserve the full selection without a
4000-character cap, including whitespace and Unicode. Available for your own
messages too, with or without a run; saving is disabled in temporary chats.

**Create Note** stays in Console. **Create+Go to Note** opens the exact created
note in Library ▸ Notes. If opening fails, a saved-note receipt lets you retry
without creating another note. If you switch chats while saving, the note keeps
its original provenance and Console leaves your new context alone. The same
applies if you leave Console for another screen while the save is pending.

The 4000-character limit applies to the passage quoted by **Add to chat**,
a side question, or review feedback. It does not apply to copying or either note action.

### Review feedback: Request changes, LGTM, Comment

These only appear when the selected text is **agent output** — an assistant
reply, a tool marker or its diagnostics, or a row inside an expanded
file-write diff. Your own messages are never reviewable.

All three compose a structured message — an action header, your selection as
a `>`-quoted block, and your comment if you left one — and send it as your
next turn. If a run is in progress it queues behind it. Your composer draft
is left completely alone. If Console refuses to send it, the message becomes
the chat's draft when that is empty, and otherwise goes to the **Draft Shelf**
in **Prompts**. A Temporary chat's message is never saved: it is added after
the draft you have, as it is when the shelf cannot take it. If you are typing a
`!` command, or closed the chat, the message is copied to the clipboard. If you
have moved to another chat, a notice names the chat whose draft holds it. If the
message is refused or stopped only later (for example while it is held for
compaction or being saved) and the composer holds text you typed, that text
stays and the message is offered above the composer as an unsent turn.

**Comment** always opens a box for your note. **Request changes** and **LGTM**
also let you add one, and cancelling that box (Escape, or **Cancel**)
abandons the whole thing — nothing is sent.

**Request changes** and **LGTM** need an active run. Without one they render
disabled with the hint *"No active run — start a run to send review
feedback"*. **Comment** stays available either way.

### What gets recorded

Feedback isn't only sent — it's kept, in two places serving two needs.

**Every action** (Request changes, LGTM, Comment) is written to the session's
trajectory ledger as a **user_feedback** event anchored to the exact message
you were reviewing, carrying the action, the quote, and your comment. To read
it back, open the **trajectory view**: feedback appears nested under the
message it was about, in chronological order, shown as e.g. *"Request
changes: tighten error paths"*. Selecting the row shows the full quote and
comment untruncated. Reviewing the same message several times gives you
several records, not one overwriting the last.

**A Comment with a note** additionally persists as a **transcript
annotation**: the annotated message gains an inline *"Review note"* marker
right in the transcript, listing your note(s), so review notes are visible
while reading — no need to open the trajectory view. Markers come back when
you reopen the conversation.

Both records survive restarting the app, and both are deliberately
best-effort: if a write fails, your feedback is still sent. Losing an audit
line or a marker should never cost you the actual message.

### Managing review notes

Click a **✎ Review note** marker (or press **`n`** on the selected message)
to open its notes. Each note offers:

- **Edit** — change your note's text. The quoted selection is fixed: it is a
  record of what you were looking at, not part of the note.
- **Delete** — asks for confirmation, then removes the note. Deleting the
  last note on a message removes its marker.

**The trajectory ledger is not edited.** Editing or deleting a note leaves
the original `user_feedback` event untouched, so the run's history still
shows what you said at the time — by design: the ledger is an append-only
record of the run, while the note is a living annotation you own.

## Common tasks

1. **Quote one paragraph back at the model.** Drag across it, click **Add to
   chat**, type your objection after the quote, and send.
2. **Ask what a term means without polluting the thread.** Drag across it,
   click **More Details**, read the answer, close the modal. Your
   conversation is untouched.
3. **Reject one step of a live agent run.** Drag across the offending tool
   output, click **Request changes**, type what should change, and submit —
   it queues as your next turn and lands in the trajectory ledger.
4. **Approve a step for the record.** Same drag, click **LGTM**, submit with
   or without a note.
5. **Pin a note to a reply for later.** Drag across it, click **Comment**,
   write your note — the message keeps an inline *"Review note"* marker you
   (and the trajectory ledger) can come back to.
6. **Leave a note when nothing is running.** Drag across the output and use
   **Comment** — it isn't run-gated.

## Keyboard & commands

Text selection is fully keyboard-reachable: select a message with `j`/`k`,
press **`s`**, and a vim-style selection mode starts on that message with
its first character selected and a hint line showing the active keys.

| Key (in selection mode) | Action |
|---|---|
| h / l | Move the selection end by one character |
| w / b | Jump by word |
| 0 / $ | Start / end of the current line |
| j / k | Grow / shrink by one line |
| o | Swap which end of the selection you're moving |
| Enter | Open the action menu on the selection |
| Esc | Leave selection mode (your message selection survives) |

Diff rows are **not** keyboard-selectable — drag with the mouse for
hunk-level selection. A second **Esc** clears the message selection as
before.

Inside the menu itself:

| Key | Action |
|---|---|
| ↑ / ↓ | Move between menu buttons |
| Enter | Activate the focused button |
| Esc | Close the menu (and restore previous focus) |

## Related settings & docs

- [Console](../console.md) — the screen, its rails, and message selection
- [Agent runs & tools](agent-runs-and-tools.md) — the runs this feedback reviews
- [Chat basics](chat-basics.md) — selecting whole *messages* (a different thing
  from selecting *text*)
- **Settings ▸ Console** — "Side chat model", "Side chat prompt template"

## Quirks & troubleshooting

- **Selections may go stale.** A selection is allowed to survive a re-render;
  if streaming replaces the row you selected, the quote clamps to the last
  stable text rather than following the new content.
- **Quotes are capped at 4000 characters.** Longer selections are truncated
  with a marker for chat, side chat, and feedback. Copying and both note
  actions preserve the full selected text.
- **Request changes / LGTM look broken with no run.** They're disabled on
  purpose — hover for the hint, or use **Comment**.
- **Keyboard selection always starts at the text's beginning.** Use `o` to
  swap ends when you want a span that starts mid-text (note: after `o`,
  forward motions stop one unit short of the other end rather than
  crossing it, unlike vim).
- **Diff rows are mouse-only for text selection.** `s` on a tool message
  selects its marker text, not the diff hunks.
- **Side-chat replies can't be recovered** after the modal closes. Copy
  anything you want to keep before dismissing it.
