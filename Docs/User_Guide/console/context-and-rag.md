# Console: Context & RAG — controlling and inspecting what the model sees

## What this page is for

Every Console send is assembled from parts you control: system prompt,
history, an optional response prefill, tools, staged sources, and — when
retrieval is on — whatever RAG pulls in. This page covers inspecting that
payload before it goes out, shaping it (`/system`, `/prompt`,
`/prefill`), narrowing retrieval (RAG scope), and tracing a grounded
reply back to its citations.

## Getting there

Open Console with **Ctrl+2**. This page's surfaces: the **Conversation
Inspector** (the token/cost chip, **Ctrl+Shift+P**, or the command
palette's **Console: View chat context** entry), the **Inspector** rail on
the right (click its handle to expand — a separate surface from the
Conversation Inspector modal, despite the similar name), the composer for
`/prompt`, `/system`, and `/prefill`, and the status chips above the
composer.

## Layout tour

![The Conversation Inspector's Context view](../images/console/context-modal.svg)

Where this page's controls live:

- **The Conversation Inspector** — a modal with **Context**, **Usage & cost**,
  and **Exchange history**. The cost chip opens Usage & cost; **Ctrl+Shift+P**
  and **Console: View chat context** open Context.
- **The Inspector rail** (right edge), top to bottom — the Project
  Instructions status row, then the pinned "What happens if I send now?"
  summary (these two never scroll; on a short terminal the summary shrinks
  to its heading and the **Run** line so the body below keeps room for a
  whole section — see [Sessions, tabs & workspaces](sessions-tabs-workspaces.md)),
  then the scrolling body: the
  **Environment** and **Tasks** sections (see [The Environment
  panel](#the-environment-panel-environment-tasks-agents) below), the
  "Sources — next send" tray, the Library search controls, the
  retrieval-scope row, the **Agents**, **Tools** and
  [**Outputs**](#outputs-what-this-chat-produced) sections, the "Prefill" rows when one
  is armed, the run/readiness groups, the "Selected turn" block, "Chat settings", the
  "Live work sources" card, and the "Chat Dictionaries" / "World Books"
  blocks at the bottom. Press **Alt+I**
  to open the rail and put the caret on the send summary; press it again to
  close. That shortcut works at every terminal width, including narrow ones
  where the rail's edge handle is hidden.

  The **Environment**, **Tasks**, and **Agents** sections each collapse by
  their own header (Enter on the header, or click it) and remember their
  open/closed state per workspace. The blocks between them are bounded
  instead: the Sources tray scrolls inside its own frame, the run groups
  fold behind the run block's **More** disclosure, and the remaining rows
  are one line each — so a deep Environment expansion never pushes the
  Scope row off the rail.

  In "Live work sources", the status word tells you what kind of claim it
  is. **Connected** means a runtime connection was actually probed (ACP,
  MCP). **Ready** / **Unavailable** report a local capability that depends
  on optional extras (RAG). **Available** marks an in-app destination you
  can hand work off to — Watchlists, Workflows, Schedules, Artifacts — which
  is always there and is not a connection. **Not checked** means nothing was
  looked up. **Off** on the MCP row means Console can't use this profile's MCP
  settings file, so a Send carries no MCP tools; the row says why.
- **The status chips** above the composer — "Library · Auto off/on · Agent
  blocked/allowed", "Sources: N staged", and the "Scope: N" chip once
  retrieval is narrowed.
- **The staged-evidence strip** — at the top of the control deck, above
  the status chips; shown only while something is staged (or right after
  a send that used it).
- **The composer** — where `/prompt`, `/system`, and `/prefill` are typed;
  the left rail's Model section carries the clickable `System:` line.

## Features & controls

### Questions about an attached project

Bind the project folder in a named Workspace, then ask a normal question such
as "Summarize this project". When file-reading tools are available, Console
guides the model to inspect relevant README files, manifests and source. With
multiple folders, name the project you mean. Folder bindings provide file access;
they do not automatically read, ingest or index the folder, and need no embeddings.
Tool permissions, read-only bindings and excluded paths still apply. A model may
need a more specific question if it does not choose the relevant files.

Your saved **Never/Automatic** retrieval and **Blocked/Allowed** assistant Library
access choices stay as you set them. Automatic or manually staged Library
excerpts can accompany file results; unrelated excerpts do not mean project files
are unavailable. Answers should identify file evidence by path and use `[S#]`
only for the supplied Library references. An answer based entirely on project
files can have no Library citation. Switching to another chat while a send is
preparing does not transfer that chat's folders or Library scope into the send.

Optional folder indexing is a separate planned capability, with explicit opt-in;
this guidance change does not enable it or retain project files as Library items.

### Model context capacity

The model controls use the selected server's reported context size when it is
available. Otherwise they use the model or API default, then **32,000 tokens**
if neither is defined. Server lookups run in the background; a slow or unavailable
server does not freeze the controls. Provider and system fallbacks are labeled
as estimates.

The displayed model window and request budget use the same resolved capacity.
Response tokens, the safety margin, and required request material are subtracted
from that total before calculating the conversation budget. Your explicit custom
budget is retained and limited to the available capacity for each request.

Applying settings preserves the values shown for the conversation, including
previous edits. Making a new default also saves that profile for subsequent
chats; changing only Streaming does not reset other fields.

### When a chat reaches its context limit

What happens depends on **When limit nears** in Chat settings ▸ Context
and memory:

- **Ask** (the default). When a message you send would take the chat past its
  compaction threshold, the message is held before anything is sent or saved.
  A card above the transcript shows how many tokens the chat uses out of its
  budget and where compaction starts (the trigger, for example "compaction
  trigger 1,200 tokens (80%)"), and offers four choices:
  - **Compact and send** summarizes older turns, then sends your message. The
    summary is one extra model call and may be billed. If it fails, the card
    stays, says why, and your message is still held.
  - **Send without compacting** sends this one message as it is. Older turns
    that do not fit the model's context window are left out of the request.
  - **Change policy** opens Chat settings at Context and memory, where you can
    set **When limit nears** to Automatic or Off, or raise the budget. Your
    message stays held until you pick one of the other choices.
  - **Cancel send** sends nothing and compacts nothing; your message goes back
    to the composer, attachments included.

  A message that is refused after you chose to send it (for example because the
  provider is not ready) usually stays on a card, where you can try again or
  cancel. If it cannot stay there (for example after the emergency stop), or you
  changed or cleared the composer before **Cancel send**, it is offered above
  the composer as an unsent turn: **Restore** gives back its text and attachments.
  If **Continue** already answered the message and the chat was saved since,
  **Cancel send** only closes the card: the message stays in the chat and is not
  offered again.

  If Chatbook restarts while your answered message waits (for example on a
  **Trace capture blocked** card), the answer is forgotten. The message's
  recovery card then stops its **Retry response** at the threshold and offers
  **Send without compacting** itself; see [Recovering an interrupted
  response](chat-basics.md#recovering-an-interrupted-response).

  To see which turns would be summarized before choosing, use `/rewind` ▸
  **Summarize up to here**: it shows a preview before anything changes, and
  it works while the message is held (the held message is not offered as a
  rewind target, because it is not part of the chat yet).
- **Automatic** compacts and sends without asking.
- **Off** never compacts.

Turns nobody typed follow the same rule. Under **Ask**, a background
sub-agent that finishes while the chat is over its trigger does not wake its
supervisor: nothing is sent, compacted or saved, and no turn is marked
Failed. The chat shows "Background agent paused: this chat reached its
compaction threshold …", and the agent fleet section reads **Paused: context
limit. Results saved. Run /compact to continue.** The results wait until you
decide:

- `/compact` (or **Compact now**, or `/rewind` ▸ **Summarize**) lets the
  agent go on with its results straight away. **Compact and send** on a held
  message of yours does too, once your message's reply is done. If `/compact`
  finds nothing to summarize (say, after you deleted turns), the agent still
  checks again and goes on if the chat is now under its trigger.
- Setting **When limit nears** to Automatic or Off lets it go on the next
  time anything in Console settles, for example after your next message.
- A message you send yourself, with or without compacting, is your own turn;
  the agent's results keep waiting and stay readable in **View all runs**.

If the chat is still over its trigger when the agent tries again, it pauses
again; it never retries on its own. While the results wait, the wait does not
count toward the agent's automatic-work time limit, so a `/compact` long after
the pause does not stop the agent at **Paused: time limit**. If other
automatic work under the same allowance starts meanwhile (for example a wake
in a chat the agent started), the clock runs again from then, and the rest of
the wait counts. A goal run's iterations send the goal's handoff instead of
the chat's history, so the trigger does not apply to them.

You can see a pause coming. Once the chat's history is over its trigger
under **Ask**, the header badge, Inspect's "What happens if I send now?" Run
line and the Context chip say so, in one of two ways:

- **Next send pauses to compact** when every input of the next send is
  measured: the header badge reads it (on narrow terminals, a short
  **Pauses**), the Run line and the run chip at the start of the status
  strip read **Pauses for compaction**, and the Context chip starts with it.
  Its tooltip gives the estimate ("Next send pauses to compact (estimated
  ~1,656 of 1,500 conversation tokens)").
- **May pause to compact** when some input is only estimated, as in an agent
  chat, which is the default. The agent's tools (their definitions, or the
  tool text a provider without native tool calls carries in the system
  prompt) are counted from the largest send this session has measured with
  the same model and tool settings, and the next send's tools may differ.
  The pause is likely but not certain. The header badge, the Run line and
  the Context chip read **May pause to compact**, and the tooltip gives the
  estimated history and names what was estimated. Below the trigger such a
  chat simply reads **Ready**. The measured figure is kept across restarts
  for each combination of model and tool settings. Until a send has measured
  the tools for the current combination (for example after you change the
  model, a tool gate, the `[mcp]` settings in config.toml, the raw shell's
  arming, the chat's Library access or an `[internal_prompts]` override, or
  after an app update), the trigger is not known, so an agent chat with any
  history reads **May pause to compact**. Servers added or removed in the MCP
  hub, and the MCP kill switch, do not count as a change: the figure from
  the last send stands until the next send measures again.
- **Next send won't fit** when the system prompt and attached context alone
  leave no room for the conversation. The send would be refused before
  anything is sent, so the badge, the Run line and the Context chip say so
  instead of Ready; the tooltip says what to remove. **Next send may not
  fit** when only the agent's tools, as an earlier send carried them, tip it
  over: the send may carry fewer tools and fit.

Either way you approve before anything is summarized: the send that reaches
the trigger is held on the card described above. While a message is held, the badge
reads **Blocked** and the Run line and run chip **Blocked — compaction
ask**. F1 help lists the same in its **Context limit** group.

The estimate counts the system prompt and greeting, your draft, staged
sources, a response prefill, and the model's input and output limits when
they are known. Images, in the history or staged for the next message, count
at the flat estimate the send itself uses (1,024 tokens each). Anything
counted only approximately makes it **May pause to compact** rather than
**Next send pauses to compact**: the agent's tools, a provider whose limits
are not known (such as a custom endpoint), a prefill, images, or a memory
summary of a range of turns (those turns are then counted in full). The
send itself decides. Two cases show no forecast because the send never
pauses to compact: a chat whose memory is an older (legacy) summary, and an
Automatic budget on a model whose context window is unknown (set a custom
budget to get a trigger).

To compact without sending, type `/compact` or choose **Console: Compact
context now** from the command palette (Ctrl+P). Both run the same summary as
**Compact now** in Chat settings ▸ Context and memory (one model call) and
report the result in the chat.

**Continue**, **Regenerate**, **Retry** and **Edit & resend** cannot show
the card. Over the trigger they stop before a reply is started (an edited
message is not added as a new branch), so nothing is marked Failed, and a note
gives the numbers and the way on: run `/compact`, then try again, or change
**When limit nears**.
A message that starts with `$` (a skill) or `/` while Capture is off cannot
show the card either. Over the trigger it is not sent: the note starts "Not
sent", your text stays in the composer, and the shelf above the composer lists
the message with **Restore** and **Discard**. To go on, clear the composer and
run `/compact`, then choose **Restore** to put the message back and send it.
Queued prompts and Buddy replies cannot show it either. A queued prompt that
reaches the trigger is not sent: it goes back to the front of the queue, the
queue pauses on **Start refused**, and the note starts "Not sent from the
queue". Run `/compact`, then **Try again** (compacting changes the context, so
the queue first asks you to review it), or change **When limit nears**. A
Buddy reply over the trigger is not sent either; Buddy keeps your text and
shows the same note, and the Console composer is left as it was.

When compacting cannot make enough room, the message is not sent and the note
says what fills the window and what to change:

- **Max tokens** (Chat settings ▸ Model and generation, Ctrl+O) plus the
  safety margin already use the whole window: lower Max tokens.
- The system prompt, tools and attached context need more than the window
  leaves: remove attached sources or tools, or lower Max tokens.
- The message does not fit and there are no older complete turns to compact:
  shorten it or its attachments, lower Max tokens, or start a new chat.

If no catalog knows the model's context window, the app assumes a size (the
**Model window** row in Chat settings ▸ Context and memory reads "unknown,
32,000 assumed"), and the card and the note say so. Set the real value in
**Settings ▸ Providers & Models (F4)**, under Advanced ▸ Context window.

### Per-turn micro-compaction

With compaction mode **Automatic**, setting `[console]
micro_compaction_every_turns = N` amortizes compaction instead of paying one
big summarize stall at the trigger ratio: every N completed turns, a
background pass folds the **single oldest exchange** into the existing
conversation memory — after the turn settles, never during a send, and it
never blocks the composer. It uses the same planner, memory record, and
provenance as ordinary automatic compaction; an exchange too small to be
worth a summary call simply waits for a later tick. **Ask** mode is never
bypassed (micro-compaction only runs in Automatic), and `0` (the default)
turns the feature off entirely. Each fold rewrites the memory row, which
breaks the provider prompt cache from that row onward — the cadence bounds
that to 1 in N turns.

### When compaction fails

A compaction that cannot finish says why, in the transcript and in the run
status. The note names the cause, for example "the model returned an empty,
oversized or malformed summary" or "the summary plus the recent turns kept
with it would still be over the target size". It also says what the failed
summary call spent, as input and output tokens, with its cost when the model
is priced. Before a send, the note starts with "Your message was not sent". A
failed **Compact now** starts with "Compaction failed and nothing changed";
when the chat has no older complete turns yet, it says "Nothing to compact
yet" instead.

A note that held your message, or that reports a failed **Compact now**, also
gives a next step. "Nothing to compact yet" is not a failure and gives none.
In **Chat settings > Context and memory** you can raise
**Conversation max tokens**, set **If compaction fails** to **Omit older
context** (the message is then sent without compacting), or set **When limit
nears** to **Off**. You can also start a new chat. In a saved chat, the
unsent turn stays in response recovery, so you can **Retry response** or
**Discard** it once you have changed something.

With **If compaction fails** set to **Omit older context**, a failed automatic
compaction does not hold the message: it is sent without compacting. The
failed summary call was still made, so a note starting "Your message was sent
without compacting" names the cause and what the call spent. It appears once,
on the send that made the call. **Compact now** is not a send, so it always
reports its failure, whatever this setting says.

After a failed summary call, automatic compaction pauses for that chat on that
model. A Retry, a new send, a **Continue** or **Regenerate** of the latest
reply, or a micro-compaction tick makes no further summary call, so nothing
more is billed. Instead, the note says "automatic compaction is paused … No
new summary call was made". A failed **Compact now** or a failed
micro-compaction tick pauses it too. The pause lifts when
the chat's compaction settings change (budget, **When limit nears**, **Reduce
context to**, **Summary response max**, **Keep after compaction**,
representation, or model), when an earlier message changes (edit, delete,
branch switch, or memory reset), or when a compaction succeeds. It is kept in
memory only, so it also ends when the app restarts; the first automatic
attempt after a restart may make one more summary call. Changing only **If
compaction fails** keeps the pause in place, so the chat goes out without
compacting. **Compact now** is an explicit retry and makes at most one summary
call; it makes none when there is nothing to summarize or when the target
size leaves no room for a summary. If the conversation changed while it was
being summarized, the note asks you to send again, and automatic compaction
is not paused. No send makes more than one automatic summary call.

The compaction attempt ledger records the reason code in its `failure_reason`
column, and the app log writes `console_compaction_failed reason=…`. Neither
contains transcript or summary text.

### Upstream model catalog (models.dev)

`[model_catalog] use_models_dev` lets the app fill in unknown models'
context windows, vision support, and pricing from the upstream models.dev
catalog — but only *beneath* the hand-maintained entries, so a deliberate
local override always wins, and only as a gap-fill (an unknown model still
refuses to fabricate a price). It is off by default; when on, the lookup
path never touches the network (the catalog is fetched in the background
with a conditional ETag request and disk-cached), and any figure sourced
from models.dev is labeled as such so it is traceable.

### Auxiliary model for side tasks

`[chat_defaults] auxiliary_provider` / `auxiliary_model` route the Console's
side-task LLM call — conversation compaction/summarization — to a cheaper
model instead of your main chat model, so an expensive reasoning model
isn't billed to summarize old turns. Both keys empty is today's behavior;
model-only keeps your main provider; a cross-provider auxiliary must resolve
ready or the side task silently falls back to the main model. The auxiliary
model never handles a user-visible chat turn, and its usage is attributed
separately in the compaction attempt ledger. (This covers manual `/rewind`
summarize, "compact now", and per-turn micro-compaction; the automatic
on-send compaction stays on the main model. Titling is deterministic and
uses no model.)

### Provider-native compaction (opt-in seam)

`[console] compaction_native_delegation = true` lets compaction delegate the
summary call to a provider's server-side compaction where the gateway
advertises the capability — **no bridged provider does yet**, so today this
is a forward seam: with it on, behavior is identical until a provider gains
the capability. When native compaction does run, only the completion step is
delegated — validation, admission, and the memory record are the local
path's — the record's provenance carries a `compaction_engine:
provider_native` marker so you can tell which path produced a summary, and
any native failure falls back to the local summarizer call instead of
failing the send.

### Context breakdown by category

The model popover's context block (Request / Conversation / Compaction rows)
gains a **"Last request by category"** breakdown once a send has been
prepared: System prompt, Tool schemas, Memory summary, Retrieved context
(when trace capture is on — with capture off those tokens appear as an
explicitly *unattributed* "Instructions & context" bucket rather than being
silently folded into another category), Attachments, and Conversation. The
figures are the request's own token accounting — the same cumulative counts
that built the payload, never a separate estimate — so they always sum to
the request total. Categories big enough to act on name their lever (e.g.
Conversation → summarize older turns via `/rewind`; Attachments →
`[agents] retire_stale_images`). Viewing the breakdown never triggers a
model call, and a model window no catalog knows still reads "unknown" with
the size it assumes.


### Reading long Context and Inspector sections

Each open Context section keeps a complete reading body until it reaches its
own ceiling:

| Context section | Complete body before local scrolling |
| --- | ---: |
| Sessions | 15 rows |
| Workspaces | 20 rows |
| Conversations | 20 rows |
| Model | 15 rows |
| Agent | 15 rows |
| Details | 15 rows |
| Character | 35 rows |

Inspector sections retain a 20-row ceiling, except **Outputs**: it shows up to
50 entries and scrolls with the rail. A shorter body hugs its content;
a longer body stops at its ceiling and scrolls locally. Context does not shrink
one open section to make a later section fit in the initial viewport. Instead,
the rail keeps each complete body and scrolls as a whole when their combined
height exceeds the terminal. The cues tell you which area to move:

- **▼ more — scroll** means the current section has more content. Scroll over
  that section, or Tab to it and use the arrow keys, Page Up/Page Down, Home,
  or End.
- **▼ more sections — scroll** means later rail sections remain below. Scroll
  the whole Context or Inspector rail, not the section you are currently
  reading.

Tab and Shift+Tab continue in normal order through controls, an overflowing
section, and controls inside it; sections that fit do not become extra Tab
stops. In the Inspector, `n` and `p` move to the next or previous named section
without wrapping, and scroll the rail to bring that section's name to the top
(or as high as the rail scrolls), even when the section is taller than the
rail. They work only while the Inspector has focus and never take over an
editable field. The footer shows **n/p Sections** while this is active, and
**F1** shows the full shortcut list.

On short terminals, scroll Context as a whole to reach every header and
complete open section. A section's local position and the rail's outer
position are independent, so reading deep inside one section does not resize
or truncate its neighbors. The full-width layout on larger terminals remains
primary, with this same cell-based behavior as the terminal narrows or
shortens.

The **Project** status row (for Project Instructions) and retrieval **Scope**
remain compact rows; they do not expand into separate 20-line sections.

### The Environment panel (Environment, Tasks, Agents)

The top of the Inspect rail answers the questions you would otherwise flip
to a terminal or GitHub for: *what has changed, is CI green, which task is
this, what are my sub-agents doing?* Three collapsible sections answer
them. **Environment** and **Tasks** sit above the "Sources — next send"
tray. **Agents** sits below the tray, its Library search controls and the
Scope row, just above the run groups, so the sources you act on before
sending stay at the top:

**Environment** — the git working tree behind the conversation. It reports
on the **active workspace's change-review root** (the same tree its **Review in
Change Review…** and **Review & commit…** actions open), so the rail and
Change Review can never describe different trees. Rows, top to bottom:

A trailing marker on each row's own text says what Enter does to it, since
the rows otherwise look alike: a `▸` (or `▾` once expanded) means Enter
expands the row in place; a trailing `…` means Enter opens another surface —
Change Review or the OS browser; a leading `+` means Enter pastes text into
the composer draft. A row with none of these is inert — Enter does nothing.

| Row | Shows | Enter expands to | Actions |
| --- | --- | --- | --- |
| **Changes ▸** | `+adds −dels` for the working tree vs `HEAD` | one row per changed file with its own ± counts (long lists end with "… N more — Review opens all" — selecting that row opens Review) | **Review in Change Review…** |
| **Local ▸** | the execution target for this instance | `Local instance ✓` and a greyed `Remote tldw_server — not configured` (both inert) | none — remote execution is a placeholder, not a feature |
| **branch ▸** | the branch name, plus `↑n ↓n` divergence and a `wt:<name>` marker inside a linked worktree | the full branch name and `upstream <ref> (↑↓ vs last fetch)`, plus the worktree name and its path (inert) | none |
| **Review & commit… · N files** | shown when the tree is dirty; `Push ↑n…` when it is only ahead — **absent when the tree is clean and in sync** | — | opens Change Review directly on its working-tree mode |
| **PR ▸** | `PR #N · Open` / `· Draft` / `· Merged`, with `Merged 6d ago` beside a merged one | the PR title with its ± counts (inert) | **Open in browser…**, **+ Add to chat** (pastes a PR summary into the composer) |
| **checks ▸** | `3 failing checks`, `2 pending checks`, or `12 checks passed` | the failing check names (inert) | **+ Fix — add failure summary to chat** (pastes the failing check names and their details URLs into the composer) |

**Review in Change Review…** and **Review & commit…** open Change Review on
the working tree; the run inspector's **Review changes** and a turn card's
**Review** open that run's recorded turn instead.

Large counts compact rather than wrap: a seven-digit pair reads
`+1.7M −278k` in the rail's 30-column width, and the exact figures stay one
Enter away in the expansion.

Two honesty notes worth knowing:

- **`↑↓` is measured against the last fetch.** The rail never runs
  `git fetch` — a status panel that mutates remote-tracking refs would be a
  surprise — so a branch that reads "in sync" is in sync *with whatever your
  last fetch saw*. The branch expansion says "vs last fetch" out loud.
- **The Environment "Changes" row and Change Review's agent diffs are
  different things.** This row reads your real git working tree. What an
  agent turn changed is still Change Review's job, one action away.

**Tasks** — the `backlog/` directory in the same root. When the branch name
carries a task id (`feat/task-3401-…`, and subtask ids like `task-3401.6`
count) the collapsed line is that task: `task-3401 · In Progress ▸`, with
`4/9 ACs · <title>` beside it. With no branch-linked task the section header
carries the counts (`3 doing · 12 todo`) **while the section is collapsed** —
expanding it hides that summary, because the rows below then say the same
thing — and the row beneath is the handle onto the list — **Backlog ▸**, with
how many tasks it holds. Enter expands the
full list (its entries are inert),
In-Progress first, capped with a "… N more" row; **+ Add task to chat** pastes
the branch task's title and file path into the composer. The list is
read-only — the rail never edits a task file. The scan runs off the UI
thread and finishes in well under a second even on a cold cache, so the
section simply appears with the git rows.

**Agents** — the sub-agent fleet. This section **moved here from the left
rail's Agent section**; the left rail keeps the viewed run's status line,
per-step lines, drilldown, and **View full log**, and only the sub-agent
list itself moved. Its rows and actions (including per-row cancel) are
unchanged. Because this rail defaults closed, the rail now opens itself when
a fleet starts producing rows — but only at 150 columns or wider, and only
until you close it: dismissing it once keeps it closed for the rest of that
busy window. Whenever the Inspector opens itself while sub-agents are
running — this auto-open, or when you close the Context rail in a window too
narrow for both rails — it scrolls down to the **Agents** section once, right
after it opens. If the Environment panel's results push Agents back out of
view in the next 15 seconds or so (pull-request details can take that long
to arrive), it scrolls there again, at most twice. Refreshes that leave
Agents in view never scroll or count toward that limit, and nothing scrolls
after that window. It never does so after you scroll, click, focus or expand
anything in the rail, the Sources list included. A rail you open yourself
keeps its scroll position.

**Refreshing.** The panel does no work at all while the rail is closed —
opening it is what triggers the first fetch. While open it re-reads the
local sources (git, backlog) about every 10 seconds, and also refreshes
right after an agent turn finishes and when the terminal regains focus, so
the numbers are freshest exactly when they just changed. PR and check data
is cached for 60 seconds; the **Refresh** action on the Environment header
forces a fresh fetch past that cache — the button reads **Refreshing…**
until the fetch lands, even when it comes back unchanged, so pressing it
never looks like a dead control while the network call is in flight. Its
tooltip names the section it refreshes: **Refresh — Environment**.

**When things are missing.** Absence is quiet by design — an unavailable
source never renders as an error:

| Situation | What you see |
| --- | --- |
| Nothing has been checked yet (cold start, or the rail has only just opened) | one muted **Checking workspace…** row — the panel never claims anything before a source has answered |
| The rail cannot work out which workspace to read (no conversation open yet, or the lookup itself failed), and that stays true | after ~30 seconds, two muted rows: **Workspace not determined.** and **Open a chat in a Workspace, or press Refresh to retry.** — the panel stops promising a check that nothing is performing. It names no cause, because more than one produces this state. A brief hiccup never reaches it, and a panel that already has real data keeps showing that instead |
| Changes aren't tracked for this workspace (no folder bound, Change Review not enabled for a bound folder, or the consent check itself failed — the rail can't always tell which) | two muted rows saying so, and that this is *not* a report that nothing changed, plus where to fix it (bind a folder and enable Change Review in Settings ▸ Workspaces); no counts, no commit/push row, no Tasks/PR/check rows |
| A folder is bound but it is not a git repo | one muted **No git workspace** row; no Tasks, PR, or check rows |
| `gh` not installed, not authenticated, or the remote isn't GitHub | the PR and check rows are simply absent — the git rows still work |
| No open or recent PR for the branch | same: no PR row |
| No `backlog/` directory | no Tasks section |
| Git status cannot be read and there is no earlier answer to fall back on | one **Environment unavailable — Refresh to retry** row |
| A source errors or times out after previously working | the last good data stays, marked `(stale)` in the row's own text (not color alone) — no toast, no flashing |
| A source fails three times running | it stops polling until you press **Refresh** or switch workspace, so a broken tool can't produce a 10-second flap loop |

`gh` is optional throughout. Nothing about the Environment panel requires
it; installing and authenticating it (`gh auth login`) is what makes the PR
and check rows appear.

**Collapse state.** Environment and Tasks each remember whether you left
them open, saved alongside the rail's other layout preferences under
whichever [layout scope](sessions-tabs-workspaces.md) is selected — one
shared layout by default, or per workspace when you choose that scope. Both
sections start open.

### Outputs: what this chat produced

The **Outputs** section of the Inspector, below **Tools**, lists what the
current chat has made: which reply made it, and whether it is still there. It
starts collapsed. Click its arrow, or press Enter on the arrow, to open it;
Console remembers your choice, also after a restart.

```
Outputs                                5 ▾
  Canvas   Budget planner, rev 3
           saved · reply at 14:02
  Files    5 changed, my-project
           on disk · reply at 13:58
  Image    Red dragon, 3 versions
           saved · reply at 13:40
  Video    Dragon in flight
           missing · reply at 13:31
  Note     Tax checklist
           saved · source reply unknown
```

| Row | One row for each | Status |
| --- | --- | --- |
| **Image** | reply with generated images; images you attached are not listed | **saved**; **temporary** in a temporary chat; **missing** when the image data is gone, or for example **1 of 3 versions missing** |
| **Video** | reply with a generated video | **temporary** while its file is still kept; **saved** for a recovered copy; **missing** once the file has expired |
| **Canvas** | Canvas, at the revision this branch of the chat has | **saved**; **temporary** in a temporary chat |
| **Files** | reply and linked folder, with the number of files changed | **on disk**; **undone**, or for example **2 of 5 undone**; **folder missing**; **folder no longer linked**; **folder held for review** when it came with an import you have not reviewed yet; **tracking failed** |
| **Note** | note saved from this chat | **saved** |
| **Chatbook** | reply saved as a Chatbook | **saved** |

**On disk** means the folder is still there. Single files are not checked. Work
that sub-agents did after the reply ended is counted apart, as in **3 changed,
then 2 by sub-agents**. A status that ends with **with sub-agent overlap**, as in
**on disk, with sub-agent overlap**, means a sub-agent from an earlier reply was
still working at the same time, so some of the changes counted may be that
sub-agent's and not this reply's.

- **Order.** Newest reply first, and within one reply, newest item first. At most
  50 rows. The number in the header counts everything, and a line under the list
  says how many are not shown.
- **Source reply.** The time is when the reply was first saved, with the date if it
  was not today. For most replies that is when their first text arrived, not when
  you sent the message; for an image or a video it is when it was finished. A
  temporary chat shows the reply's number instead, such as **reply 2**. A note you
  saved from your own message says **message at 14:02**. **Source reply unknown**
  means the item's link to a reply was not recorded, or that reply is gone. In a
  temporary chat, **Files** rows always say this and come last.
- **Branches.** Only items from the branch you are on are listed. Switch to
  another version of a reply and its items replace the others. Items whose reply
  is unknown stay on every branch.
- **File changes** are listed only where
  [Change Review](agent-runs-and-tools.md#change-review--reviewing-a-turns-file-changes)
  recorded them. Where it is off, the section says **File changes aren't tracked
  here**. Change Review deletes its records after 30 days unless you change that,
  and their rows go with them.
- **A source that fails** is named, for example **Notes couldn't be read**, and
  the other rows still appear.

**When it updates.** The list is read when you open it, when you change chat,
branch or workspace, when a reply finishes, after you save a note or a Chatbook
from Console, and after you undo a reply's file changes from its card in the chat.
A **Files** row follows a few seconds after its reply, once the changes are
recorded. Other changes show after you press **Refresh**: undoing changes on the
Review screen, adding a version to an image, unlinking or deleting a folder, or
deleting a note in Library.

**What it does not do.** Rows cannot be opened, exported or changed from here,
and the list keeps no copy of anything. Deleted items disappear from it. Replies
saved to Media or Prompts are not listed.

**Saved with an older version.** Notes are found by the `conversation:<id>`
keyword that every note saved from a saved chat now carries, whichever way you
save it. Before that, only **Capture as note** added it. Those older notes, and
older Chatbooks, are listed but usually show **source reply unknown**. Older notes
saved in other ways, such as **Save as… ▸ Note**, are not listed. Removing the
keyword from a note takes it off the list.

### Workspaces and conversation ownership

The **Workspaces** section owns every named workspace and all conversations
associated with it. Each workspace is a top-level branch in a native terminal
Tree, and its conversations are children beneath it. The separate
**Conversations** section contains only conversations assigned to the built-in
Default workspace or to no workspace. A conversation therefore appears in one
of these ordinary browsers, never both.

Starred is an ordering and status property, not another copy of a
conversation. Starred conversations sort first inside their one workspace or
inside the flat Conversations list; the remaining entries follow by recency.
Workspaces and Conversations also have independent search boxes. Workspaces
search matches workspace names and associated conversation titles, including
service results that have not yet been paged into an open branch. Conversations
search covers only Default and unassigned records. Starting, clearing, or
retrying one search does not replace the other search.

Above the Tree, the active-workspace identity stays on one compact line and
**Switch**, **New**, and **RAG** share one compact action strip. **Switch**
is the authoritative route to every workspace, including **Default**, which is
intentionally absent from the Tree. After switching to Default, the Tree stays
available for switching back while Default conversations appear in the flat
Conversations section.

The Tree uses native disclosure and scrolling:

- Select a workspace or conversation label with the pointer or **Enter**.
  Selecting a workspace switches to it without also changing disclosure.
- Toggle a workspace branch with its disclosure marker or **Space**. **Right**
  expands a closed workspace, then moves to its first child when already open;
  **Left** collapses an open workspace, then moves to its visible parent when
  already closed. A boundary action that would land on the hidden Tree root
  does nothing.
- Use **Up/Down**, **Page Up/Page Down**, **Home**, and **End** for native Tree
  navigation and paging within the section. A **Load more…** row fetches the
  next bounded conversation page for that workspace; a failed page keeps
  settled children in place and offers **Retry**.
- While a markable conversation leaf has the Tree cursor, use the contextual
  **Star**/**Unstar** action or press `s`. These controls do not intercept text
  typed in either search box.
- During Workspaces search, matching conversation results keep their parent
  visible. Temporary disclosure changes made while searching are discarded
  when the query is cleared, restoring the disclosure state from before the
  search.

### SSH workspace folders (remote bindings)

A named Workspace can bind folders that live on a remote Linux or macOS
server, over SSH, alongside its local folders. Chatbook stays on your
machine; only file-tool operations cross the connection. An SSH binding
behaves like a local folder binding for authority purposes — same ro/rw
toggle, same per-binding exclusions, same picker — but its files are
reached only through the `fs_*` file tools.

**Prerequisites.** On your machine: an OpenSSH client (`ssh`) on `PATH` —
without it the feature surfaces as disabled with "OpenSSH client (ssh)
not found — SSH workspace bindings unavailable" at the two entry points
(the Settings add form and the Console folder picker) instead of failing
mid-send. On the server: an `sshd` that allows running commands, and
`python3` ≥ 3.10 (a per-binding interpreter override covers
non-default names such as `python3.11`). Authentication is entirely your
ssh setup — key or ssh-agent, and `~/.ssh/config` aliases work as the
target. Connections run in BatchMode: Chatbook never supplies or stores
a password, and never prompts for one; if your key needs a passphrase,
load it into ssh-agent first.

**Nothing is installed on the server.** A stdlib-only worker arrives over
the SSH connection's own stdin; each operation runs in a fresh process on
the server that pins the bound folder, performs the confined operation,
and exits. A shared ControlMaster connection (sockets on your machine,
never the server) keeps the connection warm, and the first remote call of
a Console run opens one **session** per SSH binding that the rest of that
run's calls reuse — a warm call then costs about one network round trip
instead of a fresh ssh exchange. The session closes when the run ends or
after it sits idle. To make that first call cheap, the server caches the
worker in `$XDG_RUNTIME_DIR/tldw-worker/` (a private, per-user tmpfs
directory that is cleared at logout), checking it against its sha256 on
every use; when that directory is missing or not private (for example on
a macOS server) nothing is cached and the worker is sent each time.
Nothing is written anywhere else on the server.

The `[console_ssh]` config section tunes all of this: `control_persist`,
`enable_multiplexing`, `connect_timeout_s`, and `max_concurrent_calls`
for the connection; `session_worker` (default `true`; set `false` to go
back to one ssh exchange per call), `session_idle_s` (default `60`
seconds before an idle session closes), and `bundle_cache` (default
`true`; set `false` to never cache the worker on the server).

**Adding a binding.** Press **F4 → Workspaces**, select the workspace,
and use the **SSH folders** editor: a target (`user@host[:port]` or an
ssh-config alias), an absolute remote path (starting with `/`), the
**Access** toggle (read-only by default, read-write on request — a
read-only binding never advertises the mutating `fs_*` tools), and an
optional interpreter name. The save is immediate; an advisory reachability
probe then runs in the background and updates the row's status chip. Rows
offer the same ro/rw toggle and remove as local folders. (The per-binding
exclusion editor currently lists local folders only; remote roots are
enforced worker-side but have no Settings exclusion UI in v1.)

**Status chips** — `ready`, `unreachable (reason)`, `missing on host`,
`identity stale` — appear on Settings rows, on SSH options in the Console
working-folder picker, and as one worst-per-workspace chip in the Alt+W
switcher. `missing on host` means the bound folder no longer exists on
the server; `identity stale` means the folder was replaced (recreated)
since it was last admitted and the binding re-captures it on the next
successful call. Status lives in memory and is learned from real call
outcomes — a never-probed binding shows the optimistic `ready`.

**A remote being down never takes the workspace down.** If a binding is
unreachable, auth-failing, or its root is missing, it is excluded from
the run's admitted roots — the same as a missing local folder — and the
context note says so; the workspace's local bindings and your private
scratch keep working, and sends still compose. If the connection drops
mid-run, that one tool call returns a typed transport error and the run
continues on the local roots; the failed operation is not silently
retried. Recovery is automatic: a debounced background probe flips the
binding back to `ready` once the host returns.

**AGENTS.md from the remote.** An SSH binding can be the Console working
folder, so `AGENTS.md` / `AGENTS.override.md` load from the server under
every existing [Project instructions](#project-instructions) rule — byte
caps, untrusted-content handling, the activation ledger, and first-use
consent; automatic instruction text never gains tool permission. If the
remote is unreachable at load time, you get a content-free warning and
the send proceeds.

**v1 limits.** Remote roots are reachable via `fs_*` tools only
(`fs_list` / `fs_read` / `fs_glob` / `fs_grep`, plus `fs_write` /
`fs_edit` / `fs_patch` on read-write bindings). The `git_*` tools are
not supported on SSH bindings yet (a call gets a typed error saying so;
local aliases on the same run keep theirs). Change Review does not
capture remote file changes in v1. The direct-path file tools
(`read_file`, `write_file`, `list_directory`, `edit_file`) stay
local-only. Give the model the root alias plus a relative path — a bare
`ssh://…` URI passed as a path argument is rejected with a message that
teaches the correct form.

### Character image containment

The optional **Character** section uses up to a 35-row complete body so the image,
name, reaction state, and action remain together. Valid character art is
centered and shown complete with its aspect ratio preserved. It scales down
when needed, but a smaller source is not enlarged merely to fill the available
space. The image is never stretched or cropped. Missing, corrupt, or
unsupported art leaves the character controls available rather than replacing
them with a distorted image.

### The Conversation Inspector

Click the cost chip for **Usage & cost**, or press **Ctrl+Shift+P** / choose
**Console: View chat context** for **Context**. The title identifies the chat
being inspected. The modal stays bound to that chat and profile. **Close** and
`Escape` return to your previous control.

Hovering the cost chip shows a summary: context fullness, conversation budget,
compaction, current spend and the next-send estimate. When no catalog knows
the model's window, the fullness line ends "(assumed; window unknown)". When
the session's provider sends rate-limit headers (OpenAI and Anthropic do, as
do many compatible APIs), the last line shows how much its most recent reply
said was left. For example: `Rate limit at 14:32:05: 4,999/5,000 requests left (resets
14:32:53) · 39,200/40,000 tokens left (resets 14:32:06)`. The times are clock
times from that reply. A provider that sends no rate-limit headers adds no
line.

The section list and reader sit side by side in a wide terminal. At narrower
widths, select an item and press `Enter` to open its reader; **Back to sections**
returns to the same selection. Resizing preserves the selected item and reader
scroll position.

#### Context

**Current** contains retained conversation messages. **Preview** sections contain
fields in the prepared next-send request, such as model, system prompt, messages
(including the unsent draft), tools, staged sources, and response prefill. Select
one section to read it. **Raw JSON** applies only to that selected section.

The summary shows the model, estimated prepared-input tokens, input budget,
output reservation, and preview freshness. Unknown values say **Unavailable**.
**Refresh** (`r`) prepares another snapshot; it is disabled during a response.
A failed refresh retains a visibly stale preview. Opening Usage or Exchange
history does not prepare hidden live context.

**Copy payload** and **Save payload** export the whole prepared request, regardless
of the selected section. Automatic project-instruction bodies are omitted from
these exports; their disposable preview is restricted to explicit Preview
sections. Existing project-instruction recovery controls remain available for
the captured chat. Temporary chats cannot save context to a file. Sections over
1 MiB show export guidance instead of loading a giant reader.

#### Usage & cost

Totals and accounting coverage appear above the turn list. Each row shows input
and output tokens, cost, and whether the figures are estimated or reported.
Selecting a turn shows uncached input, cache read/write, output, audio, and
transcription buckets. Audio input is a subset of input, not an extra addend.
An unknown price keeps the aggregate cost unavailable; a known zero remains zero.

Captured call summaries load only for the selected message. These costs are
supporting detail, not additional spend to add to the transcript total.
**Inspect calls in Exchange history** keeps the same message identity. Missing
or ambiguous identity disables drill-in rather than guessing another turn.
A capture load failure leaves usage figures available and says why it failed.
Only a busy store offers **Select this turn again to retry**; a stored capture
that cannot be decoded says a retry will not help, and any other failure is
reported as an unexpected error. The app log records the reason and error type.

Each turn is one row, with its basis (**Estimated** or **Reported**) and cost
before the token counts; a list too narrow for the whole row clips the token
counts, never the basis. A focused list tints its background and paints the
highlighted row in the focus colours instead of drawing an outline, so its
first and last rows stay readable.

#### Exchange history

Select a turn, then a captured call in the same list. Calls are ordered by their
recorded time and sequence; stopped, failed, and abandoned calls keep explicit
labels. The reader shows the captured request, response, reported usage, omitted
fields, and provenance. Locally synthesized fallback text is labeled as such.

Capture records the request at the provider-adapter boundary, generally before
provider-internal framing and prompt-cache markers. A llama.cpp call is the
exception: its capture is the literal payload sent, and its call detail says so.
Missing captures can reflect capture being off, a failed capture, or purged
history; the modal does not reconstruct missing requests.

**View: Safe/Full** (or **v**) controls local disclosure in both historical
views. Changing it clears both readers and their cached bodies; switching to
Full requires the existing confirmation, and **Keep Safe** or **Esc** leaves it
on Safe. **Capture settings** applies to future capture and is a
separate choice. **Export selected call…** opens the existing governed export
dialog. If the conversation, profile, or capture authority changes, stale content
cannot return through a delayed load or export.

### Thinking history replay

Open the current conversation's Chat settings and find **Thinking history
replay**. Its saved policy belongs to the conversation and affects future
provider requests, not whether Thinking rows are visible:

- **Auto** replays only complete displayable blocks that the resolved adapter
  can serialize safely.
- **Include** requests the same compatible optional history, but fails before
  send if a block claimed for that adapter cannot be serialized safely.
- **Exclude** omits optional displayable thinking from the next request.
- **Required** is a read-only effective state when exact provider continuation
  must be replayed. It does not overwrite the saved Auto/Include/Exclude
  preference and cannot be downgraded for that send.

Use **Save as default for new conversations** to copy the selected optional
policy into future conversations; it does not rewrite existing ones. Optional
displayable replay is deliberately model- and format-specific. Local
llama.cpp and vLLM targets can replay compatible start-anchored blocks exactly
once, but sharing a backend URL does not make every model a thinking model.
Console uses the selected model's resolved adapter disposition and never
translates stored thinking generically for an incompatible provider.

Thinking that is eligible for the next request is budgeted with the visible
answer as one owner group. The **Show model thinking** presentation setting has
no effect on this policy or token counting.

### Project instructions

The Inspector places a one-line **Project** status above **Sources**:
**Off**, **Choose folder**, **None**, **N loaded**, or **Warning**. Select the
row to open this viewer's metadata-only **Project Instructions** section. It
shows whether the feature is enabled, the selected binding and locator match,
override/standard precedence, relative source paths, scopes, byte counts,
active or omitted outcomes, and deduplicated warning codes. When no folder is
selected yet (**Choose folder**) or a binding was removed or retargeted
(**Warning**), the section offers **Choose folder** and **Disable**; **Off**
offers **Enable**. There is no automatic-file editor or second settings
surface.

**Choose folder** and **Enable** open a picker titled "Project instructions
need a folder" that lists the folders bound to this conversation's workspace.
Pick one to select it: you return to the Inspector, its state updates, and the
Inspect rail's **Project** row stops reading **Choose folder**. **Esc** or
**Cancel** returns to the Inspector with the selection unchanged, and
**Disable** turns project instructions off. The Default workspace cannot bind
folders, so there the picker shows only "No eligible folders"; bind one in a
named workspace first.

The choice is stored with the conversation and kept after a restart. In a new
chat with no messages yet, it is saved in the same step as your first
message, so it is kept even if that send then stops before a reply (for
example, when the chat shows **Blocked**). Choosing again while the first
message is still being saved, or while the chat is stopped like that, is
stored too. A new chat where you never chose a folder reopens the way you
left it — project instructions on, no folder (**Choose folder**) — not
**Off**.

The **Context** view's explicit **Preview** sections are the only automatic UI
surface that may show the exact instruction body, as a disposable preview of
the captured session's next request. Closing the modal discards the preview.
**Copy payload** and **Save payload** omit automatic instruction bodies. The transcript, rail, context
metadata, warnings, run logs, and saved conversation state carry only
content-free metadata. If you explicitly ask a file tool to read an
`AGENTS.md`, its result is ordinary user-requested tool output and follows the
normal logging and persistence rules.

On the first send for a selected binding and provider destination, a notice
lists only destination and source metadata and asks **Proceed**, **Cancel**,
or **Disable**. Consent is repeated when the binding locator or provider/custom
endpoint changes, but not for a model-only change at the same destination.
Nested files may load later. Automatic sources are constrained independently
to `[console] project_instructions_startup_max_bytes = 32768` at the binding
root and `project_instructions_nested_max_bytes = 32768` for the run; a whole
file must also fit the exact model request's token headroom. Omitted, stale,
unsafe, unreadable, or outside-scope candidates produce content-free warnings.

This behavior deliberately combines two ecosystems without pretending they
are identical. Codex defines the `AGENTS.override.md` / `AGENTS.md` hierarchy
and broad-to-specific composition. Claude Code inspired lazy path-sensitive
loading, but its native project file is `CLAUDE.md`, not `AGENTS.md`. Chatbook
adds its own selected-binding authority boundary and delivers automatic text
as ephemeral user context rather than privileged policy.

#### Kill-switch & privacy

Every Capture On provider call gets a local, per-call semantic trace so the
Exchange tab has something to show. The saved conversation remains the source
of truth: traces reference immutable message revisions instead of copying the
whole transcript on every send. Provider-only instructions, RAG, tools, and
responses are filtered and stored once as reusable artifacts. Capture is on by
default; Capture Off stops future trace writes without erasing prior history.
Durable captures stay local to the device's conversation database and are never
synced. A temporary chat records no traces. Saving it (**Save chat** in the
composer **Menu**, or the **Temporary · not saved** segment of the status
strip) hands its later sends to its own Capture choice, else the global
default (a one-time **Next send** choice still decides the next send); the
Menu row reads **Save chat (enables capture)** only when that is Capture On.

If you turn Capture On in a chat that is still temporary, a Capture On call
needs **Save & Send** first, or you send that message once with Capture Off.
In-process temporary trace state remains coherent while switching chats but is
not restart-durable until saved. A stopped
send keeps its partial trace, marked `[stopped]`; an abandoned regenerate keeps
its own call, marked `[abandoned regeneration]`.

Two honesty limits worth knowing before you treat a capture as "the exact
bytes that went over the wire":

- **Adapter-boundary capture.** Capture happens where Console hands a
  request to the provider adapter, not at the raw HTTP layer — so
  provider-internal framing and any prompt-caching markers an adapter
  injects on its own are not visible in what you see here. The one
  exception is a **llama.cpp** (local server) send: that branch builds its
  own HTTP payload directly, so for llama.cpp its capture *is* the literal
  wire payload.
- **No fabricated history.** A turn that predates this feature, was sent
  with capturing off, or hit a capture failure never shows fake or
  guessed content — it shows the explicit "No capture recorded" row
  described above.

See [Semantic trace capture](semantic-trace-capture.md) for Safe/Full viewer
profiles, credential and PII masks, edits, forks, legacy normalization, export,
and deletion semantics.

### System prompt

Type `/system` (or use the palette entry **Console: Edit system prompt**,
or click the `System:` line in the left rail's **Model** section — it
ends in a `▸` and reads `System: none` while unset) to open the **Edit
system prompt** modal: "Applies to this session.", the prompt editor, a
**Name** field with a **Save to Library** button for keeping the prompt
in Library, and the buttons **Clear**, **Cancel**, and **Apply**.
While a save runs, its status reads "Saving…", and pressing **Save to
Library** again does not start a second save. If you edit **Name** before
the save finishes, the outcome names the prompt that save was for, for example
`Prompt "Formal Tone": Saved.`

`/system <name>` applies a saved prompt's system part directly (exact
name match, then unique prefix); anything else opens the **Apply system
prompt** picker. A saved prompt without a system part is refused with
`Prompt "<name>" has no system part.` — picker rows show " (no system
part)".

### Saved prompts (/prompt)

`/prompt <name>` **replaces your current draft** with the saved prompt's
user text (exact match, then unique prefix). Bare `/prompt`, or an
ambiguous/unknown name, opens the **Insert prompt** picker ("Search
prompts…"; empty state "No saved prompts yet — create them in Library ▸
Prompts."). A prompt body of at most 6 lines and 400 characters lands as
text (one final line break does not count as a line); a longer one keeps the
ordinary paste rule: a collapsed paste token above the paste threshold, never
when collapsing is off. Enter sends either as it is; to expand a token, press
Ctrl+E or click it. After an insert, Console says how many placeholders were
left unfilled and where:
`Prompt inserted · 1 placeholder was left unfilled — it's shown in the composer`,
or `… it's inside the pasted text (Ctrl+E expand)` when the insert is a token.
It adds `· Instructions not applied` when the Prompt's Instructions were left
out and never names a variable. An insert the composer refuses (for example,
one that would take a raw CLI command past its 16 KiB limit) gets only the
composer's warning. Inserting never sends anything.

Saved Prompt System and User lanes may contain insertion-time variables such
as `{customer}`. Names are case-sensitive and must match
`[A-Za-z_][A-Za-z0-9_]*`: `{customer}` and `{Customer}` are different. The
shared dialog (titled **Prompt variables** when the Prompt has variables, **Use
prompt in Console** when it has none) lists each name once, in first-occurrence
order across System then User, and reuses the one value everywhere that exact
name appears. Blank values are valid. A value containing braces is inserted as
text and is not scanned again.

Use `{{` for a literal `{` and `}}` for a literal `}`. For example,
`{{customer}}` inserts `{customer}`, while `{{{customer}}}` inserts the value
inside literal braces. Invalid or unmatched forms such as `{first-name}`,
`{ name }`, `{name`, and ordinary JSON object braces stay literal. An escape in
a lane that will be inserted (the User lane, and the System lane once its
replacement is on) is named above the dialog's buttons before **Apply**, for
example `{{customer}} will be inserted as {customer}`; with more than two, the
first two and `+N more`. Names too long for the line fall back to the first
name alone (plus `+N more` when there are others) or to a count, such as
`3 double-brace names will be inserted with single braces`. Every form that
does not list each name ends "will be inserted with single braces" instead of
"as {name}". The full list is always on hover. A variable
name may contain at most 64 characters, and one insertion may use at most 64
unique names. If either limit is exceeded, **Apply** is disabled and the dialog
says either `A Prompt variable name exceeds 64 characters.` or
`This Prompt has more than 64 variables.`; **Use original placeholders**
remains available.

When a Prompt has a System lane, the dialog shows
`Replace the current session System prompt with this System lane`, **Off** by
default; while it is off, the line `Instructions not applied.` sits beside it.
Turning it on may add System-only variables without losing values
already entered for shared or User-only variables. **Apply** inserts the filled
active lanes; **Use original placeholders** inserts the selected lanes
unchanged; **Cancel** changes nothing. A System-only Prompt, including one with
a blank User lane, has no active lane until you turn this option on. If System
is the only selected lane in a `/prompt` replacement, the captured draft is
cleared as part of applying that Prompt. A variable-free User-only Prompt takes
the direct guarded path without showing the dialog.

Exact `/prompt` and picker insertion replace the complete draft captured when
the command was dispatched or the picker opened, including its collapsed paste
and inline-file segments. If that draft, the active session, or the authorized
System prompt changes before application, nothing is applied and a warning asks
you to open the Prompt and retry. Library **Use in Console** uses this same
dialog but appends to the settled active draft instead of replacing it; a stale
Library target session or authorized System prompt is likewise refused. A
confirmed application expires if it has not been consumed at the 120-second
boundary; a transient composer remount may retry only while that window remains
open.

Variable values and pending applications are memory-only: they are not saved as
defaults or retained for the next insertion. Text you intentionally apply then
follows the ordinary draft and session lifecycle. **Menu → Undo Prompt change**
restores only the draft captured before the latest Prompt change; it does not
undo a System change. If the live System change succeeds but its durable save
does not, Console warns: `System prompt applied for this session, but the change
could not be saved -- it may not survive a reload.`

### Response prefill (/prefill)

A prefill is text the assistant's reply must continue from — useful for
forcing a format ("Here is the JSON:") or an opening tone.

- `/prefill <text>` arms one for the next send only. Confirmation:
  "Prefill armed for next send: '<text>'. The reply continues directly
  from the last character; tool calling is skipped on prefilled sends."
- `/prefill pin <text>` persists it — the confirmation adds "Applies to
  every send, retry, and regenerate until /prefill clear."
- `/prefill clear` removes it ("Prefill cleared.").
- Bare `/prefill` reports status: `Prefill (next send only): '…'`,
  `Prefill (pinned): '…'`, or "No prefill armed."

Prefill text is capped at 4,000 characters. While armed it shows in the
Inspector rows **Prefill (next send only)** / **Prefill (pinned)** — each
row's value ends with "— tools skipped this send" as a standing reminder of
that side effect — and in the Current Context viewer's **Response Prefill**
fold.

### RAG scope

RAG scope limits retrieval to chosen Library items instead of searching
everything. The Inspector's retrieval-scope row has three states:

- **Scope: everything** + a **Narrow…** button — no scope set.
- **Scope: N items** + **Edit** and **Clear** — a scope is active; a
  **Scope: N** chip also appears in the status strip above the composer
  (click it to reopen the picker).
- **Scope: no sources** (alert-styled, + **Narrow…**) — the configured
  scope resolves to nothing (e.g. conversation and workspace scopes don't
  overlap), so retrieval over it would return zero items.

**Narrow…**, **Edit**, and the chip open the **Narrow RAG scope —
<target>** picker: tabs **All** / **Media** / **Notes**, a "Filter by
title…" box, tag chips with "Search tags…", a **Sort:** select
(**Recent** / **Title** / **Type**), an **All** / **Selected** view
toggle, a paged list (**◂ Prev** / **Next ▸**, `▦` media / `✎` note),
bulk **Select all matching** / **Clear shown** (large select-alls ask
**Confirm** / **Cancel**), and a footer with a "N selected of M" count
plus **Save**, **Clear scope**, and **Cancel**.

Scope exists at two levels. The left rail's **RAG** button sets a
**workspace-level** scope ("Narrow RAG retrieval to items in this
workspace"); a conversation's scope then narrows *within* it — items
outside are suffixed "— outside workspace scope", and the effective scope
is the intersection (chip tooltip: "Only searching: conversation scope (2
items) and workspace scope (5 items) — 2 in both.").

### Per-conversation Library controls

Console has three separate ways to use Library evidence. **Manual Search
Library is always available** and runs only when you ask. The Library status
chip opens two independent, text-valued controls for the active conversation:

- **Auto: Never / Automatic** — whether an ordinary text send first retrieves
  from the fixed automatic categories: **Notes, Media, and Conversations**.
- **Assistant: Blocked / Allowed** — whether the model may initiate a built-in
  Library tool call. Blocked means no Library tool is advertised or dispatched.

New conversations ship as **Never** and **Blocked**. The choices are stored
only on this device and are not synced or exported. A recovered remote or
imported conversation (or one saved before these controls existed) has no
local policy, so it runs under the same safe **Never** and **Blocked**. Its
first send saves that default as its local policy rather than being refused;
nothing broader is ever saved on your behalf, and you can change it from the
chip at any time.

When Assistant is Allowed, **Direct / RAG is a selector**, not a third
permission. Direct advertises the bounded direct Library tools; RAG advertises
only `search_library_rag`. The selector comes from Settings and is shown in the
access modal for clarity. RAG scope can narrow Notes and Media items and can
exclude Conversations, but it never broadens the three fixed automatic
categories. The modal also names the resolved provider destination so you can
see whether retrieved content will stay local or leave the device.

### Staged sources & Library search

The Inspector's **Sources** tray lists context staged for the run, one
row per source with a status word (Ready / Blocked; the tray header shows
the staged count, "none" when empty). Empty state: "No sources attached.
Stage sources from Library." — and the tray's continuation is directly
beneath it: the **Ask Library sources** search card mounted under the
tray stages what it finds. To attach a file to the draft instead, use the
composer menu's **Attach file**. The control-bar **Context rail**
action opens the "Console context" rail; Library staging itself happens
from the Library surfaces named above.

Media, notes, and conversation handoffs reach the model on send, each as
a bounded excerpt of its content. A note sends the first 4,000 characters
of its body. A media item
("Use in Console") sends the first 500 characters of its stored text,
followed by its title and ID; Library's Media reader ▸ Info says whether that
excerpt is complete or truncated. A conversation ("Use as source") sends the
first 3,000 characters of its transcript, each message labelled with its
sender, followed by its title and ID; a longer conversation is cut there and
its later messages are left out. Whenever an excerpt was cut (including a
note longer than 4,000 characters), its row in the staged-evidence strip reads
"*title* (partial excerpt)", its row in the Inspector's Sources tray shows
**Partial** after the status word (for example "Ready · Partial · *title*"),
and the model receives it under "*title* (partial excerpt)". Other handoff kinds
(skills, watchlists/collections snapshots, quizzes, personas) cannot
reach the model at all yet: their Sources rows render **Listed — not
sent** (expanding a row says so explicitly) instead of Ready, because
the send-side capture only accepts notes, media, and conversation
sources (task-2375 tracks teaching capture the rest).

To gather evidence *before* sending, use the Inspector's **Live work
sources** card: type a question into "Ask Library sources before sending"
and press **Search Library** (also a control-bar action). It searches
your Library and stages what it finds.

Which *kinds* of sources it searches is shown on that card's **Sources:**
line — by default "Sources: Notes, Media, Conversations (Prompts off)" —
and is editable: **Search Library** with nothing typed opens the manual
**Library search** modal, which carries
the query box plus a toggle per source kind (**☑ Notes**, **☐ Media**,
**☑ Conversations**, **☐ Prompts** — the same checkbox pair Library uses for a
selection). Running keeps the edited query/source-kind
selection (it also survives leaving and returning to Console); **Cancel**
discards it. The separate **Library** status chip opens the per-conversation
access modal described above. Run stays disabled until there is both a query and at least
one source kind. Note this is a different setting from **RAG scope**
above: "Sources" picks the source *kinds*, "Scope" picks the *items*.

Both a manual **Search Library** run and auto-retrieve (below) search to
the depth your **active RAG profile** specifies (`Settings ▸ RAG`'s
**Default results** field) rather than a fixed count, so manual and
automatic retrieval can't disagree about how many results come back.

### Automatic retrieval details

Set the active conversation's Auto control to **Automatic** and every plain
text send —
never a slash command, a `$skill` invocation, a tool approval, or a
regenerate — first runs a Library search using your draft as the
query and stages whatever it finds into the staged-evidence strip before
the send goes out: the same visible, consume-on-send pipeline a manual
**Search Library** run produces, never invisible prompt injection. It's
skipped automatically when evidence is already staged (a manual run or a
Library "Use in Console" handoff), so a send can't double-retrieve.

The access modal requires an explicit **Save** and detects concurrent edits;
Escape does not silently commit a dirty choice. If your resolved RAG scope comes
back **empty**, auto-retrieve short-circuits with the same shared notice
the manual path shows, rather than searching everything.

While a send is retrieving, the run chip reads **Run: Searching Library…** and
**Stop** is offered. The search itself is capped at a **5-second timeout**.
How long the first automatic send after launch waits depends on your active
RAG profile ([Settings ▸ RAG](../settings/rag.md)):

- A keyword-only profile, such as the built-in **BM25 Only**, searches at
  once. It needs no embedding model, so nothing is loaded first, and it works
  without embeddings support installed.
- A profile that uses vectors (Semantic or Hybrid) first has to start the
  Library's search service, which loads the embedding libraries and model.
  That takes several seconds (about 6 on an otherwise idle machine), much
  longer on a busy one, and longer again the very first time, while the model
  downloads. The run chip reads **Searching Library…** for the whole wait.
  That start-up has its own, longer 60-second limit and does not count
  against the 5 seconds, so the first send after launch does not time out
  just because the service was cold.
- A profile that uses vectors, on an install **without** the optional search
  extras (`tldw_chatbook[embeddings_rag]`), cannot load them, so automatic
  search falls back to keyword search: the same Notes, Media and Conversations
  keyword search as BM25 Only, at once and with nothing to load. It finds
  passages that contain every word of your message (small words like "the"
  are skipped, but contractions like "what's" are not), not ones that only
  mean the same thing, so a few key words find more than a whole sentence
  does: "lighthouse code word" finds a note that "Tell me the lighthouse code
  word please" misses. The turn's line says **keyword
  search** (below); a BM25 Only turn has no such mark. This fallback is
  the Console's automatic search only. Without the extras, the Console's own
  **Search Library** (the Live work sources card, above) and Library ▸ Search /
  RAG in RAG mode still report RAG unavailable. With the extras installed
  nothing changes: if the service fails to start, the send still pauses.

Successful evidence is staged and then consumed by that send. **Zero results**
is a completed retrieval, so the send continues without evidence.

Each turn sent this way says what its search did, in one quiet line under
your message:

- **Library: 3 sources sent**: the search found evidence and the send
  carried it. The count is the number of references it sent.
- **Library: 0 matches · sent without Library evidence**: the search
  finished and found nothing.
- **Library: 3 sources sent · keyword search** (or **Library: 0 matches ·
  sent without Library evidence · keyword search**): the search fell back to
  keyword search because the optional search extras aren't installed.
- **Library: sent once without Library · search timed out** (or *search
  stopped* / *search failed*): you chose **Send once without Library** on the
  recovery card described below.

The line is read from a small record saved with your message, so it is still
there after you reopen the chat, switch branches or restart the app. A retry
that rebuilds the request (**Retry anyway**, or **Retry response** after the
chat was closed or the app restarted) searches again, unless the turn was sent
once without Library. When its request goes out, the line changes to say what
that search sent, so it describes the evidence the reply was sent with,
including **keyword search** when that search fell back to keyword. A
retry that is not sent (its search paused, the chat changed, or trace capture
could not start) leaves the line as it was.

A turn has no line when no automatic search ran for it, or when nothing
recorded one:

- Auto was set to **Never**.
- Evidence was already staged (a manual **Search Library** run or a Library
  **Use in Console** handoff), so the send used that instead of searching.
- The message was an **Edit & resend**, started with `/` or `$`, or had no text
  (only an image).
- The chat was temporary when you sent it, or the turn was sent before this
  record existed.

A timeout, a failed search, or **Stop** pauses the prepared send before
provider dispatch. The model provider is not contacted. A recovery card in
the transcript says why ("Library search timed out; your message was not
sent"), the run chip reads **Run: Blocked — Library timeout** (or *error* /
*stopped*), and the card offers three actions:

- **Retry Library search** makes one fresh retrieval attempt and, if it
  finishes, sends the message with what it found.
- **Send once without Library** skips automatic retrieval for only this
  message and sends it; the Auto setting is unchanged. If that message later
  needs **Retry anyway** or **Retry response**, the retry does not search either.
- **Cancel send** sends nothing and puts the message back in the composer,
  attachments included (when the composer is empty or still shows that
  message), and takes it off the unsent-turn list.

If Retry or Send once without Library then finds the provider not ready (a
local server that is down, or a model you switched to meanwhile), the send
pauses again and the card says so ("Provider not ready or changed; your
message was not sent", chip **Blocked — check provider**). It then offers
**Retry send** and **Cancel send**. If the message cannot be saved to the
conversation on its way out, or the app is busy at that moment, the send pauses the same way ("Send could not be
saved; your message was not sent", chip **Blocked — send not saved**) with
the same two actions; either one ends it, so your next send goes through.

The paused message is also listed as an **unsent turn** above the composer.
Its **Restore** and **Discard** release the paused send too, so the next
message you send in that conversation goes through. Once you act on the card,
the message leaves that list while the card handles it, so it is never sent
twice. **Retry Library search**, **Retry send** and **Send once without
Library** also take the message out of the composer, so you can type your next
one while the card works. If the send pauses again, the message comes back to
the composer, unless you have typed something there meanwhile. If you changed
the text in the composer while the send was paused, it stays there. On a busy
machine the list can take a moment to catch up; Restore or
Discard pressed meanwhile only says the unsent turn is no longer available.
If Cancel finds other text in the composer, that text stays and the message
goes back on the list for **Restore** later. If you switch to another
conversation while Cancel runs, the message goes back to its own
conversation's draft, not to the one on screen; if you had typed something
new in that draft, your text stays and the message is listed for **Restore**
instead. If the card is closed while
**Retry Library search** is still searching (for example you open the
Console terminal), the search stops, the send pauses as **Library search
stopped**, and the message is listed again with Restore and Discard; the
card shows it again when you return. Once a Retry or **Send once without
Library** has sent the message and its reply is arriving, closing the card
ends that reply as failed: your message stays in the conversation, it is not
listed again, and your next send goes through. Nothing is silently
downgraded to an ungrounded send.

A held message is sent only while it is in the chat shown. If you go to another
branch with `<` / `>`, use `/rewind`, or delete the message while its card waits,
nothing goes out and the card says why. Go back to the message with `<` / `>`, or
with **Console: Undo last rewind** (Ctrl+P), and choose again; or choose **Cancel
send**. **Save & Send**, **Compact and send** and **Send without compacting** keep
their card as it was. The other send buttons change it to "Held question is not
shown; your message was not sent" (chip **Blocked — question hidden**), with
**Retry send** and **Cancel send**. After you go back, **Compact and send** can
still refuse ("Conversation changed before compaction could start."); use **Send
without compacting** then. The "Held question" card also comes up if you change the
branch while a message you just sent is still being prepared.

The Inspector tray is not the only place staged evidence shows up: a
**staged-evidence strip** sits on the main surface itself, at the top of
the control deck above the status chips, so staging is visible without
opening the Inspector at all. Staged, it lists the titles (up to three, "+N more"
beyond that) with an **Un-stage** button that drops the whole bundle in
one click. Staged evidence rides only the **next** send. Once a send
consumes it, the strip disappears, the **Sources** chip reads 0 and
Inspect's "What happens if I send now?" card reads "Sources: None
staged". The reply shows a dim **Sources (N) · attached to this turn**
line for the accepted capture (or its prompted estimate), and Inspect's Run
card says "attached to the last message · N sources" until your next send.
Acceptance may still be followed by a refusal before provider contact; these
counts do not prove delivery. The existing provider-contact card reports
confirmed, absent or unknown contact independently. A send with nothing staged claims no sources anywhere.
Un-stage on an already consumed strip just hides it.
Retrying a failed reply does not send the evidence again, so the retried
reply drops its **Sources (N)** line. Restoring a chat also clears this
session-only count; persisted canonical citations remain available through
their own source records.

Staged evidence belongs to the chat you staged it in. A new tab
(Ctrl+T), another open chat, or a newly entered workspace chat starts
with nothing staged and clean Inspect source cards. Switching back to
the first chat shows its staging again, and a send in another chat never
uses it. Successful tab close discards only that chat's staging immediately,
including a background tab. A refused or unfinished close retains it. A cold
Console handoff binds to the first chat activated, even before a view reads it.

Staged evidence also survives leaving Console and coming back: navigating
to Library (or anywhere else) and returning still shows the same bundle
staged in the same chat — the strip, the Inspector's Sources tray, and
the settings estimate all keep reporting it. Staging a *new* item from Library while
something is already staged replaces it outright: a fresh "Use in
Console" click always wins, even over a bundle restored from an earlier
visit. Whatever is currently staged, the strip's count, the tray's
"Sources N" count, and the Inspector's Source Readiness line ("Evidence:
N/N available") always agree on the same number.

Staged evidence also counts toward the Chat settings context estimate
and the running-session cost chip — it used to report zero for anything
staged but not yet sent. The estimate counts the staged snippets as
they'll actually be sent (each capped at 4,000 characters, the same cap
enforced when the evidence was staged), so even a very large source
contributes a bounded, non-zero number rather than nothing. Two honest
gaps in that count: it doesn't add back in the small `[S1] label — title`
header and separator each staged source gets at send time, and the cost
chip marks the figure as an estimate (its existing `~` prefix) since
nothing has actually been sent yet.

### Citations

When a reply cites Library evidence, staged by hand or found by
**Automatic** retrieval, a **Cited sources (N)** button appears under it.
N is the number of sources the reply cites. The button opens the **Cited
sources** window: `[S1]`-numbered rows, a detail pane with the exact
snippet the model saw, an **Open in Library** button (shown when the source
can be opened), and **Close**. The labels are numbered per reply, so `[S1]`
in one reply and `[S1]` in the next can be different documents. The window
is the map from a label to its document.

Chatbook saves which sources each reply cited, so the button and the
window still work after you restart the app or reopen the chat. These
citation records are protected by a key that Chatbook creates in your
system keyring (Keychain, Secret Service or KWallet) the first time it
needs one, when you send a reply with Library evidence. Until then
Chatbook doesn't touch the keyring. Once records exist, it reads the key
in the background just after startup to maintain them.

When citation records can't be saved, Chatbook sends the evidence without
`[S1]` labels and asks the model to refer to each source by its title.
The model may still produce labels; these have no saved source map.
This happens when no secure system keyring is
available, or when records are turned off (`canonical_writes_enabled =
false` under `[rag_citations]` in `config.toml`, unless you answered
**Keep records**; see Older installs below). A reply whose saved
record can no longer be checked, for example because the keyring was
reset, shows **Cited sources unavailable**. Its window says why and what to
do next, such as unlocking or restoring the keyring and restarting
Chatbook. Chatbook never creates a new key for records that already
exist.

Two cases work differently for now:

- **Temporary chats** aren't saved, so their replies have no citation
  records. A reply in a Temporary chat can still show `[S1]` labels, but no
  **Cited sources** button.
- **Older installs** are asked once. Chatbook writes its default settings
  into `config.toml` when a profile is first set up, so a profile set up
  before records were on by default can have `canonical_writes_enabled =
  false` there. A newer profile where you set it to `false` before any reply
  kept a record is asked the same way. After the first reply in such a
  profile that used Library evidence, Chatbook asks **Keep a record of
  which sources replies cite?**
  **Keep records** turns records on from the next reply; **Don't keep**
  leaves them off. No button is selected when the question opens, so typing
  meant for the composer can't answer it. Escape closes it without an
  answer, and Chatbook asks again after a restart.

  Your answer is saved in `citation_records_choice.json` beside
  `config.toml` and is backed up with your settings; `config.toml` itself
  is not changed. To change the answer later, open the command palette and
  choose **Console: Citation records…**. The answer only overrides that
  `false`: `true`, or no setting, always means records are on. A profile
  that already has citation records of its own is not asked, because its
  `false` was set on purpose. Once you've chosen **Keep records**, `false` in
  `config.toml` no longer turns records off; choose **Don't keep** from the
  same palette entry instead. If your answer can't be saved, it
  lasts only until Chatbook closes.

Dim notices under the reply track verification: "Checking citations…",
then "Citations repaired" or "Citations repaired · View original attempt"
(the **View original attempt** message action toggles an inline preview
of the pre-repair text, headed "Original attempt (not selected)"), or
"Citation repair unavailable · Original response kept".

### Chat dictionaries & world books

Chat dictionaries rewrite matching text before it reaches the model;
world books inject lore entries into the prompt when their keywords come
up. You author both on Roleplay & Chat Dictionaries — see
[Chat dictionaries](../roleplay-chat-dictionaries/chat-dictionaries.md)
and [Lore books](../roleplay-chat-dictionaries/lore-books.md). The
Inspector shows what's in play:

- **Chat Dictionaries** — rows marked "from conversation" or "from
  character", with " (shadowed)" and/or " (disabled)" appended; actions
  **Attach dictionary…** / **Detach dictionary…**. Empty state: "No
  dictionaries in play".
- **World Books** — rows showing "N entries" (plus " (disabled)");
  actions **Attach world book…** / **Detach world book…**. Empty state:
  "No world books in play".

## Common tasks

1. **Check exactly what the next send contains** — type your draft, press
   **Ctrl+Shift+P**, open **Context**, select a Preview section; `r` refreshes.
2. **See exactly what a past turn sent and received** — open the
   Conversation Inspector (chip or Ctrl+Shift+P), switch to **Exchange history**,
   select a turn to load its calls, then select a call to read its request,
   response, usage, and capture coverage.
3. **Set a system prompt for this session** — type `/system`, write the
   prompt, press **Apply**; the rail's `System:` line now previews it.
   Name it and press **Save to Library** first to reuse it later.
4. **Make the reply start with a fixed opening** — type
   `/prefill Here is the summary:` and send; the reply continues from the
   last character. `/prefill pin …` keeps it; `/prefill clear` when done.
5. **Narrow RAG to two documents** — expand the Inspector, press
   **Narrow…** on the scope row, pick the **Media** tab, filter by title,
   click the two items, press **Save**. The strip shows **Scope: 2**.
6. **Open a citation's source in Library** — click **Cited sources (N)**
   under the reply, select an `[S1]` row, press **Open in Library**.
7. **Have ordinary sends ground themselves automatically** — click the
   **Library** chip, choose **Automatic** under Auto, and press **Save**.
   This changes only the active conversation; new conversations default to
   **Never**.

## Keyboard & commands

| Key / command | Action |
|---|---|
| Ctrl+Shift+P | Open the Conversation Inspector on **Context** |
| r (on **Context**) / Escape | Refresh the snapshot / close the Inspector |
| Tab / Shift+Tab (in either rail) | Move through controls and any overflowing section in normal order |
| Arrow keys / Page Up / Page Down / Home / End | Scroll within a focused overflowing section |
| n / p (Inspector focused) | Move to the next / previous named section, without wrapping or taking over editable input |
| `/prompt [name]` | Replace the draft with a saved prompt (picker when ambiguous) |
| `/system [name]` | Edit the session system prompt, or apply a saved prompt's system part |
| `/prefill [pin\|clear] [text]` | Set, pin, clear, or report the start of the assistant's reply |

Mistyping a command shows the full list: "Unknown command /… — available:
/prompt, /system, /skills, /prefill, /generate-image, /rewind. Press
Enter again to send as text."

## Safe and Full exchange capture

Console defaults to the **Safe viewer**. Safe and Full are disclosure profiles
over the same stored, filtered trace—not different capture depths. Safe keeps
high-disclosure provider-only sections collapsed or summarized. Full may reveal
all non-credential content that survived the call's optional PII policy and
requires confirmation for sensitive expansion, copy, or export. Changing views
does not rewrite history.

Press **c** in the Conversation Inspector or a live Trace to set Capture and
optional PII masking for **Next send**, **This conversation**, or the **Global
default**. F4 **Settings > Console Behavior** owns the same global controls.
The viewer is read-only: edits, regeneration, retries, and compaction append
new call or replacement records, while forks share their immutable inherited
prefix. Imported/shared and historical traces cannot be edited.

Known credentials are always filtered; arbitrary secrets in prose cannot be
guaranteed detectable. Optional PII masking affects future trace projections
and never rewrites the saved conversation. Legacy snapshots remain readable and
may contain explicit omissions that their older format cannot recover. Purge is
owner-scoped and logical: shared fork history, WAL/free pages, backups, prior
exports, and snapshots can retain bytes. Full details are in
[Semantic trace capture](semantic-trace-capture.md).

## Related settings & docs

- `config.toml` `[rag]` (and legacy `[rag_search]`) — retrieval and
  processing settings; covered in
  [Library ▸ Search & RAG](../library/search-and-rag.md), including how
  the active RAG profile now drives retrieval mode.
- The active conversation's Library policy is stored in the local conversation
  database. It is deliberately absent from synced/exported conversation state.
- `config.toml` `[console] exchange_capture` — the Conversation Inspector's
  capture kill-switch (default `true`); set `false` to stop recording
  per-call request/response detail for the Exchange tab.
- `config.toml` `[console_ssh]` — SSH workspace bindings' ControlMaster
  lifecycle: `control_persist`, `enable_multiplexing` (set `false` for
  per-call direct connections, e.g. where `ssh.exe` lacks ControlMaster),
  `connect_timeout_s`, and `max_concurrent_calls`; plus the per-run session
  keys `session_worker`, `session_idle_s`, and `bundle_cache` (see
  [SSH workspace folders](#ssh-workspace-folders-remote-bindings)).
- [Settings ▸ RAG](../settings/rag.md) — the profile that both auto- and
  manual Library RAG retrieval read for search mode and result depth.
- [Library ▸ Prompts](../library/prompts.md) — where saved prompts are
  created and managed.
- [Console orientation](../console.md) — layout tour, rails, and chips.
- [Branching & rewind](branching-and-rewind.md) — how regenerate, edit &
  resend, and "Summarize up to here" change what history the model sees.
- [Guide index](../index.md) — global keys and navigation.
- [Agent runs & tools](agent-runs-and-tools.md#project-instructions-before-tools-run)
  — lazy nested activation before review and execution.

## Quirks & troubleshooting

- **Prefilled sends skip tools.** While any prefill is armed, tool
  calling (including MCP) is skipped for that send — the armed
  confirmation and the viewer's Response Prefill fold both say so.
- **A one-shot prefill can't literally start with `pin `** (or be exactly
  `clear`) — those parse as subcommands. Rephrase, or pin then clear.
- **"Scope: no sources" means zero-result retrieval.** The alert-styled
  state warns before you send into it — **Clear** or **Edit** the scope.
- **Context's Prepared input count estimates the next request**, including
  its system prompt, messages, tools, and staged evidence. It is not a billing
  meter. Exchange history distinguishes estimates from provider-reported
  usage.
- **A capture is not a byte-for-byte wire log.** It's taken where Console
  hands the request to the provider adapter, so adapter-internal HTTP
  framing and any prompt-caching markers an adapter injects are not
  visible — except on a llama.cpp (local server) send, where the capture
  is the literal payload that went out.
- **Turns before this feature (or with capture off) show "No capture
  recorded"** on the Exchange tab rather than any reconstructed guess at
  what was sent.
- **Automatic retrieval fires on every plain-text send while selected**,
  including repeated sends in the same conversation — there's no
  once-per-conversation memory yet, so an empty resolved scope re-shows
  its notice on each send until you clear or edit the scope.
- **Reranking-enabled profiles cost more per search.** If your active RAG
  profile has reranking on, both auto- and manual Library RAG retrieval
  spend one LLM provider call per candidate result (up to the profile's
  **Rerank results** count) — see
  [Settings ▸ RAG](../settings/rag.md#the-editing-card).
- **An SSH workspace folder that cannot be reached is skipped, not fatal.**
  Unreachable, auth-failing, and missing-on-host bindings are excluded
  from the run and the workspace's local folders and scratch keep working;
  a mid-run drop is one typed tool error. If the SSH add form or folder
  picker refuses with "OpenSSH client (ssh) not found", install an
  OpenSSH client — the feature needs `ssh` on `PATH`.

## Assistant archive recovery and Library scope

**Assistant Library access** must be **Allowed** for assistant archive recovery.
This dedicated local archive search is available with Direct tools off in
**RAG-only** mode and needs no embedding index. It does not change the selected
RAG sources or general Library tool mode. Blocked access still permits your
manual Library actions; the app does not enable assistant access automatically.

The result header shows **All local workspaces** unless a specific workspace
filter was requested. Search includes Default, active and archived workspaces,
and saved non-deleted chats whose chat or workspace is archived. It is separate
from this Chat's selected retrieval items. A closed active chat, a remote-only
chat or a deleted chat is outside this archive search; “not found” does not
prove deletion. Use [manual Library search](sessions-tabs-workspaces.md#archive-find-review-and-resume-a-saved-chat)
to inspect other saved history.

Archive dates are actual recorded chat and workspace archive events, not
creation or modification dates. Date searches use a displayed timezone-aware
interval, including its start and excluding its end. Either applicable event
can match: a chat archived Monday in a workspace archived Friday appears in a
Monday search with a **chat** date match. Restoration clears that resource's
current archive date; this is not an event-history ledger. Device clocks can
affect dates.

Older archives can have **unknown** times. Without a date filter they remain
searchable. With a date filter, **Include unknown archive times** adds possible
matches explicitly labeled as unknown; it does not assign a date to them. A
known date for one resource does not prove the other's date. Search results
include bounded title/keyword/user/visible-assistant evidence, excluding system
prompts, hidden reasoning and tool payloads. **Preview** opens the existing
read-only Library reader without restoring or staging context.

Local storage search can return snippets to the selected model. Normal model
destination disclosure and tool-history retention still apply; returned
excerpts are not promised to remain on the device. See
[agent recovery controls](agent-runs-and-tools.md#find-and-restore-an-archived-chat-with-the-assistant)
and [ADR-166](../../../backlog/decisions/166-agent-assisted-archive-recovery.md).
