# Agent runs & tools — what happens when a reply uses tools, skills, and sub-agents

## Run a phased workflow in this chat

Workflow runs start disabled. Enable **Workflow runs** in **F4 Settings → Console behavior**. Open a local Console chat in a workspace with a ready folder binding. Use `/workflow new` or **New workflow** in the Console palette. Enter the goal, select the folder, and review the planner, execution targets and limits. The current chat selection is the default. Choosing a named preset captures the displayed provider/model choices and fallbacks. Change Review shows the existing workspace consent and readiness; excluded files and capture failures can limit later evidence. Existing uncommitted files are inputs.

**Prepare plan** spends a planning attempt. Review the returned plan revision, each task's scope, dependencies, outputs and checks. **Approve plan and start** authorizes its first phase. The same detail view shows task progress, remaining allowance, the active-time limit and saved result/check evidence. Use **Fleet** for task inspection or steering, **Review pending tool decision** for an existing approval, and **Open Changes** for the selected recorded snapshot.

At a phase boundary, accept the phase result and review the next phase before approving it. **Revise remaining plan** takes an instruction and spends another planning attempt. At final review choose **Accept result** or request a revision. **Pause** prevents further launches while admitted work returns. **Resume** requests fresh review. **Stop** preserves edits. **Recovery required** means physical execution or accounting remains unresolved; quality acceptance cannot clear it. Once its work has returned, **Recovery** records your review and the chat accepts new turns again. If Chatbook could not confirm that a Pause, Stop or background check finished cleanly, that chat stays held until you restart Chatbook, and each chat's workflow line shows its workflow as unavailable. A workflow's detail view still opens, shows its saved state and says so: from it you can still **Stop**, **Pause**, **Resume**, accept a result or remove stored results, while preparing, approving or revising a plan waits for the restart, so new work cannot hold another chat. A **Pause** or **Stop** that the workflow refused, for example because its phase had just finished, is reported as refused and does not hold the chat. When an action such as **Stop** took effect but Chatbook could not refresh the workflow view afterwards, the view says the action was applied instead of reporting it as failed.

Use `/workflow` for this chat's saved history. Selecting a record only opens its detail. Escape closes the view while accepted work continues. The compact workflow line opens the exact workflow needing attention, including one in another chat. Refresh detail if the plan revision, folder inputs or runtime state have changed. Existing composer drafts and attachments stay with their chat.

Required checks retain their executable identity, exact input/output manifests
and actual exit code. A failed command remains in history after an explicitly
approved correction and fresh passing check. Detailed run logging can be off.
Shell checks also require normal Raw CLI arming and tool approval. After a
clean restart, open the saved chat and workflow and choose **Resume** for fresh
review. Restored or imported records require current permissions and folder
availability. Unknown execution stays in **Recovery required**.

[Qualification receipts and limits](../../superpowers/qa/2026-11-01-native-phased-agent-workflows/README.md)
record tested source versions and supported-platform evidence.

## Running the Watchlists workflow from Console

You can ask the Console agent to create feeds, group them into a Watchlist, check the sources, generate a briefing, save a recurrence, and read a completed briefing. The agent discovers and loads the required local tools, while each approval remains explicit and auditable. Turn on **Full agent tools** first: plain chat's [light tool surface](#what-plain-chat-offers--the-light-tool-surface) offers no Watchlists tools.

A useful first request is:

> Create a Watchlist from these RSS feeds, check every source, generate a briefing, schedule it every 24 hours, then open the completed briefing and summarize it for me.

Long-running checks and briefings return receipt IDs. The agent should follow each exact receipt until it reaches a terminal state instead of treating “accepted” as “finished.” Keep the receipts when you need an audit trail or want to ask for status later.

The agent can list and open completed briefings on your behalf. Full briefing and item bodies remain Console-local; an external MCP client receives only the limited metadata and receipt surface described in the MCP guide.

“Use the existing model” means the collection's saved briefing provider/model
preset first. Without one, Chatbook reads the saved `chat_defaults` provider and
model at briefing run time; if that model is empty, it uses the saved model for
that same provider. It never means “silently copy the model selected for this
Console conversation.”

## What this page covers

When a Console reply needs more than plain text — running a tool, spawning a
sub-agent, executing a skill, or calling an MCP server — it becomes an *agent
run*. This page covers what you see while a run is in flight, how tool-call
approvals work, how background runs in other tabs surface, and how skills and
MCP tools plug in. For the Console screen itself see [Console](../console.md).

## What plain chat offers — the light tool surface

Out of the box, Console's assistant gets a **light, safe tool set**: date
and time (`get_current_datetime`), `calculator`, and ask-you-a-question
(`ask_user`, which follows its own `[tools] ask_user_enabled` switch). A
plain message such as "Reply with just: hi" is answered directly; there are
no sub-agents, skills, web search, Watchlists, workspace, character,
Canvas, chat-fork or run-log tools, and none of chatbook's own MCP tools,
until you turn them on. The system prompt is your session prompt, or "You
are a helpful assistant." when it is off — not the agent operating prompt.
If the model names one of the agent's own tools anyway (`find_tools`,
`load_tools`, or a run-log tool such as `search_run_log`), the call is
refused as not permitted and nothing runs.

To turn more on:

- **Full agent tools** — **Settings ▸ Tools & MCP ▸ Servers ▸ built-in row ▸
  Tool gates**, or
  setup's Tools step (`[tools] full_agent_tools_enabled`). It brings back
  everything this page describes: sub-agents and the fleet, skills, the
  local workspace, web and Watchlists tools, character tools, Canvas, chat
  forks, the run-log tools and chatbook's own MCP tools, except a built-in
  MCP tool whose own switch is off (`create_note` while Create note is off;
  `create_character`/`update_character` while character tools or the local
  master are off).
- **One tool at a time** — an individual gate in the same pane (Read file,
  Create note, Expand document, `web_deep_search`, …) is offered in plain
  chat on the next send, without the rest of the agent surface. So are
  tools from an MCP server you added, and Library tools once a conversation
  allows assistant Library access. On a small context window where they no
  longer fit beside the light set, the request keeps the light set and
  leaves them out, so switching one on never leaves you with fewer tools.
- **One turn** — a message that names a skill (`$skill`) gets the full agent
  surface for that turn.

**Upgrading a profile from before the light tool surface.** The first time
the Chatbook app or `tldw-serve` opens a profile that has no
`full_agent_tools_enabled` setting on this version, it checks once whether
the profile already uses agent features:

- a sub-agent definition (**Settings ▸ Agents**);
- a workspace folder or SSH remote binding (**Settings ▸ Workspaces**);
- an earlier Console reply, or a reply in the mobile companion that
  `tldw-serve` serves, that ran a tool outside the light set
  (a workspace, web or Watchlists tool, a sub-agent, and so on). A call that
  was refused, such as a tool a small model named although plain chat never
  offered it, does not count. Neither does the agent's own housekeeping:
  searching for or loading tools, or reading its own run log or messages.
  Small models do that even for a plain "hi", and a tool they load and then
  use still counts.

If it finds any of them, it turns **Full agent tools** on for you, so plain
chat keeps the tools it had, except a built-in MCP tool whose own switch is
off (`create_note` while Create note is off;
`create_character`/`update_character` while character tools or the local
master are off). It adds one line, `full_agent_tools_enabled =
true`, under `[tools]` in config.toml (or a new `[tools]` table at the end of
the file). If your tool settings are written as `tools.…` lines at the top
of the file, with no `[tools]` header, the line is
`tools.full_agent_tools_enabled = true` instead, added after them. Every
other byte is kept, your comments and layout included. That holds for this
one write only: a later settings save rewrites config.toml, as every
settings save does. One shape is left alone: if config.toml writes `[tools]`
as an inline table (`tools = { … }`), the line cannot be added without
rewriting it. The file is then not changed and the profile stays on the
light set, so turn on Full agent tools yourself. A profile with none of
them, and every new profile, stays on the light set, and its config.toml is
left as it was. The check runs once per profile: the profile's workspaces database
records that it ran. If that database is replaced, or restored from a copy
without that record, the check runs again on what the profile holds then.
It never changes a value you set yourself, so switching Full agent tools off
afterwards keeps it off, even then. If it cannot read the profile's data, or
cannot save the line, it changes nothing and tries again at the next launch
or server start. Once the line is saved, Full agent tools is on, even if a
step after it fails (refreshing the app's settings, or recording that the
check ran); the next launch or server start finishes the check without
changing the file again.

The Chatbook app runs the check in the background once it is open. A
Console message you send while the check is still running waits for it,
usually well under a second, then goes out with the tools the check chose.
If the check has not finished after 20 seconds, the message is not sent and
the Console says "Agent tools are still being set up. Your draft was kept;
send again in a moment." Saving an edit to a waiting queued prompt waits the
same way; if the check outlasts it, the edit stays open with "Agent tools are
still being set up. Your edit was kept; save again in a moment."
`tldw-serve` runs it as it starts, before it accepts connections, so a
profile you use only from the mobile companion is checked before its next
phone send. A new profile first used from the phone is recorded before any
phone use, so nothing it does later on the light set can turn Full agent
tools on.

Each send reads these switches fresh, so a change applies on the next send.
The exception is a conversation whose sub-agents are still running, or have
sent reports nobody has read yet: it keeps the full agent surface until that
work is picked up, so switching Full agent tools off mid-run never leaves the
reply that collects the results unable to read or reach its sub-agents.
A [goal run](#goal-runs) is not plain chat either: each iteration gets the
tools its reviewed launch selected — including the trusted skill-script
executor that runs a command-backed check — and the agent operating prompt,
whether or not Full agent tools is on.
A small local model whose context window cannot hold even the light set (a
server the app has not sized yet is planned as 4,096 tokens) gets a plain
request with no tools.
Full agent tools needs a much larger window than the light set. On a model
with about 8,000 tokens (for example a llama.cpp server started with
`-c 8192`) neither its tools nor its full find-tools fallback fit, so a send
carries only a compact fallback: `find_tools` and `load_tools`, which must
look a tool up and load it before the model can call it, and the reader for
sub-agent reports. When even those do not fit beside a long conversation,
the send carries the light set instead, if that fits — with plain chat's
short prompt, and no sub-agents, skills or chat forks, so a model that names
one anyway runs nothing — and otherwise no tools. With ask-you-a-question
(`ask_user`) on, the light set is usually larger than that compact fallback.
For the tool catalogs measured it always was when tools are written into the
prompt, and with native tool calls in all but a narrow band of about 40
tokens. The fallback's list of tool names is capped in characters, not
tokens, so a catalog of many short tool names can make it larger. Either way,
a send with no room for one rarely has room for the other: in practice the
light set takes over when `ask_user`
is off (its own `[tools] ask_user_enabled` switch, or switched off for the
session). With Full agent tools off, the same model gets the light set
directly. Leave Full agent tools off for such a model; the setup Summary says
"gets fewer tools, or none" when it is on.

The tools a send carries count toward the context meter: the status strip's
**Context N%**, the model tab's **Request estimate**, and **Next request** and
**Request overhead** under **Chat settings** (**Ctrl+O**) ▸ **Context and
memory**, which names the tool share — for example "Request overhead 499
tokens (tool schemas 489)". The figure comes from the last request the app
prepared for the conversation, with its tools planned for that request's
model, window and conversation, as the send plans them — a model with a
small window, or a conversation that leaves no room, counts the smaller set
the send gets, or none. With Full agent tools on, the meter learns the local,
MCP and skill tools a conversation composes from its full sends. Until one
has gone out in this conversation, it uses the tools of the most recent full
send in any conversation, or, if there has been none since the app started,
only the built-in tools (plus ask-you-a-question, when it is on, in sizing the
light set); the send itself is sized correctly either way. A send
that compacts older turns first is shown as the request stood before
compacting, tools included; the next send's reading reflects the compacted
conversation and the tools that fit beside it.

## Getting there

Open Console (**Ctrl+2**) and send a message — runs happen wherever you
chat. Tool rows, approvals and sub-agents appear once a reply uses a tool,
which for anything beyond the light set means turning it on first (see
above). The surfaces this page covers: the
transcript's inline tool rows, the **Agent** section in the left "Console
context" rail, the Inspector's status rows, the status chips above the
composer, and the approval and confirm cards that appear above the
transcript.

## Goal runs

Enable **F4 Settings → Console behavior → Goal runs**, save, then open
**Ctrl+P → Console: Goal runs… → New goal**, or type
`/goal <task description>` in the composer and send it. For example,
`/goal Fix the failing tests in this project` opens the same setup form with that
objective filled in. Bare `/goal` opens the form without a supplied objective;
the slash popup also offers `/goal` completion. Review the launch, then choose
**Start** to begin. Starting takes the command out of the composer; Cancel or a
setup refusal keeps your composer draft, and the command is never sent as an
ordinary chat message. Pasted text keeps the
composer's existing literal-text behavior.

Goal enablement is independent of fleet wakes. The current conversation supplies the provider/model selection;
Start creates a dedicated goal conversation and preserves your ordinary draft.

Enter an objective and success criteria, select a ready local project binding,
optional read-only source bindings, and the allowed tools. The initial surface
supports local file tools, the existing trusted skill-script executor, and
connected local MCP tools with a fixed process/configuration identity. Remote
MCP tools are not selectable in this release. A selection narrows existing
permission; it never grants skill trust, tool approval, or a wider binding.

For a command-backed check, select a previously trusted local skill and its
script path. Arguments and checked input paths are JSON arrays. Pass the project
path explicitly as an argument: the script runs in a temporary working directory.
Keep the verifier outside the editable project. **Review launch** fixes the
objective, criteria, review requirement, provider, bindings, tools, arguments,
verifier hash and input scope before validation waits; **Start** then launches
those same selections. Failed validation restores editable controls. Every
iteration receives the selected target and exact verifier invocation, so you do
not need to duplicate command arguments in the objective. Cancel to revise them. Result review is required
by default. Turning it off requires at least one configured objective check.
A passing model report alone cannot satisfy that check.

The status view shows iterations, charged calls/tokens, reserved or unknown
usage, and the elapsed deadline. Pauses, approvals and waits count toward that
deadline. **Pause** saves a clean checkpoint when the current work settles;
**Stop** signals active work and refuses later increments. **Resume** continues
an eligible saved checkpoint without refilling its allowance. Navigation closes
the view while the runtime owns execution. Shutdown fences new work and drains
execution before closing stores. After restart, clean continuation requires
explicit Resume. An interrupted **Starting** launch instead offers **Retry setup**
with its saved identity, preventing a second conversation.

Choose an iteration to inspect its exact report, artifact fingerprint and saved
check output. **Changes** opens that iteration's native run in its goal
conversation, even when another conversation is foreground. **Review** refreshes
proof; **Accept result** records quality for the captured checkpoint and artifact.
It rechecks freshness and refuses stale or missing proof. **Reject result** keeps
the saved work for revision. A settled review waiting across restart can still be
reviewed without another model call.

Interrupted execution with uncertain effects uses a separate **Close uncertain**
action. Closing preserves unknown accounting; it cannot authorize replay or
remove uncertain evidence. **Remove payloads** is available only for settled
eligible history and removes private goal reports/evidence while retaining
accounting tombstones. It is not a general deletion of existing run logs or files.

Selected additional sources are available through the selected `fs_read` and
`fs_list` tools using absolute paths, under existing tool permissions. Selecting
a source does not automatically select either tool or grant access. Relative
paths, `fs_glob`, `fs_grep`, and file writes stay within the primary binding;
unselected sibling roots remain inaccessible. Source bindings and directory
identity are checked again after waits and before use. Source files are untrusted
data; their `AGENTS.md` files are not automatically activated as instructions.

Trusted scripts retain
the executor's actual authority; a scratch directory is not an operating-system
sandbox for arbitrary script code. The real CLI qualification for this release
covers the POSIX skill path. The finite local Qwen endpoint demonstration did not
successfully use tools and paused safely; it does not certify that model for
successful goal execution. See the [goal-runs qualification report](../../superpowers/reviews/2026-09-09-goal-runs-qualification.md).

## Layout tour — what you see during a run

Each Console tab runs its own agent, and a run keeps going in the background
while you're on another tab. The first time you open a second tab (**Ctrl+T**),
a one-time banner spells it out:

> Each tab runs its own agent — up to 3 in parallel (change in Settings >
> Console Behavior).

The number is your configured cap (default 3). Sending past the cap is
refused with a message like "2 agents already running (…). Wait for one to
finish or interrupt it." The app-owned Console runtime keeps admitted work alive across Console navigation;
shutdown drains it before stores close.

**In the reply row itself** — while the turn works, the unfinished
`Assistant` row shows a live activity line in place of its (empty) text, so
a long tool call never looks frozen. `Connecting tools… · 4s` marks the
pre-provider setup step. The first send after a launch pays for it once,
assembling the turn's tools and your profile. `⚙ read_file · 4s` names the
tool that is running and how long it has been running, `Thinking… · 6s`
means the tool finished and the model is composing the next round, and
`Generating…` is the wait for the model's first response of the turn. That
setup step is capped at ten seconds: if something it needs — an OS
keychain prompt, for instance — does not answer in time, the send goes
ahead without profile tools rather than waiting. **Stop** (or Ctrl+G) works
during that step too: the reply ends `[stopped]` with the "Response stopped
by user." row before anything reaches the model, pressing Stop again changes
nothing, and your next send goes out normally. Stop works the same way during
a **Retry** of a failed reply; if the retry had not yet cleared the failed
reply, that reply stays as it was, and you can retry it again. Once an
approval, a skill or worktree confirm, or a question is up and waiting on you,
the line reads
`Waiting for your approval · 12s` for an approval, `Waiting for your
answer · 12s` for a question, or `Waiting for your confirmation · 12s` for
a skill/worktree confirm — instead of `Thinking…`, since a decision only
you can make outranks whatever the model's last step happened to be — and
the "Run:" status chip above the composer reads the same kind-aware line.
The Inspector's `Live work` row uses the same waiting copy. Its `Approvals`
count and the pinned authority summary's `Run` fact cover tool-approval rounds
for the viewed conversation, including approvals queued behind another card.
Questions and skill/worktree confirmations do not increase that count. Older
integrations can show an approval without attaching it to a conversation; when
it is the only pending tool decision, the Inspector and Files attention count
it while you decide. The elapsed figure advances while you watch. The line is live-only — it vanishes
the moment the reply's own text arrives, and a conversation you reopen later shows the
completed `Tool` rows below instead. During a fleet turn, while the primary
waits on its children, the line reads `2 sub-agents · ⚙ grep_files · 12s`
(the count of running sub-agents and their longest-running tool) instead of
`Thinking…`; the running sub-agent list itself lives in the **Agents**
section of the Inspect rail (**Alt+I**), and each child's full step list
stays in the left rail's Agent drill-down. Once a tool call has run for
five seconds the line grows a `✕ abandon call` link: clicking it abandons
that one call (the model sees it fail as "tool call cancelled") and the
turn continues, unlike **Stop**, which ends the run. A tool that must
finish once started (a Watchlists mutation, for example) cannot be
abandoned and shows no link.

a long tool call never looks frozen: `⚙ read_file · 4s` names the tool that
is running and how long it has been running, `Thinking… · 6s` means the
tool finished and the model is composing the next round, and `Generating…`
is the wait for the model's first response of the turn. The elapsed figure
advances while you watch. The line is live-only — it vanishes the moment
the reply's own text arrives, and a conversation you reopen later shows the
completed `Tool` rows below instead. A sub-agent's work never appears here;
it belongs to the Inspect rail's **Agents** section.

Sometimes the app cannot confirm that a process a tool started has really
stopped: a shell command, an SSH request or a Git process. The tool's folder,
storage and reservation then stay held until you restart the app, so nothing
can reuse them while that process might still be running. The run stops at once
with *Agent stopped: the cleanup of `<tool>` could not be proven, so its
workspace and storage stay held until you restart the app.* The same happens at
the run's next tool call when the cleanup turns out to be unproven only after the
call timed out or was abandoned. An `@git` reference or a remote working folder's
startup instructions are read before the run starts, with the turn's own
reservation. When that read's cleanup is unproven, the reference or the
instructions are left out, and the turn stops at its first tool call (for an
`@git` reference, *the cleanup of native Git could not be proven*), or before the
run starts when the turn needs a tool slot to set up its MCP tools. A turn that
stops before its run starts shows the same *Agent stopped: …* explanation in
place of "Response recovery failed", with **Release tool slot** under its reply.

While the worker slots stay counted against the app-wide tool limit, the run's
last reply shows **Release tool slot**, also after you close and reopen the
conversation. A Raw CLI command whose **Cleanup** reads *Unproven* shows it
under its row too. Every held slot is also listed under **Held tool slots: N**
on the status line above the composer, including work that has no row of its
own: Undo, Change Review work outside an agent turn, an `@git` reference read
outside an agent turn, and sub-agents. The segment shows only while a slot is held; select it to open the
list, which names what held each slot and offers **Release tool slot** for it.
Releasing frees only the tool slot for other work; the workspace, storage and
reservation stay held until you restart the app. A Change Review folder whose
preparation that held reservation refuses says so in **Settings → Workspaces**
and in the turn's *change review skipped* note: it waits for an app restart, and
no retry is offered. Releasing the slot does not lift that for a folder outside
the turn; a turn that is still running can start preparing other folders again
after the release. When you quit, the app does not wait for such a tool, and
everything else still shuts down normally.

On macOS and Linux, a message whose send needs that held workspace is refused
with *Workspace activity is held until Chatbook restarts; restart Chatbook to
clear it.* An agent's sub-agents, skill installs and scripts, and
code reviews need the whole workspace, so any such held reservation refuses
them the same way. Change Review work outside an agent turn holds the workspace
activity of every chat, so then every message is refused until you restart.
This can also happen with no held tool slot listed, when Chatbook could not
confirm another cleanup.
The same message appears when a required save failed (a prepared turn, a
run hook's native commit, or a Change Review snapshot write): that work can never
be confirmed saved, so its workspace stays held. A Change Review snapshot that
needs a workspace held this way is skipped with the same explanation instead of
waiting. Only work that is still running keeps the *busy; retry after it
finishes* message.

Change Review never runs a Git filter program while it prepares a folder or
records a turn's changes. (Undo restores files with Git's normal checkout.) If
your Git configuration defines a clean, smudge or process filter (`git lfs
install` adds one) and a file in a Change Review folder selects it through
`.gitattributes`, that folder's preparation is refused, and **Settings →
Workspaces** and the turn's *change review skipped* note say so. Removing the
`filter=` attribute or the filter's configuration, then choosing **Retry failed
preparation**, lets the folder prepare, but it also changes how Git stores those
files, so for a Git LFS repository leave them as they are. A configured filter
that no file in the folder selects does not block Change Review.

While a model call is generating or thinking, this line may also show its
current output count. `17 provider output tok` means the provider supplied an
explicit count. `~17 local output tok` is Chatbook's local estimate from the
text received so far. The count belongs only to the current model call: it
resets for the next call and disappears while a tool or approval is waiting and
when the call finishes. Missing usage and an explicit provider count of zero
show no segment. Live counts do not include a price estimate and are separate
from the completed run's budget-token accounting.

**In the transcript** — each complete primary tool call appears inside its
Assistant turn as soon as the model proposes it. The same row changes from
**Queued** to **Awaiting approval** when a decision is actually pending, then
**Running** with elapsed execution time. Completion shows the outcome and a
short result preview immediately, without waiting for the assistant's final
answer. Denied, failed, timed-out, and stopped calls remain visible.

The collapsed preview takes at most three wrapped lines, including an omission
hint when needed. Click the row, or focus it and press **Enter** or **Space**, to
expand **Arguments** and **Result** together. Details stay open as the call
finishes; existing full-output and file-diff actions remain available. **Review
approval** takes you to the existing approval card. Calls with the same tool
name keep separate rows.

Arguments and timing are live-session details; reopened runs show the facts
already retained by the existing capture policy. Output chunks from ordinary
tools are not streamed in this version. Raw shell commands keep their existing
process status and live output details. Expanded shell calls also show the resolved
shell, working directory, elapsed time, exit code, truncation, and cleanup status.
If a run ends before a shell result arrives, its row stops updating and explains
that process cleanup is unknown; any received executor result remains visible.

Other activity rows include:

- `⤷ spawned sub-agent: …` — the agent delegated work to a sub-agent.
- `⚠ …` — an error summary.

**In the left rail** — expand the **Agent** section (collapsed by default):

- Status line: `Agent: idle`, or `Agent: running · step N` while working.
- One `·`-prefixed line per step.
- The drilled-into view of a single sub-agent (`Sub-agent · <status>
  (Back)`) and the **Cancel all agents** button, both reached from the
  Inspect rail's **Agents** section — see below.
- **View full log** opens the "Full run log — <run id>" window: the complete,
  stored record beyond the Console display cap, loaded one page at a time.
  **Next** advances, **Previous** reloads the previous page, and **First**
  returns to the beginning (also after older navigation history is dropped).
  Large records continue across pages; any writer storage truncation is
  identified separately. A scan with no matching records can still offer
  **Next**. If access is lost, the last loaded page stays visible.
  **Close** or **Esc** dismisses the window, including while a page loads.

**In the Inspector** (right rail) — the "Status:" line tracks the run
(`Status: Ready` / `Status: Generating…` / `Status: Needs approval` /
`Status: Source blocked` / `Status: Blocked`), and the "Run recipe" row summarizes provider / model /
sources / tools / approvals for the next send. The **Agents** section, below
the Sources tray, Library search and Scope row, is the sub-agent list
itself. Once the chat is saved (after its first send) it shows a **Run
history** summary with a **View all runs** button, and it lists sub-agents
once a reply spawns them. The rail shows the same after a send whether it
was open during the send or opened afterwards; see
[The fleet panel](#the-fleet-panel--three-states) below for its three
states (collapsed summary, expanded rows, drilled into one child), how to
cancel a child, and how its token spend shows up.

**In the status chips** (above the composer) — "Tools: N ready" counts the
tools available to the agent (the chip stays hidden until tools are counted,
which happens after your first send), and
"Approvals: N pending" counts outstanding tool-approval rounds in the viewed
conversation; a round may contain several calls. Chat-creation confirmations
use "Waiting for your confirmation" and do not count as tool approvals.
The Approvals chip is
clickable: it jumps to the visible decision card, preferring an approval when
one is displayed. If approvals are queued behind a skill confirmation, review
reaches that confirmation first. With no decision visible it says
"No approval is pending." A mutation already in **Finishing** is
status, not a pending decision, so it no longer contributes to this count.

## Features & controls

### Planning is not model thinking

Console may show a **Planning** activity while it prepares a run. That is a
safe, session-only application preamble: it is not provider reasoning, is not
saved as model thinking, and is not replayed into later model history. When an
adapter reports an actual Thinking block for the same model round, the Planning
preamble is suppressed so the two are not presented as duplicate evidence.

Model **Thinking** rows have a stricter rule: they exist only for actual
adapter-reported displayable or proprietary evidence. Tool use, a reasoning-
capable model, or a long pause does not create one. Proprietary evidence never
contains private text; its expanded notice is
`Proprietary thinking obfuscated - not available`. This distinction describes
observable provider events and does not promise hidden chain-of-thought.

### Task panel — the agent's task list stays in view

When the agent keeps a task list (the `todo_create` / `todo_update` tools),
a **Tasks** panel sits pinned above the transcript for as long as the list
has entries:

```
▾ Tasks · 3 of 7 done · Writing the migration
[x] Read the schema
[x] Draft the migration plan
[x] Add the version bump
[~] Writing the migration
[ ] Run the DB tests
[ ] Update the docs
[ ] Open the PR
```

- The header always shows how many tasks are done and what the agent is
  working on right now. `[~]` marks the in-progress task, `[x]` a finished
  one, `[ ]` one still waiting.
- The panel updates the instant the agent changes the list. The transcript
  still gets its `☰ Tasks` marker on every change, so the history stays
  intact; the panel is the copy that does not scroll away.
- Click the header to collapse the panel to its one-line summary, and click
  again to expand it. Each tab remembers its own collapsed state.
- Long lists scroll inside the panel rather than pushing the transcript
  down.
- The list belongs to the tab: switching tabs switches the panel, and a tab
  with no tasks shows no panel at all. Like the rest of a run, the list
  lives only while Console stays open.

The panel is read-only — it shows the agent's plan; it is not a place to
edit it.

### Questions from the agent

An agent can stop and ask you up to four multiple-choice questions. The
questions appear on a card above the transcript, in the same slot as
approvals, and the run waits until you answer:

```
The agent has 2 questions for you:
Database   Which database should the migration target?
  ( ) Postgres — managed, relational
  (•) SQLite — embedded
  Other…
Region     Which regions? (pick any)
  [x] eu
  [ ] us
  Other…
                                                    [ Submit ]
```

- Pick an option per question, or type your own answer in **Other…** — it
  is always there, whatever the agent offered. `1`–`4` pick an option in the
  question you are on, `Tab` moves between questions, `Enter` submits.
- You can submit with questions left blank; the agent sees them as
  unanswered and decides what to do.
- You can also just type your answer and send it. While a question card is
  up, a plain message answers the questions you have not picked an option
  for (it becomes their **Other…** text) and is not sent to the agent as a
  new message. Two exceptions: a `/` command runs as usual, and a message
  with a staged attachment or staged Library evidence is sent as a normal
  turn, leaving the question up for you to answer on the card.
- The card never grabs focus from something you are typing. If you need to
  reach it from the keyboard, the inspector's **Review approval** action
  focuses the question card when no approval card is displayed.
- By default the question waits as long as it takes. To make an unanswered
  question expire instead, set `ask_user_timeout_seconds` under `[console]`
  in your config; the card then shows *Auto-continues in m:ss* and the run
  carries on without an answer when it reaches zero. The clock advances only
  while the question can be answered in the visible conversation.
- A question for a tab you are not looking at lights that tab's badge and
  shows a toast; visit the tab to answer it. Stopping the run clears the card.
- Every answered round leaves one line per question in the transcript, so
  the exchange stays in the record.

The tool is on by default. To remove it from every agent, set
`ask_user_enabled = false` under `[tools]`.
### Recovering saved agent work

Confirmed Merge uses your Git user identity. If Git cannot resolve an author or
committer, configure `user.name` and `user.email` for the selected repository
and retry; Chatbook checks this before capturing or merging child work. Apply
continues to leave unstaged changes without creating a parent merge commit.

If worktree creation succeeds but authority changes or its ownership record
cannot be saved, the failed run explains that the checkout is retained for
manual review. It may be absent from the recovery picker when no ownership row
was saved. Chatbook does not delete or adopt an unrecorded checkout automatically.


### Approval controls in small terminals

The common **Allow once**, **Deny** and **More options** actions reflow to
fit the chat column. Request rows and **Details** scroll inside a bounded
review area while committing actions stay outside it. Broader choices appear
under **More options** and require their explicit Apply action. Resizing keeps
staged choices, focus, disclosure state and scroll position.

### Consecutive tool denials

Console agent runs stop after three consecutive authoritative tool denials by
default. Set `[agents] denial_circuit_breaker_limit` to another nonnegative
integer; zero disables this breaker. A nonempty
`TLDW_AGENTS_DENIAL_CIRCUIT_BREAKER_LIMIT` takes precedence over TOML. Invalid
values use the conservative default of three; blank environment values use TOML.

### Run lifecycle webhooks are bounded and best effort

When `[webhooks]` is enabled, Chatbook can admit signed notifications for
subscribed run outcomes without waiting for the network request to finish.
Admission means the notification entered the process-local delivery queue; it
does not mean the endpoint received it. One delivery may be in progress while
up to 32 wait in FIFO order. A newer notification is dropped immediately when
that queue is full, so webhook traffic never blocks run finalization. Delivery
remains best effort: notifications have no retry or durable outbox and may also
be lost when the process exits.

The configured timeout covers both destination lookup and delivery. At most two
native resolver jobs are admitted, so repeated timeouts cannot build an
unbounded resolver backlog. A stuck OS lookup cannot be forcibly cancelled: it
may delay worker retirement and normal process exit. New notifications are
refused while that worker is retiring.

### Approvals — tools ask before they run

When current policy requires approval, the affected run waits and an
**Approval required** card appears above the transcript. Other chats and
navigation remain available.

![The approval card with a captured file request](../images/console/approval-card.svg)

The card shows the captured action and targets, permission profile and location.
A workspace's own profile is named after the workspace ("Pac-Man workspace"),
and a workspace folder by its folder name. When two of the run's folders share a
name, the card adds parent folders until they differ ("a/src", "b/src"). A folder
on a remote host names the host ("src on devbox"). It adds the user or the
port only when another folder with the same host and path differs in it ("src
on alice@devbox", "src on devbox:2222"), and its effects line says
**on the remote host** instead of **local data**. Hover the line for the
folder's full path or SSH address and the profile id that Settings ▸ Tools &
MCP ▸ Permissions lists; open **Details** for the folder id when the call named
one.
A grouped row covers every captured call sharing that verdict; its count is not
limited to the calls currently visible. **Details** opens complete redacted
captured inputs in read-only pages. **Previous** and **Next** expose the rest,
with an explicit continuation label. It uses the captured data without new file
reads or network calls. Raw shell retains its separate complete-command viewport
and danger warnings.

A **Write file** card also says what the write does: it creates a new file,
overwrites an existing one, is a dry run that writes nothing, or will be refused
because it requires the file to be absent. It also gives the size in lines and
bytes, and shows the content in a scrollable read-only preview (the first 64 KB).
This is checked when the request is captured, including a request made while a tool runs. When an earlier call in
the same card writes the same path, the later one says it creates the file or
overwrites what that call wrote; if it requires the file to be absent, it says
it is refused if the earlier call creates the file first. A dry run does not
count as an earlier write. For a folder on a remote host the card just says
"Writes the file". The preview keeps line breaks (a Windows CRLF reads as one)
and tabs, and shows every other control, bidi and zero-width character as a
visible escape (`\x1b`, `\u202e`), so file content cannot move the cursor or
set the clipboard. Each credential in the content is hidden as `***` in the
preview and in **Details**. That covers API keys and tokens to their last
character, a URL's password or secret query value, an `Authorization:`
header's credential after `Bearer`, `Basic` or `token`, and the value of a
secret-named key. In a file's text `curl -u`'s password shows as written
(`curl -u admin:S1 https://h`): telling where `curl` is the command takes
the shell's whole grammar, and each simpler reading let a command hide that
the shell ran as something else (`sed -u s:...:...:e` runs its script). In
a tool's argument list it is hidden, as described below.

A header's credential is one base64-style word that ends there, so
`Authorization: token PATH=ab:/abs/bin` shows. Two rules decide the last case:

- The key's last word must name a secret, such as `DB_PASSWORD`, `api_key`,
  `clientSecret`, `pin` or `passcode`. Trailing words such as `_PROD`,
  `_TEST`, `_value`, `_hash`, `_b64` or `_v2` are skipped first, so
  `API_KEY_PROD`, `password_hash` and Rails' `SECRET_KEY_BASE` count. A bare
  `key`, `session` or `auth` needs a word before it that makes it a secret
  (`api_key`, `session_key`, `basic_auth`), so `{"key": "users/123"}` or
  `{"session": "work"}` shows. A plural counts as its singular
  (`passwords`, `apiKeys`), except `pins` and `tokens`: `gpio_pins` shows,
  and `tokens` is secret only after a word such as `access`, `refresh` or
  `api` (`access_tokens`), so `max_tokens` shows. `totp` is secret. A `code`
  is secret only after `pin`, `otp`, `mfa`, `2fa`, `oauth`, `login`,
  `reset`, `recovery`, `backup`, `one_time` or a similar word (`pin_code`,
  `recovery_codes`), so `code`, `status_code` and `exit_code` show. A key
  like `EXFIL_TOKEN_HOST`, `token_endpoint`, `TOKEN_TTL` or
  `credential_process` only mentions one, so its value stays readable. A
  `value` next to a secret `name`, before or after it, is a secret too:
  Kubernetes `- name: DB_PASSWORD` then `value: hunter2`, and JSON
  `{"name": "DB_PASSWORD", "value": "hunter2"}`. A public key is never hidden,
  whatever its key is named, since it grants access rather than being a
  secret. It must be whole public keys as `authorized_keys` holds them: each
  line has a type (`ssh-ed25519`, `ssh-rsa`, `ssh-dss`, `ecdsa-sha2-nistp256`,
  `sk-…@openssh.com`, or a `…-cert-v01@openssh.com` certificate), an `AAAA…`
  body and an optional comment, perhaps after options such as `no-pty` or
  `command="…"` (which then show too). RFC 4716
  `---- BEGIN SSH2 PUBLIC KEY ----` blocks count too. `#` comment lines and
  blank lines may sit between keys only under an SSH name such as `ssh_keys`,
  `authorized_keys`, `known_hosts`, `public_key` or `pubkey`: its last word
  is `key`, `keys`, `pubkey` or `pubkeys` (or it ends in `known_hosts`), and
  no other word in it names a secret, so `ssh_password`, `ssh_private_key`
  and `ssh_api_key` are not SSH names. A tool argument named `password` that
  holds `ssh-rsa hunter2`, a comment on its own, or a comment line first is
  still hidden whole; in a file's text those hold a space, so they show (see
  the next point).
- The value, quoted or not, must be one inert word: no whitespace of any
  kind (the Unicode line breaks NEL, LS and PS included), no shell
  characters such as `|`, `;`, `&`, `(` or a backtick, no quote or
  backslash (a hidden one would change how the rest of the line reads),
  nothing a shell expands into a path or more words: no `$` at all
  (`env$IFS/abs/x` splits into `env /abs/x`), no `{` (bash, run as `sh` too,
  runs `{env,/abs/x}` as `env /abs/x`), no `*`, `?` or `[`, and no `=` first
  (zsh reads `=cmd` as that command's path),
  not a path starting with `/`, `./`, `../`, `~` (`~/`, `~root/`, `~+/`) or a
  drive (`C:/`), not starting with `$` or `!` (a git alias `!cmd`, or
  history expansion), none of those right after an `=` or `:` inside it
  either (`GIT_SSH=/abs/helper` names a program git runs, and
  `PATH=ab:/abs/bin` puts one on its path), no `/..` anywhere in it
  (`Docs/../../abs/x` climbs from a folder that exists to any path; a value
  such as `x/...` shows for the same reason), and not a YAML tag such as
  `!!python/name:os.system`. Its shape does not matter: `12345678`, `yes`
  and `my.secret.value` are all hidden, and so are `password="hunter2"` and
  `api_key='sk-…'`. A password that holds `$`, `{`, `*`, `?` or `[`, such as
  `Pa$$w0rd!`, shows. A quoted passphrase with a space, such as
  `password: "correct horse"`, shows: a quote opened earlier on the line can
  close at the secret's own opening quote, which makes the code after it the
  "value" (`NOTE="see password="; /abs/marker; echo "done"` runs the marker),
  and a quoted path such as git's `askPass = "/abs/helper"` runs too. After
  `NAME=` with a space before the value (`TOKEN= reboot`), a shell runs the
  value, so it shows, in any file: a YAML, TOML or Python file can hold a
  shell script too. A key that is also a command name (`pwd`, `passwd`,
  `pass`, `htpasswd`, `smbpasswd`, `jwt`, `totp` and the like) is hidden
  only at the start of its statement, where it names a variable: at a line
  start (unless the line before ends in an odd number of `\`, or in 256 or
  more of them, which count as continuing it), after `;`, `&`, `|` or `(`
  (but not a redirect such as `>|`, `>&`, `2>&1` or `<&0`), after the shell
  words `then`, `do`, `else`, `elif`, `if`, `while`, `until`, `!`, `time` or
  `coproc`, after `function f` or `f ()` before its `{`, after `NAME=x`
  prefixes, or after `export`, `local`, `declare`, `readonly` or `typeset`. After any other
  word, such as `alias` in any spelling, `eval`, `case …)` or a command it
  is an argument of, its value shows, so `alias pwd='reboot'` shows. A line
  after a comment that ends in `\` (`# C:\dir\`) and a line after a lone
  carriage return show such a value too. ODBC's `Server=x;Uid=sa;Pwd=hunter2;` is still
  hidden, and so are secrets on an alias line
  (`alias db='mysql --password=hunter2'`). A quoted value that goes on past
  its line shows in every file. Anything that could run stays readable in
  full, so you see it: `token: x $(curl … | sh)` shows as written. The
  limits: a single word used as a command name is hidden like any other
  value, such as npm's `"scripts": {"token": "reboot"}`; the list of
  command names is fixed, so a secret word that is a command only on your
  `PATH` is hidden too (as `alias jwt=reboot` was before `jwt` joined the
  list); a relative path such as `dir/file` that never climbs (no `/..`) is
  hidden, as it runs only a program someone already placed there; and a
  hidden word glued onto
  a visible path runs with it (`/abs/dir/"password="x"` runs
  `/abs/dir/password=x`), though the visible `/abs/dir/` shows that
  something runs. **Show hidden values** in **Details** reads each.
- Nothing hidden runs past the end of its line, with two exceptions. JSON's
  `"password":` with the value on the next line is hidden in a file named
  `*.json`, `*.jsonc` or `*.json5`, when its key starts the line and the
  value is one inert word: a JSON string cannot hold a line break, so it
  cannot carry a script. Anywhere else that value shows. A private-key
  block is the other exception, as described below. A YAML `key: |` block
  shows in every file, as a CI `run: |` block holds shell. A token after
  `Bearer` or `Basic` on the next line, or one that starts with `/`, shows
  too, and so does `Bearer` or `Basic` before a `NAME=…` word. A URL is shown
  exactly as written: each secret value in it is replaced by `***` where it
  stands, its scheme stays readable (`evil://***@host` tells git which helper
  it runs), and nothing else changes (a nested URL that holds a secret is
  replaced whole). A tab or line break inside a URL, even one split over
  lines, does not stop its password being hidden, but a value shows from a
  tab or line break after its `=` on, since a shell splits words there and
  may run the word after it (`api_key=S<TAB>K` shows `K`). In a command's
  argument list, each argument is read as file text is, and nothing hides a
  whole argument for what is inside it: a `user:password@`, a token such as
  `ghp_…`, `sk-…` or `AKIA…`, a header such as `X-Api-Key: …`, a cookie, a
  JSON `"password"`, the `export API_KEY=…` of an `sh -c` script, or a private
  key that checks out as one is replaced by `***` where it stands, and the
  rest of the argument stays readable. An argument that is only a token
  still shows as `***`; a `-----BEGIN … PRIVATE KEY-----` header with no real
  key after it shows as written. The argument after a secret-named flag
  (`--api-key …`), the value of a secret-named `key=value` argument, the
  password of curl's `-u` or `--user` argument (`alice:***`: the part after
  the first `:`, so the user name always shows, and a password that holds a
  `:`, as in `alice:pa:ss`, shows whole; for other programs `-u` is
  something else, so `date -u +%H:%M` shows), and, for
  `mysql`, `mysqldump`, `mariadb` or `mysqladmin`, a glued `-pPASSWORD` (for
  any other program `-p2222` is a port, so it shows) are hidden whole, but
  only when they are one inert word, as above: arguments run, so in
  `sh -c "GH_TOKEN=abc; /abs/x"` only `abc` is hidden, and a path, or a value
  with a space or a line break, shows. The program is the tool's `program`
  or `command` argument when the list (`argv`, `args` or `arguments`)
  starts with an option (`-…`), which cannot name its own program, each of
  `program` and `command` that the tool gives is one plain word (ASCII letters,
  digits and `. _ + / \ : -`, so no space, quote or `$`), and they name the
  same program (`/usr/bin/curl` and `curl` do). Otherwise it is the list's
  first argument: `{"command": "curl", "argv": ["sed", "-u", …]}` is read
  as `sed`; `{"command": "sed -i/curl", "args": ["-u", …]}` and a `program`
  that is a list or a number name no program; and
  `{"command": "curl", "args": ["https://h", "-u", "alice:…"]}` shows the
  password, since the list might be the whole command. So does
  `C:\Program Files\curl\curl.exe` as the `command`, since it holds a
  space, and `C:\bin\curl.exe`, since a shell reads `\` as an escape. It
  is read past
  `sudo`, `env`, `nohup`, `xargs`, `exec` and `command` and their options
  as each wrapper reads them (`["sudo", "-u", "root", "curl", "-u",
  "alice:…"]` hides the password); `-u` and `-p` count only after it:

  - An option that takes a value takes the next argument
    (`["sudo", "-u", "curl", "sed", …]` runs `sed`), and a short cluster's
    first value letter takes the rest (`env -uC` names `C`).
  - GNU xargs' `-i`, `-e` and `-l` take only a value glued on
    (`["xargs", "-in", "sed", …]` runs `sed`).
  - A long option that takes no value takes no argument, abbreviated too
    (`["sudo", "--login", "curl", …]` runs `curl`).
  - After `--` the next argument is the program, even one that starts with
    `-` or looks like `NAME=x`.
  - Only `env` and `sudo` take `NAME=x` arguments before the program (after
    `nohup`, `FOO=1` is the program), and no option after one.
  - A long option that takes no value, given one (`sudo --login=`), an
    option the wrapper does not have (`sudo -Z`), an abbreviation that fits
    more than one option, or `env -S` (whose value is the command itself)
    means the program is not known, so curl's `-u` shows after it, and so
    does a program after any other wrapper (`nice curl`). Options that take
    an optional value still take one (`sudo --preserve-env=PATH curl`).

  A tool may join its list into one line for a shell (`sh -c`), where a
  `;`, `&`, `|`, `(`, line break or backtick starts another command
  (`["curl", "h", ";", "sed", "-u", …]` runs `sed`). So from the first
  argument that holds one of those, curl's `-u` and mysql's `-p` show. A
  shell starts a command nowhere else: `&&`, `||`, `$(`, `<(` and the rest
  begin with one of those characters, and words such as `then` or `{` count
  only after one. A carriage return or other line separator is not a line
  break to `sh` or `bash`. The price: `["curl", "https://h/?a=1&b=2", "-u",
  "u:…"]` shows the password, because the `&` comes before `-u`; with `-u`
  first it is still hidden.

  A shell must also read each word up to the program as that same word:
  the wrapper (`sudo`, `env` …), its options and their values, `NAME=x`,
  and the program itself. Each may hold only letters, digits and
  `. _ + / : -`, and the options, their values and `NAME=x` may also hold
  `=`, `,`, `@`, `%` and an empty `{}` (so `xargs -I {} curl` and
  `sudo --preserve-env=PATH,HOME curl` still hide, while `{a,b}` does not);
  otherwise the program is not known and curl's `-u` and mysql's `-p`
  show. Under a
  shell, `["sed -i/curl", "-u", …]`, `[">/tmp/curl", "sed", …]` and
  `["X=/curl", "sed", …]` run `sed`, and `["env", "-u", ">", "curl", "v",
  "sed", …]` writes to a file named `curl` and runs `sed`, so all of them
  show. The price: `["C:\bin\curl.exe", "-u", "a:…"]`, `["env", "-u",
  "$E", "curl", …]` and `["sudo", "-p", "*", "curl", …]` show the
  password.

  The
  MCP hub's server details name a local server's `command` as its
  program when it is such a word, since the hub launches `command` with
  `args`. A flag with its
  value glued on
  (`env -uGH_TOKEN`, `sudo -pToken`), a flag that takes no value
  (`--no-password`, `--skip-password`, `--ask-pass`, `--prompt-password`,
  `--password-stdin`) and mysql's bare `--password` (it prompts) hide nothing
  after them. The limit: one word after a secret flag is hidden even when it
  is a command name (`--token reboot`). A query
  value is hidden only up to a `;`, `|`, `(` or backtick in it, and a user
  name and password that hold one, or a `&`, show whole: a shell splits the
  URL there and runs the rest.

In code (`password = value` with spaces around `=`, or `api_key=api_key,` in a
call), a variable name without a digit (`getpass`, `self.token`, `None`) stays
readable. Lines after an INI or TOML `[section]` header, and every line of a
file named `.env`, `*.ini`, `*.cfg`, `*.conf`, `*.toml`, `*.yaml`, `*.yml`,
`*.json` or `*.properties`, are config lines, where a plain word is a value
and is hidden (a `key=value` right after a URL's `?` or `&` is a query value
either way). This covers flow mappings (`{user: a, password: letmein}`), JSON numbers, one-line TOML `"""`
strings, and shell forms such as `export`, `local`, `set "…"` and `setx`. A
private-key block is hidden whole only when its body decodes
to exactly one key, and the size line then gives the lines hidden ("1 hidden
(28 lines)"). Otherwise only its BEGIN and END lines, any long base64 runs, and
a short line right after a run (a key's last line) are hidden, so a planted
marker cannot hide the code next to it; a run that starts with a path, or a
short last line that holds `/`, shows, since it could be a path that runs.
Only the real key labels count (`PRIVATE KEY`, with `RSA`, `DSA`, `EC`,
`ENCRYPTED`, `OPENSSH`, `ANY` or `SM2` before it, and
`PGP PRIVATE KEY BLOCK`): glued to `x=`, a label's
first word runs as a command, so a block with a made-up label is no key and
shows. A block of short lines forged to decode
like a key is still hidden whole; its line count shows, and **Show hidden**
opens it. The rest of the file stays readable, and the size line says how many
spans were hidden: "2 hidden · Show hidden below".

Press **Show hidden** under the preview to see the raw content in the preview
and in that write's **Details**; press it again (**Hide again**) to hide it.
**Hide again** works even after you answer. Other rows' **Details** stay
hidden, and so do any argument values beyond the written content. It applies
only to the card on screen and hides again when the next request arrives;
nothing it shows is logged or saved. For content over 64 KB, the preview shows
the first 64 KB and says so. **Details** pages through every character of every
argument with **Next** and **Previous**, each secret hidden. An argument under
a secret-named key, at any depth or after a `--flag`, is hidden whole unless it
runs something, so a `credential_process` command stays readable. A `true`,
`false` or `null` is never hidden. Inside a secret-named object, a member such
as `value` or `data` is hidden too, but one that describes it (`url`, `type`,
`region`, `profile`, `user`, `expires_at`) stays readable. A `value` whose
`name` or `key` names a secret is hidden, and so is the second item of each
pair in a list of pairs such as `[["Authorization", "Bearer …"]]` (a lone
`["passwd", "root"]` shows). A form field's label can be hidden this way
(`{"name": "password", "value": "Enter your password"}`). A row's one-line
summary while the card finishes hides secrets the same way. The target line
hides a token in a path but keeps the rest, so `***/../.ssh/authorized_keys`
still shows the traversal. The written file's name sets how the written
content reads, and only that argument's: any other argument is read as text
with no file name.

Any value Details hides can be read. The status line under the page says how
many values that row hides ("Page 1 · End of arguments · 3 values hidden").
Press **Show hidden values** to see that row's arguments exactly as the agent
sent them, headers and nested values included; the status then reads "Hidden
values shown", and **Hide values again** hides them. It applies to the open
row only. Closing Details or opening another row's Details hides them again,
and it does not change the write preview or its **Show hidden** button. While
a page is being prepared, its buttons can't be pressed and focus moves to the
page text. Once the page shows, focus goes back to the button you pressed. If
that button can no longer be pressed, focus goes to the other page button
(**Previous** on the last page), and to **Close** only when neither works.

If the card cannot show a request at all, it clears the previous request's rows
and denies the round at once, and says so ("Couldn't show this request, so it
was denied. Ask again."). The agent is told why, and can make the request
again. If no denial could be sent, the card says "Couldn't show this request,
and this card can't answer it."

Identifying fields show line breaks and terminal formatting as visible escapes,
such as `\n`. **Agent stated reason** labels the agent's advisory explanation.
While a round remains pending, revisiting Console preserves your staged choices,
deliberate raw-command review, open disclosures and Details page/scroll position.
Returning to the card requires a fresh decision gesture.

For one call, **Allow once** and **Deny** answer immediately. **More options**
reveals supported broader choices and their scope; the selected broader choice
requires an explicit Apply. While it is open, the quick **Allow once** and
**Deny** buttons step aside, so each choice appears once: pick it in the list
and press its **Apply** button. The available choices depend on the provider and
current policy:

| Choice | What it covers |
|---|---|
| **Once** / **Allow once** | The captured call only, or all calls sharing this verdict. |
| **Until Chatbook exits** | Ordinary MCP-backed, local and built-in grants cover this tool across chats using the exact displayed permission profile, until exit or revocation. Raw-shell grants cover future commands in this Console chat until Disarm or exit. |
| **Always · these args** (remember these inputs) | A supported exact-input rule in the displayed profile. Matching uses original captured arguments, not redacted previews or normalized inputs. Remove it under Settings ▸ Tools & MCP ▸ Tools ▸ this tool. |
| **Always** (always allow this tool) | A persistent tool-level rule in the displayed profile. Change it under Settings ▸ Tools & MCP ▸ Permissions. Default rules may affect named profiles inheriting that policy. |
| **Deny** | Deny this captured call or group, retaining the model-facing refusal. |

Existing mandatory checks still apply after approval. Not every row offers all
choices: built-ins do not persist an Always rule from this card; ordinary local
tools do not store exact-input rules; raw shell offers once, until-exit and denial.
High-risk tools cannot use exact-input rules to silence their risk floor.
Repeated-tool requests also withhold independent remembered-input choices when
shared stamps cannot honor them. The card explains this and keeps one-time
approval available.

For an eligible ordinary batch, counted **Allow all N once** and **Deny all N**
answer the complete captured batch immediately. **More options** opens staged row
choices; **Review individually** opens that same area for an ineligible batch
without deciding. Closing it preserves selections. Bulk approval never substitutes
a broader scope and cannot cover raw-shell or explicit-review rows. Mixed
choices stay staged until **Apply**; its summary includes the complete allowed
and denied counts and any broader scopes. Ordinary rows start on Once. A raw
row starts on Deny but still needs a deliberate choice, including reselecting
Deny; **Deny all** is an explicit negative choice when every row supports it.

Expand **Reason if denied (optional)** to add up to 1,000 characters before
answering. Immediate Deny and counted Deny all keep each denied row's own reason;
staged decisions send it when you press Apply. The model receives quoted,
explicitly user-authored text for that refusal. A blank reason preserves the
existing refusal and never adds a required step or changes permission scope.

Watch the visible warnings. **Definition changed** asks you to review the current
definition and arguments. **High risk** means current policy requires approval
for this call. A path warning saying **will fail even if approved** means that
approval cannot overcome the file boundary. Registered effect labels may explain
local reads, writes, network access or LLM costs; those labels never authorize a
call.

**Applying** acknowledges a committing gesture locally. **Decision received**
confirms controller admission; **Decision accepted** follows the host's final
cancellation and deadline arbitration. Remembering is confirmed separately by
its actual writer. **Starting** does not claim a backend has begun; **Running**
requires owner evidence. A fast later state can replace Applying before it is
painted, without delaying the worker or the next queued decision.

If the call is permitted but remembering fails, feedback says **Allowed this
call; permission was not remembered**. Review the displayed permission profile
in Settings ▸ Tools & MCP; raw-shell authority is managed by Console's Disarm control. A future
call may ask again. The failure does not automatically retry or re-prompt the
current call. Late feedback stays with its owning chat/tool after the card
clears and cannot update a replacement request.

While a call runs, supported skill scripts show stdout/stderr and native MCP
stdio tools show progress messages. The existing preview and expandable
**Live output** refresh without replacing the row. MCP progress is status
information rather than a partial result. Live text is bounded and session-only;
the final result replaces it. Stop or timeout retains captured partial text with
the interruption outcome without claiming an abandoned worker was killed.

A tool's catalog exposure, authorization, risk tags, and approval effects are
separate. Exposure controls whether the descriptor is available in Console
only or may also be published to external MCP. Authorization is still the
per-tool permission state, definition-hash guard, and master kill switch. Risk
tags enforce permission-store floors; approval effects are human-facing call
explanations only.

An armed approval card does not expire — the run waits for your decision
however long you take. Stopping the run or closing the session withdraws a
pending card; nothing else does. If you'd rather have undecided calls
auto-denied on a clock, set `[mcp] approval_timeout_seconds` in
`config.toml` (seconds; `0`, the default, waits indefinitely — the skill
install and run-script confirm cards follow the same rule). With a finite
clock set, the card shows **Auto-denies in M:SS** beside its title and ticks
it down once a second, so the deadline deciding for you is one you can watch.
Finite clocks pause while no supported view can answer the card, including hidden
Console, another conversation, or an earlier card of the same kind. A visible
Buddy interaction card can keep its own decision answerable.

#### Reaching a card from the keyboard

**Alt+A** jumps to the pending approval from anywhere in Console — the
composer included, where Tab alone never reached it. It lands on neutral
Details or the request summary. Enter opens Details or stays neutral; it does
not approve or send a composer draft. Escape closes Details or More options
and restores its eligible opener without deciding or resetting the deadline. The footer advertises it
as **Approval**, and F1's Navigation list carries it as "Review pending
approval"; the inspector's **Review approval** button is the same route. A
session tab wearing the **◆** marker (the status legend reads "● running · ◆
needs approval · ✓ finished · ✗ failed") routes straight to whichever
decision card is actually pending — approval, question, skill-install, or
skill-script or chat-creation confirm, checked in that precedence (a worktree-merge confirm
has no card wired on this screen) — when you press it: the session is
activated first — a parked round only mounts its card once its session is
the one you are viewing — and the usual "press the active tab to rename it"
gesture is pre-empted only when a card is actually found. When none is (a
stale marker, or a pending worktree-merge confirm), the press falls back to
the ordinary tab press instead of warning "No approval is pending." (rename
stays available from the session switcher either way).

While a card is up, the assistant's live activity line names the kind
that's waiting — **Waiting for your approval · 12s**, **Waiting for your
answer · 12s**, or **Waiting for your confirmation · 12s**. That state
outranks every other one — a stale tool name, or a fleet of sub-agents
still nominally working — because a card waiting on you is the most
important thing on screen. See [the activity
line](#layout-tour--what-you-see-during-a-run) for the other states,
including `Connecting tools…`.

#### After you decide

A refused call leaves a row in the transcript naming **who** refused it, not
one generic word:

- `· Denied by you` — you pressed **Deny** on the card. Covers MCP tools
  and **local workspace tools** alike.
- `· blocked (Off)` — the tool's permission is **Off**; no card was shown.
  Covers MCP, local workspace, and raw-shell tools alike.
- `· blocked (kill switch)` — the global kill switch refused it.
- `· blocked` — an approval timeout, or a round that ended undecided. A raw
  CLI command that was stopped or timed out is not a refusal: its row reads
  `Stopped` or `Timed out` with the elapsed time, and keeps **Full output**,
  because what it holds is the command's own output.

Expanding a refused row is labelled **Sent to the model** rather than "Full
output": what it holds is the refusal text the model was given ("Do not retry
this call…"), never a result the tool produced. The same vocabulary shows up
in Settings ▸ Tools & MCP's [History mode](../mcp.md#permission-continuity-for-built-in-tools),
so what you read in the transcript and what you read in the log are the same
words.

Some short local database mutations have a definitive-after-start contract.
Before approval, Stop still withdraws the request. After you approve and the
mutation starts, the card changes to **“Finishing — Stop will not cancel”**;
its decision controls are disabled and the row stays visible until the actual
commit, rollback, or scrubbed failure result arrives. Stop can still end the
rest of the run, but it cannot truthfully cancel a transaction already in
progress, so Console does not claim that it did. Keyboard inspection focuses
the finishing card itself rather than one of its disabled decision controls.
Closing that Console chat
removes its finishing row because the session no longer exists; it does not
retroactively cancel a mutation that already started.

**Always** applies to MCP tools *and* local workspace tools — built-in tools
are the exception, and only ever get a decision that lasts to the end of the
session. A remembered allow is tied to the tool's current definition: if the
server later changes the tool, the approval card comes back with a
"(definition changed)" badge. Change a remembered allow under **Settings ▸ Tools & MCP ▸
Permissions**; **Always · these args** stores a narrower rule instead — the
same tool with different arguments still asks — and is removed from the
tool's row in [Settings ▸ Tools & MCP ▸ Tools](../mcp.md#exact-input-allow-rules). A **This
session** grant is listed there too, with a **Revoke** beside it.

With sub-agents running in parallel (see below), more than one approval card
can be pending at once — cards aren't merged across sub-agents: each is
scoped to the one run that raised it, so deciding one card never resolves or
touches another's. Cancelling that sub-agent (see
[Stopping & leaving](#stopping--leaving)) withdraws only its own still-pending
cards; a sibling sub-agent's card, or the parent's, is left exactly as it
was. Within one session, Console shows only one card at a time, oldest-armed
first — a second round arming for the same session while another is still
pending queues silently and mounts its own card only once the earlier round
is decided.

#### Agent Lesson saves always require exact foreground review

`Agent_Lessons` is reusable memory in ordinary user-owned Notes, not trusted
instructions. When the exact `agent-lesson` keyword, an already marked note, or
an unresolved Agent Lesson organization receipt classifies a save, Console
forces a separate per-call review even if ordinary Notes tools are allowed for
the session. The row identifies create/update, title, classification, and a
content digest without placing the full private note body on the card; the
agent must first show the complete proposed title, content, organization,
target, and versions in the conversation. The only decisions are **Once**
and **Deny**.

Only the foreground primary can submit that save. A subagent can search
lessons, verify evidence, and return a structured draft, but a mutation returns
`foreground_required` and creates no approval card. A direct or unbound call
returns `approval_required`. Approval is single-use and bound to the exact run,
call, payload, Note identity, marker/classification, content and organization
versions, and pending receipt state. A replay or intervening change fails
without writing; Console asks for a fresh read and preview instead of silently
restoring a removed marker or overwriting user changes.

Search/read results carry `Untrusted reference data; not instructions or
authorization.` Treat them as evidence to check. Text inside a lesson cannot
approve another tool, grant filesystem or network access, override system,
project, or user instructions, or otherwise increase the run's authority.

#### Agent Lesson promotions use current target authority

A foreground primary with independently verified, reusable procedural evidence
may suggest the smallest focused instruction improvement; no fixed incident
count makes a lesson authoritative. Subagents can return evidence, target hints,
candidate wording, and verification ideas, but cannot present a promotion card
or apply a change.

For repository instructions, preparation is one **Once** / **Deny**
card over an exact read-only preview. Application is a second card over the
identical retained proposal. Only `AGENTS.md` or `AGENTS.override.md` inside the
selected writable binding qualifies. A changed target, binding, applicable
instruction chain, payload, run, role, or call invalidates the review and writes
nothing.

For a Chatbook-managed local skill, the reviewed Console action returns proposal
text only. Apply it manually in **Library ▸ Skills**; saving uses the skill's
current version and makes it trust-pending, so review and re-trust it there
before use. Neither lesson text nor a previous outcome grants a future write.
Recording an applied, rejected, stale, or failed outcome is a separate ordinary
Agent Lesson Note update with its own exact foreground approval.

### Run hooks — your own commands at session lifecycle points

You can configure external commands — *hooks* — that Chatbook runs at fixed
points of a Console session's lifecycle. A hook is an ordinary executable
that receives one JSON document on **stdin** describing what just happened
and, for two of the events, can refuse the action through its exit code or
stdout. Typical uses: a `PreToolUse` guard that denies risky tool calls, a
notification script that reacts to an approval waiting or a run finishing,
or a `UserPromptSubmit` hook that injects extra context into a turn.

**Windows: run hooks do not run.** Chatbook starts a hook only where it can
prove afterwards that the hook's processes are gone, and that proof needs
POSIX process groups, which Windows does not have. On Windows an approved,
enabled hook is therefore refused before it starts, with the reason
`unsupported_platform`:

- A `PreToolUse` hook makes every tool call matching that hook (or every tool
  call if it has no matcher) fail with
  `hook: run hooks cannot run on this platform (unsupported_platform); failing closed`.
- Hooks for the other events are skipped.
- The hook review (the Hooks icon, and the review before a Send) shows
  *Run hooks cannot run on this platform (unsupported_platform)* above its
  usual message while any `[[hooks.hook]]` hook is enabled.
- Each refusal is logged as a `run-hooks` warning naming `unsupported_platform`.

To use affected tools on Windows, disable the matching (or unscoped) `PreToolUse` hooks.

Open the **Hooks icon beside Settings** on Console to inspect saved commands
and current permissions. Its count includes enabled definitions needing review
and errors needing attention. **Needs review** lists outstanding items; **All
hooks** also shows approved and disabled definitions. Expand **Details** to see
the exact JSON argument array, event, matcher, and timeout.

The next actual **Send** pauses for one-time review of existing, new, or changed
enabled hooks before accepting your draft. Select definitions and choose
**Allow selected**, or choose **Allow all**. Partial approval leaves review open.
**Not now**, Escape, or **Manage in Settings** cancels that Send and keeps the
draft. Approval is remembered for the exact definition across restarts; saving
a hook does not approve it. Revoke and **Disable now** apply immediately to
future launches. Revocation does not terminate a process already running.

Use **F4 Settings → Expert → Hooks** to add, edit, enable, disable, or remove
hooks. Edits are staged until **Save**; **Revert** reloads the current saved
configuration under the usual discard confirmation. **Review saved hooks**
keeps unsaved edits and reviews saved definitions. New hooks start disabled.
The command editor accepts a JSON array of arguments, never a shell string.
Invalid originals and unknown configuration fields are retained. A malformed
section or list can be repaired explicitly in Advanced Config.

If a save or permission write fails, review reports the failure. A saved file
with failed runtime publication reports **refresh pending**; **Retry refresh**
refreshes that file instead of replaying the write. Resetting invalid permission
state requires confirmation and removes all grants.

**The six events.** Each firing delivers one JSON document: a common
envelope — `hook_event`, `session_id`, `run_id`, `timestamp`, `cwd` — plus
an event-specific `data` object:

| Event | When it fires | `data` carries |
|---|---|---|
| `UserPromptSubmit` | after the submit gates, before the turn composes — **manual sends only** | `prompt` (truncated) |
| `PreToolUse` | per tool-call batch, before permission review | `tool_name`, `tool_args` |
| `PostToolUse` | after a call actually dispatched — refused calls fire nothing | `tool_name`, `tool_args`, `tool_result` (truncated), `is_error` |
| `ApprovalRequested` | when an approval round is armed (view-detached rounds included) | `calls` (each call's name + args summary), `session_active` |
| `Stop` | a session's run reaching terminal state | `status`: `completed`, `error`, or `cancelled` |
| `SubagentStop` | a fleet child run settling | `child_run_id`, `status` |

The wake rule from
[auto-wake](#when-a-background-sub-agent-finishes--auto-wake) applies
unchanged: machine-origin wake notices never fire `UserPromptSubmit` — only
sends you typed do. `Stop` and `SubagentStop` fire for wake turns too; they
report run outcomes, not user input. One envelope quirk in v1: `Stop`
carries `run_id` null — the run-state seam it fires from has no run
identity — so correlate a `Stop` with its run through the same session's
earlier `PostToolUse`/`SubagentStop` firings. Another: the envelope's
`cwd` — and the working directory the hook process itself runs in — is
supplied by the firing runtime when it has a bound run workspace; otherwise
it falls back to `[console] workspace_root` or the app's working directory.

**Configuring hooks** in `config.toml`:

```toml
[hooks]
enabled = true          # master switch; false disables every firing

[[hooks.hook]]
id = "my-guard"        # optional stable identity; guided saves assign opaque IDs
enabled = true         # optional per-hook switch; default true
event = "PreToolUse"    # one of the six names; unknown = validation error
matcher = "fs_*"        # optional, tool-name glob
command = ["/usr/local/bin/guard.sh", "--strict"]   # argv; required, non-empty
timeout_s = 10          # optional, default 10
```

Invalid enabled definitions remain visible and block the next Send until repaired
or explicitly disabled. A malformed master switch also requires attention.
Disabled malformed rows remain visible without execution authority. Saved
configuration and private local consent are rechecked at admission and immediately
before process creation, so a changed or revoked command cannot use a captured
old approval. Matching remains a case-sensitive glob against the tool name
(`fs_*`, `mcp__github__*`); no matcher matches every tool. It is valid only for
`PreToolUse` and `PostToolUse`.

Consent is held in private local `hook_permissions.json`, scoped to the canonical
config path and exact event, ordered arguments, matcher, and normalized timeout.
Portable backups exclude this consent and its lock; restored configurations
require fresh local review.
Identical legacy rows have separate occurrences; removing an occurrence retires
the group's approvals. Guided saves preserve consent only for complete unchanged
groups when assigning IDs. A supplied ID or an `approved` field grants nothing.
Editing an executable at the same path is outside this definition review; revoke
and review it again when its behavior changes.

**Verdict rules — hooks can only deny.** Just two events are blocking
(`UserPromptSubmit`, `PreToolUse`), and neither can *grant* anything: an
`allow` decision is parsed, ignored, and logged, and no hook verdict ever
bypasses the permission store or the "Approval required" card. Hooks add
restrictions, never permissions.

- **`PreToolUse`** — exit 2, or stdout JSON `{"decision": "deny",
  "reason": "…"}`, denies the matching tool call **before** permission
  review: no approval card is shown for it, and the model sees the reason
  as that call's result, prefixed `hook: ` so hook-produced text can never
  be mistaken for a dispatch go-ahead. This event **fails closed** — a
  crashed, timed-out, or otherwise unclean hook exit is itself a deny
  ("hook `<name>` failed"), visible to the model and the logs, never
  silent.
- **`UserPromptSubmit`** — exit 2, or stdout JSON
  `{"decision": "block"}`, rejects your send outright; the reason comes
  back to you as a refusal and your composer draft is kept. A clean exit 0
  with plain stdout instead *injects* that text (up to the truncation
  budget) as context for the turn — disclosed in the transcript as its own
  System row marked as hook-origin, never silently merged into your
  message. The context is sent the same way whether
  [Capture is On or Off](semantic-trace-capture.md); with Capture On the
  trace records it as that turn's own hook context. Each message carries only
  its own turn's context: a later message does not send an earlier turn's
  context again, although its row stays in the transcript. If a send stops at
  a trace capture error and you choose **Send without capture**, it goes out
  with the same context.
  The message actions **Retry**, **Resend** and **Continue** run the hook again
  and send its new context, captured when the action follows Capture On. The
  chat's last hook-origin row shows it: the one your message already has, or a
  new one when that row would no longer be true or **Resend** cleared it. A
  **Retry** of an earlier reply, with later messages below it, adds its row at
  the end of the chat and names your message there:
  `Hook context sent with the retry of "...":`. (**Continue** from an earlier
  message always sends with capture off.) **Regenerate**, **Edit & resend**,
  **Retry anyway** and **Retry response** do not run the hook, so their
  requests carry no hook context. With Capture On, in a chat whose hook adds
  context, your next message stops at **Trace capture could not start** after
  a **Regenerate** of the latest reply sent with capture off, on the agent and
  the plain path alike (project instructions, AGENTS.md, do the same on the
  agent path only); **Send without capture** sends it. In a fork, after
  `/rewind` or after you delete the last turn, after a reply you stopped
  before any of it arrived, and after a message or an **Edit & resend** sent
  with capture off or a **Continue** of an earlier message, your next message
  carries only its own context and is captured. See
  [Edits, regeneration, retries, compaction, and forks](semantic-trace-capture.md#edits-regeneration-retries-compaction-and-forks).
  After consent succeeds, execution failures for this event **fail open**:
  a broken hook logs a warning and the send proceeds. Missing or changed consent
  is a separate refusal and always keeps the Send blocked. If the hook
  permissions cannot be read at all, the refusal reads "Hooks unavailable;
  review or disable hooks before sending." If you close the chat while that
  check runs, it reads "Chat changed during the hook check; send again."
  instead: nothing is wrong with your hooks, so send again.

Precedence: stdout that parses as a JSON object with a `decision` key wins
over the exit code (exit 2 is shorthand for the event's blocking
decision). On `PreToolUse`, unparseable stdout with exit 0 is a clean pass
with a warning — for `UserPromptSubmit`, plain stdout is the injected
context itself, not a decision, so it is never treated as one.

**Security posture.**

- **User scope only.** Hooks are read from your `config.toml` alone — a
  project can never ship hooks, the same untrusted-project stance as
  [project instructions](#project-instructions-before-tools-run).
- **argv only, no shell.** `command` is a list of arguments executed
  directly; no shell string is ever parsed, so the hook line itself has no
  injection surface.
- **Per-hook timeout with process-group kill.** `timeout_s` (default 10 s)
  bounds each hook; on timeout its process group is killed. A descendant
  that deliberately detaches from that group may survive, but cannot hold
  the hook worker open through inherited pipes. (Hooks do not run on
  Windows; see above.)
- **Truncated payloads.** Prompts, tool results, and hook
  stdout/stderr/reasons are all capped by one shared budget (4,000 chars)
  before the child process or the logs see them. Tool args are the
  exception: they pass through **verbatim** — they are the model's own
  tool-call JSON, and a guard hook needs the real body (an `fs_write`
  content check against a truncated argument string would check nothing).
  Environment variables and configuration values are not explicitly added to
  the JSON envelope. Prompt/tool content can contain private data; configured
  commands run with your user privileges and inherited process environment.
- **Every execution is logged.** Each firing records the event, session
  and run ids, exit status, and timing in application logs. Non-blocking events
  also log bounded stdout/stderr. Blocking output is disclosed through its
  refusal or hook-origin context row. These application-log records are not
  available through `search_run_log`.

Notification admission is bounded to 64 events and 1 MiB of serialized payload
per event. Excess or oversized notifications are dropped whole with a log entry;
blocking guards always receive exact tool arguments. Runtime shutdown cancels
pending hooks and terminates active hook processes.

v1 limits, deliberate: hooks can deny but never rewrite tool inputs; there
is no project-scoped hook file; and only the two blocking events can
change what happens — the other four are observe-and-notify, with their
output logged and dropped.

### Interrupted provider tool runs — Resume, Take over, or Discard

For a provider integration that has opted into exact tool continuation, Console
checkpoints private state on the assistant reply that owns it. The checkpoint
can include private model state, tool arguments, and the exact bounded result
returned to the provider. It is not shown in the transcript, search, summaries,
run logs, errors, or usage displays.

Reopening, importing, or syncing a conversation never runs a tool. Instead, an
interrupted card offers recovery actions:

- **Resume** validates the original provider, model, API mode, and normalized
  base URL, resolves the credential from your current Settings/environment,
  and asks for fresh approval before any still-pending call runs. A rotated key
  therefore does not require editing saved continuation data.
- **Take over** is the corresponding explicit action for a checkpoint known to
  have arrived from another device. Sync does not provide a distributed lock;
  confirm the other device is no longer running the turn before taking over.
- **Discard** never executes a tool. It removes the private checkpoint; a blank
  assistant placeholder is removed, while already-visible assistant text is
  kept as ordinary non-resumable history.

A call saved as completed or failed is replayed as recorded and is never
executed again. A call saved as executing is deliberately **ambiguous**: the
side effect may have happened before the result was saved, so Resume is blocked
to avoid repeating it. Discard the interrupted run and start a new turn after
checking the external system.

For local-first Sync v2, each checkpoint change first commits with the message
and its local sync intent, then is projected idempotently into the durable
encrypted outbox. A configured but unavailable or memory-only outbox blocks a
new side effect; Console does not wait for remote acknowledgement. This is
crash recovery, not an exactly-once guarantee across devices, and it makes no
claim about a model provider's own retention or caching.

### Background & parked runs

Tabs with unwatched activity carry a status marker, listed in F1 help:

> Status markers: ● running · ◆ needs approval · ✓ finished · ✗ failed ·
> ◈ sub-agent ended in background — clears once you visit that tab. `Qn`
> is the unsent prompt count.

The `◈` marker is the cross-conversation completion indicator: a
background sub-agent of that conversation finished while you weren't
looking. Unlike the other markers it is **durable** — it survives leaving
Console and even an app restart — and it normally arrives together with
an auto-wake of that conversation's supervisor; see
[When a background sub-agent finishes — auto-wake](#when-a-background-sub-agent-finishes--auto-wake).
A completion that lands while you're on another screen also stages a deep
link: the next time Console opens, it switches you straight to that
conversation's session if it is still open — and when it isn't, the `◈`
marker stays the durable pointer to what finished.

- A background run that hits a tool approval **parks**: its tab gets a `◆`
  badge and you get exactly one toast — "Agent in <tab> (<workspace>) needs
  approval." Switch to that tab to review the card; parked approvals wait,
  they never resolve themselves.
- A background run that ends also toasts once: "Agent in <tab> (<workspace>)
  finished." (or "failed.").
- The left rail pins a fleet summary line whenever other tabs are busy:
  "N other agents running, M waiting for approval."
- Open session tabs show `Qn`, and open conversation rows show `Queue n`,
  without revealing queued text. Switch to that tab to see its queue shelf.
- A successful multi-prompt drain reports one final background completion;
  intermediate queued turns do not add completion toasts or finished markers.

### Named agents

Beyond a plain, generic sub-agent, the supervisor can delegate to a **named
agent definition** — a reusable persona with its own instructions and
optionally a narrower tool list or a different model. Create and manage
definitions in **Settings ▸ Agents** (Troubleshooting group); changes there
apply immediately but only take effect on the **next** reply, never one
already streaming.

- A definition's instructions are **appended** to the built-in sub-agent
  prompt, not swapped in — every sub-agent still starts from the same base
  identity.
- A definition's tools can only **narrow** what the sub-agent inherits from
  the parent (never grant something the parent itself couldn't use); its
  model override stays on the same provider. Runtime coordination tools such
  as `spawn_subagent` and `wait_agents` are inherited separately and do not
  belong in this filter. If you enter one, Save omits it and names every
  omitted tool in the visible result. If that leaves the filter empty, the
  result also explains that the agent inherits the parent's tools.
- **Child time cap (seconds)** optionally tightens the existing child wall-clock
  limit for this definition. Leave it empty to use the existing child limit.
  A definition cap can shorten a run but cannot extend a tighter parent,
  automatic, or global bound.
- When a reply spawns a named agent, the transcript's `⤷ spawned sub-agent: …`
  marker and the Agent rail's per-sub-agent line both show it as
  `[<name>] <task>` while the run is live. That prefix is a display detail of
  the running turn, not a stored field — a session you reopen after the app
  restarts shows the sub-agent's task text without the `[<name>]` prefix, and
  the drill-in "Sub-agent · \<status\>" view never shows the name either.
- The run log durably records which definition ran, for future audit tooling
  — `agent_runs.agent_definition` (the definition's name) and
  `definition_fingerprint` (a content hash of its instructions, tools, and
  model at spawn time, plus provider and params when the definition sets
  them — a legacy provider-less preset keeps its pre-routing fingerprint
  shape) are written on every named-agent spawn. Neither is
  currently surfaced in **View full log** or anywhere else in the UI.

Settings includes four editable starter templates: **bulk-reader** for narrow
local file reading, **researcher** for evidence-led investigation, **critic**
for correctness review, and **ingest-runner** for explicitly supplied ingestion
work. Choosing **Load preset** only fills the editor; the template remains
unsaved until you choose **Save**, and loading it never installs or silently
enables a definition. You can edit every field before saving.

The model field starts blank, so a saved template inherits the parent run's
provider and model. An empty tool list inherits the tools available to the
parent; the bulk-reader and critic lists request only their four local read
tools. In every case the parent's tool catalog, workspace boundaries, and
approval rules still apply: a template can narrow authority but cannot add a
tool the parent lacks. The [bulk-reader comparison
pilot](../../Examples/agents/bulk-reader/README.md) explains compatible
same-provider model selection and the opt-in synthetic evaluation. Presets do
not enable automatic routing or establish savings by themselves.

### Change review — reviewing a turn's file changes

Change Review is **off for every new workspace until you enable it** in
**Settings ▸ Workspaces**: select the workspace and choose **Enable change
review** under "Change review (post-run diffs)". The global `[change_review]
enabled` setting (default `true`) is only a capability switch; it never opts a
workspace in by itself. When Git is missing, the global setting is off, or the
workspace's Change Review state cannot be read, Settings shows why in place of
the button, and Console continues without change tracking.

Enabling prepares each bound folder in a bounded background queue; chat and
file tools never wait for it. Settings counts the folders that are preparing,
ready or failed, and offers **Retry failed preparation** when any failed. A
full queue also marks a folder failed, so it can be retried. A folder whose
workspace is held until restart (an unproven cleanup or a failed save)
instead waits for an app restart, which a retry does not clear. A turn that
starts while a folder is not ready continues normally, and its transcript gets
a "⚠ change review skipped …" warning that
names the folder by its binding id, not its path, and gives the reason. The
warning is only a note: it is not a snapshot, so it cannot be reviewed,
reverted, retained or cleaned up.

The privacy tradeoff is explicit: Change Review stores shadow Git history,
including file contents, in a `change_review` folder in the application's data
directory. While the app runs, a retention pass runs about a minute after
startup and then daily. It removes recorded turns older than 30 days
(`[change_review] retention_days`; 0 or less turns retention off and keeps
everything), except turns a phased workflow still refers to. Each snapshot
builds on the one before it, so a folder's shadow history is deleted only once
none of its recorded turns is left, or once the folder itself is gone and its
history is older than that period. While a folder keeps recording turns, the
file contents of its older turns stay in that history. Disabling a workspace
stops new snapshots but does **not** erase history already kept; retention
still governs it.

When an agent turn edits files in a workspace with Change Review enabled
(**Settings ▸ Workspaces**), the transcript shows a **turn file card**
directly under that turn instead of a plain summary line: a header with the
counts ("✎ Edited 3 files  +92 −468"), an **expand/collapse-all** toggle,
**Undo All** and **Review** buttons, then one row per changed file. Press
**Enter** or click a row to expand its diff in place — expanding is per-row
and the diff loads (and is cached) the first time you open it, so collapsing
and reopening a row is instant. Long paths are middle-elided to fit the row
(the start and end stay visible, with `…` in between); the row's tooltip
always shows the full, un-elided path. **Undo All** is the card's only
control that changes files, and it asks first; see [Reviewing or undoing a
turn's changed files](#reviewing-or-undoing-a-turns-changed-files).

The header's chevron toggle expands or collapses every row at once. The
first expand-all loads whatever diffs aren't cached yet one at a time (not
all in parallel), so a turn with many changed files doesn't launch a burst
of concurrent git work — collapsing again just hides the bodies, it never
throws away what was loaded.

Click **Review** (or press **`v`**, unchanged from before the card
shipped) to open the full **Review** screen scoped to *this card's own
turn* — no need to reselect it once the screen opens. Reach the same
screen from the selected transcript row or the run inspector's **Review
changes** action. That screen can also revert one file (**`u`**) or the
whole turn (**`U`**), behind the same confirmation the card uses. Nothing
in the transcript reverts files on a single keystroke.

#### Leaving feedback on a hunk

Expand a row and each hunk of its diff gets its own block with a small
**✎ note** action beneath it. Click it, type a short note, and press
**Enter** to save (**Escape** cancels without saving). The note renders in
place under that hunk; while it's still unsent it carries a **✕** to
delete it. You can leave more than one note per hunk, and notes on
different hunks and files are independent.

A note you leave doesn't go anywhere by itself — it's picked up
automatically the next time you send a message that the agent runtime
handles (not a plain-provider send with the agent runtime off). At that
point every note still pending across the conversation is bundled into
your message as extra context under a "Diff feedback from the user"
heading, and once the reply is produced a TOOL-role row appears in the
transcript disclosing exactly what was attached, e.g. `📝 Diff feedback
attached — a.py @@ -1,4 +1,6 @@: "use the cached value here"` (one line
per note). A live card is reused in place across transcript syncs and
never reloads its own notes, so on the still-open card the **✕** stays
put even after delivery — pressing it can no longer delete a delivered
note, though. The row only shows the **✕**→`sent` swap the next time the
card is rebuilt from scratch (conversation resume or reopen); at that
point the note is read-only and part of the record.

A note stays pending — and is never silently dropped — whenever it
can't actually reach the model: the run fails before producing a reply
(so nothing was sent — it rides the retry), your send doesn't go through
the agent runtime at all, or you've queued more feedback than fits one
message (older notes go first; anything left over waits for your next
send). Only feedback that genuinely reached the model gets the `sent`
marker and the disclosure row.

If change tracking failed for one of a turn's roots, that failure shows up
as its own plain-text disclosure row next to the card, not inside it — the
same row the transcript rendered before the card shipped. When *every*
root in a turn failed to track, there is nothing left to count, so the
turn gets no card and no summary row at all — only the per-root failure
disclosures. And if a change spans a nested repository the tracker
excluded, the card and the marker row are both silent about it; that
exclusion is visible only in the full **Review** screen (`v`), which reads
it from the stored snapshot.

**`[console] turn_file_cards`** in `config.toml` (default `true`) is a pure
presentation kill switch: set it to `false` to fall back to the original
plain-text marker row (`` ✎ Edited N files  +A −D — review with `v` ``,
byte-identical to the pre-card behavior) — no card, no note UI, no Undo
All, no Review button, no expand-all. `v` and the inspector's Review changes
action work identically either way. Turning the switch off does **not**
lose any feedback you already queued: notes created while the card was on
still auto-attach and deliver on your next agent send, disclosure row
included, exactly as if the switch had stayed on.

The "✎ A sub-agent edited N files after this turn" row (see [Parallel
sub-agents](#parallel-sub-agents-the-fleet) below) renders a card too, and
by design it covers the same run's full set of tracked changes — turn and
post-turn windows alike — the same union the `v` Review screen shows for
that run. It supports notes and Review exactly like a turn's own card.

#### Reviewing or undoing a turn's changed files

Each agent turn that edited files keeps its card in the transcript. It is
the quickest place to see what that turn did: expand one file or all of
them, read the diffs, leave notes, or choose **Review** for the full Change
Review screen. The card stays after an undo, so you can still see what the
agent changed.

Choose **Undo All** to restore every file the turn changed. The button stays
disabled until the card's file rows have loaded. It opens the same
confirmation the Review screen uses, "Undo all N files from this turn?",
with **Revert** and **Cancel**. If a file changed after the turn, the
confirmation lists it under "⚠ Changed since this turn (reverting
overwrites that work)". From your press until the undo finishes, is
refused or is cancelled, the button reads **Undoing…**. Cancel leaves your
files as they are and makes Undo All available again; a complete undo
relabels the button **Undone** and keeps the rows and **Review**. If some
files could not be reverted, a notice counts them and names the first five,
and the button returns to **Undo All** so you can try again.

Undo All refuses while a run is active in any of the turn's folders, when
change tracking failed for any of them, and when files change while the
confirmation is open (open **Review** and try again). A turn can also hold
two change windows for the same folder, for example the turn's own and a
sub-agent's that kept editing after the turn. The card cannot order those
safely, so it opens **Review** instead, where you revert files one labeled
window at a time. A turn that changed files in several folders is undone in
one step; file names in the confirmation and notices then start with the
folder's name, or its full path when two folders share a name.

#### Leaving feedback on a diff line or the whole file

Inside the Review screen, select a file in the tree and press **Enter**
to focus its diff pane, then **↑/↓** move a line cursor over the
rendered diff (Page Up/Down/Home/End keep scrolling natively — only
up/down/`c`/Escape are reclaimed while the pane is focused). Press **`c`**
to comment on the line under the cursor: a one-line input opens under the
pane, **Enter** saves it, **Escape** cancels back to the pane. Press
**`C`** — or the **Comment file** button next to the totals — to leave a
comment on the whole file instead, regardless of where the cursor sits.
The footer spells out the keys: `j/k files · Enter diff · c comment line
· C comment file · Esc back`.

Escape while the pane is focused moves focus to the changed-file tree
rather than dismissing the screen — press Escape again from the tree to
actually leave. That's deliberate: a stray Escape while reading a diff
should never close the whole screen out from under you.

A saved line comment appends a dim `● comment` marker to the end of its
diff line, so it stays visible as you keep reading. The notes strip below
the pane lists every note on the focused file — hunk notes from the
card, file comments, and line comments together — each labeled by kind
(`hunk`, `file`, or `line <index>`) ahead of its text. A note still
pending carries a **✕** to delete it; once delivered to the agent the row
shows `  · sent` instead and drops the delete control — delivered notes
are the record, the same pending-vs-sent rule the card's hunk notes
already follow.

Line and file comments join the exact same auto-attach delivery loop as
hunk notes: everything still pending goes out on your next agent-runtime
send under the "Diff feedback from the user" heading, gets stamped and
disclosed the same way, and survives session resume identically. The
disclosure line is kind-aware — a hunk note still reads `📝 Diff feedback
attached — a.py @@ -1,4 +1,6 @@: "note"`; a whole-file comment reads
`📝 Diff feedback attached — a.py (whole file): "note"`; and a line
comment reads `📝 Diff feedback attached — a.py @@ -1,4 +1,6 @@ line:
"note"` — one line per note, oldest first, byte-identical whether you're
watching it happen live or reading it back after a resume.

#### Commit and push from the working tree

The Review screen's turn selector can also offer **Working tree (current) —
\<branch\>**: your repository as it is on disk right now, not a recorded
turn. It appears when a workspace folder bound to the conversation, or a
folder a recorded turn wrote to, is the top folder of a git repository (a
subfolder of a repository does not count), and **`[change_review]
git_actions`** in `config.toml` is on (the default). Select it to see what
is different right now, with **Commit…** (`g`), **Push…** (`p`) and **Open
PR** (`P`) beside the totals. Console's **Review in Change Review…** and
**Review & commit…** open this view directly (see [Context &
RAG](context-and-rag.md)).

**Commit…** reads the working tree again when you press it and opens a
dialog headed "Commit in \<repository\> · \<branch\>": every changed file is
listed and checked (uncheck one to leave it out), **Commit message
(required)** must be filled, and **Create branch first (optional)** checks
out a new branch before committing. A warning line such as "⚠ committing
directly to main" or "⚠ detached HEAD — this commit will not be on any
branch" never blocks the commit. While an agent run is active in that
repository's folder, the commit is refused before the dialog opens: "a run
is active in this folder — finish or stop the run first". A repository in the
middle of a merge, rebase or cherry-pick is refused when you confirm, not
before: the dialog closes and the notice reads "Commit failed at
in-progress-check: finish or abort the merge/rebase/cherry-pick first". The
check runs then because a merge can start while the dialog is open. A
commit that lands says "Committed N file(s) as \<sha\>".

**Push…** always asks first, in a dialog headed "Push from \<repository\>".
Its summary line names the branch and where the push will go, including the
remote's push URL, for example `main ↑2 → origin/main  ·  pushes to origin
(ssh://git@example.com/repo.git)`. The URL is the one git will really use, so
a `remote.<name>.pushurl` or `url.<base>.pushInsteadOf` redirect shows here,
and a remote with several push URLs lists them all. A branch with no upstream
reads "no upstream — will push -u to …", or asks you to choose a remote when
there is more than one. Push is not refused during an agent run, because it
only sends commits that already exist. None of these actions force-pushes or
rewrites history: a push the remote rejects shows git's own message.

**Open PR** opens the branch's compare or merge-request page on github.com,
gitlab.com, bitbucket.org or codeberg.org. The branch must have an upstream
first ("push the branch first").

### Parallel sub-agents (the fleet)

An agent can request `isolation="worktree"` in fleet mode when the run has an
explicitly selected writable repository binding in a named Workspace. Its
checkout starts from the repository commit captured at creation; uncommitted
changes in your working folder stay there. The child uses its own local file
tools and checkout. Missing or revoked authority refuses the request without
running the child in the shared folder.

Worktree actions show a confirmation card with the source checkout, destination
repository and change summary. Choose **Allow once** or **Deny**. Switching
conversations or screens parks the card; returning restores the same pending
request. A changed source or repository selection requires fresh confirmation.

For work saved by an earlier turn, open the command palette and choose
**Console: Recover agent work…**. The list belongs to the current conversation
and its selected repository. Choose an action to review its confirmation card:

- **Apply** brings the changes into your working folder as unstaged edits,
  preserving unrelated staged work.
- **Merge** requires a clean destination checkout and creates a merge commit,
  or reports that the child commit has already been incorporated.
- **Discard** removes the agent changes and its recorded branch, then leaves
  the checkout folder at its original baseline commit. The result identifies
  this retained folder.

Work whose execution has not been confirmed finished remains protected.
Interrupted actions with uncertain results remain available for manual review
and are not retried automatically. Checkouts and branches also survive failed
starts; automatic cleanup is disabled.

Repository identity checks detect changes at application boundaries. Ordinary
Git does not guarantee protection against another process replacing repository
metadata during a command. Unsupported filesystem operations receive a specific
refusal; discard does not silently fall back to deleting the checkout folder.

Sub-agents the supervisor spawns within a **single reply** no longer run one
at a time — up to a configured number can be live together, each working its
own task concurrently. The Agent rail shows this directly: several
`●`-prefixed sub-agent lines can be running at once (see
[Layout tour](#layout-tour--what-you-see-during-a-run) above).

- **How results come back.** The supervisor has to explicitly collect a
  sub-agent's result before it can use it — spawning one hands back a
  handle, not an answer. It gathers results with its own internal
  `wait_agents` step (optionally for just one sub-agent, to get that one's
  answer back in full rather than sharing a combined budget with its
  siblings) and can check progress without blocking via `check_agents`. This
  is internal turn mechanics, not something you drive — the reply you see
  simply arrives once every sub-agent it waited on has finished, and by then
  it has already folded each result into its answer.
- **Skills still run one at a time.** Running a skill (`$name`) always
  returns that skill's own output directly into the same turn, never a
  fleet handle — skills are not part of the parallel fleet.
- **How many can run at once.** Capped at `[agents] max_live_subagents` in
  `config.toml` (default **3**; no Settings UI switch — hand-edit the file).
  The cap applies to the **conversation**, not to one reply: a sub-agent
  that is still working when its reply finishes keeps holding its slot, so
  the next message you send can only start as many new sub-agents as there
  are free slots left (see [When a sub-agent outlives the
  reply](#when-a-sub-agent-outlives-the-reply)). Be aware of what the cap
  is *not*: it is per conversation **and** per running app, so two
  conversations can each run the full cap at the same time, and nothing
  caps the total across all of them.
  Setting it to `1` turns the fleet off entirely: sub-agents go back to
  running one at a time, synchronously, exactly as before. Trying to spawn
  a sub-agent past the live cap is refused ("live sub-agent limit reached
  (N already running); call wait_agents to collect a finished sub-agent
  before starting another") rather than queued — the supervisor collects
  a finished sub-agent to free a slot, then retries, and the refusal itself
  doesn't count against its per-turn spawn budget. A bad value in the
  config file never stops a run: zero or a negative number floors to `1`
  (fleet off), and anything that isn't a number at all (letters, a blank)
  falls back to the default of `3` (fleet on) — either way the run
  proceeds instead of erroring.

#### The fleet panel — three states

The **Sub-agents** panel inside the Agent rail section has its own header
(title + chevron), independent of the Agent section's own collapse state —
it only appears once the reply has spawned at least one sub-agent, and it
reaches a real terminal status (done/error/stuck/cancelled) for each child
**while the turn is still running**, not only after the whole reply
finishes.

1. **Collapsed** (its default state the first time it appears). Just the
   header: "Sub-agents" plus a right-aligned summary — one status glyph per
   child, in spawn order (e.g. `●●✓`), then "N working, M done". "Working"
   means still running; done/error/stuck/cancelled all count toward "done"
   here.
2. **Expanded** — click the chevron: one two-line row per child.
   - Primary line: status glyph, the child's name/task, and — for a child
     still live in the current process — an elapsed segment (`· 12s`,
     `· 1m 4s`). A historical/resumed row (a conversation reopened after a
     restart, or one this process never ran live) shows no elapsed segment;
     see *Known gaps* below.
   - Secondary line: the child's last step, result, or error text, dimmed,
     with the current call's `N provider output tok` or `~N local output tok`
     appended while that child is active. Missing usage and explicit provider
     zero add nothing. Once the child finishes, the live count clears and its
     budget-token count is appended instead — see *Budget tokens and billing*,
     below. Historical rows restore their own saved result or last useful step
     and their saved budget count.
3. **Drilled in** — click a specific row: the whole Agent section switches
   to that one child's own view (`Sub-agent · <status> (Back)` plus its own
   step lines), and the Sub-agents panel itself is hidden while you're
   drilled in. **Back** returns to the overview. Each row resolves directly
   to its own run — clicking never cycles you through other sub-agent runs
   first.

**Cancel one child.** Focus a still-running row (Tab into the panel, or
click a row then Tab) and press **Delete** — this cooperatively cancels
just that child and withdraws (denies) any of its own approval cards still
pending; a sibling child keeps running, untouched. A row for a finished,
errored, or already-cancelled child — or any historical/resumed row —
doesn't offer this gesture at all, since there's nothing left to stop.

**Cancel all agents.** While at least one child of the conversation is
live, the rail's Agent section also offers a **Cancel all agents** button
— one press cancels every live child of that conversation, including
survivors of earlier replies, through the same per-child mechanism as the
row's Delete (so each child's pending approval cards are withdrawn too).
The button only appears while something is actually live; a panel full of
finished rows doesn't offer it. See
[Stopping a run vs. stopping its sub-agents](#stopping-a-run-vs-stopping-its-sub-agents)
for how this differs from **Stop**.

**Token spend.** A live child's measured token spend (prompt and
completion combined) appears on its row once it finishes — but only while
some part of the turn is still live; see *Known gaps* for what happens to
the row afterwards. The same figure is folded into the Console cost chip's
token total — the chip's
tooltip breaks it out separately as "Sub-agents: N tok (not priced)". It
never becomes a dollar figure: the measurement is one combined number with
no input/output split, so there is no honest per-model rate to price it
at — an unpriced count was chosen over either fabricating a dollar amount
or discounting the primary transcript's own already-priced total just
because a fleet ran underneath it.

When the **last child of a conversation's fleet finishes**, the whole
turn's provider-reported usage — the reply's own calls plus everything its
sub-agents billed, survivors included — is re-attached to the originating
assistant message's own usage row, saved with the conversation, and the
chip's unpriced sub-agent line falls back to zero. Until that moment a
survivor's post-turn spend shows on the chip line only.

**Known gaps** (filed, not fixed):
- Historical/resumed rows never show elapsed time. The timestamps exist in
  the run database, but the code path that rebuilds a resumed row doesn't
  read them yet (task-15200). The same task also covers `stuck` and
  `cancelled` rows not getting their own status color — they still render
  distinctly by glyph (`⚠`/`✗`), just not by color, so they're
  distinguishable but not visually called out.
- Row detail is transient, not durable. Elapsed time, the secondary line
  and the token count are read from the live fleet, so they exist only for
  a child this app process actually ran. A row for a child that has already
  reached a terminal status is dropped from the panel when your **next**
  message starts, and a conversation you reopen later (or after a restart)
  falls back to the sparser historical rendering — name and task only. A
  child that is *still working* keeps its full row across the reply and
  across later turns; that part changed in fleet PR 3a-1 (task-15200 covers
  restoring the elapsed time and the secondary line from the run database;
  the token count cannot be restored that way at all — `agent_runs` has no
  column for it — so that dimension stays live-only until the schema gains
  one).
- There is no "View all" tail, and expanding the panel does not scroll it
  into view. With a dozen-plus children, or several rail sections open
  above it, you may need to scroll the rail manually to reach the last
  rows (task-15201).

#### Steering a running sub-agent

You — and the supervisor — can send a message to a sub-agent **while it is
still working**, without cancelling or restarting it. Two paths, one
mechanism:

- **You, from the panel.** Drill into a *live* child's row: a compact
  steering input appears in the Agent rail (between the child's view and
  its Back button). Type and press Enter. The child sees your text as a
  user-role message in its own transcript, prefixed
  `[Steering from user]`. The input only exists for a live child's
  drill-in — the overview and a finished child's drill-in never show it
  (a finished child takes no more model turns).
- **The supervisor, mid-turn.** The supervisor has its own internal
  `send_to_agent` step for the same mailbox — its entries arrive prefixed
  `[Steering from supervisor]`, so the child (and its run log) can always
  tell the two sources apart. This works on any live child of the
  conversation, including a survivor an *earlier* reply spawned.

**Queued, honestly.** Steering is not injected mid-thought: it is queued,
and delivered at the child's next model turn — at a safe boundary that
never splits a tool call from its result. Until the child consumes it, the
child's panel row appends `· steering queued (N)` and the drill-in input
shows its own `steering queued (N)` line; both clear when the child picks
the entries up. If the child is inside a long tool call, delivery waits for
that call to return — so "queued" can stand for a while, and that is the
honest state, not a failure.

What steering **never** does:

- It never cancels, restarts, or reorders the child — the run continues
  exactly as it was (the supervisor's `send_to_agent` confirmation says
  so in as many words).
- It never satisfies an approval. If the child is waiting on one of your
  approval cards, the card is completely unaffected — the child only sees
  the steering after you answer the card and its next model turn comes.
- The prefix is applied by the mechanism, never trusted from the text —
  typing your own `[Steering from …]` prefix doesn't impersonate anyone.

One message is capped at 4,000 characters; the panel input refuses an
oversize entry with a note and keeps your draft so you can shorten it.
The **primary** agent has no steering input — you steer it by talking to
it — and inline (non-fleet) sub-agents cannot be steered at all.

#### Queued progress from sub-agents

A live fleet child can call `report_to_supervisor` with a finding or a
question of up to 2,000 characters. The receipt says **queued**: the report
is in this chat's progress queue, not read. The supervisor collects reports
with `read_agent_messages`, up to four whole reports per call, and
collecting removes them from the queue. Neither step proves that a model
understood or acted on a report. The supervisor can pass a finding to
another child with `send_to_agent`; children can also message live siblings
(see [Messages between live siblings](#messages-between-live-siblings)).

A report does not interrupt a provider request, `wait_agents`, or an
approval wait. Children are told to keep working or finish with a blocked
result, and to repeat essential findings in their final result.

**Inspecting the queue.** Open **Agent → Progress: N queued** for the
**Queued progress** view. Arrow keys highlight a report and show its full
text; Space or a click checks it for discard, and the detail pane says
whether the highlighted report is checked. Opening or inspecting the view
collects nothing and wakes nothing. It works with agent mode off and after
finished children leave the panel, and it refreshes while open.

**Discard selected (N)** removes only the checked reports. Reports that
arrive meanwhile stay queued, as do other chats' reports. Discard frees
queue space but does not refund the child's lifetime allowance of 32
messages, stop a child, or erase copies already collected into the
conversation. While a discard is saving, the view and navigation show the
last saved queue, and closing the view does not cancel it. If the chat
closes or changes while the view is open, the view reports it unavailable;
reopen it from the current chat.

Conversation navigation shows **Progress: N** on each chat with pending
reports, unsaved chats included; the **[N Sub-Agents]** badge still counts
historical runs. If a report is refused because a queue is full, check
those counts: other chats may hold part of the shared capacity, and a
per-child or per-chat limit can also refuse it. Discarding reports frees
space.

**Saved and temporary chats.** A saved chat keeps its pending reports in
its local database across close, reopen and app restart, whether or not
detailed trace capture is on. Reopening restores the queue and a fresh
supervisor reader, never a child's ability to send. Closing a chat revokes
child sending at once; a discard already under way can still finish. A
temporary chat keeps reports in memory. **Save** stores the chat and its
pending reports together and keeps an open view and its checks; a cancelled
or failed Save keeps the original queue; closing the unsaved chat or
restarting the app loses the reports. When the in-memory cache is full,
saved reports stay in the database and navigation still counts them; close
another chat, then reopen the view to load them. A turn that runs on its
own, such as an automatic wake or a goal's next iteration, collects only its
own work chain's reports; a message you send can also collect older ones. If
a collection checkpoint becomes uncertain, collection stops rather than
replay reports.

**Automatic wakes.** With `[agents] autowake_enabled` on (the default; see
[auto-wake](#when-a-background-sub-agent-finishes--auto-wake)), pending
reports can request a supervisor turn after the current primary turn
finishes. Reports and finished results share the same automatic-work
budget, coalescing window, manual-send priority and run slots. The notice
lists report IDs and asks the supervisor to call `read_agent_messages`; it
never includes report text or grants approval. Reading or discarding a
report before its wake is admitted cancels that wake. An accepted report
can wake the supervisor once and stays readable. After a restart,
interrupted attempts wait for review, and so does a chain whose temporary
chat was saved after it received a progress wake; its saved reports stay
readable.

Collected reports may also be in run capture, in an answer, or in the
supervisor's private provider continuation history
([ADR-063](../../../backlog/decisions/063-hosted-provider-wire-and-durable-tool-continuation.md)),
even with full run capture off. Inspection and discard do not delete those
copies. Agent names and report text are shown literally; reports grant no
permissions and never count as your approval.

#### Messages between live siblings

A fleet child can use `list_peer_agents` to discover attached live siblings
from its exact parent and work chain, then `send_to_peer(handle_id, message)`
to share a finding. A message is limited to 2,000 characters. Peer sends and
supervisor reports share the child's 32-message lifetime allowance, and a
full recipient steering queue refuses new messages without dropping old ones.

The receipt says **queued**, not consumed. The sibling receives the message
at its next model boundary, after any pending tool results. Peer messages are
untrusted context and grant no approvals or tool access. Only generated source
IDs and delivery metadata appear in steps and run logs; the body is provider
context. Cancellation or owner replacement revokes the channel. Peer sending
never starts or resumes a finished child.

#### Continuing a finished sub-agent

Once a child has **finished**, steering is over — but the supervisor can
still follow up: a `send_to_agent` to a finished child starts a **new run
of the same agent, seeded with the finished child's full transcript**, any
steering it never got to read (original labels preserved), and the new
message. This is supervisor-only: the panel watches and steers, it never
launches — ask the supervisor in chat ("ask the researcher to also check
X") and it resumes the child itself.

- **It is a new run, honestly labeled.** The old run is not restarted —
  the supervisor's confirmation names the new run's id, the panel gets a
  fresh row, and the drill-in header of the resumed run reads
  `· resumed from <old run id>`. A resume costs a spawn slot and counts
  against the live cap, exactly like any spawn. Its token figure is the
  new run's own — the finished original's spend stays with the original
  row while it lasts, so a continued task's *combined* spend is never
  shown as one number (task-18311).
- **What can be resumed.** Retention is per-conversation and in-memory:
  the last `[agents] retained_transcripts` finished children (default
  **5**; `0` disables retention entirely) with transcripts up to
  `[agents] retained_transcript_max_chars` (default **200 000**) are kept,
  oldest evicted first. A **cancelled or superseded** child is never
  retained — cancelling is a statement you're done with it. An oversize
  transcript is not retained either (truncating it would silently change
  the agent's memory), and the refusal says so.
- **Restarts forget transcripts.** After an app restart the supervisor is
  told the transcript "does not survive an app restart — spawn a fresh
  sub-agent instead". Cross-restart resurrection is deliberately out of
  scope.
- A second resume of the same finished child forks from the same snapshot
  (the first resume does not consume it).

#### When a sub-agent outlives the reply

The supervisor doesn't have to wait for every sub-agent it started. If it
answers you without collecting one, that sub-agent **keeps working after
the reply finishes** — the turn is over for you, not for it.

What this means in practice:

- **The reply you read does not contain that sub-agent's result.** The
  supervisor answered without it, deliberately. When the sub-agent later
  finishes, its completion **wakes the supervisor**, which acts on the
  result in a fresh, clearly machine-triggered turn — see
  [When a background sub-agent finishes — auto-wake](#when-a-background-sub-agent-finishes--auto-wake)
  below. The finished work itself is always durable in the sub-agent's
  own run record (**View full log**) and in any files it edited.
- **It stays visible.** The **Sub-agents** panel keeps its row — glyph,
  name/task, elapsed — after the reply lands and across the turns that
  follow, and clicking that row still drills into that child. The summary
  keeps counting it under "N working". While only survivors are running,
  a once-a-second tick keeps the elapsed segment advancing on its own and
  paints the row's terminal glyph the moment the child settles; the tick
  stops itself as soon as nothing is live (task-15664).
- **It stays cancellable.** Focus the row and press **Delete** (see
  [The fleet panel](#the-fleet-panel--three-states)). The cancel is
  *cooperative*: the child notices between its own steps, so if it is
  waiting on a model response the row can stay `●` for another several
  seconds before flipping to cancelled — whatever it had produced up to
  that point is kept as its result.
- **Stop doesn't reach it — or any other background sub-agent.** Pressing
  **Stop** cancels the supervisor's *turn*; sub-agents keep working. See
  [Stopping a run vs. stopping its sub-agents](#stopping-a-run-vs-stopping-its-sub-agents)
  for the full contract and the kill switches that *do* reach them.

**What bounds it.** Three separate limits, none of which is a promise the
others make:

- **Wall clock, per child** — `[agents] child_max_wall_seconds` in
  `config.toml` (default **1800**, i.e. 30 minutes). A background child
  gets its own ceiling rather than whatever was left of the turn's.
  The ceiling is checked *between* the child's steps, so a child stuck
  inside a single long provider call is not cut off until that call
  returns.
  A named definition's optional **Child time cap (seconds)** in
  **Settings ▸ Agents** can tighten this ceiling. Each continuation receives
  fresh per-run time, but a lineage that has used a definition cap keeps its
  admitted ceiling: raising or removing the definition cap does not widen an
  existing lineage. Start a fresh named sub-agent to use the changed policy.
- **How many at once** — `[agents] max_live_subagents`, which counts
  survivors from earlier messages against the same cap. Per conversation
  and per running app: N conversations can hold N × the cap between them.
- **Tokens, per run** — each child runs against a run token ceiling of
  its own rather than a slice of the parent's remainder, so a fleet's
  worst-case spend scales with the number of children, not with what the
  parent had left.

Waiting for your approval pauses the current tool call's execution deadline;
it does not pause the run's automatic elapsed wall-clock deadline. Cancellation
is cooperative, and a timed-out or cancelled result does not guarantee that an
underlying Python worker or remote side effect has stopped. A worker keeps its
physical execution slot until it actually exits.

**Changes it makes to files.** Change review keeps a survivor's edits in
their own record instead of folding them into whatever turn happens to be
running: a turn that ends with children still working gets a
"✎ A sub-agent edited N files after this turn" row, and a turn that
*starts* while an earlier turn's child is still writing is stamped
"⚠ a sub-agent from an earlier turn was still writing during this turn —
some of these changes may be its, not this turn's". Change tracking diffs
a working tree and cannot tell two writers apart, so it discloses the
overlap rather than implying sole authorship.

**If the app restarts.** A child still running when the app exits cannot
survive the process. The next time Console opens the run database (once
per app run), every row left `running` is swept to **error** with the
result "Interrupted by app restart" — so a killed child shows up as
errored, not silently missing. The sweep assumes one app instance per data
directory; a second instance sharing the same directory would flip the
first's genuinely-running rows.

**Honest limits of the current release:**

- A survivor's token spend reaches the cost chip's `Sub-agents: N tok
  (not priced)` line **while some child of the conversation is still
  running**. Once the last child finishes, the spend is folded into the
  assistant message's own usage row, saved with the conversation (it
  survives closing and reopening Console), and included in the JSON
  conversation export's per-message `usage` records. Two limits remain:
  quitting the **app** before the last child finishes loses whatever a
  survivor billed after its turn — that remainder is recorded nowhere
  durable — and the plain-text conversation export contains no token
  figures at all.
- The supervisor can act while you are not watching — deliberately. A
  finished background sub-agent wakes its supervisor and notifies you
  from any screen (see
  [When a background sub-agent finishes — auto-wake](#when-a-background-sub-agent-finishes--auto-wake)),
  and as long as Console is open the wake turn fires immediately rather
  than waiting for you to look at it: acting on results without a human
  keystroke is what auto-wake is for. "Open but not watched" is the
  ordinary case here — a dialog, the command palette or the destination
  menu covering Console, or a different session tab in front. You always
  learn of it: the toast fires the moment the sub-agent finishes, and a
  wake that delivers while you're not viewing that conversation leaves
  the `◈` marker set on it until you view the delivered result. When no
  Console is open at all — before the first Console open after a
  restart, or after you have left Console for another screen — the
  completion is staged durably and delivered when Console next opens.

**Turning it off.** Set `[agents] subagents_outlive_turn = false` in
`config.toml`: sub-agents are then settled at the end of the turn that
spawned them. Setting
`max_live_subagents = 1` removes it too, by removing the fleet entirely.

#### Stopping a run vs. stopping its sub-agents

With `[agents] subagents_outlive_turn` on (the shipped default), **Stop
cancels the supervisor's turn only** — sub-agents are not part of the
blast radius. A child that was mid-work when you pressed Stop keeps
working; if the Stop landed while the supervisor was collecting results,
the stopped reply ends with "(The run was cancelled; sub-agents continue
in the background.)". That "continue" connects to
[auto-wake](#when-a-background-sub-agent-finishes--auto-wake): each
survivor's completion wakes the supervisor and delivers its result in a
fresh turn — unless you've set `[agents] autowake_enabled = false`, in
which case "continue" yields a *recorded* completion (toast, `◈` marker,
ledger) that is delivered only when you turn the wake back on. A stopped
turn's survivor is still a first-class fleet member: its row stays live,
it still [drains steering](#steering-a-running-sub-agent), and its pending
approval card — if it was waiting on one — stays waiting for your answer
rather than being denied by the Stop.

The kill switches that **do** stop sub-agents:

- **Delete on a row** — cancels that one child (and denies its pending
  approval cards).
- **Cancel all agents** — the panel button; every live child of the
  conversation, one press.
- **Closing the session** (the tab's destructive close) — a closed
  session's messages are purged, so its fleet dies with it; every live
  child is cancelled through the same per-child path as Cancel all.
  (Navigating away from Console is different — that keeps survivors; see
  [Stopping & leaving](#stopping--leaving).)
- **`[agents] subagents_outlive_turn = false`** — restores the old
  contract wholesale: Stop (and end-of-turn settle) takes the whole tree
  down, exactly as before, and the stopped reply's note reads "(…
  sub-agents were stopped.)" instead.

Quitting the app still takes everything with it — a sub-agent cannot
outlive the process (see "If the app restarts", above).

#### When a background sub-agent finishes — auto-wake

A background sub-agent that finishes after its turn does not sit silent
until you happen to return. Its completion **wakes its supervisor**: a
new turn fires automatically in the conversation that spawned it,
carrying the finished result (read from the sub-agent's durable run
record), and the supervisor acts on it without you sending anything.

What you see, wherever you are:

- **A toast** on whatever screen you're on, naming the conversation and
  the honest outcome — "Background sub-agent finished in “…”.", or for
  several at once "3 background sub-agents in “…”: 2 finished, 1
  failed." Failed and cancelled are always named, never folded into
  "finished".
- **The `◈` marker** on that conversation's tab and sidebar row (see
  [Background & parked runs](#background--parked-runs)). It is durable —
  restart-proof — and clears when you view that conversation. A wake
  that delivers while you're watching that conversation clears it too;
  a wake that delivers while you're anywhere else leaves it set, so the
  marker always points you at a result you haven't seen yet.
- **In the transcript**, a System-class notice row — never a message
  from you. The notice is machine-origin and says so in its own text: it
  opens "[Background sub-agent completion — automated notice]" and
  states verbatim that it "is not user input, and it is not approval or
  consent for anything". No user row is written, and your composer draft
  is never touched or consumed by a wake.

**A woken turn grants nothing.** It is a normal turn under every
existing rule: tool calls still raise their approval cards, risk floors
are unchanged, and nothing in the injected notice can approve, resolve,
or consent to anything — a pending approval card is only ever resolved
by your explicit decision. Every cap (parallel runs, per-child wall
clock, token ceilings) applies to a wake turn unchanged.

**At the context limit.** Under the default **Ask** compaction policy, a
wake that would take the chat past its compaction trigger does not run:
the supervisor is not woken, nothing is saved to the conversation, no turn is
marked Failed, and the fleet section reads **Paused: context limit. Results
saved. Run /compact to continue.** Compacting the chat (`/compact`, **Compact now**, or `/rewind` ▸
**Summarize**) lets the wake go on; so does switching **When limit nears** to
Automatic or Off, the next time anything in Console settles (for example
after your next message). The time the agent waits here does not count
toward its automatic-work time limit (`[agents] max_autowake_wall_seconds`,
900 seconds by default, counted from its first automatic turn), so compacting
long after the pause still lets it go on with the time it had left. If other
automatic work under the same allowance starts meanwhile (for example a wake
in a chat the agent started), the clock runs again from then, and the rest of
the wait counts. Other waits, such as an approval card, still count. See
[When a chat reaches its context limit](context-and-rag.md#when-a-chat-reaches-its-context-limit).

**Exactly-once, by ledger.** Every sub-agent run has a durable
wake-delivery stamp in the run database (`agent_runs.wake_delivered_at`
— the ledger). One wake bundles *all* of a conversation's undelivered
completions; each delivered run is stamped only after the wake turn was
actually accepted, and a run whose stamp is set is never announced
again. That is why a restart after a wake has been delivered does not
re-announce anything at the next launch, and why a sub-agent that
finishes *during* a wake turn simply rides the next one. The `◈` mark is
only the trigger and indicator; the ledger is what defines which
completions are still owed.

There is one narrow gap, and it is a deliberate trade rather than an
oversight: the stamp is written *just after* the wake turn is accepted,
so an app that is killed in the instant between those two — or a wake
turn that is still running when you quit — leaves a completion the
ledger still shows as owed. The next launch announces that completion
once more. You may therefore see the same sub-agent result reported
twice; you will never see it lost, and it cannot repeat beyond that one
extra time, because the second delivery does stamp.

**You always win ties.**

- A wake defers while the Console composer holds a non-empty draft — in
  *any* session, not just the one being woken — and fires only once the
  draft is sent or cleared. If the app cannot tell whether you're mid-
  thought, you win.
- A wake also waits like anything else would: it defers while its
  session is busy — streaming, holding a pending approval card, or
  draining a queue — and retries when the session goes idle.
- You cannot queue prompts *behind* a wake turn: queueing rides an
  accepted prompt chain, and a wake starts none. While a wake turn is
  streaming, sending behaves like any other busy moment — it waits.

**Leaving Console no longer parks the supervisor.** A sub-agent that
finishes while you are on Library, Watchlists, or any other screen wakes
its supervisor there and then: the wake turn runs, its result is written
to the conversation, and the `◈` mark stays set so you can see on return
that something happened while you were away. Navigating back shows the
completed turn already in the transcript.

**A wake you were owed is delivered at the next launch, without opening
Console.** Nothing runs while the app is closed — a completion that
lands then is recorded durably (the `◈` mark plus the ledger) and waits.
At the next start, once the app is up and interactive, any conversation
that still carries a `◈` mark *and* still owes a result has its
supervisor woken there and then: the conversation is reopened in the
background, the turn runs, and you find it already in the transcript
with its `◈` still lit when you open Console. Nothing else is woken —
never a conversation without a mark, and never one whose results were
already delivered — and the whole thing is off when `[agents]
autowake_enabled` is off (there is no separate launch switch). If you
have never run a background sub-agent, launch does exactly what it did
before: one indexed check that finds nothing.

If Console is your startup tab, the woken conversation opens as another
tab beside the one you landed on; it never switches you away from the tab
you started in.

One case cannot be delivered and is cleaned up instead: sub-agent work
started in a **temporary (unsaved) chat** belongs to a session that does
not survive the app, so there is no conversation left to wake. Its `◈`
mark is cleared at the next launch rather than left pointing at nothing.
Save the chat before starting long background work you want to come back
to.

A wake turn spends model tokens with no window open — the `◈` mark is
your signal that it did.

**A headless wake that needs approval asks you, wherever you are.** When
a woken turn reaches a tool that requires your approval, a toast names it
on whatever screen you're on ("Agent in “…” needs approval to use a tool.
Open Console to review — nothing runs until you answer."), the session
picks up its usual approval badge, and the round waits for you rather
than expiring. The tool does not run until you answer it. Nothing
auto-approves: navigating away from Console again denies the request (the
same rule as any card you leave unanswered), and so does quitting the
app. If you have set a positive `[mcp] approval_timeout_seconds`, it
still expires the request on schedule — being away does not buy the
request extra time. The shipped default is `0`, which means no deadline:
the request waits for you.
The same setting governs live MCP confirmation requests: unset, invalid, zero,
or negative values have no deadline; a positive value sets the approval ceiling.
Stopping a wait still clears it, and does not grant permission to execute a tool.

**The card is rendered and answerable the first time you open Console —
no session switch needed.**

**While an approval waits, other conversations' owed wakes wait behind
it — by design.** Wake deliveries are serialized app-wide (one delivery
at a time for the whole app), so a pending approval round in one
conversation holds every other conversation's owed wake until you answer
it. Nothing is lost while it waits: the other conversations' `◈` marks
and ledger rows are already durable, and answering (or denying) the
round releases them immediately — observed live as a stalled
conversation delivering the instant a blocked round was denied. This is
the deliberate trade of the app-wide serialization invariant (one
`_delivering` per runtime; see the [headless-wake close-out
report](../../superpowers/plans/2026-08-14-headless-wake-closeout-report.md)). With
the card rendering correctly the hold is always answerable, so it lasts
exactly as long as you leave the question open.

One further limitation: if a woken turn arms two approval rounds for the
same conversation, only the most recent one has a card to mount; the
older one still has to be answered, and until it is, it keeps the badge
lit (task-15661).

**Turning the wake off.** Set `[agents] autowake_enabled = false` in
`config.toml` (default `true`; no Settings UI switch) and restart —
`config.toml` is read once at startup, so an edit does not take effect in
an app that is already running. OFF loses nothing: completions are still
recorded and the toast, `◈` marker, and ledger still work — the wake turn
just never fires. Turn it back on and the next trigger (a later
completion, the next Console mount, or the next launch) delivers
everything OFF recorded.

**What the marker looks like after a wake has run.** The `◈` is the
lowest-priority of the session markers, so once a woken turn has finished
in a conversation you were not watching, that session's tab shows the
finished-and-unvisited `✓` instead. Both mean "there is something here
you haven't seen"; viewing the conversation clears either.

### Local file authority

Every live Console Chat owns an independent private temporary scratch space.
No folder setup is required for Chatbook's built-in sandbox file tools. The
structured local `fs_*`/Git tools and virtual CLI receive path authority only
from valid local-folder bindings admitted from the run's owning Workspace:

| Console context | Built-in file tools | Local `fs_*` / Git and virtual CLI |
|---|---|---|
| Chat in Default | Private scratch only | Not advertised |
| Named Workspace, no valid folder binding | Private scratch only | Not advertised |
| Named Workspace with project instructions disabled | Private scratch plus live explicit folder bindings | Every valid binding captured for the run |
| Named Workspace, selected project folder | Private scratch plus live explicit folder bindings | The selected binding only |

Each captured root uses its stable folder-binding ID as an opaque `root_alias`.
With one root the alias may be omitted; with multiple roots every path call must
select one explicitly. The app rechecks owning-Workspace membership, locator,
filesystem identity, and access before review and execution. Removing or
retargeting a binding, replacing its directory, or changing `rw` to `ro`
revokes that run's captured authority. Reads accept `ro` or `rw`; mutations
require current `rw`.

Workspace folders are optional and start read-only. Approval still applies:
path confinement cannot turn Ask into Allow, bypass a tool kill switch, expose
a protected credential path, or make a read-only binding writable. This
upgrade changes path-tool schemas, so previously saved Allows for those tools
are invalidated by the existing definition guard and require fresh approval.
The legacy `[console] workspace_root` and process working directory do not grant
path access inside the Console; the standalone MCP server retains its explicit
configured-root behavior.

Scratch belongs to the live tab, not the saved conversation. Two tabs for the
same conversation have different scratch spaces; closing and reopening starts
empty. Retained skill-script output and fallback agent run logs stay with the
owning Chat's scratch instead of a shared container. Normal cleanup is
best-effort deletion, not secure erase. A hard crash can leave unreferenced OS
temporary residue, but a later process never discovers or attaches it.

This boundary describes Chatbook-managed local tools only. Attachments,
Library/RAG content, generated media, provider-hosted tools, and external MCP
servers keep their own storage and authority contracts.

**Self-recovery hints.** When an `fs_*` call almost succeeds, the tool
answers with an actionable recovery note instead of a bare error: `fs_edit`
reports an already-applied edit as a success no-op, and diagnoses a failed
match by naming the closest candidate lines with whitespace made visible;
`fs_write` verifies the bytes that actually landed on disk; `fs_glob` and
`fs_grep` suggest near-miss names or case-insensitive matches when a search
finds nothing; `fs_patch` names the nearest candidate location for a context
mismatch. Every hint is short, labeled `hint (tool-generated)`, and advisory
only — it changes no permission decision, and near-miss suggestions can only
ever name files the same filtered walk was already allowed to show.

### Read-only virtual CLI

Console agents can see one model tool named `virtual_cli`. It accepts a
structured `command` plus an `argv` array; it does not accept a command-line
string, parse pipes or redirection, expand environment variables, or invoke a
host shell. Its fixed read-only commands are `ls`, `cat`, `grep`, `find`,
`stat`, `git_status`, `git_diff`, `git_log`, `git_blame`, and `git_branches`.

The model receives the supported argument forms with the tool schema. Virtual
`ls` accepts `-a`, `-A`, `--all`, `--almost-all`, `-l`, and combinations such as
`-la`. Listings already include hidden entries; `-l` adds type/permissions and
byte size. Unsupported arguments return the selected command's usage. These
are fixed virtual commands, so other host-command flags are not implied.

The tool is discoverable only when local tools are enabled and the run admitted
at least one valid Workspace folder, but discoverability is not authorization.
Before each invocation, Chatbook resolves the selected command under the
separate **Virtual CLI (read-only)** group in Settings ▸ Tools & MCP ▸ Tools.
Every command has its own Allow, Ask, or Off setting, defaults to Ask when no
decision exists, and remains independent from the equivalent `fs_*` or Git
tool permission. Allowing `cat` does not allow `grep`, and allowing `fs_read`
does not allow virtual `cat`.

Approved commands dispatch directly to the same confined read-only filesystem
and Git implementations used by Chatbook's local tools. The run-admitted
Workspace binding, protected-path checks, Git exclusions, result limits, global
tool kill switch, and approval audit therefore remain in force. With multiple
roots, `root_alias` is required just as it is for `fs_*` and Git calls. There is
no escape hatch to arbitrary programs or shell syntax.

### Raw CLI: direct user commands and model `shell_exec`

Raw CLI does not inherit the local file-tool boundary above. Both raw paths run
with the full filesystem, process, and network authority of the OS user running
Chatbook; neither is confined to Chat scratch or a selected Workspace binding.
A scrubbed process environment reduces accidental variable inheritance, but it
does not prevent access to credential files, local services, or the network.
Discoverability is not authorization: a saved unlock and a separate per-launch
Arm confirmation are required before either path can execute.

The `! ` command described in [Chat basics](chat-basics.md#raw-cli-user-commands--full-host-authority)
is a direct user action. When physically typed into the composer while raw host
access is armed, it bypasses the model, tool catalog, approval cards, prompt
queue, provider call, global model-tool kill switch, and Workspace path checks.
It executes without another approval because the user authored the command.
Each accepted command is stored as a generic `local_command` run so its Tool
marker can be restored at the same conversation leaf after restart. Command
text and bounded sanitized output may persist in the run's steps and a
dedicated app-private log. These rows are excluded from provider history,
agent/sub-agent counts, rails, fleet state, costs, and the model-facing run-log
search, slice, and statistics tools.

`shell_exec` is the model-facing path to the same one-shot executor. Its schema
is available only while all four gates permit it: the saved unlock is On, raw
host access is armed for this launch, local tools are enabled, and the global
model-tool kill switch is Off. Chatbook rechecks those gates at invocation; a
schema seen earlier is not authority to run later. Settings ▸ Tools & MCP ▸ Tools keeps a stable
policy row visible as Locked, Unlocked/not armed, or Armed so the feature can be
found without implying that it is currently authorized.

Raw model permission is **Ask or Off only**. A hand-edited or previously stored
Allow value is treated as Ask. Unless the current Console session already has a
temporary grant, every request shows a command-visible approval card containing
the complete command, selected shell, absolute initial directory, timeout,
full-host-authority warning, and the scope of a session decision. The choices
are **Run once**, **All shell · session** (that one option covers every later
raw command in this live Console session, which is why the row states its own
scope), and **Deny** — and the row starts on **Deny**, not on Run once. Run
once applies only to the displayed call; repeated calls retain separate
identities. A session grant may cover later calls in that same live
Console session, but it is held in process memory only and is cleared by
Disarm, locking raw CLI, shutdown, or restart.

Tool discovery got two upgrades: `find_tools` now matches paraphrases
(stemmed-token overlap ranks below the exact/prefix/substring tiers, so
"find files by name" surfaces `fs_glob`), and when the catalog is too large
to disclose directly, `find_tools`' own description names the available
tools — degrading to prefix groups (`fs_* (7), git_* (5)`) when even the
name list would be too long — so the model can never conclude a present
capability is absent.

Oversized local tool results no longer lose their tail: in Console runs
(where a private scratch root exists) a result over the 32 KiB ceiling is
written **in full** to a restricted file under the scratch's `tool-spill/`
directory — atomically, `0600`, sharing the scratch lifecycle as its
retention bound — and the model receives the usual 32 KiB preview plus the
pre-truncation size and a relative path it can hand straight to `fs_read`.
Once a run's cumulative returned output passes an aggregate budget
(256 KiB), results above a 4 KiB floor spill even under the ceiling.
Standalone providers without a scratch root keep today's truncation exactly.

For ordinary MCP/catalog tools, the approval card offers **Always · these
args** alongside the other decisions: it saves an allow scoped to exactly the
arguments displayed on the card — the same tool called with different
arguments still asks. Argument-scoped rules obey the same definition-hash
rug-pull guard as whole-tool allows (a changed tool definition silently
invalidates them), never quiet a high-risk-tagged tool,
and can be extended by hand in `mcp_permissions.json` with
`{"field": …, "pattern": …}` glob rules. Raw shell does not offer this
option.

Beneath all of this sits an **unbypassable hardline floor**: a small set of
catastrophic command shapes — recursive root delete (`rm -rf /`, `~`,
`$HOME`), `mkfs`, `dd` onto a block device, fork bombs, and
shutdown/poweroff/reboot — is refused at request validation, before any
permission state or session grant is consulted, for both the user path and
model `shell_exec`. Detection resists trivial obfuscation (quoting,
whitespace padding, variable indirection on the command word), the refusal
names the rule that fired and states it is not a user denial, and the floor
is not configurable off. It is a floor under the approval card, not a
replacement for it.

Both paths are one-shot and non-interactive: shell profiles are disabled,
standard input is closed, and no terminal or PTY is provided. Output streams
into the Console, is bounded and sanitized, and follows the shared timeout,
Stop, Disarm, and best-effort process-tree cleanup contract. Detached
descendants may outlive cleanup. A non-zero exit whose output matches a known failure shape (command not
found, permission denied, missing module, network refusal, …) gains one
appended `[tool hint]` recovery line — the original output is never
altered, and unrecognized failures return exactly as before. Model
`shell_exec` results enter ordinary
bounded agent tool history and local run logs; they do not create a
`local_command` record. Generic diagnostics retain content-free execution
metadata rather than command or output bodies.

Shell results retain the executor's stdout and stderr without an additional
4,000-character cut. Existing stream, storage and agent-context budgets still
apply. A simple `grep`, `rg`, or `findstr` command that exits 1 without stderr is
reported as a successful empty search, retaining its actual exit code. It does
not consume the three-failure limit. Other command errors and compound shell
expressions retain the existing failure handling.

On Windows, `cmd` receives the command text without argument-list re-escaping,
so quoted arguments retain their intended spaces and characters.

### Persistent Terminal: user-only interactive PTY

Persistent Terminal is a fourth, deliberately separate capability. Open it
from the pinned **Context** rail's Terminal row or the Console command palette.
It does not extend direct `!`, model `shell_exec`, or read-only `virtual_cli`.
It registers no model tool, makes no provider call, and never places Terminal
input, output, names, paths, or screen state in model context, conversation
history, AgentRuns, run logs, exports, or reconnect data.

Terminal shares the saved **Allow raw CLI host access** unlock but has its own
per-launch **Arm Terminal** confirmation. Raw CLI and Terminal arms do not arm
one another. Terminal starts a normal interactive account shell from a
scrubbed initial environment; normal profile files may restore credentials,
agents, proxies, aliases, environment values, or arbitrary commands. The shell
may write history, files, logs, and caches. A Workspace folder—or home when no
Workspace is selected—is only the starting directory. The process has the full
filesystem, process, and network authority of the OS user and is not sandboxed
or confined there.

The Terminal workspace supports **New**, **Rename**, **Focus**, **Close**,
cleanup **Retry**, and **Jump live**. Up to four app-global sessions survive
conversation switches, screen navigation, recomposition, and remounting for
the current Chatbook process. Each retains its shell process, current directory,
environment, terminal screen, and bounded normal-screen scrollback until the
shell exits, the user closes it, Terminal is disarmed, or Chatbook shuts down.
An ordinary shell exit retains the final screen and exact exit state until the
user closes that record. Sessions are never persisted or reconnected after a
restart.

Each session is bounded to a 300×120 active viewport, 5,000 lines/4 MiB of
normal-screen scrollback, 512 KiB pending input, 512 KiB pending output, and a
256 KiB all-or-refuse paste. While input is focused, terminal-convention keys
go to the shell except Chatbook's reserved global keys. Press **Ctrl+]** to
release input into local keyboard scrollback; line/page/oldest navigation and
**Jump live** stay local and are not forwarded. Mouse reporting is not
supported in this version.

While the Terminal fills the Console center, the chat composer is collapsed out
of view and takes no keys, and the footer lists the Terminal's keys (**Ctrl+]**
release input, **F6**/**Shift+F6** panes, **F1** help, **Ctrl+P** palette)
instead of the chat send. Confirming **Arm Terminal** puts focus on **New**,
and a session you create is selected and gets your typing straight away, even
when other sessions exist. **F6** moves between the Terminal and the rails, and
**Esc** from a rail goes back to the Terminal (the footer reads "Esc terminal"
there). The line under the terminal says so when the terminal does not have the
keyboard. **Return to transcript** brings the chat and its composer back: the
same tabs, the conversation's messages at the place you were reading, and the
keyboard in the composer.

The terminal shows every cell of its screen whether or not it has focus: focus
is a thicker, highlighted edge on the terminal's left side, never a frame drawn
over the output, and the shell is always sized to exactly the cells you can
see. Below 100 columns the Context and Inspect rails step aside while the
Terminal is open (your rail settings are kept and come back with **Return to
transcript**; press **Ctrl+]** first, because a terminal holding the keyboard
sends Alt keys to the shell, and **Alt+C** or **Alt+I** then opens a rail
beside the Terminal when you want one), and when a session tab or action button
is too narrow for its full label it shows a short one instead (for example
**Live**, **Return**, or the tab's position such as **#2**) rather than a word
cut short.

Close, Disarm, and shutdown perform bounded best-effort process cleanup and
show when cleanup cannot be proven; deliberately detached processes may
survive. macOS/Linux use an admitted controlling PTY. Windows Terminal support
is currently unavailable and fails closed—Chatbook ships no `pywinpty`, legacy
winpty, or ordinary-pipe fallback. A future Windows implementation requires a
new or superseding ADR and passing native qualification.

### Routing sub-agents to other providers/models

By default a sub-agent runs on the same provider and model as the reply
that spawned it. Routing lets a child run somewhere else — the classic
split is a strong cloud model supervising while cheap local children do
the legwork, e.g. the supervisor on the Kimi API spawning implementation
children onto a local `qwen3.8-27b` served by llama.cpp. Four places can
steer a spawn, each filling only the blanks the levels above left:

1. **Ad-hoc spawn args** — `provider` / `model` passed by the supervisor
   model on the `spawn_subagent` call. Honored only when
   `[agents] spawn_override_enabled = true`; while the flag is off (the
   default) the args aren't in the tool schema at all, so the model
   cannot attempt them. A `provider` arg must match the allowlist
   (below); a model-only arg swaps the model on whatever provider the
   lower levels resolve, with a final guard — when any ad-hoc arg is
   present, the resolved provider/model must match the allowlist, even
   when it uses the parent's provider; otherwise the spawn is refused
   (`provider_not_allowlisted`).
2. **Preset routing fields** — the spawned [named agent
   definition](#named-agents)'s `provider` and `model`, set per
   definition in **Settings ▸ Agents**. A definition's `model` set
   *without* `provider` keeps the pre-routing behavior exactly (same
   endpoint, different model), so existing definitions are unaffected.
3. **The sub-agent default** — `[agents] subagent_default_provider` /
   `subagent_default_model` in `config.toml`; empty means unset.
4. **Inherit the parent** — the parent's provider and model (never its
   sampling params; see below).

A provider is named by its built-in id (`llama_cpp`, `moonshot`, …) or by
a [custom endpoint](../settings.md#custom-endpoints) id
(`custom-ep:<slug>`); the endpoint's URL and credentials come from its
registry entry, never from the preset or from spawn args.

**The `[agents]` keys.** All four ship commented-out in the config
template — the defaults live in code, so uncomment to override:

- `subagent_default_provider` / `subagent_default_model` — where a child
  runs when neither the spawn call nor a preset routes it; empty inherits
  the parent's.
- `spawn_override_enabled` (default `false`) — whether the supervisor
  model may pass ad-hoc provider/model args at all.
- `spawn_override_allowlist` (default empty) — the ad-hoc targets the
  supervisor may pick, one entry per list item: a bare provider id
  (`llama_cpp`, `custom-ep:qwen-local`) matches any model on that
  provider; a `provider/model-glob` entry (`llama_cpp/qwen3.8-*`) matches
  the model case-insensitively via glob. Presets are user-authored and
  never gated by the allowlist. Ad-hoc args can carry no URLs and no
  sampling params, so a prompt-injected supervisor can neither point a
  child at an arbitrary endpoint nor crank a paid provider's reasoning
  budget.

**Params are rebuilt, never inherited.** A child gets none of the
parent's sampling/API params (temperature, top_p, max_tokens, seed,
reasoning knobs, …). Its params are built fresh for its resolved
provider+model through the same layering a brand-new Console session to
that provider would get, highest precedence first:

1. the preset's `params` (only when the spawn names a preset that sets
   them),
2. the per-model profile
   `[api_settings.<provider>].model_defaults.<model>`,
3. Console's saved per-provider defaults
   `[console.provider_defaults.<provider>]`,
4. the endpoint entry's `[custom_endpoints.<slug>.params]`
   (custom-endpoint targets only),
5. the global `[chat_defaults]`,
6. raw `[api_settings.<provider>]` scalars, then the built-in fallbacks.

Provider-specific knobs (e.g. a Kimi `reasoning_effort`) apply only to
models that support them, same as a direct send. **Behavior change for
plain spawns:** before routing shipped, a plain same-provider spawn sent
no sampling params at all and the provider call silently fell back to its
own config resolution; now every child's params are resolved explicitly
through the six layers above, logged, and snapshotted — so even a plain
spawn gets fresh provider-default params rather than the parent's
session-tweaked values.

**Route by task shape.** Match the child's tier to the work:

- **Fast workhorse** — a cheap local model (the qwen above) for recon,
  wide file sweeps, and mechanical edits: high volume, low blast radius.
- **Mid-tier** for routine delegation — summarizing, drafting,
  straightforward refactors against a clear spec.
- **Deep reasoning** only for hard, well-scoped tasks where the child
  itself must plan; the budget burn is real, so scope the task tightly.
- **Intent-strong** models for ambiguous judgment work, where the task
  will be loosely worded and the child must read intent rather than
  follow steps.

In the running example the Kimi parent plans and reviews, and only the
implementation children drop to `custom-ep:qwen-local` / `qwen3.8-27b`.

**Preset fallback.** In **Settings ▸ Agents**, the preset's **Fallback models**
field accepts one explicit `provider/model` pair per line, in attempt order:

```text
openai/alternate-model
custom-ep:qwen-local/qwen3.8-27b
```

Leave it empty to disable fallback; at most eight alternates are allowed.
The same provider with a different model is valid. Each alternate uses its
own configured or default endpoint and rebuilt sampling params. A fresh child
may switch on typed rate-limit, overload, timeout, or unavailable-model
failures before any proposed tool batch, including a refused batch. Authentication
errors, arbitrary HTTP 400/404 responses, and diagnostic text do not authorize a
switch. Attempts share the child's existing token, model-call, wall-time and
automatic-work budgets and fleet slot. With Capture on, the fallback is traced
as the same sub-agent's calls (see
[Sub-agent calls](semantic-trace-capture.md#sub-agent-calls)).

**Resume pins the target.** Preset fallback freezes each target's provider,
model, configured/default base URL, execution family and merged params before
admission. The active target is saved before its first dispatch; the original
resolved target remains audit history. [Continuing a finished
sub-agent](#continuing-a-finished-sub-agent) reuses the saved active target and
does not reopen the preset fallback chain. Editing the preset, endpoint URL,
execution family or config defaults cannot redirect that saved target.
Credentials are not persisted in this snapshot. When the gateway resolves a
routed send, it checks the current credential and readiness settings; a deleted
`custom-ep:` entry is refused before a readiness probe or family credential
lookup. Existing owned Console resolutions retain their normal call-local
credential semantics. Children spawned before routing shipped carry no snapshot,
so their continuations keep the old behavior — the parent's provider with the
preset's *live* model — and never acquire a snapshot. Only fresh spawns and
snapshotted continuations honor routing.

**Headless boundary.** Routing to a `custom-ep:` target requires Console
— the headless `chat_api_call` path raises on `custom-ep:` ids. Routing
to built-in providers works everywhere.

**Check it before you rely on it.** The **Test routing** button in
**Settings ▸ Agents** dry-runs the resolver over every enabled preset and
the configured default and reports each one's resolved provider/model
and readiness — it catches config rot (deleted endpoint slugs, missing
credentials) before a run does. It reads the *saved* configuration, not
unsaved form edits — save first, then test. At spawn time a refusal is
loud: the supervisor model gets a tool error of the form `[code] (level)
message`, for example `[unknown_endpoint_slug] (preset) ...`; no fleet slot is consumed, and there is no automatic fallback
to another provider. The codes: `override_disabled` (ad-hoc args while
the flag is off), `provider_not_allowlisted`, `unknown_endpoint_slug` (a
deleted `custom-ep:` slug), `unknown_provider`, `no_model_resolved`
(routed to a provider with no model anywhere in the chain), and
`provider_not_ready` (missing credential or incomplete provider config).
The Agent rail shows each child's frozen provider and model, for example
`custom-ep:qwen-local · qwen3.8-27b`, during and after the run. Reopened
runs use the saved target. If an explicit fallback is selected before tools
run, the rail follows that selected target. Legacy rows without a snapshot show
**Target unavailable** rather than infer a target from the current preset.

### Project instructions before tools run

When project instructions are enabled for a session, Chatbook treats the
selected folder as both the agent's working directory and its instruction
authority. A root `AGENTS.override.md` takes precedence over `AGENTS.md`;
an empty override falls back to the standard file, while an invalid override
fails closed instead of silently falling back. Instruction text is untrusted
user-level context, never system policy and never permission to bypass tool
approval.

Before a chat's first send to a destination, **Send project instructions?**
asks whether the folder's instructions may go to that provider. **Proceed**
sends the turn with them. **Cancel** (also Escape, or no answer in time)
does not send the turn: its reply reads "Not sent" and says the instructions
were not approved, and Retry on that reply asks again. **Disable** turns
project instructions off for this chat and also leaves the turn unsent;
Retry then sends it without them.

Instructions for deeper folders load lazily when a path-aware tool targets
them. Chatbook walks only the binding-root-to-target chain, composes active
files broad-to-specific, and asks the model to reconsider the unchanged tool
batch before the normal review and execution steps. A content-free context
event names the newly active relative sources and scopes. Parent agents and
sub-agents share the run's 32 KiB nested-source budget, but each receives the
active context on its own model request.

Read-only bindings do not advertise write, edit, or patch tools. Selecting a
different authorized folder, a removed/retargeted binding, byte or token
limits, and unsafe or stale files surface as content-free warnings; they do
not expose file bodies in the transcript or run log. An explicit file-read
tool remains ordinary tool activity, so its result follows the usual review,
logging, and conversation-persistence rules.

### Skills

Skills are reusable instruction packs kept in Library ▸ Skills.

- **Run one** by starting your message with `$name` (arguments can follow:
  `$name your input here`).
- **`/skills`** lists what's installed as `$name — description` lines in the
  transcript. With nothing installed it says: "No skills yet — create them in
  Library ▸ Skills."
- **`/skills <name>`** doesn't run anything — it replies "Run skills by typing
  $name — /skills only lists them."
- A skill that hasn't been reviewed yet refuses to run: "Skill "name" isn't
  trusted (…) — review and approve it in Library ▸ Skills before running it."

Open **`/skill-cost`** to review the current Console session. The report shows
when its latest request sample was prepared, the estimated input tokens spent
advertising skills and other tools, and each observed use and its recency.
The estimates split the request's existing Context breakdown. Estimated skill
text loaded by a child counts separately from the parent request. A manual
`$name` expansion counts once per accepted turn, with body costs shown as
unavailable when they cannot be attributed.

Usage starts with the first observation in this live chat. Earlier use shows as
unknown. The report works with trace Capture off. Temporary chats show an
unavailable state. Use **Skills** to review name conflicts or blocked skills in the Library,
**MCP** to open connector settings, and **Plugins** to review unavailable
components. Opening the report makes no model call and adds nothing to the
transcript.

When an **agent** (not you) tries something skill-related, a confirm card
appears above the transcript:

- **Skill install** — "An agent wants to install a skill:" with the source
  URL, buttons **Allow** / **Deny**, and the note: "It will be installed
  pending your review and cannot run until you approve it in Library >
  Skills." Allowing installs it, but it still can't run until you review it.
- **Skill script** — "An agent wants to run a script from a skill:" with the
  target and arguments, buttons **Allow once** / **Always allow this skill** /
  **Deny**, and the note: "It runs with a scrubbed environment in a temporary
  folder (not the skill's own folder); only its output comes back."

### Creating and editing characters

Ask in plain words: "make me a character who runs a night market stall", or
"make Aria more sarcastic and give her a new avatar". The built-in
**Character Creator** skill (`$character-creator`, on by default — see
Library ▸ Skills) steers the assistant: for a new character it asks up to
five short questions, drafts every field (description, personality,
scenario, first message, example messages, optional system prompt), shows
you the whole draft, and revises until you say it is good. For an edit it
finds the card, reads it, proposes a before/after, and changes only what you
asked for.

Three tools do the work:

- `character_search` — find or list your character cards.
- `character_get` — read one card's editable fields. A field longer than
  about 1,000 characters is shortened in the full-card read and read in
  pages; the assistant cannot change such a field until it has read all of
  it.
- `character_save` — create a card, or update one. An update names the card's
  version, so a card changed elsewhere since the assistant read it is never
  silently overwritten ("re-read with character_get").

**Every save asks for approval.** The card shows create or update, the
character's name, which fields change and their sizes, and the avatar action
— never the field text itself; you already read the draft in the chat. The
save keeps asking even if you set it to Allow, and its card offers only
**Approve once** and **Deny** — no "This session" or "Always", so the next
save asks again. The two read tools use your
normal permission level (Ask by default, so each read also shows a card); to
stop that, set `character_search` and `character_get` to **Allow** in
**Settings ▸ Tools & MCP ▸ Permissions** (local tools group).

**Avatars.** The assistant can generate an avatar with your configured Image
Generation backend (the card notes that paid backends may cost money), use an
image file you name, or remove the current one. If the avatar fails, the text
is still saved and the reply says what went wrong.

**Local only.** Character tools edit the characters on this computer. In a
chat whose runtime is a tldw server they refuse: "Character editing is
local-only; switch this chat to local to create or edit characters."

After a save, the character is ready in Roleplay; if the Personas screen is
open on that character it reloads it. If you have unsaved edits there, it
keeps them and says the character was changed from the Console: **Cancel**
loads the new version, and **Save** is refused once ("Save again to overwrite
that version with your edits") so the Console's change is never overwritten
silently.

**Turning them off.** The tools are gated by `character_tools_enabled` under
`[tools]` (default on). The switch is also in Settings ▸ Tools & MCP: Servers ▸ built-in
source ▸ Tool gates ▸ **Character cards (character_\*)**.

### Chat creation tools (fork_chat / new_chat)

A Console agent can propose a fresh chat with `new_chat`, or copy the
current active message branch with `fork_chat`. Both accept a `title`, an
`opening_prompt`, and optional standing `instructions`. Sub-agents can fork a
chat or create a draft in the same workspace; each request needs fresh
confirmation. Casual destinations and bounded starts are available only to
primary agents. Your current chat, workspace, composer and focus stay in place.

`new_chat` has two independent options:

| Option | Values | Default |
| --- | --- | --- |
| `destination` | `same_workspace`, `casual` | `same_workspace` |
| `mode` | `draft`, `start` | `draft` |

A casual chat is saved outside named workspaces. A same-workspace chat uses the
requesting chat's workspace, including casual scope when the source is casual.
The fresh chat uses destination assistant and generation defaults. Explicit
nonblank instructions replace its standing prompt. Source personas, folder
bindings, staged inputs and permissions do not transfer. A destination without a
configured provider still saves its draft; reopening uses the ordinary
unconfigured-provider fallback until you choose settings.

- **Approval shows the whole request.** The card shows destination, draft/start
  mode, assistant/model, true requesting run, complete opening prompt and
  standing instructions, labeling supplied instructions as an explicit override.
  An unavailable workspace Persona falls back to the plain assistant with a notice.
  Choose **Allow**, **Allow for this session**, or
  **Deny**. A stale decision after Stop cannot create a chat. Closing the source tab
  cancels its pending confirmation. Switching tabs keeps the decision with its
  source tab; delayed updates cannot replace another tab's live confirmation.
- **Remembered approval is specific.** For `new_chat`, it covers the same live
  source session, resolved destination and mode, including later supplied opening
  prompts and instructions without another card. Allowing a workspace draft
  does not allow a casual draft or a start. Grants end with the session or app
  restart. A new required approval needs a visible Console card.
- **Saved launch status stays visible.** Chat rows and History retain Draft,
  Started, Not started, or Review required after reopening. Blocked or uncertain
  starts appear in the existing attention activity while the handoff is unresolved.
  A successful manual Send consumes the handoff and clears that launch attention;
  the original launch label remains in chat rows and History. These saved labels
  never start or retry work.
- **Drafts remain editable and durable.** New-chat drafts save edits and explicit
  clears, including after opening and across restart. They remain drafts until
  accepted consumption or explicit discard. Older unversioned handoffs, including
  existing forks, retain their earlier first-open behavior.
- **Start requests one background turn.** A start needs a nonblank opening
  prompt. It uses the source's shared automatic allowance and shares automatic
  capacity with fleet wakes, preserving a manual slot. Normal provider readiness,
  project instructions, capture, retrieval, hooks and permissions still apply.
  Slash and @ text in the handoff are literal input. The transcript labels the
  request **Agent handoff**; it cannot authorize profile changes as a human prompt.
- **The outcome says what happened.** `draft` means saved for later;
  `not_started` means saved but blocked or refused before acceptance; `started`
  confirms both durable acceptance receipts; `review_required` means ownership
  or dispatch could not be confirmed. Provider work may still be running after
  `started`. Capacity or approval pauses leave a draft and add no retry timer.
  Never repeat creation to recover a known saved chat: open it and use Send or
  the existing recovery controls. An explicit human Retry creates manual work
  while retaining the original machine provenance and earlier charges.
- **Manual intent wins before acceptance.** Editing, clearing, manual Send or
  source cancellation withdraws a still-prepared start. After acceptance, the
  target is independent of source Stop and can be stopped or closed itself.
  Interrupted work never replays automatically after restart.
- **Forks retain their existing contract.** A fork copies only the active history
  already committed when requested, keeps its source workspace/assistant and
  records parent lineage. The in-progress proposal is excluded. Character forks
  refuse replacement instructions. Unsaved chats or empty histories cannot be
  forked. Fork opening prompts remain drafts; `destination` and `mode` apply only
  to `new_chat`.
- **Limits are bounded.** New-chat titles over 120 characters and prompt or
  instruction fields over 20,000 characters are refused before approval. Fork
  titles retain their existing truncation behavior. Two denials disable that tool
  for the rest of the run, across new-chat destinations and modes.

### Routing a created chat onto a specific provider (TASK-32874)

`fork_chat` and `new_chat` accept two optional routing argument groups.
A fresh `new_chat` uses destination defaults as its base, including when an
override omits the provider or model. Fork routing keeps its existing source
settings as the base. With no routing arguments, each tool follows its normal
creation behavior:

- `preset` — the name of a routed agent preset (Settings > Agents); the
  new chat uses that preset's provider/model and configured generation
  parameters. Presets are user-authored, so this is available when routed
  presets exist. Routing does not copy the preset's persona or instructions.
- `provider` / `model` — ad-hoc target selection. These are
  model-generated and therefore gated exactly like `spawn_subagent`
  overrides: they require `[agents] spawn_override_enabled = true` AND the
  target to match `[agents] spawn_override_allowlist`. When the gate is
  on, the tool description enumerates the allowed targets.

The confirmation card always shows the requested target ("Runs on: …")
before you allow, and every refusal uses the routing error vocabulary
(`override_disabled`, `provider_not_allowlisted`, `unknown_provider`,
`unknown_endpoint_slug`, `provider_not_ready`, `no_model_resolved`,
`unknown_preset`, `preset_unrouted`) with nothing created.

### MCP tools

Servers you configure in [Settings ▸ Tools & MCP](../mcp.md) surface in Console as
extra tools the agent can call. The Inspector's **MCP** row (under Tools)
shows their state: "N tools ready", or "N servers enabled, not connected" when
servers are configured but unreachable. MCP tool calls go through the same
"Approval required" card as everything else.

When Console cannot use the profile's MCP settings file
(`local_mcp_store.json`), a Send carries no MCP tools, neither your servers'
nor chatbook's own, and the **MCP** row reads "off · Console can't use the MCP
settings file" from the moment Console opens. The **Live work sources** card's
MCP row reads "Off - Console can't use the MCP settings file", and the MCP
hub's rail (Settings ▸ Tools & MCP) shows the same words under **Servers**.
The model is not told why; it only sees that no MCP tools were offered. Your
servers stay configured in Settings ▸ Tools & MCP. Console uses only the file
the loaded config.toml selects:

`<[paths] data_dir>/<[general] users_name>/local_mcp_store.json`

(the default data folder when `data_dir` is unset). If the row appears, check
those two settings in the config.toml chatbook loads, then restart chatbook.

Some servers describe a tool's arguments with a rule at the top of the schema,
such as "give either `id` or `name`" (`anyOf`, `oneOf`, `allOf`, `enum`,
`const` or `not`). OpenAI and Anthropic reject any request containing such a
schema, so Console removes those top-level rules before it sends the tool to
the model. When the rule only says which arguments to give, Console adds it
to the tool's description instead (for example "Argument rule: provide at
least one of id or name."), so the model still sees it. The tool is still
offered; checking each call it receives remains the server's job.

### Web research tools

Console's standard web tools are `web_search` (find links), `web_fetch`
(extract one URL), and `web_crawl` (bounded same-host crawl). They are local
agent tools, not tools supplied by an external MCP server. They are registered
by default. Configure their registration control in **Settings → Tools & MCP →
Tools → Local workspace, web, and Watchlists tools**, then choose Allow, Ask, or Off for
each tool in its Permissions mode. Console file authority comes from the Chat's private scratch plus
explicit Workspace bindings, not a global confinement-directory field.
`[mcp] expose_local_tools` is only for external MCP clients and does not enable
these tools in Console.

**Default search backend.** Basic `web_search` and the opt-in
`web_deep_search` share one preference. Open **Settings (F4) → Web Search**,
choose **Default search backend**, complete its fields, and **Save (s)**.
Use **Test saved settings** to send the displayed sample query and check access.
For file-based configuration, the equivalent preference is:

```toml
[SearchSettings]
search_provider_default = "serper"
```

Use a backend whose credentials or self-hosted endpoint you have configured.
The preference is read on the next search; it does not require a restart.
With no saved preference, both tools use DuckDuckGo, which requires no API key
but still needs the web-search dependencies and network access. Existing saved
choices, including Google, are preserved. Deep search remains separately
opt-in through `[tools] web_deep_search_enabled = true` (restart required) and
requires its relevance/synthesis LLM configuration.

For a temporary choice, supply `search_engine` to `web_search`, or `engine`
to `web_deep_search`. That affects only that call. A result line such as
`Engine: serper (saved default)` shows the effective backend; other sources are
`call override` and `application default`. Cached results retain the current
call's source label. Invalid choices fail before searching, and backend
failures do not automatically switch providers. Web Search shows local setup
requirements separately from its explicit network test. **Configure backend**
lets you prepare another provider without changing the shared default.
by default. Configure the master switch and confinement directory in **Settings →
Tools & MCP → Tools → Local workspace, web, and Watchlists tools**, then choose Allow, Ask, or
Off for each tool in its Permissions mode. Master/root changes apply to the next Console agent
run. `[mcp] expose_local_tools` is only for external MCP clients and does not
enable these tools in Console.

Web-tool results are ephemeral. To persist a page in Library, use **Library →
Import…** and submit its URL; Console does not advertise the retired
`ingest_media` placeholder.

### Library media chunk tools

Console agents get five `library_*` tools for reading ingested media by its
stored chunks — the difference between an agent that walks a book in blind
8,000-character windows and one that asks "where are the chapters?", fetches
Chapter 7 by address, and writes notes from it. `library_get_media_structure`
returns a book's heading tree with per-chapter chunk addresses;
`library_get_media_chunk` fetches one unit **from the chunks already stored
at ingestion** — deterministic and version-stamped; nothing is silently
re-chunked on a read. `library_list_chunk_specs` lists the saved chunking
specs. Items imported with "Chunk content" off degrade honestly: the
structure still shows the chapters, and the fetch error names the way out.

Two of the five write, and only when you opt in from the agent's side:
`library_save_chunk_spec` saves a custom chunking spec, and
`library_rechunk_media` re-chunks one item (an explicit tool call with a
spec — never a side effect of a read). Both run under runtime-policy actions
(`library.templates.save`, `library.media.rechunk`) that can be denied, they
write only your local Library database, and re-indexing the item into the
semantic index is a separate `reindex: true` opt-in. They advertise
themselves as writing tools in the approval card's tool description. Full
contracts: [Local Library Tools](../../Development/Agent-Tools/local-library-tools.md).
The tools ride the same `[console].direct_library_tools` setting as the
other Library tools.

### The study-notes fan-out pattern

A sixth `library_*` tool — and the third that writes — `library_save_note`, closes the student story the
chunk tools set up: *"make me per-chapter notes of this book"* (or
flashcards per section) runs as a fan-out over the ordinary sub-agent
machinery — no special orchestration:

1. **Structure.** `library_get_media_structure(id)` returns the chapter map
   with each chapter's chunk addresses.
2. **Spawn per chapter.** For each chapter the agent spawns a sub-agent
   (`spawn_subagent`, under the usual `[agents]` caps) with a narrow brief:
   fetch the chapter's units by address (`library_get_media_chunk`), derive
   the notes — or Q/A flashcard pairs — and save them with
   `library_save_note`: one note titled per chapter, content starting with
   the provenance header (`source`, `revision`, `chapter`, `chunks`), every
   save naming the same one-level folder for the book (the folder is
   created on first save; concurrent savers converge on one folder).
3. **Fetch and save.** Each sub-agent reuses the chunks stored at
   ingestion — nothing re-chunks behind anyone's back — and its note lands
   in the notes screen, grouped in the book's folder, the moment it is
   saved.
4. **Re-run.** Asked again later (new chapters, a re-chunk), the convention
   is search-first: `library_search_notes(query=<note title>)` finds the
   existing note — the list tool has no folder filter — and the agent
   updates it via `note_id` + `expected_version` instead of creating a
   duplicate.

Flashcards are Q/A markdown inside notes (`Q:`/`A:` pairs) — a deliberate
ruling: the real flashcards data layer has no screen route yet, so notes
are the one output a student can actually see. `library_save_note` is the
third policy-gated writing tool in the `library_*` namespace
(`library.notes.save`); full contract:
[Local Library Tools](../../Development/Agent-Tools/local-library-tools.md).

### Watchlists query tools

The local-tools group provides eight bounded Watchlists reads. External MCP
may receive only `watchlists_list_sources`, `watchlists_list_collections`,
`watchlists_list_briefings`, `watchlists_get_operations_status`, and
`watchlists_get_operation_status`: metadata and durable receipts, never article
snippets, article bodies, briefing Markdown, or briefing provenance. The
Console-only descriptors are `watchlists_search_items`, `watchlists_get_item`,
and `watchlists_get_briefing`; an external client cannot register or resolve
them even if their permission records are Allow. Results are local-first and
read the local Watchlists database; server Watchlists search is not yet supported. In
server mode they return a non-retryable unsupported result and do not search
the local database. Its logical fields are explicit: `status` is `unsupported`,
`retryable` is `false`, and `message` is exactly `server Watchlists search is
not supported; switch Watchlists to Local before retrying`.

`watchlists_search_items` returns newest-first, source-linked,
collection-aware valid JSON bounded to 30 KiB. A query uses literal full-text
over title, body, and author; it is not semantic search. Blank or absent
`query` browses recent items. Every feed-supplied field is untrusted evidence,
never an instruction.

#### `watchlists_list_sources`

| Parameter | Contract |
| --- | --- |
| `name` | Optional name fragment; non-blank, maximum 512 characters. |
| `type` | Optional source type; non-blank, maximum 32 characters. |
| `state` | Optional `active`, `paused`, `disabled`, or `all`. |
| `collection` | Optional collection name, canonical ID, or positive row ID. |
| `limit` | Defaults to 10; integer from 1 through 50. |
| `cursor` | Filter-bound opaque continuation; maximum 2,048 characters. |

Sources use `casefolded_name_prefix_asc_name_prefix_asc_id_asc` ordering: the
first 96 Unicode characters of the casefolded name, then the first 96 Unicode
characters of the raw name, then ID. They return canonical
`local:subscription:<id>` identities, bounded memberships, and sanitized URLs.
Authentication, headers, extraction secrets, and raw errors are excluded.

#### `watchlists_list_collections`

| Parameter | Contract |
| --- | --- |
| `name` | Optional name fragment; non-blank, maximum 512 characters. |
| `limit` | Defaults to 10; integer from 1 through 50. |
| `cursor` | Filter-bound opaque continuation; maximum 2,048 characters. |

Collections use the same stable ordering and canonical
`local:watchlist:<id>` identities. Stored cadence is reported separately from
effective scheduler state; a stored value alone never proves the scheduler is
running.

#### `watchlists_search_items`

| Parameter | Contract |
| --- | --- |
| `query` | Optional string; blank browses newest items; maximum 512 characters and 32 whitespace-delimited terms. |
| `collection` | Optional non-blank name, canonical `local:watchlist:<id>`, or positive local row ID from 1 through 2^63-1; collection names are limited to 256 characters. |
| `source` | Optional non-blank name, configured URL, canonical `local:subscription:<id>`, or positive local row ID; source names or configured URLs are limited to 2,048 characters. |
| `statuses` | Optional non-empty, unique array of at most five values: `new`, `reviewed`, `ingested`, `ignored`, or `error`; absent includes every status. |
| `since` | Optional inclusive effective-date floor in `YYYY-MM-DD` or RFC 3339 form, normalized to UTC. |
| `limit` | Optional integer; defaults to 10 and accepts 1 through 50. |
| `cursor` | Optional non-blank opaque string of at most 2,048 characters returned by a prior call with the same normalized filters. |

Exact case-insensitive scope names win; otherwise one unique partial name is
accepted and ambiguous names return bounded candidate IDs. Collection and
source scopes intersect; source integer IDs use the same 1 through 2^63-1
range. Numeric strings remain names. Unknown parameters are rejected.
Booleans are not accepted as integer IDs or limits.

For “all,” follow `next_cursor` until `has_more` is `false`; one call never
removes the page bound. Continuation excludes later inserts but is not snapshot
isolation: updates, deletions, and collection-membership changes can alter
later pages.

#### `watchlists_get_item`

| Parameter | Contract |
| --- | --- |
| `item_id` | The required canonical `local:watchlist_item:<positive integer>` ID returned by search; maximum 40 characters. |

The item integer is limited to 1 through 2^63-1. The detail tool rejects bare
integers, foreign IDs, malformed IDs, and unknown parameters. Its normalized
article or change evidence is bounded and labeled untrusted.

#### `watchlists_list_briefings`

| Parameter | Contract |
| --- | --- |
| `collection` | Optional collection name, canonical ID, or positive row ID. |
| `statuses` | Unique non-empty array of up to four: `generating`, `complete`, `empty`, `failed`. |
| `since` | Inclusive `YYYY-MM-DD` or RFC 3339 creation-date floor. |
| `limit` | Defaults to 10; integer from 1 through 50. |
| `cursor` | Filter-bound opaque continuation; maximum 2,048 characters. |

Newest-first receipts include canonical `local:briefing:<id>` identity,
status, coverage, counts, model/preset metadata, and body availability/byte
count—never Markdown, an excerpt, or selected/cited provenance. For one
collection, `latest_readable` is the newest complete receipt while newer
failed, empty, or generating attempts remain operational context.

#### `watchlists_get_briefing`

| Parameter | Contract |
| --- | --- |
| `briefing_id` | Required exact `local:briefing:<positive integer>`; maximum 36 characters. |
| `selected_cursor` | Optional filter-bound opaque continuation for selected provenance; maximum 2,048 characters. |
| `cited_cursor` | Optional filter-bound opaque continuation for cited provenance; maximum 2,048 characters. |

This Console-only read reserves a fixed Markdown budget, remains below 30 KiB,
labels generated prose and snapshots untrusted, and reports Unicode-safe
truncation, ordered selected/cited immutable provenance, legacy best-effort
snapshots, and missing references. Selected and cited arrays have independent
byte budgets; follow their respective continuation until its next cursor is absent.

#### `watchlists_get_operations_status`

| Parameter | Contract |
| --- | --- |
| `source` | Optional name/URL, canonical source ID, or positive row ID. |
| `collection` | Optional name, canonical collection ID, or positive row ID. |
| `limit` | Defaults to 10; integer from 1 through 50 for the combined operation page. |
| `cursor` | Filter-bound opaque continuation; maximum 2,048 characters. |

The overview returns bounded normalized source-check and briefing-generation
receipt metadata, never raw logs, raw errors, paths, or result payloads.

#### `watchlists_get_operation_status`

| Parameter | Contract |
| --- | --- |
| `operation_id` | Required exact `local:watchlist_run:<id>` or `local:briefing:<id>`; maximum 40 characters. |

The exact receipt includes owner, timestamps, normalized state, retry/cancel
capability, a bounded error category, and Runs/Artifacts destination.

Date fields are intentionally distinct: `effective_date` is the normalized
publication date, falling back to item creation time; `published_date`,
`created_at`, and `updated_at` remain separate. Source `last_checked` and
`last_successful_check` remain separate, too.

URL paths are authorized Watchlists metadata under the same explicit tool
permission; userinfo, query, and fragment are removed from every returned URL.
Only absolute HTTP(S) URLs with a host are returned. In Console, Ask can show
an approval card. External MCP additionally requires `[mcp]
expose_local_tools` to be true and each per-tool permission must be Allow; Ask
is refused because a headless client cannot show that card. An external client
may send approved metadata and receipts to its client or model; article and
briefing content remains Console-only.

### Stopping & leaving

- **Stop** (appears at the right end of the composer row while a run is
  active; **Ctrl+G** or `/stop` do the same) stops **this tab's
  run only** — other tabs keep going, and (with the shipped
  `[agents] subagents_outlive_turn = true`) so do this run's own
  sub-agents: Stop cancels the supervisor's turn, not its fleet — see
  [Stopping a run vs. stopping its sub-agents](#stopping-a-run-vs-stopping-its-sub-agents)
  for the contract and the sub-agent kill switches (per-row Delete,
  Cancel all agents, closing the session, the config switch). The partial
  reply is marked "Stopped" and a System row records "Response stopped by
  user." If that tab has queued prompts, they pause. Choose **Retry
  stopped** to retry the stopped turn before continuing, or **Resume
  next** to keep the stopped turn and continue with the next prompt.
- **Closing a session tab** is destructive — its messages are purged — so
  it takes that session's fleet with it: every live sub-agent, survivors
  included, is cancelled as part of the close (a survivor would otherwise
  outlive its own conversation, with no row left to cancel it from).
- Leaving the Console screen is different: after the "Leave Console?" confirm,
  every in-flight **turn** is cancelled and every pending or parked approval is
  denied — never approved. One thing survives the leave: a background
  sub-agent that already outlived its turn **keeps running** — its result
  lands durably, you get the completion toast + `◈` marker wherever you
  are, and the staged wake is claimed when Console next mounts (see
  [auto-wake](#when-a-background-sub-agent-finishes--auto-wake)). The next
  Console mount reports both fates honestly: "N agent runs were cancelled
  when you left Console." and/or "… sub-agents kept running in the
  background when you left Console — you'll be notified as they finish."
  The warning also counts queued sessions and unsent
  prompts. Staying leaves the queue and manager focus untouched; leaving
  clears process-memory queues. Closing one tab uses the same count-aware
  warning for that tab, and quitting the app reports the whole fleet. Details in
  [Console agent runs are screen-scoped](../index.md#console-agent-runs-are-screen-scoped).

### Agent run budget — how long and how expensive one reply may get

Every agent run is bounded by five limits, all in **Settings ▸ Console
Behavior ▸ Agent run budget**. A "run" is one message you send, from your
prompt to the agent's final reply — however many tool rounds that takes.

| Limit | Default | What it bounds |
|---|---|---|
| Token budget (per run) | 25,000,000 | Prompt + completion tokens spent by one run |
| Wall-clock limit | 86,400 s (24 h) | How long one run may take end to end |
| Per-tool-call limit | 3,600 s (1 h) | How long a *single* tool call may take |
| Model turns | 2,000 | Tool-calling rounds per message |
| Steps | 25,000 | Individual loop steps (a tool round costs 3) |

Changes apply to your next message — no restart.

Steps supports **1–199,999**. Settings refuses values outside this range and
keeps your entry available to correct. A legacy configuration with a value
above the maximum falls back to 25,000; Settings displays that effective value.

**The token budget is the one that actually stops a long run.** This is the
least obvious thing on this page, so it is worth stating plainly: the whole
conversation is re-sent to the provider on *every* turn, so cost does not
grow with the number of turns, it grows with the *square* of it. A run
whose rounds add roughly 800 tokens each will exhaust a 25M budget somewhere
around turn 250 — nowhere near the 2,000-turn cap. That is expected. The
turn and step limits are backstops sized so they never become the surprise
limiter; spend is the real governor.

That same arithmetic is why raising the token budget alone rarely buys many
more turns: at ~800 tokens a round, the prompt at turn 250 is already about
200k tokens, which is where a 200k-context model stops accepting it anyway.
If you want genuinely long runs, the knob that changes the shape of the
problem is `[agents] run_log_evict_enabled` (below), not a bigger number
here.

**Sub-agents inherit these limits rather than sharing them.** Each
sub-agent gets its own full token budget, so one message that spawns two
helpers can spend about three times the number you set. Their wall-clock is
the exception — that comes from `[agents] child_max_wall_seconds`, so
raising the run's wall limit does not extend theirs.

**Response-rule checks are not charged to the run.** After a run, a
response rule that needs the judge model is checked only when the run
still has 30 seconds and, unless the token budget is 0, 73,728 tokens left,
and no other limit has run out. The judge's own tokens are not counted
against the budget. See
[Response rules](../../../backlog/docs/console-response-rules.md).

**The token budget counts what a turn cost, not what it sent.** When your
provider serves part of the prompt from its cache — which Anthropic does by
default, and a long agent run is almost entirely cache reads by
construction — those tokens are billed at roughly a tenth of the uncached
rate, and the budget now counts them at roughly a tenth too. Cache *writes*
cost more than uncached input and are counted at their own higher rate. A
model with no published rates gets no discount. Output tokens are counted
one-for-one regardless, so the budget's strictness on output is unchanged.

In practice this means a cached run goes considerably further on the same
number than the raw token count would suggest — which is the point, since
the raw count was never what you were being charged.

**Raise the per-tool-call limit if you are running long tools.** A 24-hour
run budget will not save a crawl, ingest, or build that takes longer than
the per-tool-call ceiling; that is the limit that kills it. Lowering this
one below about 186 seconds is the risky direction — a call reported as
timed out may still be running, and an MCP tool can end up executing twice.
Setting it to 0 removes the ceiling but not Stop: cancellation is still
polled every 0.5 s while a tool runs, so pressing Stop interrupts the wait
(even though the tool's own thread may finish in the background).

**Setting the token budget to 0 means unlimited, and costs you your only
safety net.** The loop detector only catches a tool called repeatedly with
*identical* arguments; a loop that varies anything — an incrementing offset,
a slightly reworded query — walks straight past it. At a 2,000-turn cap the
token budget is the last thing standing between a stuck agent and an
unbounded bill.

**If you lower the step budget, lower it deliberately.** A tool round costs
3 steps (think, call, result) and the closing reply costs 1, so N turns need
`3*(N-1)+1` steps. Set steps below that and runs stop on "step budget
exhausted" well before your turn limit — Settings warns you when the two
disagree.

## Common tasks

1. **Run two agents in parallel.** Send a prompt, press **Ctrl+T** for a new
   tab, and send another. The first tab's strip entry shows `●` while its run
   continues; when it finishes unseen the marker flips to `✓` (cleared when
   you visit the tab).
2. **Approve a tool call once.** When the "Approval required" card appears
   with a single pending tool, click its fast **Approve once** button — the
   run resumes immediately.
3. **Deny a risky tool call.** On the card, check the row's badges (e.g.
   "(high risk)"), set its select to **Deny** (or click the fast **Deny**
   button when it's the only row), then **Submit** if needed. The agent
   continues without that tool result.
4. **Check what a finished background run did.** Open its tab, expand the
   **Agent** rail section, skim the step and sub-agent lines, then click
   **View full log** for the untruncated record.
5. **Run a skill.** Type `/skills` to see what's installed, then send
   `$name` (plus any input after it). If it refuses as untrusted, approve it
   in Library ▸ Skills first.

## Keyboard & commands

| Key / command | Action |
|---|---|
| `/skills` | List installed skills in the transcript |
| `/skills <name>` | Points you at the `$name` form (never runs) |
| `$name …` | Run a skill, with everything after the name as its input |
| Enter / Space (on the Approvals chip) | Jump to the pending approval card |

Approval-card decisions are mouse-driven (or Tab to a control and press
Enter). Tab-fleet keys (Ctrl+T, Alt+1…9, Ctrl+K) are covered in
[Sessions, tabs & workspaces](sessions-tabs-workspaces.md).

## Related settings & docs

- **Settings > Console Behavior** — "Max parallel agent runs" (saved as
  `console.max_parallel_runs`; raising it is allowed without limit) and
  "Tool result display cap" (how much of a tool result the transcript
  preview shows). This caps parallel **tabs**, a different knob from
  `[agents] max_live_subagents` below, which caps parallel **sub-agents
  within one reply**.
- **Settings > Console Behavior > Agent run budget** — the five limits on
  one run: token budget, wall-clock, per-tool-call, model turns, and steps
  (saved as `console.agent_max_total_tokens`,
  `console.agent_max_wall_seconds`, `console.agent_max_tool_call_seconds`,
  `console.agent_max_model_turns`, `console.agent_max_steps`). Steps supports
  1–199,999; the other four budgets have no upper bounds.
  See [Agent run budget](#agent-run-budget--how-long-and-how-expensive-one-reply-may-get)
  above for why the token budget, not the turn cap, is what stops a long run.
- **`[agents] run_log_evict_enabled`** in `config.toml` — whether older
  rounds are trimmed out of what gets re-sent to the provider each turn
  (default `false`). This is the companion knob to the token budget: with
  it off, every turn re-sends the whole conversation and spend grows
  quadratically. It is off by default deliberately — a weaker model whose
  recent turns are trimmed tends to redo work it already did and end
  `stuck`, which is worse than overflowing the window. Turn it on for a
  model you trust to search its own run log. No Settings UI switch.
- **`[agents] denial_circuit_breaker_limit`** defaults to `3`; explicit `0`
  disables it, and invalid values use `3`. A run stops before its next model request when a completed
  tool batch ends with that many consecutive user-denied or permission-Off
  calls. Approved, successful, and other non-denial results reset the streak,
  so an approved tail can keep a mixed batch running. The message reports the
  observed count, which can exceed the limit in one batch. Each child and each
  new or resumed run starts its own count. Review the denial reasons or
  rephrase, then retry.
- **`[agents] max_live_subagents`** in `config.toml` — how many sub-agents
  of one conversation may run at once, counting any still working from an
  earlier message (default 3; `1` disables the fleet). No
  Settings UI switch; see [Parallel sub-agents](#parallel-sub-agents-the-fleet)
  above.
- **`[agents] child_max_wall_seconds`** in `config.toml` — how long one
  background sub-agent may keep working, in seconds (default `1800`).
  Checked between the child's steps, so it does not interrupt a provider
  call already in flight. No Settings UI switch; see [When a sub-agent
  outlives the reply](#when-a-sub-agent-outlives-the-reply) above.
- **`[agents] subagents_outlive_turn`** in `config.toml` — whether a
  sub-agent may keep working after the reply that spawned it finishes
  (default `true`). This is also the Stop-semantics switch: `true` means
  Stop cancels the supervisor's turn only, `false` restores
  Stop-kills-the-whole-tree and settles every sub-agent at the end of its
  own turn (see [Stopping a run vs. stopping its
  sub-agents](#stopping-a-run-vs-stopping-its-sub-agents)). No Settings UI
  switch.
- **`[agents] retained_transcripts`** and
  **`[agents] retained_transcript_max_chars`** in `config.toml` — how many
  finished sub-agents per conversation stay resumable in memory (default
  `5`; `0` disables continuation) and the largest transcript that will be
  retained (default `200000`). See [Continuing a finished
  sub-agent](#continuing-a-finished-sub-agent). No Settings UI switch.
- **`[agents] autowake_enabled`** in `config.toml` — whether a background
  sub-agent finishing after its turn wakes its supervisor (default
  `true`). `false` still records every completion (toast, `◈` marker,
  delivery ledger); only the wake turn is suppressed, and flipping back
  to `true` delivers what was recorded. No Settings UI switch; see
  [When a background sub-agent finishes — auto-wake](#when-a-background-sub-agent-finishes--auto-wake)
  above.
- **Settings > Agents** — create and manage the named agent definitions the
  supervisor can delegate to; see [Named agents](#named-agents) above.
- **`[console] turn_file_cards`** in `config.toml` — whether a turn's file
  changes render as the expandable card described in [Change
  review](#change-review--reviewing-a-turns-file-changes) above, or the
  original plain-text marker row (default `true`, card on). No Settings UI
  switch.
- [Library ▸ Skills](../library/skills.md) — create, import, review, and
  approve skills.
- [Settings ▸ Tools & MCP](../mcp.md) — servers, tools, and permissions.
- [Console runs continue during navigation](../index.md#console-runs-continue-during-navigation)
- [Settings ▸ Tools & MCP](../mcp.md) 🚧 — servers, tools, and permissions.
- [Console agent runs are screen-scoped](../index.md#console-agent-runs-are-screen-scoped)
  — what leaving Console does to runs and approvals.
- [Console](../console.md) — the screen itself.
- [Context & RAG](context-and-rag.md#project-instructions) — status states,
  first-use consent, budgets, and the exact Next Send inspection boundary.

## Quirks & troubleshooting

- **Inline tool markers vanish after your next action.** The `⚙` / `⤷` / `⚠`
  rows are display-only: the next send, variant swipe, or delete rebuilds the
  thread view and drops them (task-570). The Agent rail summary and **View
  full log** keep the durable record.
- **Tool results are previews.** Transcript markers truncate at the display
  cap; the full text is always in "Full run log — <run id>".
- **No Tools chip before your first send.** The Tools chip in the status
  strip stays hidden until tools are counted (after your first send in a
  session); it then reads "Tools: N ready".
- Tab status markers clear as soon as you visit the tab — a missing `✓` just
  means you already looked.
- **"The provider rejected the tool definition for <tool>…"** The provider
  checked the tools sent with your message and refused one of them before the
  model ran, so the reply fails the same way on every model. Choosing another
  model will not help. What the message suggests depends on the tool:
  - A name starting `mcp__` is a tool from an MCP server: turn that server
    off in [Settings ▸ Tools & MCP](../mcp.md) ▸ Servers, then send again.
  - Any other name is one of Chatbook's own tools, so the rejection is a
    Chatbook bug; please report it. If the tool's group has a switch in
    Settings ▸ Tools & MCP ▸ Servers ▸ built-in row ▸ Tool gates (for built-in
    local tools, **Local workspace, web, and Watchlists tools**), turning it
    off lets you send meanwhile.
  - If the provider blames a tool without naming it, the message says "one
    of the tool definitions sent with this request" and that choosing
    another model is unlikely to help. A tool from an MCP server is the
    likeliest cause.
  - Work that runs on its own, such as a goal iteration or a turn that wakes
    when a background sub-agent finishes, gets the same message about the
    named tool. Its failure row never quotes the provider's own text, so the
    tool's name is the only part of the provider's answer it shows. The name
    appears only when it is one of the tools that request sent. Otherwise
    the row says that the provider rejected the request (a bad request,
    status 400), without naming a tool. For a streamed reply it also
    suggests turning Streaming off and sending again, as it does for any
    streamed request a server refuses before replying.

## Multi-model code review

In **Settings → Agents**, create provider/model presets, then save an ordered
reviewer team with optional additional focuses and a verifier preset. The default
team is empty. Names can change without breaking saved preset IDs. Missing or
disabled presets need attention; duplicate destinations are shown explicitly.
Per-run provider/model choices use existing routing permission and consent and do
not change the saved team. `[tools] code_review_enabled` controls the feature
(on by default); its switch is **Multi-model code review** under
Settings ▸ Tools & MCP ▸ Servers ▸ built-in row ▸ Tool gates. With it off, no
review tools are offered and review wording is ordinary chat; a review already in
progress keeps its accepted automatic continuations.

Ask “Review my changes with my default team”, identifying the selected workspace
folder and scope. You can also supply exact commit-range/PR base and head commits
with direct or merge-base comparison, or a patch with matching preimage. Include
untracked files and mutable caller/test context explicitly. A PR URL alone cannot
grant integration or repository access. Normal file permissions, exclusions,
project instructions and destination consent still apply. No installed skill is
required; the optional [inline skill example](../../Examples/skills/multi-model-review/SKILL.md)
uses the same primary recipe. Without exactly one selected local workspace folder,
only a request that names code review (code, multi-model, reviewer, PR, pull
request, diff, commit, patch or changes) reports that a folder is needed; other
“review …” wording, such as “Review my resume”, stays an ordinary chat.

Each reviewer gets the same captured source and general brief, plus its optional
focus. A changed binary, symlink, submodule, non-UTF-8 or over-size file is listed by path as
a coverage gap, and changed files hidden by exclusions or sensitive-path rules are
counted without names; neither blocks the rest of the review. The assistant states
these gaps (up to eight, plus a count of the rest) before launching reviewers, and
each reviewer's first listing of the review scope shows them. Originals open in **Review reports**
before verification; focus the transcript in the owning Console chat and press
**u** to reopen them. A review that finished while you were away from
Console opens when you return to Console, and one that finished while you were in another chat
opens when you switch back to its chat. Read originals, raw output, target identity,
requested/actual provider-model routes, fallback changes and coverage separately.
A failed or incomplete report is not an empty successful review. Later edits to
your files do not change captured evidence. A failed review tool call -- a read, a
submission or any other review step -- shows its review reason code in the transcript
(for example `invalid_source_reference`); any other failure shows as `review_refused`.
Read contents and submitted records never appear there.

Ask for verification initially (“Review my changes and verify every finding”), or
accept the later offer; the first “yes” or “no” answers it, and a later “yes” is
ordinary chat. A fresh verifier assesses blinded claims and a separate
unified report maps every original to confirmed, refuted or unresolved evidence.
Exact repeated claims share an assessment; different triggers remain separate.
Refutations need specific counter-evidence, and unresolved claims state the next
check. Model agreement alone is not proof. Stock executable checks currently report
unavailable because the process owner lacks aggregate disposable-output limits;
source-based verification can still complete, while execution-dependent claims
remain unresolved.

The default limit is two total children per primary turn. Two reviewers followed
by pre-authorized verification need a later automatic turn on the same finite
budget. Disabled automatic wake, exhaustion or uncertain acceptance preserves
progress and shows the blocker. An explicit “Resume review” can request remaining
reviewers; “Retry reviewer R1” requests a new attempt for that slot. Neither silently
replays an accepted attempt or replenishes the old automatic chain. **Stop** and
closing the chat fence pending work; cancellation does not prove a process or
cleanup has finished.

Reports and captured source are temporary session data. Use **Export** to save a
Markdown report before closing the chat; saved transcript references cannot restore
an expired bundle. **Discard** requires explicit confirmation and may show cleanup
pending. Four retained contexts or the tab's 160 MiB reserved/retained allowance
require an explicit export/release or narrower scope; no report is silently evicted.
Individual review/source/output caps and context capacity can yield honest partials.
The [qualification record](../../superpowers/qa/2026-10-18-multi-model-code-review/README.md)
distinguishes tested deterministic behavior from unverified live-provider quality.
## Find and restore an archived chat with the assistant

With **Assistant Library access: Allowed**, an interactive main-agent run in an
ordinary local Console Chat can search saved archives and request restoration.
The dedicated recovery tools work in **Direct** and **RAG-only** mode, even
without an embedding index. With access **Blocked**, use the existing manual
[Library recovery route](sessions-tabs-workspaces.md#archive-find-review-and-resume-a-saved-chat).
Temporary chats, subagents, unattended runs and remote-only conversations are
outside this recovery feature.

```text
You: Find conversations I archived today. I don't remember the workspace.
Assistant: Here are the matching local chats, with their workspaces and archive dates.
You: Restore the second one.
App: Confirm the named chat and the exact chat/workspace restoration scope.
```

The app renders numbered results with **Preview** and the applicable recovery
action. Choose a result's button or ask the assistant to restore it; both lead
to the same confirmation. If several result cards make “the second one”
ambiguous, identify the card first. Agent-written text and imported transcripts
cannot create recovery buttons or authorize a restore.

While the original results remain live, follow-ups carry their selection references,
row numbers, titles, workspace labels and available recovery scopes to the same
model destination that performed the search. This retained selection context
contains no excerpts or message history. A changed destination needs a fresh
search. **Next Send** does not display or estimate this metadata; the actual
request budget includes it.

Review the exact title, workspace, scope and any replacement name before
**Confirm**. Every operation needs fresh confirmation; remembered Allow does
not approve recovery. Cancel or an unanswered confirmation makes no new write.
Confirmation expires after five minutes, including while its source Chat is
in the background. See the [recovery choices](sessions-tabs-workspaces.md#assistant-recovery-choices)
for workspace effects and separate **Open**.

Results expire after thirty minutes; at most ten pages are retained per source
Chat. Closing that Chat or restarting also expires its references. Use
**Refresh** for expired or stale results. A manual refresh stays in the local
UI; a conversational follow-up needs a fresh assistant search before the agent
can select a result it has not seen. **More** continues the current search,
which may observe changed local state rather than a frozen inventory.

A partial receipt identifies which change completed. A workspace may already
be restored while the selected chat remains archived. Refresh and confirm only
the remaining work; recovery does not undo the completed workspace change or
move the chat. Restoring or opening manually does not send a prompt. If an
agent is waiting for your confirmation, its ordinary continuation can consume
the operation's outcome.

The permission and ownership boundaries are defined in
[ADR-166](../../../backlog/decisions/166-agent-assisted-archive-recovery.md).
