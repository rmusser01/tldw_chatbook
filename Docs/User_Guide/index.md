# tldw_chatbook User Guide

tldw_chatbook is a terminal (TUI) app for working with LLMs: chat with local
or cloud providers, manage conversations/notes/media in a local library,
run roleplay characters with lorebooks, schedule watchlists, and drive
agent/tool workflows — stored locally in SQLite by default (some surfaces
can sync with a tldw server you configure).

> This guide tracks the **dev** branch; stub pages awaiting a full write-up
> are marked 🚧. If your build is older, screens may differ slightly.

## Quick start — your first five minutes

1. Install and launch — see the [README](../../README.md#installation). On a
   brand-new install the app opens on Home underneath the
   [first-run setup wizard](First_Run_Setup.md), which offers to do step 2
   for you; skipping or exiting it lands you on [Console](console.md), whose
   composer stays locked with a "Get started" card until a provider exists.
2. Open **[Settings](settings.md)** — press **F4**, click **F4 Settings** in
   the nav bar, or **Ctrl+P** → "Tab Navigation: Switch to Settings" — and
   set a provider + model (or point at a local server) under **Providers &
   Models**.
3. Open **[Console](console.md)** — press **Ctrl+2**, click **⌃2 Console**
   in the nav bar, or **Ctrl+P** → "Tab Navigation: Switch to Console"; then
   send your first message.
4. Press **F1** anywhere to open the current screen's keyboard-shortcuts
   list; **Ctrl+P** opens the command palette.

## The screens

| Hotkey | Screen | What it's for |
|-----|--------|----------------|
| Ctrl+1 | [Home](home.md) | Triage snapshot: what needs attention, what's running, what's recent, and a suggested next action. |
| Ctrl+2 | [Console](console.md) | Live agent conversations, approvals, tools, RAG, and runs. |
| Console → Menu → Buddy | [Buddies](buddies.md) | Manage artwork and Personas; follow and reply to conversations across screens. |
| Ctrl+3 | [Library](library.md) | Source material, imports, notes, media, conversations, prompts, skills, Search/RAG — plus hand-offs to Study for flashcards and quizzes. |
| Ctrl+4 | [Roleplay](roleplay-chat-dictionaries.md) | Characters, personas, chat dictionaries, and lore/world books. |
| Ctrl+5 | [Watchlists](watchlists.md) 🚧 | Monitored sources, runs, alerts, and recovery. |
| Ctrl+6 | [Library ▸ Artifacts](artifacts.md) 🚧 | All artifacts, Chatbooks, and Reports. Not a screen of its own: Ctrl+6 opens this Library section, and it has no nav label. |
| Ctrl+7 | [Schedules](schedules.md) 🚧 | When jobs, watchlists, and workflows run. |
| Ctrl+8 | [Workflows](workflows.md) 🚧 | Reusable procedures, recipes, dry-runs, and outputs. |
| Ctrl+9 | [Settings ▸ Tools & MCP](mcp.md) 🚧 | MCP servers, tools, permissions, auth, and history. Not a screen of its own: Ctrl+9 opens this Settings category, and it has no nav label. |
| Ctrl+0 | [ACP](acp.md) 🚧 | Agent Client Protocol agents, sessions, runtimes, diffs, and terminals. |
| F2 | [Lab](lab.md) 🚧 | Models, speech, and evaluation runs. |
| F3 | [Logs](logs.md) 🚧 | Application logs and diagnostics. |
| F4 | [Settings](settings.md) | Global app preferences, appearance, accounts, and storage. |
| F5 | [Research](research_workspace.md) | Authority-explicit research workspaces, plus navigation to durable Research Runs. |
| F7 | [Meetings](meetings.md) | Record a call or a room with a live labelled transcript, then file it in the Library. |
| F8 | [Plugins](plugins.md) | Installed plugins, source-qualified browsing, and marketplaces. |
| F9 | [Kanban](kanban.md) | A keyboard-first board of columns and cards over the local Kanban store. |
| F10 | [Writing](writing.md) 🚧 | Distractionless two-mode prose editor with outline and minimal assistant. |

Lab, Logs, Settings, Research, Meetings, Plugins, Kanban, and Writing sit past the ten
digits, so they continue the walk onto the function-key row from its left end:
**F2**, **F3**, **F4**, **F5**, **F7**, **F8**, **F9**, **F10** (F1 is Help and F6 is
Next Pane; F6 is skipped) — the nav labels say so ("F2 Lab", "F3 Logs",
"F4 Settings", "F5 Research", "F7 Meetings", "F8 Plugins", "F9 Kanban", "F10 Writing"). The
nav bar and the command palette (**Ctrl+P**) reach them too.

Two more screens exist with **no nav label and no "Tab Navigation" palette
entry**: **Study** (flashcards and quizzes — reached from
[Library](library.md), e.g. **Continue in Study**) and **Statistics**
("Settings & Preferences: Show Database Stats"). Typing "study", "media", or
"search" into the palette surfaces the **Library** command — those words are
aliases for Library, not entries of their own. The command palette's "Media
& Content: Open Media Library" and "Quick Actions: Search All Content"
entries are deep links into Library's Media and Search/RAG rows, not
separate screens.

## How-to guides

| Guide | What it covers |
|-------|----------------|
| [Set up and use Persona Buddy](buddy.md) | Select Migu, move and resize the companion, use Console voice, handle approvals, and troubleshoot. |
| [Set up and manage your Personal Context Profile](settings/personal-context-profile.md) | Optional interviews, global/workspace context, agent proposals, synchronization boundaries, export, and removal. |
| [Turn feeds into a scheduled Watchlist briefing](watchlists-quickstart.md) | A start-to-finish Console walkthrough: create feeds and a Watchlist, follow receipts, generate a briefing, schedule it every 24 hours, and verify the saved result. |
| [Enable and use Dreams](dreams.md) | Turn on the opt-in daily discovery digest: `[dreams]` config keys, where stories surface (Artifacts ▸ Dreams), and the keep/dive/export/ingest/feedback actions. |
| [Using OpenAI-compatible TTS servers](openai-compatible-tts.md) | Pointing text-to-speech at your own server (e.g. a local, keyless engine like pocket-tts) via Settings ▸ Speech & TTS; also covers the app-wide default voice profile and per-character voices. |

**Note:** The "⌃\<digit\>" (or "F\<n\>") shown before each nav label is
that screen's hotkey: press **Ctrl+digit** (Ctrl+1 … Ctrl+9, Ctrl+0) — or
**F2**–**F5** / **F7**–**F10** for the last eight — to switch to it from anywhere;
the keys work even while a text field has focus. While a modal dialog
is open it owns the keyboard — destination keys stay inert until it closes
(the Ctrl+K session switcher additionally uses **Shift+F3** for its mode
toggle and **F2** for rename). Bare digit keys are not
navigation shortcuts (typing `2` in the composer just types "2"). Clicking
the nav label and **Ctrl+P** work everywhere too.

No screen borrows these keys for itself: the Ctrl+digit chords and the
F2–F5 / F7–F10 tail navigate from everywhere, including
[Roleplay](roleplay-chat-dictionaries.md) (whose four modes use the single
letters **c / p / d / l**).

## Global keyboard shortcuts

| Key | Action |
|-----|--------|
| F1 | Open the current screen's keyboard-shortcuts list (content is screen-specific) |
| Ctrl+P | Open the command palette — search and jump to any screen or command from anywhere |
| Ctrl+Q | Quit the app — also while a dialog or picker is open. It asks first when quitting would discard unsent Console work (a composer draft, a Temporary chat or other unsaved messages, a staged attachment, an unsent turn waiting on the shelf; command output such as `/help` or `/doctor`, and error notices, do not count) or cancel Console runs or queued prompts, naming the affected tabs (see [Sessions & tabs](console/sessions-tabs-workspaces.md)); it also asks when quitting would discard unsaved Settings changes (from any screen, including a draft you left in Settings), unsaved Settings ▸ Theme edits or unsaved [Roleplay](roleplay-chat-dictionaries.md) drafts, discard [Library](library/notes.md) work it could not save for you (in Library, Ctrl+Q first saves the open note or Folder files edit, and asks only about one it cannot save and about an unsaved Prompt or Skill draft), or discard work that a dialog asks about before closing (a Schedules form, a response rule's unsaved edits, a generated video still waiting for a storage choice or in its Save to disk picker, or a memory-only profile interview, for example). If a dialog is still finishing something it will not let you close it during — creating a fork, starting a goal, saving a policy, collection change or portrait regions, testing, saving, changing or promoting a response rule, writing an export, importing skills — Ctrl+Q stays open, says what is still working, and works on the next press once it finishes; pressed again before then, it asks **Quit while still working?** (**Quit anyway** quits; **Wait** returns to the dialog. A dialog that closes itself when done — fork, portrait regions save, Trace export, profile review or interview, Prompt Workbench apply — still closes as usual if it finished in the meantime; a character chat that finished opening from the session switcher meanwhile is rolled back instead, with **Could not open chat** and **Retry**). If that question closes before you answer it, Chatbook stays open and says "Quit cancelled." |
| Ctrl+1 … Ctrl+9, Ctrl+0 | Switch to the screen with that hotkey digit (see the nav map above; Ctrl+9 opens Settings ▸ Tools & MCP) — works from every screen, [Roleplay](roleplay-chat-dictionaries.md) included |
| F2 / F3 / F4 / F5 / F7 / F8 / F9 / F10 | Switch to Lab / Logs / Settings / Research / Meetings / Plugins / Kanban / Writing — the eight destinations past the digit row; they work while a text field has focus, like the Ctrl+digit chords (F6 is skipped: Next Pane) |
| F6 | Cycle through the current screen's panes; on screens without a pane cycle it only shows a notice |
| Shift+F6 | Cycle panes backward — bound on [Console](console.md), [Roleplay](roleplay-chat-dictionaries.md), [Library](library.md) (the landing included) and [Settings](settings.md); elsewhere it does nothing |

Everything else (Enter/Ctrl+K/Ctrl+T in Console, and the single-letter
mnemonics like `s`/`r`/`t` on Settings) is screen-specific — see that
screen's own page for its "Keyboard & commands" table.

### When a panel fails

An internal error inside one panel or dialog does not close the app. Chatbook
shows a red **Something went wrong in …** notice and writes the details to the
log file. A failed panel may stop responding until you reopen it. A failed
dialog or overlay is closed, along with anything it opened, so the screen
underneath takes your keys and clicks again. A screen that fails while you are
on another one is rebuilt fresh the next time you open it. **Ctrl+Q** still
quits. If the main screen itself fails, the app exits and reports the error
instead of leaving a screen that ignores input.

<a id="console-agent-runs-are-screen-scoped"></a>
## Console runs continue during navigation

Switching to Settings, Home, Library, or another destination keeps accepted
Console turns, queued prompts, sub-agents, and pending decisions running. Returning
resumes the same Console with its latest results. Opening or closing a modal also
preserves work. Console microphone capture and Console automatic speech stop while
Console is hidden. Optional [Buddy speech](buddies.md) can continue across screens.

A decision that needs your input while Console is hidden raises one notice and a
navigation badge. Answer it in Console or a supported Buddy interaction card.
Configured decision timeouts count only while that session's card is available to
answer; time away from an answerable card does not consume the budget. Nothing is
approved automatically.

**Stop** still interrupts the selected turn and pauses its queue. Closing a session
cancels its work, and confirmed application quit shuts down the runtime. Continuation
after an application exit or crash is not guaranteed. An unsaved queue-manager edit
must still be saved or cancelled before navigation.

Full detail on runs, approvals, and tools:
[Console ▸ Agent runs & tools](console/agent-runs-and-tools.md).

## Where did … go? (legacy names)

| Old name | Now lives in |
|----------|--------------|
| Notes | [Library ▸ Notes](library/notes.md) |
| Prompts | [Library ▸ Prompts](library/prompts.md) |
| Skills | [Library ▸ Skills](library/skills.md) |
| Subscriptions | [Watchlists](watchlists.md) 🚧 |
| Coding | [Console](console.md) |
| Conversations | [Library ▸ Media & conversations](library/media-and-conversations.md) |
| CCP (Conversations, Characters & Prompts) | [Roleplay](roleplay-chat-dictionaries.md) for characters and personas; prompts moved to [Library ▸ Prompts](library/prompts.md) |
| LLM management | [Lab](lab.md) 🚧 |
| Research | [Research Workspace](research_workspace.md) for the workbench; its **Runs** mode preserves the durable run operator. |
| Ingest | [Library ▸ Import & export](library/import-and-export.md) |
| Writing | [Writing](writing.md) 🚧 (promoted to its own top-level destination on F10) |
| Chatbooks | [Artifacts](artifacts.md) 🚧 |
| Characters / Roleplay | [Roleplay](roleplay-chat-dictionaries.md) |
| Speech (STTS) / Evals | [Lab](lab.md) 🚧 |
| Tools & Settings | [Settings ▸ Tools & MCP](mcp.md) 🚧 |
| MCP | [Settings ▸ Tools & MCP](mcp.md) 🚧 — Ctrl+9 still opens it |
| Stats | [Settings](settings.md) (the palette's "Show Database Stats" opens the separate Statistics screen) |
| Customize | [Settings](settings.md) — the Theme editor specifically |

## Conventions

- Keys are **bold** in prose (**Ctrl+P**, **s**) and bare inside tables;
  slash commands are shown as `/rewind`.
- Pressable controls are **bold**; verbatim on-screen text is in "quotes";
  command-palette entries are quoted with their group prefix
  ("Tab Navigation: Switch to Library").
- Breadcrumbs use ▸ (Settings ▸ Providers & Models); config keys are shown
  as `[section]` + `key`; known defects are cited as (task-NNN).
- What happens to unsaved work when you leave a screen **differs per
  screen** — each page's "Quirks" or save-model section states its own rule;
  do not generalize from one screen to another.
- 🚧 marks stub pages awaiting a full write-up.
- Deep dives live in [Docs/Features](../Features/); pages link out rather
  than duplicate them.
