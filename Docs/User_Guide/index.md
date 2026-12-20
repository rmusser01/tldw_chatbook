# tldw_chatbook User Guide

Use **Console** to chat with a model, **Library** to keep notes and work with sources, and **Settings** to choose your provider and defaults. Chatbook keeps conversations and notes on this computer by default. These guides follow the dev branch.

## Quick start — your first five minutes

**[Your first session in Chatbook](getting-started.md)** walks you from launch to a conversation you can reopen or a note you can keep without connecting a model. If you still need the app, follow the [installation steps](../../README.md#quick-start).

Already set up? Choose a task below, look up a [screen by shortcut](#the-screens), or jump to the [global keyboard shortcuts](#global-keyboard-shortcuts).

## How-to guides

| I want to… | Guides |
| --- | --- |
| Connect a model or fix setup | [First-run wizard](First_Run_Setup.md) · [Providers & Models](settings.md#core--providers--models) |
| Send a message and work with the reply | [Chat basics](console/chat-basics.md) · [Select text and give feedback](console/text-selection-and-feedback.md) · [Branch or rewind](console/branching-and-rewind.md) · [When a send fails](console/when-a-send-fails.md) |
| Organize chats and see what a model received | [Sessions, tabs and workspaces](console/sessions-tabs-workspaces.md) · [Context and sources](console/context-and-rag.md) · [Trace capture](console/semantic-trace-capture.md) |
| Write, import or find material | [Library notes](library/notes.md) · [Folder-backed notes](library/file-notes.md) · [Import and export](library/import-and-export.md) · [Browse files and folders](file-picker.md) |
| Read saved material or ask about a source | [Media and conversations](library/media-and-conversations.md) · [Web reading list](library/collections.md) · [Search and use results in Console](library/search-and-rag.md) · [Configure retrieval](settings/rag.md) |
| Reuse a prompt or run tools | [Saved prompts](library/prompts.md) · [Skills](library/skills.md) · [Agent runs and approvals](console/agent-runs-and-tools.md) · [Tool permissions](mcp.md) |
| Use images, voice or video | [Attachments and images](console/attachments-images-voice.md) · [Hands-free chat](console/voice-and-hands-free.md) · [Connect a speech server](openai-compatible-tts.md) · [Video](console/video.md) |
| Create something to keep or share | [Console Canvas](console/canvas.md) · [Chatbooks and reports](artifacts.md) |
| Set up a character or shape a conversation | [Characters and personas](roleplay-chat-dictionaries/characters-and-personas.md) · [Chat dictionaries](roleplay-chat-dictionaries/chat-dictionaries.md) · [Lore books](roleplay-chat-dictionaries/lore-books.md) · [Personal context profile](settings/personal-context-profile.md) |
| Use a floating companion | [Set up Persona Buddy](buddy.md) · [Manage Buddies](buddies.md) · [Reply through a Buddy](console/buddy-conversation.md) |
| Follow feeds or automate recurring work | [Create a scheduled Watchlist briefing](watchlists-quickstart.md) · [Schedules](schedules.md) · [Workflows](workflows.md) |
| Try a daily digest or notice patterns in my prompts | [Dreams](dreams.md) · [Guardian](guardian.md) |

## The screens

Use the shortcut or select the destination in the navigation bar. A 🚧 marks a guide with a partial screen tour.

| Hotkey | Screen | What it's for |
|-----|--------|----------------|
| Ctrl+1 | [Home](home.md) | Triage snapshot: what needs attention, what's running, what's recent, and a suggested next action. |
| Ctrl+2 | [Console](console.md) | Live agent conversations, approvals, tools, RAG, and runs. |
| Console → Menu → Buddy | [Buddies](buddies.md) | Manage artwork and Personas; follow and reply to conversations across screens. |
| Ctrl+3 | [Library](library.md) | Source material, imports, notes, media, conversations, prompts, skills, Search/RAG — plus hand-offs to Study for flashcards and quizzes. |
| Ctrl+4 | [Roleplay](roleplay-chat-dictionaries.md) | Characters, personas, chat dictionaries, and lore/world books. |
| Ctrl+5 | [Watchlists](watchlists.md) 🚧 | Follow feeds, see Next check and schedule text in Briefings. |
| Ctrl+6 | [Library ▸ Artifacts](artifacts.md) | Open the Library section for saved Chatbooks and reports. |
| Ctrl+7 | [Schedules](schedules.md) | Manage reminders and questions, find Watchlist schedules and open Library Reports. |
| Ctrl+8 | [Workflows](workflows.md) | Reusable procedures, recipes, dry-runs, and outputs. |
| Ctrl+9 | [Settings ▸ Tools & MCP](mcp.md) | Manage tool servers, permissions, and history in Settings. |
| Ctrl+0 | [ACP](acp.md) 🚧 | Agent Client Protocol agents, sessions, runtimes, diffs, and terminals. |
| F2 | [Lab](lab.md) 🚧 | Models, speech, and evaluation runs. |
| F3 | [Logs](logs.md) 🚧 | Application logs and diagnostics. |
| F4 | [Settings](settings.md) | Global app preferences, appearance, accounts, and storage. |
| F5 | [Research](research_workspace.md) | Work with sources in a research workspace and revisit research runs. |
| F7 | [Meetings](meetings.md) | Record a call or a room with a live labelled transcript, then file it in the Library. |
| F8 | [Plugins](plugins.md) | Installed plugins, source-qualified browsing, and marketplaces. |
| F9 | [Kanban](kanban.md) | Organize work in columns and move cards between them. |
| F10 | [Writing](writing.md) 🚧 | Distractionless two-mode prose editor with outline and minimal assistant. |
| F11 | [Calendar](calendar.md) | Agenda and week calendar over local events, tasks, scheduled runs, and connected CalDAV calendars. |

Lab, Logs, Settings, Research, Meetings, Plugins, Kanban, Writing, and Calendar sit past the ten
digits, so they continue the walk onto the function-key row from its left end:
**F2**, **F3**, **F4**, **F5**, **F7**, **F8**, **F9**, **F10**, **F11** (F1 is Help and F6 is
Next Pane; F6 is skipped) — the nav labels say so ("F2 Lab", "F3 Logs",
"F4 Settings", "F5 Research", "F7 Meetings", "F8 Plugins", "F9 Kanban", "F10 Writing", "F11 Calendar"). The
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

**Note:** The "⌃\<digit\>" (or "F\<n\>") shown before each nav label is
that screen's hotkey: press **Ctrl+digit** (Ctrl+1 … Ctrl+9, Ctrl+0) — or
**F2**–**F5** / **F7**–**F11** for the last nine — to switch to it from anywhere;
the keys work even while a text field has focus. While a modal dialog
is open it owns the keyboard — destination keys stay inert until it closes
(the Ctrl+K session switcher additionally uses **Shift+F3** for its mode
toggle and **F2** for rename). Bare digit keys are not
navigation shortcuts (typing `2` in the composer just types "2"). Clicking
the nav label and **Ctrl+P** work everywhere too.

No screen borrows these keys for itself: the Ctrl+digit chords and the
F2–F5 / F7–F11 tail navigate from everywhere, including
[Roleplay](roleplay-chat-dictionaries.md) (whose four modes use the single
letters **c / p / d / l**).

## Global keyboard shortcuts

| Key | Action |
|-----|--------|
| F1 | Open the current screen's keyboard-shortcuts list (content is screen-specific) |
| Ctrl+P | Open the command palette — search and jump to any screen or command from anywhere |
| Ctrl+Q | Quit Chatbook. If a draft or a running job needs your attention, review the [quit confirmation](#when-chatbook-asks-before-quitting). |
| Ctrl+1 … Ctrl+9, Ctrl+0 | Switch to the screen with that hotkey digit (see the nav map above; Ctrl+9 opens Settings ▸ Tools & MCP) — works from every screen, [Roleplay](roleplay-chat-dictionaries.md) included |
| F2 / F3 / F4 / F5 / F7 / F8 / F9 / F10 / F11 | Switch to Lab / Logs / Settings / Research / Meetings / Plugins / Kanban / Writing / Calendar — the nine destinations past the digit row; they work while a text field has focus, like the Ctrl+digit chords (F6 is skipped: Next Pane) |
| F6 | Cycle through the current screen's panes; on screens without a pane cycle it only shows a notice |
| Shift+F6 | Cycle panes backward — bound on [Console](console.md), [Roleplay](roleplay-chat-dictionaries.md), [Library](library.md) (the landing included) and [Settings](settings.md); elsewhere it does nothing |

Everything else (Enter/Ctrl+K/Ctrl+T in Console, and the single-letter
mnemonics like `s`/`r`/`t` on Settings) is screen-specific — see that
screen's own page for its "Keyboard & commands" table.

### When Chatbook asks before quitting

**Ctrl+Q** works from a screen, dialog, or picker. If quitting would discard work, the confirmation tells you what needs attention.

- **Console** names tabs with unsent drafts, temporary chats, attachments, active runs, or queued prompts. You can return to the affected tab before quitting. [Sessions and tabs](console/sessions-tabs-workspaces.md)
- **Settings** and **Roleplay** ask about unsaved changes. In **Library**, Chatbook first tries to save the open note or folder file. It asks if that save fails or a prompt or skill still has edits.
- A dialog can also have work to finish, such as an export in progress or a generated video awaiting a save location. If the app asks **Quit while still working?**, choose **Wait** to let the operation finish or **Quit anyway** to exit.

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
| Chatbooks | [Artifacts](artifacts.md) |
| Characters / Roleplay | [Roleplay](roleplay-chat-dictionaries.md) |
| Speech (STTS) / Evals | [Lab](lab.md) 🚧 |
| Tools & Settings | [Settings ▸ Tools & MCP](mcp.md) |
| MCP | [Settings ▸ Tools & MCP](mcp.md) — Ctrl+9 still opens it |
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
- Deep dives live in [Docs/Features](../Features/); pages link out rather
  than duplicate them.
