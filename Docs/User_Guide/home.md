# Home — A triage snapshot of your work, taken when you arrive.

## What this screen is for

Home answers one question: **is anything waiting on you?** It lists work
needing attention (failed imports, items pending a decision, flashcards due),
what is running, and what recently finished — with one suggested next action —
and hands you off to the screen that owns each item. Nothing is created or
edited here.

- **Finding Home.** Press **Ctrl+1**. On a fresh profile you may first see the
  setup wizard. On later launches the default destination is Console unless
  you change it. [Your first session](getting-started.md)
- **Home refreshes itself while you watch it.** Active work re-syncs on a
  short timer (paced to the underlying data cache, a few seconds), so an
  import progressing queued → parsing → writing moves on screen on its own;
  the refresh pauses while another screen is on top (fixed, backlog
  task-2763).

## Getting there

- **Ctrl+1** from anywhere — it works even while a text field has focus.
- Click **⌃1 Home** in the nav bar, or **Ctrl+P** → "Tab Navigation: Switch
  to Home".

## Layout tour

![Home with a failed import needing attention](images/home/overview.svg)

| Region | What it shows |
|---|---|
| **Header line** | "Home \| Ready · Local" — "Ready", "Not ready" or "Not set up" is model readiness (the same send-path check Console enforces; see Details below), then "Local", or "Server: \<name\>" when a server is the runtime source. |
| **Rail** (left) | Four collapsible sections — **Needs Attention**, **Running**, **Recent**, **Details** — each headed by its title (plus " (N)" only when it has items) and a **▾**/**▸** toggle. Work items are two-line rows: a status glyph and title, then the owning source and age ("● g2_demo_article.txt" / "    Library - 6d"). The selected row is marked **▸**. Titles longer than 20 characters are cut with "..." — hover for the full title. |
| **Canvas** (right) | The selected item's card: title, a status line ("● failed · Library"), the failure reason when there is one ("Interrupted by app restart · retry 1"), and "Opens: \<screen\>" — plus that item's action buttons. With nothing selected it shows the **next-action card** instead (see below). |
| **Footer** | The global "Ctrl+Q quit \| Ctrl+P palette" hints and the token/DB read-outs — Home adds nothing of its own. |

Both panes scroll when their content is taller than the terminal, with a
visible scrollbar — nothing is hidden past the fold on short terminals
(task-2762). Section state survives restarts (collapsed/expanded is saved to
your config); **Details starts collapsed**. Empty sections say so in plain words: "No
approvals or failures pending.", "Nothing running right now.",
"Conversations, notes, media, runs, chatbooks, and imports will appear here."

![Home idle, nothing needing attention](images/home/idle.svg)

With nothing needing attention, the canvas *is* the suggestion: a title like
"Resume last conversation" ("Start a conversation" when the newest thing you
touched is not a conversation; "Import Library sources" while the Library is
still empty), the reason ("Pick up where you left off." / "Console is ready for
a task."), a content-count line ("Conversations: 2 · Notes: 1 · Media: 1" —
only non-zero counts appear), and buttons — **Resume conversation/note/reading:
\<title\> (\<age\>)** for the thing you touched last, **Start a
conversation** (unless that is already the suggestion), and the suggestion
itself.

## Features & controls

### What lands in each section

- **Needs Attention** — failed watchlist runs, failed Library import jobs
  (including those marked "Interrupted by app restart" when the app closed
  mid-import), items pending approval, and a synthetic "Flashcards due: N"
  row when Study cards are waiting.
- **Running** — in-flight watchlist runs and Library imports
  (queued / parsing / writing).
- **Recent** — the last 8 things you touched, newest first: conversations,
  notes, and media you recently worked on, terminal runs, done
  imports, and Chatbook artifacts, each with an age ("Conversations - 3m").
  (Reading media without editing it does not resurface it — reading counts
  once the opens journal lands; see the follow-up task.)
  The single newest conversation/note/media item feeds the resume banner
  instead of repeating as the first row.

Selecting a row repaints the canvas for that item; the highest-priority item
(approval > failed > running > paused) is selected for you when you arrive.

### The item card's buttons — what each really does

| Button | What it does |
|---|---|
| **Retry** | Real for Library import jobs: "Retry queued for \<file\>." (or "This import job can no longer be retried." for permanent failures — those rows omit the button). For anything else, see the warning below. |
| **Open details** | Navigates to the owning screen — "Opening Library import job details." lands on Library's import queue; a watchlist run opens Watchlists at that run. |
| **Open in Console** | Only offered for watchlist runs and Chatbook artifacts — opens Console following that work. |
| **Open** | On a selected **Recent** conversation/note/media row — one click resumes it: conversations open in Console *at that conversation* (a live session is switched to when one already holds it), notes in Library's notes editor, media in Library's item view. A conversation whose record has gone missing explains itself with a warning toast. |
| **Approve** / **Reject** / **Pause** / **Resume** | **Decorative today.** Each shows the same warning toast — "\<Label\> is not connected to an active run service yet. Open details or Console to inspect the work." — and changes nothing. Decide approvals on the owning screen. |
| **Review flashcards** | On the "Flashcards due: N" row — opens Study directly at its flashcards section. Study's breadcrumb reads "Home ▸ Study" and Escape returns here, to Home (task-4011). |

### The next-action ladder

The suggestion (and the "Next: \<label\> — \<reason\>" line under an item
card) is the first match in a fixed priority order:

| Priority | Suggestion | Goes to |
|---|---|---|
| 1 | "Set up Console model" — Console needs a working model before live AI tasks. Or, when the Model word reads "Not ready" (the default connection's last connection check failed), "Reconnect Console model" — Console's model failed its last connection check. | Settings (fires whenever Model is not Ready: no usable credential+model resolves, or the last check failed — readiness is honest, task-2764; not for a model whose last first reply never started, which still sends) |
| 2 | "Review pending approvals" — Agent work is waiting for a decision. | Console |
| 3 | "Review failed schedules" — Scheduled work needs recovery. | Schedules |
| 4 | "Review failed work" — Failed work needs recovery. | the failed item's screen |
| 5 | "Resume active work" — Live work is already running. | Console |
| 6 | "Review notifications" — Unread notifications need review. | **Watchlists** (that is where notifications live) |
| 7 | "Review eval runs" — Pending or failed eval runs need attention. | Evals |
| 8 | "Read-it-later: N items" — Your saved reading queue is waiting. | Library ▸ Media, with your Read later items open as a review set and focus in the Reader. The first time, the Reader shows the newest saved item ("Reviewing: Read later — 1 of N"); later, it picks up where you left off, and the set catches up with what is saved for later each time it opens. It is the same set Media ▸ Sets ▸ **Review read-later (N)** opens. If you pick something else while it loads — another item, another part of Library — your choice stands. |
| 9 | "Import Library sources" — Library content makes Console and RAG more useful. | Library, opened straight at its import surface (fixed, task-2765) |
| 11 | "Resume last conversation" — Pick up where you left off. With a recent conversation, this replaces the plain start suggestion and deep-links that conversation into Console. | Console |
| 12 | "Start a conversation" / "Start in Console" — Console is ready for a task (fresh profiles, or when the newest work wasn't a conversation). | Console |

With a failed item selected, the "Next:" line and the suggestion button
deliberately fall through to the next suggestion rather than repeating the
item's own recovery controls — the button always goes where its label says
(fixed, task-2760).

### Details — the readiness read-out

![Home with Details expanded](images/home/details.svg)

Expanding **Details** shows one dense block: a summary line
("Model: Ready | ACP: Blocked | Mode: Local | Server: Configured; local mode
| Active: 1 | Approvals: 0"), then "Runtime:", "Server sync:", a one-line
explanation ("Local mode is active. Server sync is optional."), "Agent
readiness: …", "Server events: …", and "Work: N active, N approvals" (plus
"Notifications: N unread" when any). Every readiness field shown is real:
"Model:" is driven by the same send-path check Console enforces. It reads
"Not set up" until a usable credential+model resolves, and "Not ready" when
the default connection's last connection check could not reach the server
or had its key rejected (or a local server answered it with any other error
status, a redirect, or an unreadable model list; a 403 or 404 only means the
model list is unavailable and leaves Model at Ready), wherever it ran
(Settings, Chat settings, Switch model or setup). It also reads "Not ready"
when the default model's last first reply never started (Console says "Not
ready · no reply"); Console still sends to that model, so Home still offers
**Start a conversation** rather than a setup or a reconnect, and a reply
clears it. "ACP:"
comes from the ACP runtime manager. The former "RAG:"/"MCP:" segments —
hard-coded constants nothing ever updated — were removed rather than shown
as lies (task-2761).

## Common tasks

1. **Recover an import that died with the app.** Reopen the app after a crash
   or quit mid-import: Home's **Needs Attention** lists the job as "● failed ·
   Library" / "Interrupted by app restart". It is already selected — press
   **Retry** ("Retry queued for \<file\>.") and check progress in
   [Library ▸ Import & export](library/import-and-export.md); Home's own
   row moves on its own as the job progresses (task-2763).
2. **Pick up where you left off.** With nothing urgent, the canvas offers
   **Resume conversation/note/reading: \<title\> (\<age\>)** for the newest
   thing you touched, and the terminal suggestion itself becomes "Resume
   last conversation" when one exists. Notes open in Library's editor,
   media in Library's item view, conversations in Console *at that
   conversation* — the one place "resume" actually resumes. Older work is
   one section down, in **Recent**.
3. **Clear flashcards that are due.** The "Flashcards due: N" row's **Review
   flashcards** lands on Study's flashcards section.
4. **See why agent work is blocked.** Expand **Details** for the runtime,
   server, and readiness lines — then verify anything surprising on the
   owning screen, not here (see Quirks).

## Keyboard & commands

**Home defines no keys of its own.** There are no single-letter mnemonics, no
way to select a rail row or press a canvas button from the keyboard beyond
**Tab**/**Shift+Tab** focus-walking, and nothing for a focused field to
swallow (Home has no text fields). What works is global: **Ctrl+1 … Ctrl+0**,
**F2–F5/F7–F10**, **Ctrl+P**, **Ctrl+Q**.

- **F1** here lists only the three inherited bindings (Tab / Shift+Tab /
  Ctrl+C copy) — it does not mention the global navigation keys.
- **F6** shows "No workbench pane focus target is available." — Home has no
  pane cycle.

Palette entries that land here: "Tab Navigation: Switch to Home".

## Related settings & docs

- Where the work comes from: [Library ▸ Import & export](library/import-and-export.md)
  (import jobs), [Watchlists](watchlists.md) 🚧 (runs and notifications),
  [Artifacts](artifacts.md) (Chatbooks), Study (flashcards),
  [Console](console.md) (conversations, agent runs).
- [Settings ▸ Providers & Models](settings.md) — what "Model: Ready" *should*
  reflect; [Settings ▸ Storage](settings.md) — where the databases behind the
  counts live.
- `config.toml`: `[home]` → `rail_state.sections` is the only key Home writes
  (which rail sections are expanded). Failures to save it are silent.
- [Guide index](index.md) — global keys and navigation.

## Quirks & troubleshooting

- **Approve/Reject/Pause/Resume did nothing.** By design today: they only
  toast "…is not connected to an active run service yet." Decide approvals on
  the owning screen — and note a Console approval waiting on you is **not**
  counted here: Home can show "Approvals: 0" and an empty Needs Attention
  while Console blocks on a decision.
- **"Review notifications" opened Watchlists.** Correct, if surprising —
  notifications live on the Watchlists screen.
- **No "Conversations: … · Notes: …" line at all.** Either you truly have no
  content, or the count queries failed silently — the two cases look
  identical, and a failed count also revives the "Import Library sources"
  suggestion for a full Library.
