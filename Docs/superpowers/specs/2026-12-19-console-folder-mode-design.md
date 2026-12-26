# Console folder mode: build in a folder the way Claude Code and Codex do

Date: 2026-12-19
Status: Approved by the owner 2026-12-19. In the same message the owner asked for a review of the design before work continued; it was revised after that review and the owner then said to continue. Revised again 2026-12-26 after the merge-gate review (secret files hidden by name from runs that can reach a model on another machine, with a warning on switching, per owner decision 9; instructions never re-enabled behind the user's back; the trust prompt names later instruction files).
Related task: TASK-47903 (Design the Build view and one-step folder setup)
Related ADRs:
- ADR-071 (focus mode)
- ADR-084 (Change review opt-in)
- ADR-110 (provider fallback)
- ADR-174 (binding exclusions)
- ADR-317 (project-instruction consent; amended by TASK-47859)
- ADR-325 (workspace assistant defaults)
Evidence: the 2026-12-19 live Console UX critique (`.impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md`, 19/40)

## Intent

**What we observed.** In a live walkthrough, asking the Console to build a small game and save it into `~/Projects/pacman-game` took all of the following:
- a named workspace, with the folder typed and *Add folder* pressed (a typed path is otherwise dropped);
- **Allow write** in Settings ▸ Workspaces;
- **Full agent tools**, found under the built-in MCP server's detail page and marked "(next chat)";
- a new tab;
- a project-instructions consent prompt before every chat;
- an approval for every directory listing and every file write.

Nothing in the Console offered any of these steps. The empty Console gave no starting point for building, and after a successful write the user got a hash but no path and no way to open the result.

**Goal.** The owner wants the build-in-a-folder path to be as frictionless as possible for two people:
- a **non-technical user** who wants to "use AI to build stuff";
- a **technical power user** who uses Chatbook as a harness over several model APIs.

**Model to follow.** The owner asked for the handling Claude Code and Codex use:
- the folder you open is the project;
- one trust prompt the first time;
- a visible permission mode you can switch at any time;
- edits shown inline as diffs, with a way to undo.

## Owner decisions (2026-12-19)

1. Design the build path for **both personas**. The power-user cockpit stays. This design, folder mode (§1–§5) together with the layout of §6 and the empty folder screen of §7, is the **Build view** TASK-47903 asks for.
2. In a folder set up for building, **file edits do not ask, and every change can be undone**.
3. Handle it **the way Claude Code and Codex do**: folder-first, one trust prompt, a permission mode, inline diffs, undo.
4. Launching from a terminal opens a folder **only when one is named**: `tldw-cli .` or `tldw-cli ~/Projects/pacman-game`. A plain `tldw-cli` starts exactly as it does today.
5. **Approach A** (below): a folder is a one-folder workspace that Chatbook sets up automatically.
6. Related rulings from the same session:
   - amend ADR-317 so the project-instruction consent is asked **once per workspace + folder + destination** (TASK-47859);
   - fix the four local-model runtime P0s first (TASK-47843..47846).
7. **Trust is remembered per folder + provider.** The first time a folder is used with a provider it hasn't been trusted for, the trust prompt shows again; later switches to that provider don't ask. This is the same rule as the project-instruction consent.
8. **`tldw-cli <folder>` while another copy of Chatbook is running on the same profile** prints a message and exits. Handing the folder to the running copy automatically is a possible follow-up, not part of this project.
9. **Secret files are hidden only from a model on another machine** (2026-12-26), with a warning when a chat that holds one's contents is switched to such a model.

Decision 2 is read strictly. **An edit goes through without asking only when Chatbook can prove this turn can undo it.** Everything else asks, and its card says why. The review found several ways today's Change review can miss an edit (§4.2), so "every change can be undone" is enforced per call rather than assumed per folder.

## Goals

- Open a folder and start building in one step, from three places: the terminal (`tldw-cli <folder>`), the empty Console, or first-run setup.
- Ask at most **one** question before the first send in a new folder: the trust prompt.
- Make **Accept edits** the default in a trusted, writable folder. Edits that this turn can undo never raise approval cards, and each turn's edits can be undone from the transcript.
- Show the permission mode at all times and let the user change it with a click, a key or the palette.
- Show every edit inline: what changed, where the file is, and how to open it.
- Leave power users their full Console. A folder workspace is an ordinary workspace in the rail, and multi-folder workspaces keep working as they do today.

## Non-goals

- A new top-level navigation destination. The Console stays the one place to work.
- Changing how a plain `tldw-cli` launch behaves.
- Auto-allowing shell or command execution. `virtual_cli`, raw shell and the persistent terminal keep their own arming and approvals.
- Replacing named multi-folder workspaces or the classic New Workspace dialog. That dialog still gets its own fixes (TASK-47857, 47858, 47860).
- Folder mode for `--serve` browser sessions.
- A hosted sandbox. Everything stays local.

## Anti-goals (failures even if it technically works)

- An edit that this turn cannot undo goes through without asking. That includes edits let through by an earlier "Always allow" or "Until Chatbook exits".
- Undo deletes or damages a file that existed before the turn.
- A user has to edit `config.toml`, or visit Settings, before their first file is written.
- Opening a folder silently changes tools or permissions for **other** chats or workspaces, or flips a global setting (for example Full agent tools).
  - Focus layout is app-wide by design (ADR-071). Opening a folder turns it on, and Ctrl+Shift+F turns it off.
- A folder's secrets (`.env`, key files) reach a provider on another machine without the user seeing that they would.
- Workspace extras (an auto-created Persona, memory controls, index settings) reappear in the folder flow.
- The trust prompt becomes a wall of jargon (UUIDs, binding ids, "root source", AGENTS.md without explanation).

## Approaches considered

- **A. A folder is a one-folder workspace, set up automatically (chosen).** "Open folder" finds or creates a workspace for that folder. It reuses bindings, project instructions, approvals, Change review and focus mode. One source of truth for what the agent can touch. Cost: workspace extras must be switched off for folder workspaces.
- **B. A new per-chat "current folder", separate from workspaces.** The closest mental model to Claude Code. Rejected: bindings, project instructions and Change review are all keyed to workspaces, so this would duplicate each of them and leave two permanent ways to give the agent a folder.
- **C. Let the Default workspace hold a folder.** Rejected: it breaks the deliberate rule that Default-workspace chats only get private scratch space, and it still needs everything A builds for permission modes and undo.

## Design

### 1. Entry points

**Terminal: `tldw-cli [FOLDER]`.** An optional positional folder (`.` allowed), with these rules:
- **Path rules.** The folder is resolved to a real path and checked with the binding admission rules (`_validate_folder_path_rules`) **before the UI starts**. A refused path prints the reason and exits. For example, run from `$HOME`: "Your home folder can't be opened as a project. Open a folder inside it, e.g. `tldw-cli ~/Projects/my-game`."
- **Already running.** If another copy is running on the same profile, the command prints "Chatbook is already running. Open this folder there with Ctrl+P ▸ Open folder… → /Users/…/pacman-game" and exits.
  - This is a lock **probe** in `app_entry`, before the app is built. The real instance lock is taken in `TldwCli.__init__` (app.py:1244 on dev `a475cb983f`), after DB migrations.
  - A plain `tldw-cli` keeps today's second-copy behaviour.
- **First launch.** On a fresh profile, first-run setup comes first. The folder is deferred the way a focus request already is (app.py:2818-2840 on dev `a475cb983f`), and finishing setup lands in the folder.
- **`--serve`.** FOLDER together with `--serve` is rejected with a one-line reason. Each browser session spawns its own app with no arguments (`asyncio.create_subprocess_exec` in Web_Server/serve.py, :2414 on dev `a475cb983f`).

**Other entry points:**
- **Empty Console.** The empty state offers **Open folder…** and a short **Recent folders** list (the folder workspaces used most recently). A folder that no longer exists shows as missing, with Remove.
- **Palette.** "Open folder…" and "Use this chat's folder for building" (the second converts a single-folder workspace; see §2).
- **First-run.** The "Build something" exit (TASK-47876) routes to Open folder….

### 2. The folder workspace

**A stored kind.** A folder workspace is a workspace marked "folder". `workspace_records` has no kind column today, so this needs a WorkspaceDB migration.

Everything folder-specific in this spec applies **only** to folder workspaces:
- the permission modes;
- prompt-free reads;
- the folder tool surface;
- Recent folders;
- the secret-file hiding.

Ordinary workspaces behave exactly as today.

**Find or create.** Opening a folder:
- **A folder workspace already holds this exact real path:** open it. If it is archived, offer to restore it.
- **A named workspace already binds this path, or a folder that contains it or sits inside it:** never add a second binding over the same tree. Two workspaces on one tree would share one Change review history per root, and one workspace's writes would get folded into the other's Undo. Offer:
  - **Open "‹named workspace›"**: opens it as an ordinary workspace, as today;
  - **Use it for building**: converts it (below). Only offered when it binds exactly this one folder and no SSH folder.
- **Otherwise:** create a folder workspace named after the folder's basename, then "basename (parent)", then a numeric suffix, and bind the folder.

**Converting a workspace.** Converting a single-folder workspace, from the palette or the offer above, is an explicit user action:
- its existing chats stay;
- an existing Persona and `ws-` permission profile stay attached;
- folder-mode defaults apply from the next send.

**Settings a folder workspace gets:**
- **The working root is always the folder.** ADR-317 ties the `fs_*` root to project instructions being on; folder workspaces don't. The instruction toggle only controls whether AGENTS.md is sent. This needs an ADR-317 amendment.
- **Indexes are off.**
- **Change review is enabled when the user chooses an edit option** (§3).
- **No auto-created Persona.** This needs an ADR-325 amendment: an explicit New Workspace still gets the "{name} Agent" Persona.
- **Its own permission profile (`ws-<id>`)**, so an "Always allow" clicked in a folder chat stays inside it. The profile id is stored outside the Persona-bound `assistant_defaults` shape, for example in workspace settings. This is covered in the ADR-325 amendment.

**Startup jobs skip folder workspaces:**
- The Full agent tools upgrade counts any binding as "uses agent features" (`full_agent_tools_upgrade.py`) and would otherwise flip the global switch on a fresh profile.
- The ADR-325 Persona backfill would otherwise give the workspace a Persona on its retry path.

**Leaving folder mode.** Adding a second folder ends folder mode: the chip hides, edits ask, and the workspace becomes ordinary. Removing the folder again does not silently restore it; the palette command converts it back.

**Mode scope.** The mode is stored per folder workspace, so two tabs on the same folder share it.

### 3. The trust prompt

**When it shows:**
- the first time a folder workspace is used with a provider endpoint;
- again the first time the same folder is used with a provider it hasn't been trusted for (owner decision 7).

It is the only question before the first send.
- **Trust key.** Trust reuses the TASK-47859 workspace acknowledgement as its record, so one record answers both the trust prompt and the project-instruction consent:
  - the key is `workspace_acknowledgement_key`: the workspace, its full folder set and the destination `(execution_key or provider, base_url)`;
  - it is stored in `workspace_project_instruction_acks`;
  - it is not the per-session `project_instruction_notice_key`.

  Because the key includes the folder set, re-pointing a binding at another folder re-asks. A model change on the same endpoint does not.
- **Switching provider.** Switching a folder chat to an untrusted provider shows the prompt before the next send. The choices are pre-filled from the folder's current state, so it is one click.
- **Mid-run provider changes never bypass trust:**
  - ADR-110 fallback candidates the folder isn't trusted for are refused through `FallbackRuntime.refuse`, with a plain reason in the transcript;
  - a sub-agent or review slot routed to an untrusted provider (`override_provider`) is refused when the child starts, and the parent sees why.

  Neither case prompts mid-run.

```
┌ Open pacman-game? ──────────────────────────────────────────────┐
│ ~/Projects/pacman-game                                           │
│ The assistant can read the files in this folder.                 │
│                                                                  │
│ (•) Let it create and edit files                                 │
│     Changes can be undone. Chatbook keeps a private history of   │
│     this folder for 30 days.                                     │
│ ( ) Read-only                                                    │
│                                                                  │
│ This folder's AGENTS.md (2 KB), and any added later here or in   │
│ its subfolders, are sent to OpenAI as project guidance.          │
│ Hidden from the assistant: .env, and any secret files added      │
│ later  ·  Manage                                                 │
│                                    [ Open folder ]   [ Cancel ]  │
└──────────────────────────────────────────────────────────────────┘
```

**The instruction-file line** is always shown, and it **is** the ADR-317 consent, as amended by TASK-47859. It covers this folder's instruction files now and later, including AGENTS.md files in subfolders and files created after the prompt, for this folder and provider.
- When files exist, it names them and their size, and says that ones added later, here or in subfolders, are sent too.
- When none exist, it reads "If this folder gets AGENTS.md files, they're sent to ‹provider› as project guidance."

**Secrets.**
- A folder workspace hides well-known secret files (`.env` and its usual variants, plus private-key files) from any run that can reach a model **on another machine**: its own model, a fallback model or a sub-agent's model (owner decision 9). They are matched **by name**, in the check every workspace-confined read path already makes (reading, listing, searching file contents, the git tools), so a secret file created after the prompt is hidden too. It writes no ADR-174 exclusions, so the user's own exclusions keep their meaning. Such a run cannot write them either.
- A run the user started, whose every model is on this machine, can open, create and edit one **by name**, one call at a time. Listings, searches and git output keep leaving them out for every run, because a search cannot say which secret files it returned. Any localhost address counts as this machine, so a local proxy or a tunnel to another machine does too.
- **Switching models warns.** When a chat that holds a secret file's contents (read earlier on a model on this machine) is switched to a model on another machine, the switch asks first: "Send .env to OpenAI? This chat includes the contents of .env, read while using a model on this machine. If you switch, they're sent to OpenAI with the rest of the chat. To leave them behind, start a new chat." [Switch anyway] [Cancel]. A send that reaches such a model another way (a Settings or Persona change, a fallback) is refused, and Console shows the same warning for the model that was refused. Yes allows it and retries the turn, or, where no failed turn is left to retry, says to try again. Underneath, one check on every provider call in the app (`chat_api_call`, and the Console's llama.cpp transport) refuses any request to a model on another machine that carries a value from a secret file a local model opened, unless the user said yes: a summary on a hosted helper model, a sub-agent, a fallback, a retry, a workflow, research, or another chat that retrieved it. "Not sent to OpenAI: this includes the contents of .env, which stays on this machine." A summary that would carry such a value goes to the chat's own model instead of a hosted helper model when that model may receive it (it is on this machine, or you said yes for it); otherwise the summary fails and nothing is sent. The check keeps fingerprints of the values, taken when a model on this machine opened or wrote the file, and looks for them in the text itself. So forks, restarts and a deleted or changed `.env` are covered. It catches whole values copied verbatim, not encoded or paraphrased ones, nor a value containing whitespace, a quote, backtick, backslash or `=,:;`. Saying yes covers those files for that provider and endpoint, in every chat, until Chatbook restarts. A palette command forgets every recorded value, for a false match.
- Automatic runs (workflows, goals, scheduled and mobile), `@` references, code review and the external MCP server never open them, whatever the model.
- Not caught: a secret read by an armed `shell_exec` or a filesystem MCP tool the user added, because neither is recorded; `/generate-image` and remote TTS, which send text outside the provider call; a value a local model puts into its own web or MCP tool arguments; and conversation indexing with a hosted embeddings model. The external MCP server withholds a conversation message that holds such a value.
- When the folder is trusted for a model on another machine, the prompt lists the ones that exist now, under "Hidden from the assistant", and says later ones are hidden too. Manage (slice 3) turns the hiding off for this folder. The exact name list is left to the builder; it is a list of names, so a secret file under another name stays visible.
- Today `.env` is deliberately readable (`Utils/sensitive_paths.py:104-106`), so this is new, scoped to folder workspaces.
- Folder workspaces are local. Adding an SSH folder makes the workspace an ordinary one, because the remote worker has no copy of the rule.
- Not covered: an armed `shell_exec`, which is not confined to the workspace and can read anything the user can.

**The undo line is honest about storage.** Change review keeps a shadow history of the whole folder, not just changed files, so the copy says "a private history of this folder".
- Choosing the edit option is the user's opt-in to Change review. This needs a dated ADR-084 amendment: opting in may happen in the folder trust prompt as well as in Settings.
- "Read-only" does not enable Change review. Switching to an edit mode later enables it and shows the same line.

**When undo can't work, the edit option says so instead of promising undo.** In each case it reads "Let it create and edit files — asks before each edit", followed by:
- *No usable Git:* "(install Git 2.36 or newer to make edits undoable)". This is a capability test that runs Git and checks its version: reuse the check in `Workspaces/native_git.py:213-220`. Don't use `ShadowRepoService.available` (`change_tracking.py:420-424`): it only tests that a Git file exists, which passes for macOS's command-line-tools stub.
- *Folder over Change review's budget* (20k files or 2 GB): "(this folder is too large to track changes)". The size check runs before the prompt is drawn.

### 4. Permission modes

A chip in the status line shows the mode and opens a three-item menu. The chip stays visible at every width.

| Mode | Binding | Edits inside the folder | Reads inside the folder |
|---|---|---|---|
| **Accept edits** (default after "Let it create and edit") | read-write | no card **when this turn can undo the edit** (§4.2); otherwise a card that says why | no card |
| **Ask before edits** | read-write | a card per edit, with the TASK-47887 preview | no card |
| **Read-only** | read-only | edit tools are not offered (today's read-only behaviour) | no card |

#### 4.1 What counts as an edit tool

Today four hand-kept lists disagree:

| List | Contents |
|---|---|
| `WRITE_TOOL_NAMES` | `write_file` |
| `workflow_task_scope._FILE_WRITES` | 4 fs tools |
| `console_tool_inventory` | the same 4, plus a non-existent `fs_delete` |
| `local_tool_dispatch` | 3 fs tools |

Define the edit set once:
- **Source:** the edit set is `worktree_effect == "write"` (`local_tool_provider.py:3771`): `fs_write`, `fs_edit`, `fs_patch`, `fs_mkdir`.
- **Derived lists:** derive the other lists from it, including Change review's `WRITE_TOOL_NAMES`.
- **Deletes:** no agent tool deletes or renames files (`fs_patch` refuses both), so deletes happen only through the shell, which always asks.
- **External MCP clients:** the `fs_*` tools are also exposed to external MCP clients. Folder modes never apply to those calls.

#### 4.2 The undo gate (per call, not per folder)

Accept edits lets an edit through only when all of these hold for **this call**:
1. **This turn has a usable baseline for the folder.** The turn's `TurnHandle` for the root has a baseline and no tracking error, checked at the existing `await_baseline` gate. Sub-agent child windows use their own handle. A baseline can fail per turn: over budget, timed out after 120 s, a Git error, or a filter or promisor refusal.
2. **The target can be tracked:**
   - it is not ignored by the folder's `.gitignore`;
   - it is not under Change review's forced excludes (`dist/`, `build/`, `node_modules/`, `.venv/` and others; `change_tracking.py:54-72`) or a binding exclusion;
   - it is not inside a nested repo;
   - it stays under `max_file_bytes` (10 MB) both before and after the write.
3. **Nothing stronger applies:**
   - an explicit per-tool **Ask** or **Off** in Tools & MCP;
   - a Persona rule with `require_confirmation` (ADR-325).

Otherwise the call shows a card. The card says "This change can't be undone" with the reason, or names the setting that asks.

While the folder's first baseline is still being made, the chip reads "Accept edits · preparing undo…". ADR-084 never makes a chat wait for that.

#### 4.3 Grants can't skip the gate

Today an explicit tool-level **allow** is never floored (`MCP/permission_store.py:2522-2528`), and approval cards offer "Until Chatbook exits", "Remember these inputs" and "Always allow this tool". In folder workspaces:
- **"Can't be undone → ask" is a floor applied after all grants**, saved or for the session, the same way ADR-325 applies `require_confirmation`.
- **Edit cards drop the standing grants.** They offer **Allow once** and **Switch to Accept edits**, not "Always allow" or "Until Chatbook exits".
- **An explicit Allow** set in Tools & MCP lets trackable edits through in every mode. Untrackable edits still ask.

#### 4.4 Undo must be safe

These are fixes to Change review that Accept edits depends on:
- **Undo never deletes a file that existed before the turn.** Today a pre-existing ignored file is missing from the baseline and force-added only at the end snapshot. It then looks "Added", and Undo All's un-create deletes the original (`change_turn_tracker.py:29`, `change_revert.py`). This is a live bug today, filed separately.
- **Every edit tool feeds Change review's write set** (§4.1).
- **Directories a turn created are removed by Undo when they are empty.** Until then, `fs_mkdir` of a new empty folder counts as harmless.

#### 4.5 Other rules

- **Reads.** In a trusted folder workspace, `fs_list`, `fs_read`, `fs_glob` and `fs_grep` inside the root don't ask, except on excluded paths, which still refuse, and secret files, which refuse for a model on another machine. In a run the user started whose every model is on this machine, a secret file opens by name like any other file. Those tools carry no risk tags; they ask today only because the default is *ask*. This needs a new ADR, "permissions by folder trust", which also records the undo gate. It resolves TASK-47901 for folder workspaces.
- **Still asks in every mode:**
  - command execution (`virtual_cli` writes, raw shell, the persistent terminal);
  - any tool that isn't a file read or edit inside this folder and whose policy asks: MCP servers, web tools, notes, characters.
- **Writes outside the folder** are impossible already: `fs_*` is confined to the root, `.git` writes are refused, and the sensitive-path denylist applies.
- **Sub-agents** inherit the parent chat's mode and are never more permissive.
- **Persistence.** The mode is restored when the folder is reopened.
- **Key binding.** The builder picks a key that passes the key-ownership tests. Not Shift+Tab, which moves focus backwards for keyboard users. Click and palette also work.
- **Audit.** The run log records "allowed by Accept edits" or "asked: can't be undone (reason)" for each edit call.

### 5. Tool surface

**The set.** A folder-mode chat is offered a named, small set **without** turning on the global Full agent tools switch:
- `fs_list`, `fs_read`, `fs_glob`, `fs_grep`, `fs_write`, `fs_edit`, `fs_patch`, `fs_mkdir`;
- the read-only `git_*` tools, only when the folder is a Git repo.

**What's taken away:**
- **The built-in `read_file` / `list_directory` / `write_file` are hidden in folder chats.** Their relative paths land in private scratch (`Tools/file_operation_tools.py:176-198`). That is the "hash but no path" trap from the walkthrough.
- **`fs_write`'s Agent-Lesson promotion fields are left out of its schema in folder chats**, to save tokens.

**Fitting small windows.** Measure the set's token cost and set a minimum context window for building.
- An unverified local model is planned at 4,096 tokens, with a 3,072-token input ceiling and a 1,024-token reply (`Agents/first_request_window.py:29-31`). The full 68-tool surface costs about 13.8k tokens, so even the small set may not fit that plan, and a 212-line file can't be written in a 1,024-token reply.
- Below the minimum, §7 says the model is too small to build and how to fix it. TASK-47843 (use the server's real window) is a hard dependency.

**Timing.** Tool changes take effect at the next send (TASK-47856).

### 6. Layout

- Opening a folder from `tldw-cli <folder>` or the empty Console turns on the **focus layout** (ADR-071): status line, transcript and composer.
  - Focus is app-wide, so it applies to other tabs too.
  - Ctrl+Shift+F toggles it.
  - This needs an ADR-071 amendment for the new entry point.
- Opening a folder from the cockpit's palette keeps the current layout.
- Fix actions that would open Settings (which turns focus off) are offered inline where possible, and otherwise return to focus afterwards.
- The folder-mode status line shows the folder name, the model's short name (TASK-47873), the permission chip and context use.

```
 pacman-game  ~/Projects/pacman-game
 ──────────────────────────────────────────────────────────
  You  Build me a Pac-Man game I can play in my browser.
  Assistant
   ✎ Created index.html  +212        ▸ diff  Open in browser
   Done. Open index.html to play; arrow keys move.
   ✎ 1 file changed  +212 −0             Undo All  Review
 ──────────────────────────────────────────────────────────
 > make the ghosts faster
 ──────────────────────────────────────────────────────────
 Qwen 27B · local   ✎ Accept edits   context 4%
```

### 7. The empty folder screen

Before the first message, the folder screen shows:
- **The folder** and its access.
- **A one-line model status** with an inline fix when something will fail. These reuse TASK-47843 / 47851 / 47846 copy:
  - "No model set up — Set up";
  - "Context window unknown — Set";
  - "Max tokens 4,096 is low for a reasoning model — Raise";
  - "This model's context window is too small to build (needs ‹N›) — Choose another".
- **Three starter prompts**, which put their text into the composer for editing and never send by themselves. They depend on whether the folder is empty:
  - **Empty folder:** "Build a small game I can play in my browser", "Make a one-page website about …", "Write a script that …".
  - **Existing project:** "Explain what's in this folder", "Find and fix a bug in …", "Add a feature: …".

### 8. Edits in the transcript

- **Reuse the existing pieces.** The turn file card already has per-file rows, expandable diffs and **Undo All** / **Review**, and `ConsoleToolDiffRow` already exists. Add **Open** and **Reveal** to them (TASK-47866) rather than building a second row type.
- **Open in browser.** For an `.html` file, Open is labelled **Open in browser**.

### 9. Security and safety

- **Folder admission** uses the existing rules (`_validate_folder_path_rules`: real path, not root or home, not app data, no symlink escape) before the UI starts.
- **Trust** is keyed per folder + provider + endpoint. Fallback candidates and sub-agent providers can't bypass it.
- **Accept edits** lets an edit through only when this turn can undo it (§4.2). Grants can't skip that check (§4.3), and Undo never deletes a pre-existing file (§4.4). Every edit decision is logged.
- **Secrets.** In a folder workspace, well-known secret files are hidden by name, on every workspace-confined read path (not an armed `shell_exec`), from any run that can reach a model on another machine. Switching a chat that holds one's contents to such a model warns first, and one check on every provider call refuses to send their values to another machine without a yes.
- **Scope.** Nothing in folder mode affects another workspace's permissions or tool gates, or flips a global setting. External MCP clients never get folder modes.

### 10. Accessibility

- Every action is reachable by keyboard.
- The mode is named in text, never by colour alone, and the chip never hides at narrow widths.
- Plain language everywhere: no binding ids, profile ids or UUIDs in folder-mode copy.

## Testing

**The fresh-profile UAT** (extends TASK-47899) walks this path, with no `config.toml` edit:
1. `tldw-cli <tmp folder>` on a fresh profile with a scripted local model. First-run setup comes first and lands in the folder.
2. The trust prompt, choosing Let it create and edit.
3. The build request.
4. The file is written with no card, and shows a diff row and an Undo All card.
5. Undo All restores the folder.
6. A write to an ignored file asks, saying "can't be undone".
7. Switching to Ask brings the card back.
8. Switching the chat to a second provider shows the trust prompt.

**Unit tests cover:**
- the mode-to-policy mapping;
- every undo-gate condition in §4.2;
- grants not skipping the gate;
- Undo never deleting a pre-existing ignored file;
- the derived edit-tool set;
- the Git capability and size fallbacks;
- trust keying, including refusing an untrusted fallback provider and an untrusted sub-agent provider;
- secret files hidden from runs that can reach a model on another machine, the switch warning, and the egress check on every provider route (llama.cpp transports included, local sends never refused);
- startup jobs skipping folder workspaces;
- the `tldw-cli` cases: refused path, already running, `--serve`, first-run deferral;
- find-or-create, including nested and named-workspace overlap, conversion and name clashes;
- no Persona and a separate permission profile;
- the per-chat tool surface: built-in file tools hidden, minimum window;
- external MCP `fs_*` calls unaffected by folder modes, and MCP conversation reads withholding a message that holds a recorded secret value (plan Task 3b).

## Documentation

- A short "Build in a folder" section at the top of the Console guide.
- Updates to:
  - `sessions-tabs-workspaces.md` (folder workspaces);
  - `agent-runs-and-tools.md` (permission modes, undo gate);
  - `First_Run_Setup.md` (the Build exit);
  - `getting-started.md` (`tldw-cli <folder>`).

## Left to the builder

- The mode key.
- Exact copy, within the plain-language rule.
- Where the mode and trust are stored (Workspace DB columns or workspace settings), following the schema migration rules.
- The exact secret-file name list.
- The per-chat tool-surface mechanism, and the measured minimum window.
- How Recent folders are ranked.
- Splitting a task further where a PR would be too large.

## Implementation tasks to file after approval

They are grouped into three slices. Each slice is useful on its own.

**Slice 1: open a folder and build, with edits still asking.** No new undo risk. It removes five of the six frictions from the walkthrough. Because slice 1 promises no undo, it deliberately differs from the full design in four places:
- **The prompt promises no undo.** The trust prompt's edit option reads "Let it create and edit files — asks before each edit". It does not enable Change review and has no undo line. Opting in, and the Git and size checks, come in slice 2.
- **Instructions stay on, and the user's choice is never undone silently.** Folder sessions start with project instructions on and the trust prompt is the consent. A folder session whose instructions were turned off is not sent: the send is refused with copy that says how to turn them back on. Fully separating the root from the instruction toggle, with a "don't send AGENTS.md" switch, comes later.
- **No Manage link.** The secrets line has no link, and in slice 1 the hiding cannot be switched off; Manage comes in slice 3.
- **Plan:** `Docs/superpowers/plans/2026-12-19-console-folder-mode-slice-1.md`.

1. **The folder workspace kind:**
   - WorkspaceDB migration;
   - find-or-create, with overlap handling and conversion;
   - no Persona; its own permission profile (ADR-325 amendment);
   - startup jobs skip folder workspaces;
   - the root always the folder (ADR-317 amendment).
2. **The folder tool surface:** the named set, the built-in file tools hidden, the promotion fields trimmed, and the measured minimum window. Depends on TASK-47843.
3. **The trust prompt:**
   - keyed per folder + provider, merged with the TASK-47859 consent;
   - secret files hidden from runs that can reach a model on another machine (one name rule in the shared sensitive-path check), with a warning before a chat holding one is switched to such a model, and one egress check on every provider call (plan Task 3b);
   - fallback and sub-agent trust enforcement.
4. **Reads without prompts** in a trusted folder workspace (new ADR, "permissions by folder trust"; resolves TASK-47901 for folder workspaces). Edits ask with the TASK-47887 preview. Palette "Open folder…".

**Slice 2: Accept edits.**
5. **Undo hardening:**
   - one edit-tool set derived from `worktree_effect`;
   - empty created directories removed by Undo;
   - builds on the separate fix for Undo deleting pre-existing ignored files.
6. **The undo gate and the grant floor:**
   - §4.2–4.3, extending the new ADR;
   - the ADR-084 amendment for opting in from the prompt;
   - the prompt's undo line, with the Git capability and folder-size checks.
7. **Permission modes and the chip:** persistence, precedence of explicit settings, sub-agent inheritance, audit lines, the card's "Switch to Accept edits".

**Slice 3: surfaces.**
8. **The empty folder screen:** Open folder…, Recent folders (including missing and archived), starter prompts, the model status line.
9. **Open / Reveal / Open in browser** on the existing turn card and `ConsoleToolDiffRow` (builds on TASK-47866).
10. **The focus layout on folder entry** (ADR-071 amendment) and the folder status line.
11. **`tldw-cli [FOLDER]`:** the early already-running probe, refused-path messages, the `--serve` rejection, first-run deferral.
12. **Docs**, and the fresh-profile folder-mode UAT (extends TASK-47899).
