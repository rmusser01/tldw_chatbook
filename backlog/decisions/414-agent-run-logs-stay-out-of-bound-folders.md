# ADR-414: Agent run logs stay in app-owned storage, never in a bound folder

- Status: Accepted
- Date: 2026-12-19
- Deciders: owner delegate (2026-12-19 Console project-work UX review, TASK-47900)
- Governance: TASK-47900; amends the run-memory design spec §3.3
  ([2026-07-27-agent-programmatic-run-memory-design.md](../../Docs/superpowers/specs/2026-07-27-agent-programmatic-run-memory-design.md));
  keeps TASK-1270's guarantee

## Context

The run-memory design (§3.3) wrote each agent run's full log into the run's
first writable workspace folder, "making it a user-visible artifact they can
open, diff, and keep". TASK-1270 later dotted the directory (`.agent-runs/`)
because TASK-850 let `grep_files`/`glob_files` search workspace folders, so a
sub-agent could read its parent's log. It added a `.gitignore` containing
`*`.

The 2026-12-19 walkthrough found the cost: as soon as a user made a project
folder writable, the app created `.agent-runs/` in it. That is clutter in the
user's project, and it holds full tool results, which can include secrets.
No reader needs the log in the folder. The Console reads it through a
process-local locator, and `search_run_log` resolves it by run id.

## Decision

1. The log root is always the run's app-owned sandbox root (`roots[0]` of
   `allowed_file_roots`), never a bound folder. Outside the Console that is
   `<user data>/tool_sandbox/.agent-runs/`. In the Console it is the chat's
   private scratch space, which is what a chat with no folder already used.
   `resolve_log_root` and the Console's native source selection
   (`native_source_storage._AgentSources.prepare`) both choose it.
2. The app no longer writes, renames or deletes anything under a bound
   folder for run logs. A log an older version left there stays where it is.
3. Readers still find those logs. `search_run_log scope="conversation"`
   searches the resolved log root and the current writer's own root (a
   Console chat's scratch, which the global root does not name), admitting
   both as `agents.history` sources. Only for a run it cannot find there
   does it call `legacy_log_roots(writer)`: the Console chat's own admitted
   folders (read roots), read through the chat's own Workspace registry with
   its handle retired afterwards (TASK-46524). Any other writer gets no
   folders, and the app's active Workspace is never read. That lookup is
   best effort: a refused or failed admission leaves the run reported as not
   located. The backup owner (`Agents/recovery.py`) keeps claiming
   `<folder>/.agent-runs` for registered folders, unchanged.
4. TASK-1270's guarantee holds without renaming anything in a user's folder.
   New logs sit outside every folder the file tools search, apart from the
   sandbox root, where the dot hides them. An undotted `agent-runs/` an older
   version left at the top of a bound folder is hidden from `grep_files` and
   `glob_files` like a dotted one (`_is_hidden_within`), so a sub-agent
   cannot read the tool results it holds.

Per-folder keying under the app data directory was considered and skipped:
run ids are UUIDs, and every reader resolves a log by run id.

## Consequences

- A user's project folder gets no new `.agent-runs/` directory.
- In the Console, a folder-bound chat's run logs now end with the chat's
  scratch space, as an unbound chat's always did. A later chat session for
  the same conversation can still search logs from before this change that
  sit in the folder, but not logs written after it.
- TASK-1270's undotted-to-dotted rename now runs only under the log root. A
  folder whose last agent run predates 2026-07-28 may still hold an undotted
  `agent-runs/`. The app leaves it on disk but hides it from the file tools,
  and the user guide says it is safe to delete. A user's own top-level
  directory with the run-log name is hidden from those tools too; deeper ones
  are not.
