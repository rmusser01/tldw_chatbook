# ADR-367: Local tools in a temporary chat: an allowlist, with the rest refused

Date: 2026-12-01
Status: Accepted (TASK-43813)
Supersedes: none (amends the agent-tool half of the temporary-conversations
design, `Docs/superpowers/specs/2026-07-31-temporary-conversations-design.md`)

## Context

A temporary (never-saved) Console chat promises one thing: nothing it does is
saved locally. `Chat/console_ephemeral.py` keeps that promise for agent tool
calls with a policy that is deliberately a **whitelist of sources**. Only the
built-ins are audited ("does this write locally?" is answerable by reading
them), so only they are judged one name at a time; a tool from any other
source is refused outright, "so unknown capability must fail toward
not-writing". The registry enforces it at its single dispatch point,
`ToolCatalogRegistry.invoke_by_name`.

Local tools (`LocalToolProvider`, source `local`) were added after that policy
was written and were never audited. The default did what it was designed to
do: in a temporary chat **every local tool is refused, reads included**. Two
things were wrong with that state, and neither was a decision anyone made
about local tools:

- the bridge still registered the local provider and added every local name to
  the run's allow-list regardless of `ephemeral`, so the model was offered
  tools that could only fail, and
- the refusal said "provided by an unaudited provider and may write to this
  device", which misdescribes a read such as `fs_read`.

The owner's ruling (2026-12-01) is that a temporary chat is read-only for
every durable-store tool. For local tools that means auditing them.

## Decision

**The `local` source becomes audited, with an allowlist rather than a
blocklist.** In a temporary chat a local tool runs only if it is on
`EPHEMERAL_ALLOWED_LOCAL_TOOLS`; every other local tool is refused with a
reason, and any local tool added later is refused until someone classifies
it. The built-ins keep their existing blocklist of write-shaped names: they
are a small, fixed, enumerated set. Local tools are 46 and growing across six
feature areas, so for them the fail-closed property is kept at the name level
instead of the source level.

A test builds the real local catalog with every gate on and fails on any tool
that is neither allowed nor refused by name, which the policy module's own
docstring admits its older tests cannot do for the built-ins.

**Refused tools are not offered.** In a temporary run the bridge registers a
name-filtered view of the local provider (the same view class it already uses
for colliding MCP tools) and builds the allow-list from that view, so neither
the allow-list nor the registry's catalog contains a refused local tool. The
registry's dispatch gate stays as it was: a refused tool named anyway, or
pulled in through tool discovery, is refused there.

**The audit.** Each allowed tool was read for anything that outlives the chat.

| Group | Tools | Verdict | Basis |
| :--- | :--- | :--- | :--- |
| File reads | `fs_list`, `fs_read`, `fs_glob`, `fs_grep` | allowed | the worker routes these outside its mutation path |
| Git reads | `git_diff`, `git_log`, `git_blame`, `git_branches` | allowed | read-only git subcommands |
| Web | `web_search`, `web_fetch`, `web_crawl`, `web_deep_search` | allowed | no local file or database writes |
| Attention, session | `ask_user`; `todo_create`, `todo_update`, `todo_get`, `todo_list` | allowed | the todo store is in memory |
| Store reads | `character_search`, `character_get`; the eight Watchlists reads; the three Kanban reads | allowed | no write statement in those paths |
| File writes | `fs_write`, `fs_mkdir`, `fs_edit`, `fs_patch` | refused | writes to disk |
| Store writes | `character_save`; the six Watchlists writers; the three Kanban writers | refused | each reason names its store |
| Not certified | `git_status`, `fs_search_index` | refused | see below |

Four calls inside that, each approved by the owner on 2026-12-01:

1. **File writes stay refused, including to the chat's own scratch.** This
   matches the built-in `write_file`, which the existing policy already
   refuses. A temporary session's file authority comes from its workspace's
   bindings with no ephemeral check, so inside a workspace with a writable
   folder binding (or a remote root) the file tools would write real project
   files. Allowing scratch-only writes would need policy that knows the run's
   file authority; that is a larger change and is not made here.
2. **Web tools are allowed, including `web_deep_search`, which spends LLM
   calls.** The promise is local durability only, never privacy or cost.
3. **`git_status` and `fs_search_index` stay refused.** `git_status` runs
   without `--no-optional-locks`, so it can rewrite the repository's index.
   The project-index package writes to disk and the index's own storage was
   not traced. Either can be allowed later once it is certified, by moving
   one name between two sets.
4. **It ships stacked on the Kanban tools branch (TASK-43781)**, which it
   depends on and classifies.

**Unchanged.** Every other source keeps the default: skills and MCP are not
registered in a temporary run, the virtual CLI and raw-shell providers are
refused, and the existing exceptions (session-local Canvas, the built-in
Library tools) stand.

## Alternatives considered

- **Leave the default and only stop offering local tools.** Smallest and
  safest, but a temporary chat would keep losing `fs_read`, `web_search` and
  `ask_user`, which is not what "read-only for durable-store tools" means.
- **Add `local` to the audited sources with a blocklist of writers**, as the
  built-ins do. Rejected: a local tool added later would be allowed in a
  temporary chat until someone noticed. The allowlist refuses it by default.
- **Allow the file-writing tools when the run's only root is scratch.**
  Rejected for now: it puts a file-authority decision inside a name-based
  policy, and it diverges from the built-in `write_file`. Named as a possible
  follow-up.

## Consequences

- In a temporary chat, 30 local tools now run that were refused before,
  `ask_user` and the file, web and store reads among them, and 16 are refused
  with a reason that says what each one writes.
- Adding a local tool now has a second step: classify it for temporary chats.
  The completeness test fails until it is on the allowlist or in the reasons;
  until then it is refused in temporary chats, which is the safe direction.
- The provider file (`Agents/local_tool_provider.py`) is untouched. The
  architecture boundary forbids it importing the temporary-chat policy, and
  the filtering belongs to composition: `Chat/console_ephemeral.py` holds the
  policy and the view, `Chat/console_agent_bridge.py` applies it.
- The ordinary tree must keep binding the real provider, not the filtered
  view: `bind_local_provider` rejects anything that is not the native class.
  That is pinned by the composition test.
