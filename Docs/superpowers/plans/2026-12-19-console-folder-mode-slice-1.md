# Console folder mode, slice 1: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Open a folder from the Console palette and build in it. Slice 1 covers five things: a one-folder workspace that Chatbook manages, a small folder tool surface, one trust prompt per folder and provider, secret files kept from models on another machine, and reads that don't ask. Edits still ask.

**Architecture:** Approach A from the spec. A folder is a workspace with a stored kind of `folder`. Everything folder-specific keys off that kind and the workspace's one folder binding:
- the folder tool set;
- the trust prompt;
- the read lift;
- the derived `ws-<id>` permission profile.

Trust reuses the TASK-47859 workspace acknowledgement, so one record answers both the project-instruction consent and the folder trust prompt.

**Tech Stack:** Python 3.12, Textual 8, SQLite (WorkspaceDB), pytest.

**Spec:** `Docs/superpowers/specs/2026-12-19-console-folder-mode-design.md`. Slice 1 is tasks 1–4 of its "Implementation tasks" section, with Task 3b here for owner decision 9 (2026-12-26). Read §2, §3, §4.5 and §5.

---

## Read this first: spec corrections, dependencies, open questions

### Corrections to the spec (verified in code at base `b9ad5e77c9`)

> **Refreshed 2026-12-26 against dev `a475cb983f`:** the schema numbers, the size-ratchet table, the ADR number and the line numbers of `Workspace_DB.py`, `console_chat_controller.py`, `app.py` and `serve.py`. Every other line number is a snapshot from `b9ad5e77c9`: find the place by the symbol named beside it, not by the number.

1. **The trust key in §3 is the wrong function.**
   - `project_instruction_notice_key(locator, provider, endpoint)` is the per-session key. Its callers are `Chat/console_project_dispatch.py:136-142` and `console_chat_controller.py` (around :980).
   - The amended consent on branch `fix/console-ux-B-workspace` (PR #4310) keys by **workspace, the full folder set (`binding_id\0locator` of every runtime binding) and the destination**:
     - `project_instruction_acknowledgement_key` builds the key, through `workspace_acknowledgement_key(registry, workspace_id, provider, endpoint)` in the new `Chat/console_project_consent.py`;
     - the table `workspace_project_instruction_acks` stores it.
   - The destination tuple is `(resolution.execution_key or resolution.provider, resolution.base_url)`.
   - This plan uses that key as the trust key. The behaviour is unchanged: re-pointing the folder re-asks, and a model change on the same endpoint does not.
2. **Slice 1 cannot promise undo.** The spec's slice line says "no new undo risk", yet the §3 prompt says "Changes can be undone" and makes "Let it create and edit files" the user's opt-in to Change review.
   - That opt-in is the ADR-084 amendment the spec lists under slice **2** task 6.
   - Undo today can delete a pre-existing ignored file (TASK-47905, not fixed).
   - In slice 1, therefore:
     - the edit option reads **"Let it create and edit files — asks before each edit"**;
     - the prompt does **not** enable Change review;
     - the Git-capability and folder-size checks move to slice 2. They only choose undo copy.
   - Slice 1 has no undo line.
3. **The Persona backfill already skips explicit-None workspaces.** `Workspaces/agent_provisioning.py:161-167` skips archived, Default, defaults-set and `assistant_defaults_explicit_none`. Creating folder workspaces with `assistant_defaults=None` is enough; Task 1 only adds a test.
4. **A version-checking Git test already exists.** §3 says "today's Git check only tests a file exists". That is true of `ShadowRepoService.available` (`Workspaces/change_tracking.py:420-424`). However, `Workspaces/native_git.py:213-220` already runs `git --version`, refuses the macOS stub and requires 2.36 (`GIT_TOO_OLD`, :81/:94). Slice 2 should reuse it, not write a new one.
5. **The Full agent tools upgrade is one-shot, and its runs signal also matters.**
   - `run_full_agent_tools_upgrade` (`Agents/full_agent_tools_upgrade.py:620-665`) returns early once its marker is recorded. On a fresh profile it records LIGHT at the first launch, before any folder exists.
   - The exposure is the retry after a FAILED check. On that path both signals see folder use:
     - the binding (:559);
     - the runs DB, because `fs_*` calls are not in `LIGHT_SURFACE_TOOL_NAMES` (:533).
   - Task 1 fixes the binding signal and Task 2 fixes the runs signal.
6. **The working root is already the folder for a fresh folder chat.**
   - The `fs_*` root follows project instructions (`Chat/console_provider_composition.py:552-566`, `console_agent_reply.py:152`).
   - New sessions start enabled (`ProjectInstructionControlState.new_session()`, `Chat/console_project_instructions.py:51-58`).
   - A sole eligible binding is auto-selected (`console_chat_controller.py:1036-1092`).
   - Only "Disable" (`console_chat_controller.py:2198-2202`, the notice and setup modals, the recovery panel) or a legacy disabled session falls back to scratch.
   - Fully decoupling the root from the toggle, as §2 asks ("the toggle only controls whether AGENTS.md is sent"), would rework the selection and authority chain. That chain lives in `console_agent_reply.py`; the cost is the rework, not the lines (it has 30 lines of headroom on dev `a475cb983f`).
   - **Slice 1 keeps instructions on in folder workspaces, and never overrides the user to do it.** New folder sessions start enabled and the trust prompt is the consent. A folder session whose instructions are off (the user pressed Disable, or a legacy disabled session in a converted workspace) is **not sent**: the pre-send step refuses with copy that says why and how to turn them back on, and keeps the draft. Silently re-enabling would undo a choice the user can still see in the UI. There is no "don't send AGENTS.md" switch in slice 1 (open question Q1).
7. **Indexes are already off.** Project indexes have "one application-owned, explicitly started writer" (`Workspaces/project_index/service.py:1`) and never auto-start. Nothing to do.
8. **The "Manage" link** in the §3 mock-up would open Settings mid-send. In slice 1 the line reads "Hidden from the assistant: .env, and any secret files added later". A run that can reach a model on another machine never sees them; a run whose every model is on this machine can open, create and edit one by name, and switching a chat that holds one's contents to another machine warns first. That is owner decision 9: Task 3 hides them from every run, and Task 3b relaxes that for local runs and adds the warning. The line shows only for a model on another machine. Slice 1 has no control to turn hiding off; slice 3's Manage adds one. The Manage link moves to slice 3, with the Settings-return work in §6.
9. **The spec's other citations check out:**
   - `first_request_window.py:29-31`;
   - `change_tracking.py:54-72`;
   - `permission_store.py:2522-2528`;
   - `sensitive_paths.py:104-106`;
   - `file_operation_tools.py:170-198`;
   - `local_tool_provider.py:3771-3784`;
   - `console_tool_inventory.py:54` (`fs_delete`).

   TASK-47901's description used to call the reads "risk-tagged". They are not (`tags=()`, `local_tool_provider.py:459-490`); the task text was corrected on 2026-12-26.

### Work in flight

| Dependency | State on 2026-12-19 | Effect on this slice |
|---|---|---|
| TASK-47859, ADR-317 workspace consent (`fix/console-ux-B-workspace`, PR #4310; the branch also carries TASK-47857/58/60/61/67) | Implemented on its branch, not merged. On 2026-12-26 PR #4310 conflicts with dev: its v15→v16 migration number is taken by dev's ADR-244 migration, so it moves to the next free version | **Hard dependency for Task 3.** Task 3 can be written stacked on that branch, but it merges after it. Tasks 1 and 2 don't need it. |
| TASK-47843, real context window (`fix/task-47843-ctxwin`) | Backlog commits only | Task 2 ships the folder set, the schema trim and the measured `FOLDER_MIN_CONTEXT_TOKENS` constant without it. The **minimum-window refusal** (Task 2, Step 9) lands only after it merges. Without it, every unverified local model plans at 4,096 tokens and would be refused. |
| TASK-47856, gates at the next send | No branch | **No dependency.** The folder surface is computed on every send inside the planner (Task 2), so it already applies at the next send. |
| TASK-47887, write preview | No branch | No dependency. Edit cards keep today's form and gain the preview when it lands. |
| TASK-47905, Undo deletes ignored files | Filed | Not a slice-1 dependency once correction 2 is applied. |

### Open questions (recorded, not blocking; the plan's default is in brackets)

- **Q1.** Should folder mode offer "Don't send AGENTS.md" without losing the folder root? [No in slice 1; needs real root/toggle decoupling.]
- **Q2.** Should a server-level `ask` on the `local:__local__` key block the read lift? [Yes. The lift applies only to a state whose `origin == "global_default"`, so a server-level (`server_default`) or per-tool (`tool_override`) Ask wins, as does a changed definition. A profile-wide Ask set as the `global_default` of the folder's own `ws-<id>` profile is still lifted: that profile exists only for this folder, and the trust prompt is the newer, more specific choice.]
- **Q3.** Do archived **named** workspaces count for overlap? [No. Only non-archived named workspaces count; an archived **folder** workspace on the exact path gets the restore offer.]
- **Q4.** How do non-queue routes (wake, goal, workflow, mobile companion) behave in an untrusted folder? [No prompt. They run without the read lift, and the project-instruction consent returns cancel in folder workspaces (Task 3).]
- **Q5.** What happens to hidden secret files after switching to a local provider? [A manual Console run whose every model, fallbacks included, is on this machine can open, create and edit them by name, one call at a time; listings, searches and git still leave them out (Task 3b). Their values are then never sent to a model on another machine without a yes: one content check in `chat_api_call` and the gateway's two llama.cpp transports refuses any route that would. Switching models warns first, and a refused Console turn offers "Send anyway…". Automatic runs (workflows, goals, scheduled and mobile) never open them. User-added ADR-174 exclusions are untouched either way.]
- **Q6.** What does the trust check cost? [Each queued send in a folder workspace pays one extra bounded provider resolution (`_resolve_for_send_bounded`). Task 3b adds no preflight. Its check runs at dispatch and costs one `stat` while no secret value is recorded. Once one is, tokenizing a 200k-character history took 6-43 ms under load, and hashing the unique tokens about 1 ms.]
- **Q7.** How are plain-chain (ADR-110) fallback candidates keyed? [As `(provider, None)`. Hosted engine providers resolve with an empty `base_url` (`console_library_destination.py:144-150`), so they match. Local providers whose resolution carries a URL (llama.cpp) are refused until trusted under that key. This fails closed.]

---

## Global Constraints

- **Workspace scope.** Everything folder-specific applies only when `WorkspaceRecord.workspace_kind == "folder"`. Ordinary workspaces behave byte-identically, and each task has a test that proves it.
- **No global setting changes.** Opening a folder never writes `config.toml` or flips a global gate, Full agent tools included. It never changes another workspace's permissions.
- **Plain-language copy.** Folder-mode text never shows binding ids, profile ids or UUIDs.
- **Markup** (CLAUDE.md, TASK-1513):
  - `notify()` calls that interpolate runtime text pass `markup=False`;
  - Button labels and tooltips wrap runtime values in `escape_markup(...)` from `tldw_chatbook/Utils/input_validation.py`;
  - `Static(..., markup=False)` for modal copy.

  `python scripts/check_markup_interpolation.py` must pass.
- **Size ratchets.** No growth in `chat_screen.py`, ever. Measured on dev `a475cb983f` (2026-12-26); PRs #4319, #4418 and #4333 raise several of these when they land, so re-measure on the fresh `origin/dev` each PR branches from (the two ratchet tests print every file's measure and pin):

  | File | Budget | Headroom |
  |---|---|---|
  | `Chat/console_agent_bridge.py` | 10,361 | 0 |
  | `Chat/console_chat_controller.py` | 28,980 | 0 |
  | `Agents/local_tool_provider.py` | 5,673 | 0 |
  | `UI/Console_Modules/workspace.py` | 9,195 | 0 |
  | `UI/Console_Modules/wiring.py` | 4,062 | 0 |
  | `Tools/remote_worker_bundle.py` (generated from `Utils/sensitive_paths.py`, `Tools/local_tool_impls.py` and others) | 5,875 | 0 |
  | `Workspaces/registry_service.py` | 4,541 | 8 |
  | `Agents/agent_service.py` | 7,828 | 9 |
  | `Chat/console_agent_reply.py` | 1,199 | 30 |
  | `Chat/console_runtime.py` | 7,222 | 36 |
  | `app.py` | 5,776 | 38 |

  New logic goes in new modules. A wiring line that must go into a file with no headroom (a constructor argument, a call-site argument) raises that file's pin by exactly the lines added, with a dated comment (owner rule 2026-10-04); each task below names those lines. Run both ratchet tests before every push (the light CI tier skips them).
- **Branching.** Branch each PR from a fresh `origin/dev`, not this worktree. This worktree's base has `chat_screen.py` 20 lines over budget; dev fixed that in #4293.
- **Schema.** On dev `a475cb983f` WorkspaceDB is at **v16** (`_CURRENT_SCHEMA_VERSION`, `Workspace_DB.py:32`; v15→v16 is the ADR-244 mobile migration, with `(15, 16, WORKSPACE_MIGRATION)` in `DB/recovery_operations.py:128`). TASK-47859 (PR #4310) needs the next version for `workspace_project_instruction_acks`. This plan assumes it lands first and takes **v16→v17**, so the folder kind is **v17→v18**; if the folder kind lands first, it takes v17 and PR #4310 moves to v18. Either way, check `_CURRENT_SCHEMA_VERSION` on `origin/dev` before writing the migration. The step follows `tldw_chatbook/DB/migrations/README.md`:
  - log `db_sha256`, never a path;
  - no VALID_TABLES or EXPECTED_CHACHANOTES_INDEXES rows (those apply to chachanotes only);
  - no new index, so no plan pin;
  - a `(17, 18, _WORKSPACES_FOLDER_V17_TO_V18_SQL)` step in `_workspace_catalog()` (`DB/recovery_operations.py`): the ALTER, the trigger and, last, `INSERT INTO schema_version (version) VALUES (18)`. The catalog loop (:131-136 on dev) adds each later step's `statements[:-1]` verbatim to the installed-DDL catalog, and an ALTER is not text that `sqlite_master` holds. So this step needs a catalog transform like `_agent_runs_v23_catalog` (:1100-1121), applied by the loop for this step in place of `statements[:-1]`: rewrite the v17 `CREATE TABLE workspace_records (…)` text as `sql[:-1] + ", workspace_kind TEXT NOT NULL DEFAULT 'named' CHECK (workspace_kind IN ('named', 'folder')))"` and add the trigger's `CREATE TRIGGER` text. A test compares the result with `sqlite_master` of a migrated database. (`WORKSPACE_MIGRATION` is ADR-244's mobile constant, not a template; PR #4310's own step is `migrations.project_instruction_acks_migration()`.)
- **Test isolation.** Every pytest run uses a scratch profile (memory: pytest-always-through-scratch-wrapper). Define this once per shell:

```bash
ptest() {
  S=$(mktemp -d "${TMPDIR:-/private/tmp}/fm.XXXXXX")
  mkdir -p "$S/home/.config/tldw_cli" "$S/xdg/config" "$S/xdg/data" "$S/xdg/cache"
  HOME="$S/home" XDG_CONFIG_HOME="$S/xdg/config" XDG_DATA_HOME="$S/xdg/data" \
  XDG_CACHE_HOME="$S/xdg/cache" TLDW_CONFIG_PATH="$S/home/.config/tldw_cli/config.toml" \
  PYTHONPATH="$PWD" .venv/bin/python -m pytest --basetemp="$S/bt" -q "$@"
}
```

- **Pre-push gate for every PR:**
  - `./scripts/preflight.sh`
  - `.venv/bin/ruff check tldw_chatbook --select F`
  - `.venv/bin/python Tests/lint/ruff_gate.py`
  - `.venv/bin/python scripts/check_markup_interpolation.py`
  - `ptest Tests/Architecture/test_module_size_ratchet.py Tests/Architecture/test_screen_size_ratchet.py`
- **ADR numbers collide across branches.** Take the next free number when the ADR is written (the highest on dev `a475cb983f` is 431) and recheck at merge time (`lessons-backlog-hygiene.md`).
- **Backlog.** File one task per PR before starting, with ids assigned against `origin/dev` (memory: backlog-ids-assign-against-origin-dev). Record verification in each task's Implementation Notes, never in User Guide pages.
- **PR hygiene.** Never arm auto-merge or un-draft a PR that isn't queue-ready.

## Review Focus

Each line names the input most likely to hurt a user, and the test that pins it in the owning task.

1. **A second "Add folder" on a folder workspace** must end folder mode: no read lift, no folder tool set. Pinned by Task 1, `test_adding_a_second_folder_makes_the_workspace_ordinary`.
2. **Trusting provider A must not cover provider B.** That includes a fallback candidate and a sub-agent `override_provider`. Pinned by Task 3, `test_fallback_to_an_untrusted_provider_is_refused_with_a_reason` and `test_subagent_override_to_untrusted_provider_is_refused`. The inverse also holds: a child routed to an already-trusted provider is admitted (`test_subagent_to_a_trusted_second_provider_is_admitted`, which builds both keys from real `ConsoleProviderResolution` objects so a `base_url` mismatch fails the test).
3. **A folder that was deleted or moved after trust** must refuse the send with a plain reason. It must not fall back to scratch silently. Pinned by Task 3, `test_missing_folder_refuses_the_send`.
4. **`.env.example` and a `.key` Keynote file must stay visible**, while `.env`, `.env.production` and `id_ed25519` are hidden on every workspace-confined read path from any run that can reach a model on another machine, including files added later and nested repositories, and openable by name by a run whose every model is on this machine. Pinned by Task 3, Step 4b, and Task 3b, Step 1 (`Tests/Chat/test_console_folder_secret_by_name.py`).
5. **An explicit per-tool Ask in Tools & MCP beats the read lift.** So does a Persona `require_confirmation` rule. Pinned by Task 4, `test_explicit_tool_ask_beats_folder_trust` and `test_persona_confirmation_still_floors_a_lifted_read`.
6. **Switching a chat that holds `.env`'s contents to a model on another machine** must warn before anything is sent, and Cancel must keep the current model. Pinned by Task 3b, `test_switching_to_a_remote_model_warns_when_the_chat_holds_secrets`.
7. **A listing or search after an allowed by-name read** must still leave `.env` out, and a summary of a chat that quotes it must not go to a hosted auxiliary model. Pinned by Task 3b, `test_listing_and_search_hide_secrets_after_an_allowed_read` and the egress tests.
8. **A local send that quotes a recorded value** must never be refused, or the local chat stops working. Pinned by Task 3b's "Not refused" egress tests.

---

## PR order and parallelism

```
Task 1 (kind) ──┬── Task 2 (tool surface)   [Step 9 waits for TASK-47843]
                └── Task 3 (trust prompt)   [merges after TASK-47859] ──┬── Task 4 (reads + palette)
                                                                         └── Task 3b (local reads + switch warning)
```

- Task 2 and Task 3 can be built in parallel once Task 1 is on `dev`. They touch disjoint files, except that both add one line to `Chat/console_runtime.py` and Task 3 extends Task 1's preflight module. Rebase whichever lands second.
- Task 4 needs Task 3's acknowledgement helper and destination field.
- Task 3b needs Task 3's root sets, stale mark and `FolderTrustFacts`, and can be built beside Task 4. Until it lands, Task 3 hides secret files from every run in a folder workspace, which is safe.

---

### Task 1: The folder workspace kind (PR 1)

**Files:**
- Modify: `tldw_chatbook/DB/Workspace_DB.py`
  - `_CURRENT_SCHEMA_VERSION` (:32 on dev `a475cb983f`) becomes 18;
  - add `_MIGRATE_V17_TO_V18_STATEMENTS` beside the module's other statement tuples;
  - add `needs_v18` in `_initialize_schema` (:434) and the step `_migrate_v17_to_v18` after the newest step (`_migrate_v15_to_v16`, :905, on dev; `_migrate_v16_to_v17` once PR #4310 lands);
  - add `set_workspace_kind`;
  - change `has_runtime_binding` (:951).
- Modify: `tldw_chatbook/DB/recovery_operations.py`: the `(17, 18, …)` step and its catalog transform (see Schema in Global Constraints).
- Modify: `tldw_chatbook/Workspaces/models.py:165-200`. `WorkspaceRecord` gains `workspace_kind`.
- Modify: `tldw_chatbook/Workspaces/registry_service.py`:
  - add one line to `_workspace_from_row`;
  - add the `workspace_kind` keyword to `create_workspace` and pass it to the row insert (Step 7);
  - delete the redundant comment `# Filter to only local-filesystem bindings` (:3399 on dev).

  About +2 net, within the file's 8 lines of headroom.
- Modify: `tldw_chatbook/Chat/console_turn_context.py:176-193`. `resolve_turn_tool_policy_profile_id` falls back to `ws-<id>` for folder workspaces.
- Create: `tldw_chatbook/Workspaces/folder_workspace.py`.
- Create: `tldw_chatbook/UI/Console_Modules/folder_send_preflight.py`.
- Modify: `tldw_chatbook/UI/Console_Modules/prompt_queue.py:1338-1349`. Call the preflight after the tools-check hold, before `scope`.
- Modify ADRs:
  - `backlog/decisions/325-workspace-assistant-defaults.md`, adding a dated amendment;
  - `backlog/decisions/317-console-project-instruction-local-state-and-preflight.md`, adding a dated amendment;
  - the matching rows in `backlog/decisions/README.md`.
- Test:
  - `Tests/DB/test_workspace_db.py`
  - `Tests/Workspaces/test_folder_workspace.py` (new)
  - `Tests/Workspaces/test_agent_provisioning.py`
  - `Tests/Agents/test_full_agent_tools_upgrade.py`
  - `Tests/Chat/test_turn_context_posture.py`
  - `Tests/UI/test_console_prompt_queue.py`

**Interfaces:**
- Produces:
  - `WorkspaceRecord.workspace_kind: str`, either `"named"` (the default) or `"folder"`.
  - `WorkspaceDB.set_workspace_kind(workspace_id: str, kind: str) -> None`. It raises `sqlite3.IntegrityError` for any other value, through the CHECK constraint.
  - `folder_workspace.FOLDER_KIND = "folder"`.
  - `folder_workspace.FolderOpenOutcome`, a frozen dataclass with these fields:
    - `status: Literal["opened", "created", "restore_offer", "overlap", "refused"]`
    - `workspace_id: str | None = None`
    - `name: str | None = None`
    - `convertible: bool = False`
    - `message: str = ""`
  - `folder_workspace.find_or_create_folder_workspace(registry, path: str | Path) -> FolderOpenOutcome`
  - `folder_workspace.convert_to_folder_workspace(registry, workspace_id: str) -> FolderOpenOutcome`. It refuses unless the workspace is not Default and its local plus SSH folder bindings number exactly one, a local one (the trigger's own predicate). It sets the kind with `registry.db.set_workspace_kind(id, "folder")` and then calls `registry._bump_mutation_generation()`, as Research does (`research_source_sync.py:465`): the direct DB write bypasses the registry, and Console's caches (`UI/Console_Modules/workspace.py:410-480`, :4775-4830; `Chat/console_turn_context.py:129`; `tools_inspector_wiring.py:429`) and the secret-hiding listener (Task 3) revalidate only on that generation.
  - `folder_workspace.is_folder_workspace(registry, workspace_id: str | None) -> bool`. True only for a `folder`-kind workspace with no SSH binding. It never raises; any failure means False.
  - `folder_workspace.folder_binding(registry, workspace_id: str) -> WorkspaceRuntimeBinding | None`. It returns the sole local-filesystem binding from `registry.list_folder_bindings`, or None.
  - `folder_send_preflight.run_folder_send_preflight(controller: Any, session_id: str | None) -> Awaitable[str | None]`. It returns refusal copy, or None to proceed.

- [ ] **Step 1: Write the failing migration tests** in `Tests/DB/test_workspace_db.py`. Model them on the rollback test of dev's newest Workspace migration (`test_v10_archive_chronology_migrates_unknown_history_and_rolls_back` is the older precedent).

```python
def test_v18_workspace_kind_defaults_named_and_rolls_back(tmp_path):
    # create "old"; drop the trigger + column, delete version 18,
    # add trigger refuse_v18 on schema_version insert of 18
    # -> WorkspaceDB(path) raises IntegrityError("version failure");
    #    MAX(version) == 17 and "workspace_kind" not in table_info
    # drop refuse_v18, reopen -> version == _CURRENT_SCHEMA_VERSION
    assert LocalWorkspaceRegistryService(upgraded).get_workspace("old").workspace_kind == "named"

def test_workspace_kind_rejects_unknown_values(tmp_path):
    with pytest.raises(sqlite3.IntegrityError):
        db.set_workspace_kind("w", "project")

def test_adding_a_second_folder_makes_the_workspace_ordinary(tmp_path):
    # registry.create_workspace(... assistant_defaults=None); set kind folder;
    # add_folder_binding(w, a)  -> kind stays "folder"
    # set_folder_binding_access(binding_a, allow_write=True) -> still "folder" (upsert of the sole binding)
    # add_folder_binding(w, b)  -> get_workspace(w).workspace_kind == "named"

def test_an_ssh_binding_makes_the_workspace_ordinary(tmp_path):
    # folder workspace, its local binding removed; add an ssh-filesystem binding -> kind "named"

def test_has_runtime_binding_ignores_folder_workspaces(tmp_path):
    # a folder workspace with one binding -> has_runtime_binding(("local-filesystem",)) is False
    # plus a named workspace with a binding -> True
```

- [ ] **Step 2: Run them and confirm they fail.**
  Run `ptest Tests/DB/test_workspace_db.py -k "v18 or workspace_kind or second_folder or ssh_binding or has_runtime_binding_ignores"`.
  Expected: FAIL (no `workspace_kind` column, no `set_workspace_kind`).

- [ ] **Step 3: Implement the v18 migration** in `Workspace_DB.py`.
  - **Statements.** Use a statements tuple like v8→v9, not a `.sql` file. The `.sql` loader of the v9→v10 step splits on `;`, which would break a trigger body.

```python
_MIGRATE_V17_TO_V18_STATEMENTS = (
    "ALTER TABLE workspace_records ADD COLUMN workspace_kind TEXT NOT NULL "
    "DEFAULT 'named' CHECK (workspace_kind IN ('named', 'folder'))",
    "CREATE TRIGGER workspace_folder_kind_second_folder AFTER INSERT ON "
    "workspace_runtime_bindings WHEN NEW.binding_kind IN ('local-filesystem', "
    "'ssh-filesystem') BEGIN UPDATE workspace_records SET workspace_kind = 'named' "
    "WHERE workspace_id = NEW.workspace_id AND workspace_kind = 'folder' AND "
    "(NEW.binding_kind = 'ssh-filesystem' OR (SELECT COUNT(*) FROM "
    "workspace_runtime_bindings WHERE workspace_id = NEW.workspace_id AND "
    "binding_kind IN ('local-filesystem', 'ssh-filesystem')) > 1); END",
)
```

  - **`needs_v18`:** `version < 18 or "workspace_kind" not in table_info(workspace_records)`. The step runs the statements and then `INSERT INTO schema_version (version) VALUES (18)` in one `transaction(immediate=True)`.
  - **Why a trigger.** It is the "leaving folder mode" rule of §2, and it costs `registry_service.py` no lines. The count guard keeps an upsert of the sole binding from flipping the kind. An SSH binding always flips it: folder workspaces are local-only, because an SSH binding's worker never receives the secret-name rule (Task 3).
  - **`set_workspace_kind`:** a parameterized `UPDATE workspace_records SET workspace_kind = ? WHERE workspace_id = ?`.
  - **`has_runtime_binding`:** join `workspace_records` and add `AND r.workspace_kind != 'folder'`.
  - **`WorkspaceRecord`:** add `workspace_kind: str = "named"`, validated in `__post_init__` against `("named", "folder")`.
  - **`_workspace_from_row`:** add `workspace_kind=row["workspace_kind"],`. Every reader uses `SELECT *`, so no query changes. Delete the comment line at registry_service :3399.

- [ ] **Step 4: Run the Step 1 tests, then the whole DB and registry suites.**
  Run `ptest Tests/DB/test_workspace_db.py Tests/Workspaces/`.
  Expected: PASS.

- [ ] **Step 5: Write the failing find-or-create tests** in `Tests/Workspaces/test_folder_workspace.py`. Use a real registry on `tmp_path` and a real folder tree.

```python
def test_open_creates_a_folder_workspace_bound_read_only_without_persona(tmp_path):
    out = find_or_create_folder_workspace(registry, tmp_path / "pacman-game")
    assert out.status == "created" and out.name == "pacman-game"
    rec = registry.get_workspace(out.workspace_id)
    assert rec.workspace_kind == "folder"
    assert rec.assistant_defaults is None and rec.assistant_defaults_explicit_none
    (b,) = registry.list_folder_bindings(out.workspace_id)
    assert b.metadata.get("access", "ro") == "ro"

def test_open_twice_returns_the_same_workspace(...):  # status "opened", same id
def test_archived_folder_workspace_offers_restore(...):  # status "restore_offer"
def test_named_workspace_on_the_exact_folder_offers_convert(...):  # "overlap", convertible=True
def test_named_workspace_on_a_parent_or_child_offers_open_only(...):  # "overlap", convertible=False
def test_name_clash_falls_back_to_parent_then_number(...):
    # existing names "app", "app (work)" -> third "app" under work/ becomes "app 2"
def test_home_and_root_are_refused_with_the_path_rule_message(...):  # status "refused", message from validator
def test_convert_requires_exactly_one_folder_and_never_default(...):
def test_convert_refuses_a_workspace_with_an_ssh_folder(...):  # "This workspace has an SSH folder."
def test_convert_bumps_the_mutation_generation(...):  # Console caches see kind "folder" at once
def test_convert_keeps_persona_defaults(...):  # assistant_defaults unchanged, kind folder
def test_bind_failure_after_create_archives_the_half_made_workspace(monkeypatch, ...):
```

- [ ] **Step 6: Run them and confirm they fail.**
  Run `ptest Tests/Workspaces/test_folder_workspace.py`.
  Expected: FAIL with ModuleNotFoundError.

- [ ] **Step 7: Implement `Workspaces/folder_workspace.py`.** Write the behaviour these tests pin, in this order.
  1. Resolve with `validate_folder_binding_path(path)` (registry_service :490). Catch `WorkspaceRegistryServiceError` and return `refused` with its message.
  2. Scan `registry.list_workspaces(include_archived=True)` and each workspace's `registry.list_folder_bindings(id)`.
     - An exact locator match on a folder workspace gives `opened`, or `restore_offer` if it is archived.
     - Overlap (equal, ancestor or descendant) with a non-archived named workspace gives `overlap`, with `convertible = (exact match, its local plus SSH folder bindings number exactly one and that one is local, and it is not Default)`.
  3. Otherwise create the workspace:
     - `workspace_id, _ = next_local_workspace_identity(registry)` (registry_service :4210);
     - the name is the first free of `basename`, `f"{basename} ({parent.name})"`, `f"{basename} {n}"` for n ≥ 2, compared case-folded against every workspace name;
     - call `registry.create_workspace(workspace_id=..., name=..., assistant_defaults=None, workspace_kind="folder")`, so the record is born a folder workspace in one insert (`create_workspace` gains a keyword `workspace_kind: str = "named"`, passed to the row insert; +2-3 lines in `registry_service.py`, which has 8 of headroom), then `registry.add_folder_binding(id, resolved)`.
     - If the bind fails, `registry.archive_workspace(id)` (best effort) and return `refused`.
     - **Leftovers.** A crash between the insert and the bind leaves a folder workspace with no binding. Step 2's scan archives a non-archived folder workspace that has no folder binding **and no conversations** (`registry.list_workspace_conversations(workspace_id)` is empty; registry_service :2788 on dev), so a leftover never shows up as a workspace and never takes the name. Only a half-made record looks like that: a folder workspace whose user removed its folder keeps its chats and is left alone. Tests: `test_half_made_folder_workspace_is_archived_on_the_next_open` and `test_folder_workspace_whose_folder_was_removed_keeps_its_chats`.
  4. Do **not** call `ensure_profile`. Permission-store writes seed a missing profile (`MCP/permission_store.py:1209-1216`), so `ws-<id>` comes into being on the first "Always allow".

- [ ] **Step 8: Write the failing profile, backfill and upgrade tests.**
  - In `Tests/Chat/test_turn_context_posture.py`:
    - `test_folder_workspace_without_defaults_resolves_its_own_profile` asserts the profile is `"ws-" + workspace_id`;
    - `test_converted_folder_workspace_keeps_its_explicit_profile`;
    - `test_named_workspace_without_defaults_stays_default`.
  - In `Tests/Workspaces/test_agent_provisioning.py`, `test_backfill_skips_folder_workspaces` asserts `run_workspace_agent_backfill` creates no Persona for a workspace made by `find_or_create_folder_workspace`.
  - In `Tests/Agents/test_full_agent_tools_upgrade.py`, `test_folder_workspace_binding_is_not_an_agent_signal` asserts `detect_agent_feature_use(None, db)` is None when the only binding belongs to a folder workspace.

- [ ] **Step 9: Implement the profile fallback** in `resolve_turn_tool_policy_profile_id`. After the explicit-profile branch, add `if getattr(record, "workspace_kind", "named") == "folder": return f"ws-{record.workspace_id}"`.

- [ ] **Step 10: Write the failing preflight tests** in `Tests/UI/test_console_prompt_queue.py`.
  - `test_folder_send_with_instructions_off_is_refused_and_says_how_to_turn_them_on`: a session in a folder workspace whose instructions are off. Pressing Disable writes `ProjectInstructionControlState.legacy_disabled()` (controller :2201 on dev), so that one state covers both a user's Disable and a legacy session. `dispatch` returns REFUSED with the copy below, nothing launches, the draft is kept, and the store state is **unchanged**.
  - `test_new_folder_session_sends_with_instructions_on`: a fresh session (`ProjectInstructionControlState.new_session()`) is not refused.
  - `test_named_workspace_with_instructions_off_still_sends`: today's behaviour, unchanged.

- [ ] **Step 11: Implement `run_folder_send_preflight`, then the hook.**
  - **Lookups.** The session comes from `controller.store.sessions()` and the registry from `controller.app.workspace_registry_service`.
  - **Non-folder workspaces.** If `not is_folder_workspace(registry, session.workspace_id)`, return None.
  - **Disabled folder sessions.** If `session.project_instruction_state.project_instructions_enabled` is false, return the refusal "Not sent. Project instructions are off for this chat, and in a folder workspace the assistant works in the folder with its instructions. Turn them on from the rail: Project ▸ Enable." On dev the way back is the rail's "Off · Project" item, its Chat context view and **Enable** (`Chat/console_display_state.py:718-723`, `Widgets/Console/console_project_instructions.py:410-420`); use the labels as they read when this is built. The project-instruction notice is the wrong pointer: in folder workspaces it never shows, because consent returns cancel. Never change the state here. Slice 1 offers no way to chat in a folder workspace without its AGENTS.md (Q1), and the copy promises none.
  - **Missing session.** When `session_id is None`, the caller passes `self._ensure_active_session()`'s result through `store.active_session_id`. If there is still no session, return None; the folder check runs on the next send.
  - **Hook in `prompt_queue.dispatch`**, right after the tools-check block (:1348):

```python
refusal = await run_folder_send_preflight(controller, session_id or controller.store.active_session_id)
if refusal:
    self._notify(refusal, "warning"); self._focus_composer()
    return ConsolePromptDispatchResult(ConsolePromptDispatchStatus.REFUSED, detail=refusal)
```

  Check that `self._notify` reaches `app.notify` with `markup=False`. If it doesn't (wiring.py :3194 passes none), route the copy through `append_system_message` instead. Do not edit `wiring.py`, which has 0 headroom.

- [ ] **Step 12: Run every Task 1 test and the touched suites.**
  Run `ptest Tests/DB/test_workspace_db.py Tests/Workspaces/ Tests/Chat/test_turn_context_posture.py Tests/Agents/test_full_agent_tools_upgrade.py Tests/UI/test_console_prompt_queue.py`.
  Expected: PASS.

- [ ] **Step 13: Write the ADR amendments** (dated 2026-12-19, linked to the task).
  - **ADR-325:**
    - folder workspaces are created with explicit-None defaults and get no Persona; the backfill skip at `agent_provisioning.py:161-167` covers them;
    - their tool profile is the derived `ws-<workspace_id>`, created lazily;
    - conversion keeps existing defaults;
    - an explicit New Workspace is unchanged.
  - **ADR-317:**
    - folder workspaces keep project instructions on;
    - a folder session whose instructions are off is refused before sending, with copy that says how to turn them back on, so the `fs_*` root is always the folder and the user's choice is never undone silently;
    - decoupling the root from the toggle is deferred (Q1).
  - **README.** Update both rows in `backlog/decisions/README.md`.

- [ ] **Step 14: Run the pre-push gate (Global Constraints), then commit.**

```bash
git add tldw_chatbook/DB/Workspace_DB.py tldw_chatbook/DB/recovery_operations.py tldw_chatbook/Workspaces/models.py \
  tldw_chatbook/Workspaces/registry_service.py tldw_chatbook/Workspaces/folder_workspace.py \
  tldw_chatbook/Chat/console_turn_context.py tldw_chatbook/UI/Console_Modules/folder_send_preflight.py \
  tldw_chatbook/UI/Console_Modules/prompt_queue.py Tests/ backlog/decisions/
git commit -m "feat(workspaces): folder workspace kind, find-or-create, own profile (TASK-<id>)"
```

---

### Task 2: The folder tool surface (PR 2)

**Files:**
- Create: `tldw_chatbook/Agents/folder_tool_surface.py`.
- Modify: `tldw_chatbook/Agents/plain_chat_tool_surface.py:299-361`. `light_surface_allowed_tools` gains `extra_local_names`.
- Modify: `tldw_chatbook/Chat/console_tool_surface_preview.py:1463-1544`. `apply_first_request_light_surface` passes `extra_local_names` through, and the meter capture callback receives the folder names.
- Modify: `tldw_chatbook/Chat/console_agent_bridge.py`, wiring only (the file has no headroom):
  - add the ctor arg beside `light_tool_surface`;
  - add a `folder_tool_names` param to `build_console_first_request_plan` and one call after the light block into `folder_tool_surface.apply_folder_names(...)`;
  - pass it from the bridge call site.
  - `folder_surface_for` and the application logic live in `Agents/folder_tool_surface.py`, not in the bridge. Raise the bridge's pin by exactly the wiring lines (about 4), with a dated comment.
- Modify: `tldw_chatbook/Chat/console_agent_preparation.py:583` and `tldw_chatbook/Chat/console_agent_preview_request.py:90`, the other planner callers.
- Modify: `tldw_chatbook/Chat/console_runtime.py:4926`, adding one line beside `light_tool_surface=`.
- Modify: `tldw_chatbook/Agents/full_agent_tools_upgrade.py:533`. The runs signal's light names include the folder set.
- Test:
  - `Tests/Agents/test_folder_tool_surface.py` (new)
  - `Tests/Chat/test_console_light_tool_surface.py`
  - `Tests/Chat/test_console_light_surface_context_meter.py`
  - `Tests/Agents/test_full_agent_tools_upgrade.py`

**Interfaces:**
- Consumes: Task 1's `is_folder_workspace` and `folder_binding`.
- Produces, in `folder_tool_surface`:
  - `FOLDER_READ_TOOL_NAMES = ("fs_list", "fs_read", "fs_glob", "fs_grep")`
  - `FOLDER_EDIT_TOOL_NAMES = ("fs_write", "fs_edit", "fs_patch", "fs_mkdir")`
  - `FOLDER_GIT_READ_TOOL_NAMES = ("git_status", "git_diff", "git_log", "git_blame", "git_branches")`, read from `_NATIVE_WORKTREE_EFFECTS`, `local_tool_provider.py:3769-3784`.
  - `folder_tool_names(root: Path) -> frozenset[str]`: read + edit, plus git reads when `(root / ".git").exists()`.
  - `narrow_to_folder_surface(allowed: Sequence[str], folder_names: frozenset[str]) -> tuple[str, ...]`. It keeps order and drops `SCRATCH_RELATIVE_PATH_TOOLS` (`Tools/file_operation_tools.py:170-198`). It is a no-op when `folder_names` is empty.
  - `folder_schema(schema: ToolSchema) -> ToolSchema`. For `fs_write` it returns a copy without `parameters["properties"]["promotion"]`. Every other schema comes back unchanged.
  - `FOLDER_MIN_CONTEXT_TOKENS: int`, the measured value (Step 7).
  - `folder_surface_names(registry, workspace_id: str | None) -> frozenset[str]`. It is empty unless the workspace is a folder workspace with a READY binding. It never raises.
- Produces in the bridge: `ConsoleAgentBridge.folder_surface_for(session_id: str | None) -> frozenset[str]`. The session's workspace comes from `self._store.sessions()`, read the way `_preview_conversation_id` (:6067) reads it. Any failure means empty.

- [ ] **Step 1: Write the failing unit tests** in `Tests/Agents/test_folder_tool_surface.py`.

```python
def test_folder_set_has_git_reads_only_in_a_repo(tmp_path):
    assert "git_status" not in folder_tool_names(tmp_path)
    (tmp_path / ".git").mkdir()
    assert {"git_status", "git_log"} <= folder_tool_names(tmp_path)

def test_builtin_scratch_file_tools_are_hidden_in_folder_chats():
    out = narrow_to_folder_surface(("read_file", "fs_read", "write_file", "calculator"), frozenset({"fs_read"}))
    assert out == ("fs_read", "calculator")

def test_promotion_fields_are_trimmed_from_fs_write_only():
    ...  # fs_write loses "promotion"; fs_edit schema identical object/content

def test_light_surface_keeps_folder_tools_when_asked():
    assert "fs_write" in light_surface_allowed_tools(
        ("fs_write", "web_fetch"), builtin_names=(), local_names=("fs_write", "web_fetch"),
        user_source_names=(), extra_local_names=("fs_write",))
    # and web_fetch is still dropped
```

- [ ] **Step 2: Run them and confirm they fail.**
  Run `ptest Tests/Agents/test_folder_tool_surface.py`.
  Expected: FAIL (ModuleNotFoundError).

- [ ] **Step 3: Implement `folder_tool_surface.py` and the `extra_local_names` kwarg.** The kwarg joins `keep` as `local & frozenset(extra_local_names)`, and session-disabled tools still win.

- [ ] **Step 4: Write the failing planner tests** in `Tests/Chat/test_console_light_tool_surface.py`. Reuse `_production_bridge` and `_send`.
  - `test_a_folder_chat_is_offered_the_folder_set_without_full_agent_tools` asserts that, with `full_agent_tools_enabled` absent, the native names equal light set ∪ folder set.
  - `test_a_folder_chat_with_full_agent_tools_hides_scratch_file_tools`.
  - `test_an_ordinary_workspace_chat_is_unchanged` asserts exactly today's light set.
  - `test_folder_surface_applies_at_the_next_send_after_conversion` converts between two sends.
  - In `Tests/Chat/test_console_light_surface_context_meter.py`, `test_the_meter_counts_the_folder_set`.

- [ ] **Step 5: Thread the folder names through the planner.**
  - **Planner signature.** `build_console_first_request_plan(..., folder_tool_names: frozenset[str] = frozenset())`.
  - **Light mode.** Pass `extra_local_names=folder_tool_names` into `apply_first_request_light_surface`.
  - **Every mode.** After the light block, set `allowed_tools = narrow_to_folder_surface(allowed_tools, folder_tool_names)` and map the plan's schemas through `folder_schema` when `folder_tool_names` is non-empty.
  - **Callers.** Each of the three planner callers passes `folder_tool_names=self.folder_surface_for(session_id)`.
  - **Wiring.** ConsoleRuntime injects `folder_tool_surface=lambda ws: folder_surface_names(self._app.workspace_registry_service, ws)` as one line.
  - **Ordinary chats.** An empty set leaves every list and schema byte-identical. The Step 4 test proves it.

- [ ] **Step 6: Run the planner tests.**
  Run `ptest Tests/Chat/test_console_light_tool_surface.py Tests/Chat/test_console_light_surface_context_meter.py Tests/Chat/test_console_ordinary_tree_widening.py`.
  Expected: PASS.

- [ ] **Step 7: Measure the folder set and pin the minimum.**
  - Add `test_folder_min_context_covers_the_folder_schemas`. It builds the real `LocalToolProvider` schemas for the folder set (git included) through `folder_schema`, and measures them with `catalog_schema_tokens(schemas, model="qwen", api_endpoint="llama_cpp", native_tools=True)` (`Agents/agent_service.py:1260`).
  - Assert `FOLDER_MIN_CONTEXT_TOKENS >= measured + 1024 (reply) + 1024 (prompt and one file read)`.
  - Set the constant to the measured value rounded **up** to the next 1,024.
  - Record the measured number in the task's Implementation Notes.

- [ ] **Step 8: Fix the upgrade's runs signal.**
  - Add `test_folder_tool_runs_are_not_an_agent_signal` to `Tests/Agents/test_full_agent_tools_upgrade.py`. A runs DB whose only tool calls are `fs_read`/`fs_write` gives no signal.
  - Then set the default `light_names` to `(*LIGHT_SURFACE_TOOL_NAMES, *FOLDER_READ_TOOL_NAMES, *FOLDER_EDIT_TOOL_NAMES, *FOLDER_GIT_READ_TOOL_NAMES)` at :533.
  - Run `ptest Tests/Agents/test_full_agent_tools_upgrade.py`.
  - Expected: PASS.

- [ ] **Step 9: Add the minimum-window refusal. Only after TASK-47843 is on `dev`; otherwise leave it for a follow-up PR and say so in the PR body.**
  - **Test.** `test_a_folder_send_on_a_too_small_window_is_refused_with_the_fix` in `Tests/UI/test_console_prompt_queue.py`.
  - **Copy:** "This model's context window is too small to build (needs {N:,} tokens). Choose another model or raise its context window."
  - **Implementation.** Add a step to `run_folder_send_preflight`. It compares the session's authoritative window (the value TASK-47843 makes authoritative; read it from the same place the first-request plan does) with `FOLDER_MIN_CONTEXT_TOKENS`.
  - **Unknown windows.** An unknown window does not refuse.

- [ ] **Step 10: Run the pre-push gate, then commit.**

```bash
git add tldw_chatbook/Agents/folder_tool_surface.py tldw_chatbook/Agents/plain_chat_tool_surface.py \
  tldw_chatbook/Chat/console_tool_surface_preview.py tldw_chatbook/Chat/console_agent_bridge.py \
  tldw_chatbook/Chat/console_agent_preparation.py tldw_chatbook/Chat/console_agent_preview_request.py \
  tldw_chatbook/Chat/console_runtime.py tldw_chatbook/Agents/full_agent_tools_upgrade.py Tests/
git commit -m "feat(console): folder chats get the fs tool set, scratch tools hidden (TASK-<id>)"
```

---

### Task 3: The trust prompt (PR 3)

Until Task 3b lands, the secret-file rule below hides them from every run in a folder workspace.

**Files:**
- Modify: `tldw_chatbook/Chat/console_project_consent.py`. This file is from TASK-47859.
  - Add `dispatch_destination` and `remember_workspace_consent`.
  - Return `"cancel"` instead of `"prompt"` for folder workspaces without an ack.
- Modify: `tldw_chatbook/Chat/console_project_dispatch.py:136-142` and `tldw_chatbook/Chat/console_workflow_preparation.py:~2184`. Both inline destination tuples become `dispatch_destination(resolution)`.
- Create: `tldw_chatbook/Chat/console_folder_trust.py`.
- Create: `tldw_chatbook/Widgets/Console/folder_trust_modal.py`.
- Modify: `tldw_chatbook/UI/Console_Modules/folder_send_preflight.py` (from Task 1), adding the trust step.
- Modify: `tldw_chatbook/Utils/sensitive_paths.py`, the one place the rule lives, so the readers do not change:
  - `SECRET_FILE_NAMES`, a frozenset of exact names (Step 3), and `is_secret_file_name(name)`. Both fold names with the module's one rule, `_name_key` / `fold_path_part` (`sensitive_paths.py:876-886`), not `.casefold()`;
  - two sets of resolved roots behind one lock, which readers consult as a union:
    - the published set, which `set_secret_hiding_roots(roots)` replaces whole;
    - a run-scoped map from run id to worktree root, which `add_run_secret_hiding_root(run_id, root)` and `remove_run_secret_hiding_root(run_id)` change and publishing never touches;
  - a stale mark: `mark_secret_hiding_roots_stale()` advances a counter that `secret_hiding_generation()` returns, and `set_secret_hiding_roots(roots, *, as_of)` clears the mark only when `as_of` is still the current value. While the mark is set, the name rule applies under **every** root, so a read between a change and its publish fails closed;
  - `is_under_secret_hiding_root(path) -> bool`, for the worktree check;
  - `is_sensitive_path` also refuses a path whose folded name is in `SECRET_FILE_NAMES`, that is not an existing directory, and that lies under a hiding root. Edit it in place, not by wrapping it: `run_log.py:629-656` compares it with `_IS_SENSITIVE_PATH_ORIGINAL` and quietly stops sharing the context when they differ;
  - `sensitive_exclusions_under(root)` also emits `SensitiveExclusion("name", n)` for each secret name when `root` is under a hiding root or contains one. In the second case the names cover the whole outer root, which over-hides a named workspace that holds a folder workspace; that fails closed and is rare.
- Why there. Every reader already goes through those two functions, whoever built it:
  - Console's executors (`Agents/local_tool_provider.py:897-900`, :1114-1117), through `WorkspaceToolExecutor._call_context` (:451-484) and `_parent_read_exclusions` (:1114-1119);
  - `virtual_cli_provider.py:203-206` and its `cat`/`grep`;
  - `file_operation_tools.py`'s `glob_files` and `grep_files` (`_exclusion_aware_context`, :138-160);
  - `code_review_source.py:105-116`, `external_file_scan.py`, the index-scan fence (`registry_service.py:2858`) and workflow reads (`workflow_task_scope.py:599-614`);
  - the git tools, which render `name` entries as exclude pathspecs (`git_tool_impls.py:516-537`) and pass them to nested repositories (:704-706);
  - the local workspace worker, the external scan worker and the index scan, which receive serialized exclusions computed on the parent and match `name` today (`local_tool_impls.py:1938-1940`).

  An SSH binding's worker gets only the user's exclusions (`_build_remote_request`, `workspace_tool_executor.py:948`), and the bundle's copy of the sets is always empty. So folder workspaces are local-only: an SSH binding turns one into an ordinary workspace (Task 1's trigger).

  An earlier draft threaded a flag through each reader and missed five. Exact names ride the existing `name` kind, so the wire validators (`workspace_tool_protocol.py:460-467`, `workspace_wire_decode.py:226-228`), the worker, the git tools and the index filters (`Workspace_Project_Index_DB.py:188-208`, :2008-2030) need no change.
- The project-index query needs no change. The run's `fs_search_index` merges the live fence's exclusions, which include `sensitive_exclusions_under(root)` (`Workspaces/project_index/service.py:1092-1095`; the fence is `registry_service.py:2858`), and filters candidates in SQL and again before each live read (`service.py:1184-1189`). Step 4b's `test_fs_search_index_hides_a_secret_indexed_before_conversion` pins it.
- A child process starts with empty sets. Every reader that runs in a child today gets serialized exclusions from the parent, so it is covered; a future reader that resolves the context inside a child would not be. Step 4b pins today's readers.
- Regenerate: `tldw_chatbook/Tools/remote_worker_bundle.py` with `Tools/build_remote_worker_bundle.py`. It vendors `sensitive_paths.py` verbatim, docstrings included; it has no headroom, and `Tests/Tools/test_remote_worker_bundle.py` checks it byte for byte. Keep the addition small and raise the bundle's pin by exactly the lines it grows. New top-level names must pass `_assert_no_top_level_collisions`.
- Modify: `tldw_chatbook/Workspaces/folder_workspace.py` (from Task 1):
  - `publish_secret_hiding_roots(registry)`. Take `as_of = secret_hiding_generation()`, list `registry.list_workspaces()`, keep the non-archived `workspace_kind == "folder"` ones, list each one's `registry.list_runtime_bindings(id)` filtered to `local-filesystem`, and call `set_secret_hiding_roots([Path(b.locator) for b in …], as_of=as_of)`. Locators are resolved when bound, so nothing here stats or resolves; `folder_binding` is not used because it stats each folder (`registry_service.py:233`). A module lock spans the listing and the swap. Any error is logged and the stale mark stays set.
  - `secret_hiding_listener(registry) -> Callable[[], None]`, the callable attached to the registry. It runs on whatever thread mutated, including the event loop (`UI/Console_Modules/workspace.py:2174-2187`) and inside an open Research transaction (`research_chat_sync.py:666`), and the Default cleanup bumps from inside a listing (`registry_service.py:3583-3585`). So it does no I/O and never re-enters the registry: it calls `mark_secret_hiding_roots_stale()` and submits one `publish_secret_hiding_roots` to a single-worker background executor, dropping the submit when one is already queued.
- Modify: `tldw_chatbook/Workspaces/registry_service.py`: a class attribute `_mutation_listener: Callable[[], None] | None = None`, `attach_mutation_listener(listener)` beside `attach_change_review_consent_service` (:725), and a two-line call at the end of `_bump_mutation_generation` (:721-723). Every committed record or binding change reaches that method after its transaction closes, whichever screen started it: binding save (:2963), binding removal (:3469) and restore from archive (:1102) included, from Settings ▸ Workspaces, Console, archive recovery or Research. Some Research bumps run inside an open transaction, and binding saves bump under `_BINDING_EXCLUSION_EDIT_LOCK` (:3286, :3337); the listener above is safe in both. About +7 lines, which with Task 1's +2 passes the file's 8 lines of headroom: raise its pin by the lines that do not fit, with a dated comment.
- Modify: `tldw_chatbook/app.py`, after `_wire_workspace_registry_services` (:1480): attach `secret_hiding_listener(registry)` and call `publish_secret_hiding_roots(registry)` once (+2 lines, 38 of headroom). Every run, Console or not, starts after this.
- Modify: `tldw_chatbook/Agents/agent_service.py`, the worktree sub-agent (:4661-4673). The worktree lives under app storage (`agent_worktree.py:139-148`) and is a second copy of the same files. When `is_under_secret_hiding_root(source.root)`, call `add_run_secret_hiding_root(child_run_id, created.worktree_path)` only after `admit_run_workspace_root` returns, because the `admit_failed` path never retires. Call `remove_run_secret_hiding_root(run_id)` in `_retire_agent_worktree`, keyed by run id because `self._agent_worktrees[handle_id]` can be lost (`agent_service.py:4697-4705`). That is about +3 lines, within its 9 lines of headroom.
- Already refused, no change: `@` references validate with `allow_hidden=False` and then `is_sensitive_path` (`console_references.py:338-350`; the `@folder` listing's `visible()`, :251-258), so they refuse every secret name. Slice 1 has no way to hand the assistant a hidden file.
- Writes are refused too: `resolve_workspace_path` refuses a sensitive path whatever the intent (`local_tool_impls.py:238-241`), so `fs_write`, `fs_edit`, `fs_patch` and `fs_mkdir` of `.env` fail in every folder workspace, and "create .env from .env.example" is the user's step.
- Not covered: `shell_exec`, which is not workspace-confined (`raw_shell_tool_provider.py:47-51`). It is off until the user arms it, and an armed shell can read anything the user can; the trust prompt does not change that. Nor the external MCP server, which runs as its own process (`python -m tldw_chatbook.MCP`, `MCP/server.py:1207`) and so has empty sets; external MCP clients never get folder modes (spec §9).
- Modify: `Tests/conftest.py`, an autouse fixture that empties both sets after each test (xdist isolates worker processes, not the tests inside one).
- Modify: `tldw_chatbook/Agents/fallback_chain.py`, adding `build_plain_fallback_runtime`.
- Modify: `tldw_chatbook/Agents/agent_service.py`:
  - add the ctor arg `destination_refusal` (:2685/:2730);
  - use it in both FallbackRuntime constructions (:6436-6498);
  - the plain branch calls the new helper, so the file shrinks overall.
- Modify: `tldw_chatbook/Agents/agent_run_tools.py:~557-610`. The spawn admission refuses an untrusted child destination.
- Modify: `tldw_chatbook/Chat/console_agent_preparation.py:2374`. Pass `destination_refusal=folder_destination_refusal(...)`.
- Modify ADRs:
  - `backlog/decisions/317-...md`, a second amendment covering trust as consent, no mid-run prompts and the refusals;
  - `backlog/decisions/174-workspace-binding-exclusions.md`, a dated note that every folder workspace hides a fixed list of secret file names on every workspace-confined read path, through `is_sensitive_path` and `sensitive_exclusions_under` with the existing `name` kind, beside the user's exclusions and without writing any;
  - `backlog/decisions/110-cross-provider-fallback-and-history-projection.md`, a dated note that a plain-chain candidate the folder isn't trusted for is refused visibly.
- Modify: `Docs/User_Guide/console/agent-runs-and-tools.md`, adding a "Folder trust" subsection.
- Test:
  - `Tests/Chat/test_console_folder_trust.py` (new)
  - `Tests/UI/test_console_folder_trust_modal.py` (new)
  - `Tests/Agents/test_fallback_chain.py`
  - `Tests/Agents/test_agent_routing_integration.py`
  - `Tests/Chat/test_console_agent_project_instructions.py`

**Interfaces:**
- Consumes:
  - Task 1: `is_folder_workspace`, `folder_binding`, `run_folder_send_preflight`.
  - TASK-47859: `workspace_acknowledgement_key`, `workspace_consent_remembered`, `WorkspaceDB.record_project_instruction_acknowledgement`.
- Produces in `console_project_consent`:
  - `dispatch_destination(resolution) -> tuple[str, str | None]`, which returns `(resolution.execution_key or resolution.provider, resolution.base_url or None)`. This is the one formula; the consent and trust paths both call it.
  - `remember_workspace_consent(registry, workspace_id: str, provider: str, endpoint: str | None) -> bool`. It returns True when the ack was written.
- Produces in `Utils/sensitive_paths`: `SECRET_FILE_NAMES: frozenset[str]`, `is_secret_file_name(name: str) -> bool`, `set_secret_hiding_roots(roots: Iterable[Path], *, as_of: int) -> None`, `mark_secret_hiding_roots_stale() -> None`, `secret_hiding_generation() -> int`, `is_under_secret_hiding_root(path: Path) -> bool`, `add_run_secret_hiding_root(run_id: str, root: Path) -> None` and `remove_run_secret_hiding_root(run_id: str) -> None`.
- Produces in `WorkspaceRegistryService`: `attach_mutation_listener(listener: Callable[[], None] | None) -> None`.
- Produces in `Workspaces/folder_workspace`: `publish_secret_hiding_roots(registry) -> None` and `secret_hiding_listener(registry) -> Callable[[], None]`.
- Produces in `console_folder_trust`:
  - `find_secret_files(root: Path, *, max_entries: int = 20_000) -> tuple[str, ...]`, returning binding-relative POSIX paths, sorted. It only feeds the prompt's "Hidden from the assistant" line; hiding itself is the rule in `Utils/sensitive_paths` (Files).
  - `root_instruction_files(root: Path) -> tuple[tuple[str, int], ...]`, returning `(name, bytes)` for `AGENTS.override.md` and `AGENTS.md` at the root.
  - `FolderTrustFacts`, a frozen dataclass:
    - `folder_name: str`
    - `display_path: str` (home shown as `~`)
    - `allow_write: bool` (current access)
    - `destination_label: str`
    - `instruction_files: tuple[tuple[str, int], ...]`
    - `hidden: tuple[str, ...]`
  - `gather_folder_trust_facts(binding, resolution) -> FolderTrustFacts`. This does blocking I/O; call it via `asyncio.to_thread`.
  - `apply_folder_trust(registry, workspace_id: str, binding, destination: tuple[str, str | None], *, allow_write: bool) -> str | None`. It returns refusal copy on failure.
  - `folder_destination_refusal(registry, workspace_id: str | None, parent_destination: tuple[str, str | None]) -> Callable[[str, str | None], str] | None`. It returns None outside folder workspaces. The callable returns `""` when allowed.
- Produces in `Widgets/Console/folder_trust_modal.py`: `FolderTrustModal(SafeModalDismissMixin, ModalScreen[bool | None])`. It dismisses with True for edits, False for read-only and None for cancel.
- Produces in AgentService: `AgentService(..., destination_refusal: Callable[[str, str | None], str] | None = None)`, stored as `self._destination_refusal`.

- [ ] **Step 1: Write the failing pure tests** in `Tests/Chat/test_console_folder_trust.py`.

```python
@pytest.mark.parametrize("name,hidden", [
    (".env", True), (".env.production", True), (".env.local", True), (".envrc", True),
    ("id_ed25519", True), ("privkey.pem", True), ("server.key", True),
    (".env.example", False), (".env.sample", False), ("talk.key", False), ("env.py", False),
    ("cert.p12", False)])  # names, not patterns: a secret under another name stays visible
def test_secret_name_rule(name, hidden): assert is_secret_file_name(name) is hidden

def test_find_secret_files_prunes_heavy_dirs_and_caps(tmp_path):
    # .env at root and app/.env.local found; node_modules/x/.env and .git/.env not;
    # max_entries=3 stops the walk (returns what it found, no error)

def test_dispatch_destination_is_the_consent_formula():
    r = SimpleNamespace(execution_key="openai", provider="OpenAI", base_url="")
    assert dispatch_destination(r) == ("openai", None)

def test_apply_trust_sets_access_and_ack_without_writing_exclusions(tmp_path):
    # binding access "rw", workspace_consent_remembered(...) is True afterwards,
    # and the binding's ADR-174 exclusions are exactly what they were before
def test_secret_names_are_emitted_only_under_or_around_a_hiding_root(tmp_path):
    # set_secret_hiding_roots([a]): sensitive_exclusions_under(a / "sub") and
    # sensitive_exclusions_under(a.parent) contain SensitiveExclusion("name", ".env");
    # sensitive_exclusions_under(b) for an unrelated b does not
def test_publish_lists_folder_workspaces_only(tmp_path):
    # one folder workspace, one named workspace with a binding, one archived folder
    # workspace -> only the first one's root is published
def test_folder_workspace_consent_without_ack_cancels_instead_of_prompting(...):
    # commit_project_instruction_dispatch_decision(decision=None) -> "cancel" for a folder ws,
    # "prompt" for a named ws (today's behaviour)
```

- [ ] **Step 2: Run them and confirm they fail.**
  Run `ptest Tests/Chat/test_console_folder_trust.py`.
  Expected: FAIL (ModuleNotFoundError).

- [ ] **Step 3: Implement the consent helpers and `console_folder_trust.py`.**
  - **Secret names.** `SECRET_FILE_NAMES` holds exact names, folded like the module's other names: `.env`, `.env.local`, `.env.development`, `.env.development.local`, `.env.test`, `.env.test.local`, `.env.production`, `.env.production.local`, `.env.staging`, `.envrc`, `id_rsa`, `id_dsa`, `id_ecdsa`, `id_ed25519`, `privkey.pem`, `private.pem`, `key.pem` and `server.key`.
    - Exact names, because the `name` exclusion kind that every enumerating reader already understands matches exact names only. Patterns (`*.pem`, any `.env.*`) would need a new kind in two wire validators, the worker, the git tools and the index filters.
    - The cost: a secret file under another name stays visible. The user can exclude it in Settings ▸ Workspaces (ADR-174).
    - `.key` alone stays out, because it is Keynote's extension. `.netrc`, `.npmrc` and `.pypirc` are already refused everywhere (`Utils/sensitive_paths.py:271-282`).
    - `is_secret_file_name(name)` folds `name` with `_name_key` and checks `SECRET_FILE_NAMES`, so the prompt lists exactly what is hidden.
  - **One rule for every folder workspace, until Task 3b.** Every folder workspace hides these names from creation or conversion, whatever the provider, including files added later; Task 3b then lets runs whose every model is on this machine read them (Q5). Nothing is written to the binding's ADR-174 exclusions, so the user's own exclusions keep their meaning. A direct read gets the existing protected-path refusal (`local_tool_impls.py:238-241`); listings, searches and git output leave the file out. The prompt's "Hidden from the assistant" line is what tells the user.
  - **`find_secret_files`.** Use `os.walk`. Prune `.git`, `node_modules`, `.venv`, `venv`, `__pycache__`, `dist` and `build`. Don't follow symlinks. Stop after `max_entries` entries. It only lists what exists now for the prompt.
  - **`apply_folder_trust` order:**
    1. `registry.set_folder_binding_access(binding.binding_id, allow_write=...)`;
    2. `remember_workspace_consent(...)` **last**.

    A failed ack write returns "Chatbook couldn't save that choice. Try again." The send is refused, so it never runs half-trusted.
  - **Consent change.** In `commit_project_instruction_dispatch_decision`, add `if decision is None and is_folder_workspace(registry, session.workspace_id): return "cancel"` after the ack check.

- [ ] **Step 4: Run the Step 1 tests.**
  Run `ptest Tests/Chat/test_console_folder_trust.py Tests/Chat/test_console_agent_project_instructions.py`.
  Expected: PASS.

- [ ] **Step 4b: Pin the rule on every workspace-confined read path, test first.** Write `Tests/Chat/test_console_folder_secret_hiding.py` against a real registry and a `tmp_path` folder workspace that is a git repository, with its root published by `publish_secret_hiding_roots`. Create `backend/.env`, `.env.production` and `.env.example` **after** publishing, so the tests cover files added later. Then:
  - `test_fs_read_refuses_a_secret_added_later`: `.env` and `.env.production` refuse; `.env.example` reads.
  - `test_fs_list_and_fs_glob_leave_secret_names_out`.
  - `test_fs_grep_never_returns_secret_file_contents`: a token present only in `backend/.env` is not found.
  - `test_grep_files_and_glob_files_leave_secret_files_out`: the `file_operation_tools` searches, with their gates on.
  - `test_virtual_cli_cat_and_grep_refuse_secret_files`.
  - `test_git_tools_leave_secret_files_out`: `git_status` and `git_diff` with a modified tracked `.env`, at the root and in a nested repository below it.
  - `test_worktree_sub_agent_cannot_read_a_tracked_secret`, with a publish between admission and the read.
  - `test_fs_search_index_hides_a_secret_indexed_before_conversion`: index a named workspace holding `.env`, convert it, then query.
  - `test_at_reference_to_a_hidden_file_is_refused`: `@id_rsa` and `@backend/.env`.
  - `test_writes_to_a_secret_name_are_refused`: `fs_write` of `.env`.
  - `test_hiding_does_not_depend_on_the_provider`: the same reads with an on-device destination. Task 3b replaces it.
  - `test_converted_workspace_with_an_earlier_remote_ack_hides`: convert a named workspace that already has a remote ack, then read.
  - `test_relinked_folder_is_hidden_without_a_send`: remove the binding and add another through the registry, with no Console send in between, then read.
  - `test_restored_folder_workspace_is_hidden_without_a_send`: archive, restore, read.
  - `test_reads_between_a_change_and_its_publish_fail_closed`: mark stale, read a secret name under an unrelated root, expect a refusal; publish, expect the unrelated root readable.
  - `test_listener_is_safe_inside_a_transaction_and_on_reentry`: fire it from inside `db.transaction()` and from inside a registry listing; it returns at once and the publish still lands.
  - `test_named_workspace_reads_are_unchanged`.
  - `test_remote_worker_bundle_matches_its_sources`: the existing `Tests/Tools/test_remote_worker_bundle.py`, run after regenerating.

  Run them, confirm they fail, implement the Files-list changes, regenerate the bundle, and run them again with `Tests/Tools/test_git_tool_sensitive_paths.py` and `Tests/Tools/test_remote_worker_bundle.py`.
  Expected: FAIL first, then PASS.

- [ ] **Step 5: Write the failing modal tests** in `Tests/UI/test_console_folder_trust_modal.py`, using a minimal Textual `App.run_test()` harness.
  - **Copy.** `test_prompt_copy_names_the_folder_destination_and_instruction_files` asserts:
    - the title is "Open pacman-game?";
    - the text includes "~/Projects/pacman-game";
    - "The assistant can read the files in this folder.";
    - "Let it create and edit files — asks before each edit";
    - "Read-only";
    - "This folder's AGENTS.md (2 KB), and any added later here or in its subfolders, are sent to OpenAI as project guidance.".
  - **No instruction files.** `test_prompt_without_instruction_files_says_what_would_happen` asserts "If this folder gets AGENTS.md files, they're sent to OpenAI as project guidance.".
  - **Hidden files.** `test_hidden_secrets_line_when_secret_files_exist` asserts "Hidden from the assistant: .env, and any secret files added later" when `hidden` is non-empty, for an on-device and a remote destination alike, and no such line when it is empty.
  - **Pre-fill.** `test_choice_is_prefilled_from_current_access`: rw pre-selects edits and ro pre-selects read-only. For a first-time folder (ro by default), pre-select **edits**, per the spec's (•) mark.
  - **Keyboard.** `test_escape_cancels_and_enter_confirms`.
  - **Markup safety.** `test_markup_in_folder_name_renders_literally` uses the folder name `"[b]x[/]"`.

- [ ] **Step 6: Implement `FolderTrustModal`.**
  - **Pattern.** Copy the structure of `ProjectInstructionNoticeModal` (`Widgets/Console/console_project_instructions.py:581-687`):
    - `BUNDLED_CSS`;
    - `SAFE_MODAL_CONTENT`;
    - `Static(..., markup=False)` for all copy;
    - a `RadioSet` of two `RadioButton`s;
    - the buttons "Open folder" (id `folder-trust-open`) and "Cancel".
  - **First-time folder.** A first-time folder is one with no ack for any provider. Pass a `first_time: bool` constructor arg, computed by the caller as "binding access is ro and the folder has never been trusted". Pass it only when that holds.
  - **Copy.** Sizes are shown in KB, rounded up.
  - **CSS bundle.** Regenerate the CSS bundle with `.venv/bin/python tldw_chatbook/css/build_css.py`, then confirm `.venv/bin/python tldw_chatbook/css/check_bundle_sync.py` passes.

- [ ] **Step 7: Write the failing send-gate tests** in `Tests/UI/test_console_prompt_queue.py`. Model the queue test after the existing modal test in `Tests/UI/test_console_prompt_queue_modal.py`.
  - `test_first_send_in_a_folder_shows_the_trust_prompt_once`: confirm, send again, and no second modal.
  - `test_cancelling_the_trust_prompt_refuses_and_keeps_the_draft`.
  - `test_switching_to_an_untrusted_provider_asks_before_the_next_send`.
  - `test_model_change_on_the_same_endpoint_does_not_ask`.
  - `test_missing_folder_refuses_the_send`, with the copy "This folder is missing: ~/…. Open it again from Ctrl+P ▸ Open folder…".
  - `test_folder_with_agents_md_sends_without_the_old_notice_modal`. The ack written by the trust prompt satisfies `confirm_project_dispatch`.
  - `test_named_workspace_send_is_unchanged`.

- [ ] **Step 8: Extend `run_folder_send_preflight`**, after the Task 1 instructions-off check:
  1. Get the binding with `binding = folder_binding(registry, ws)`. If it is None or `status != READY`, return the missing-folder copy.
  2. Resolve: `selection = controller._provider_selection_for_session(session.id)` (controller :21186 on dev `a475cb983f`), then `resolution = await controller._resolve_for_send_bounded(selection)` (:3557). If `resolution.ready` is false, return None and let today's setup gate speak.
  3. Set `destination = dispatch_destination(resolution)`. If `workspace_consent_remembered(registry, ws, *destination)`, return None.
  4. Gather: `facts = await asyncio.to_thread(gather_folder_trust_facts, binding, resolution)`.
     - The label comes from `sanitized_destination_label(resolution.provider or resolution.execution_key, resolution.base_url)` (`console_project_instructions.py:232`).
  5. Show the modal. Push `FolderTrustModal(facts, first_time=...)` with `controller.app.push_screen(modal, callback=...)`, and await an `asyncio.Future` that the callback resolves. None returns "Not sent. The folder wasn't opened for {label}." and keeps the draft.
  6. Apply: `return await asyncio.to_thread(apply_folder_trust, registry, ws, binding, destination, allow_write=choice)`.

- [ ] **Step 9: Write the failing mid-run tests.**
  - In `Tests/Agents/test_fallback_chain.py`:
    - `test_fallback_to_an_untrusted_provider_is_refused_with_a_reason` covers the plain chain. The refused candidate is skipped and the reason shows in the transcript step;
    - `test_fallback_to_a_trusted_provider_is_admitted`: trust the folder for a second provider through the real prompt path (`dispatch_destination` of a real `ConsoleProviderResolution`), then let the plain chain fall back to it; the candidate runs. A key-format mismatch between `execution_key` and the provider string fails this test instead of refusing every fallback unnoticed;
    - `test_preset_fallback_refusal_and_trust_refusal_compose`.
  - In `Tests/Agents/test_agent_routing_integration.py`:
    - `test_subagent_override_to_untrusted_provider_is_refused`, a `SpawnAdmissionRefusal` whose error carries the copy;
    - `test_review_slot_to_untrusted_provider_is_refused`;
    - `test_subagent_inheriting_the_parent_destination_is_admitted`;
    - `test_subagent_to_a_trusted_second_provider_is_admitted`. Build the ack from a real second-provider `ConsoleProviderResolution` via `dispatch_destination`, and the child target via `resolve_spawn_target`.

- [ ] **Step 10: Implement the mid-run refusals.**
  - **Copy.** `folder_destination_refusal` returns "Not sent to {provider}: this folder isn't trusted for it yet. Switch the chat to {provider} to be asked."
  - **Allowed without an ack:**
    - when `(provider, endpoint)` equals `parent_destination` after normalizing `""` to None;
    - when the provider matches and the endpoint is None.
  - **Otherwise.** Allowed only when `workspace_consent_remembered(registry, ws, provider, endpoint)` is true.
  - **Fallback.**
    - Move the plain-chain branch (agent_service :6487-6496) into `fallback_chain.build_plain_fallback_runtime(configured, api_endpoint, provider_is_ready, build, refuse) -> FallbackRuntime | None`.
    - Plain candidates are provider strings, so `refuse=lambda c: destination_refusal(c, None)`.
    - The preset `refuse` becomes `lambda c: (preset_reason(c) or (destination_refusal(c.target.execution_provider or c.target.provider, c.target.base_url) if destination_refusal else ""))`.
    - Keep `agent_service.py` at or under 7,828 lines. The extraction pays for the new lines.
  - **Spawn.** In `agent_run_tools.py`, after `target` and `child_execution_provider` are known (:610), add `reason = self.service._destination_refusal and self.service._destination_refusal(child_execution_provider, target.base_url)`. If `reason`, return `SpawnAdmissionRefusal(ok=False, error=reason)` **before** the budget increment. This covers review slots too, because `review_claim.slot.target` flows through the same lines.
  - **Wiring.** In `console_agent_preparation.py:2374`, add `destination_refusal=folder_destination_refusal(registry, session.workspace_id, dispatch_destination(resolution))`.

- [ ] **Step 11: Run every Task 3 test and the neighbours.**
  Run `ptest Tests/Chat/test_console_folder_trust.py Tests/UI/test_console_folder_trust_modal.py Tests/UI/test_console_prompt_queue.py Tests/UI/test_console_prompt_queue_modal.py Tests/Agents/test_fallback_chain.py Tests/Agents/test_preset_fallback.py Tests/Agents/test_agent_routing_integration.py Tests/Chat/test_console_agent_project_instructions.py Tests/UI/test_console_project_instructions.py`.
  Expected: PASS.

- [ ] **Step 12: Update the ADRs (dated) and the User Guide.**
  - In `agent-runs-and-tools.md`, add a "Folder trust" subsection. It says what the prompt asks, that it's asked once per folder and provider, what "Hidden from the assistant" means (the assistant can neither read nor write those files, and slice 1 has no way to turn this off; Task 3b narrows it to models on another machine), and that fallback and sub-agents never reach an untrusted provider.
  - Update the README rows.

- [ ] **Step 13: Run the pre-push gate (it includes CSS bundle sync via `preflight.sh`), then commit.**

```bash
git add tldw_chatbook/ Tests/ backlog/decisions/ Docs/User_Guide/
git status --short   # nothing left unstaged, and nothing staged that this task did not change
git commit -m "feat(console): one trust prompt per folder and provider; fallback/sub-agent refusals (TASK-<id>)"
```

---

### Task 3b: Local models open secret files by name; one egress check keeps them on this machine (PR 3b)

Owner decision 9 (2026-12-26): hide secret files only from a run that can reach a model on another machine, and warn when a chat that holds one's contents is switched to such a model. Task 3 ships the safe half, hidden from every run in a folder workspace. This task relaxes that for runs whose every model is on this machine, and adds the check and the warning in the same PR. No merged state lets a local model read `.env` without the check behind it.

**What a model on this machine gets (planner's call, 2026-12-26).** It can open, create and edit a secret file **by name** (`fs_read`, `fs_write`, `fs_edit` naming that path), one call at a time. Listings, searches, the virtual CLI and git output keep leaving secret files out for every run, before and after such a call. A search runs in a one-shot worker process (`workspace_tool_executor.py:770-857`) and cannot report which secret files it returned, so letting searches through would leave nothing exact to check.

**Why one check at `chat_api_call` (planner's call, 2026-12-26).** Two reviews found that a chat's text reaches a model on another machine by many routes. Any per-route refusal list kept missing one:
- summaries and compaction on the auxiliary model (`console_chat_controller.py:3525`);
- impersonate, citation repair, direct prefill and the llama fallback (`ConsoleRequestRoute`, `console_trace_provenance.py:174-188`);
- the direct stream path (:26195);
- fallbacks, and sub-agents that outlive their turn (`agent_service.py:331-332`) and are messaged later (`send_to_agent`, `send_to_peer`);
- retrieval of another chat (`library_rag_tool_provider.py:62`), and forks.

Almost every provider call in the app goes through `chat_api_call` (`Chat/Chat_Functions.py:1153`): the Console gateway's generic path calls it at `console_provider_gateway.py:7757-7761`, agents and sub-agents (`_default_chat_call`) included, and summarization, Library RAG, research, evals, Dreams and the MCP server call it directly. The exceptions are the gateway's two llama.cpp transports, `stream_llamacpp_chat` (:4986) and `complete_llamacpp_chat` (:5383), which post with the gateway's own client. A tool-less send, retry, regenerate, continue or edit-and-resend to `llama_cpp` takes them, and so does the llama fallback. So the guarantee is one content check in `chat_api_call` and in those two transports, after each builds its payload. The values of secret files that a model on this machine opened are never sent to a model on another machine unless the user said yes. The warnings are the same check, run early on the chat's history. No per-route refusal, per-chat record or fork copy is needed. The check keeps **fingerprints of the values**, taken when a model on this machine reads or writes the file, not the file's path. So a deleted or rotated `.env`, or a worktree that has been retired, still counts. The check never opens a secret file. Its only I/O is one `stat` of the record, and a read of it when that changed.

**Files:**
- Modify: `tldw_chatbook/Utils/sensitive_paths.py`. It stays stdlib-only, because it is vendored into the bundle.
  - `allow_secret_path_for_call(path: Path)`, a context manager over a `ContextVar`. While it is active on a thread, `is_sensitive_path` lifts the `SECRET_FILE_NAMES` check for that exact resolved path only, never the location rules (`sensitive_paths.py:942-1003`, such as `~/.ssh`), and `sensitive_exclusions_under(root)` drops that one name's exclusion. That is how the call's worker process gets the decision.
  - The stale mark still hides for everyone.
  - Regenerate the bundle, and raise its pin by exactly the lines it grows.
- Modify: `tldw_chatbook/Agents/agent_request_execution.py`, inside `_invoke` (:764), after `use_run_actor` (:768). `_build_request` runs on that thread, so it sees the allowance.
  - For `fs_read`, `fs_write` and `fs_edit` (confirm the names against Task 2's folder tool set), when the path argument is a secret name, the run is classified on device, and the path resolves exactly as `resolve_workspace_path` resolves it, wrap that one call in `allow_secret_path_for_call(path)`.
  - Fingerprint its values with `record_secret_values(name, text)` from `Utils/secret_egress`. `name` is the root-relative display name, such as `backend/.env.local`. Fingerprint what enters the context, and nothing else:
    - the `fs_read` result, without its `N\t` line prefixes (`local_tool_impls.py:548-551`; binary is refused at :533);
    - the `fs_write` `content` argument;
    - the `fs_edit` `old_string` and `new_string` arguments. The results of `fs_write` and `fs_edit` carry no file content (`workspace_tool_dispatch.py:160-180`).

    The parent never reads the file itself, so there is no time-of-check window and no risk from a FIFO or a symlinked `.env`.
  - The run's `secret_on_device` reaches `_invoke` on the run config: a new `AgentConfig` field, `secret_on_device: bool = False` (`Agents/agent_models.py:1264`).
  - Any other case leaves the file hidden.
  - `project_instruction_runtime.py:494` calls `path_targets` before `_invoke`, without the allowance, so every by-name `.env` call would raise an `outside_instruction_scope` warning. Check the same condition there.
- Modify: `tldw_chatbook/Agents/agent_service.py`, a per-run classification `secret_on_device: bool`, default False.
  - The main run takes it from preparation.
  - A child that inherits the provider takes its parent's, because its `config.base_url` is None (`agent_models.py:1341-1343`).
  - Any other child is on device only when its target and every one of its fallback targets (`agent_run_tools.py:561`, :589) are on device, and its parent is too.
  - Children are classified through a `destination_on_device: Callable[[str, str | None], bool]` ctor argument that Console preparation passes. `Tests/Architecture/test_agents_chat_boundary.py` freezes Agents imports of `Chat.console_*` (`FROZEN_CONSOLE_IMPORTS` may only shrink), so Agents imports only `Utils/secret_egress`.
  - Task 3 uses 3 of the 9 lines of headroom. This task adds about 8: the classification and the `console_secret_egress` outcome (below). Raise the pin by exactly the lines beyond the headroom, with a dated comment.
- Modify: `tldw_chatbook/Chat/console_library_destination.py` (403 lines, no pin).
  - Add `egress_class_for_endpoint(base_url: str | None) -> ConsoleEgressClass` beside `_resolve_origin_destination` (:164), built from `_parse_endpoint_origin` (:261), `_LOCAL_TRANSPORT_SCHEMES` (:28) and `_classify_origin` (:373). Have `_resolve_origin_destination` call it, so the two cannot disagree.
  - A missing or unparseable URL is `UNKNOWN`, which counts as another machine.
  - Any localhost or loopback address counts as this machine (:378-386), so a local proxy or an SSH tunnel to another box does too. The User Guide says so.
  - `0.0.0.0` and `[::]`, which Ollama setups often use, are classified UNKNOWN (:373-403). `is_on_device` (below) treats them as this machine, but this function does not change, so the Library destination rules keep their meaning.
- Modify: `tldw_chatbook/Chat/console_agent_preparation.py` (2,981 lines, no pin), at Task 3's `destination_refusal` site (:2374). Pass `secret_on_device=True` only when all of these hold:
  - the work origin is `WorkOrigin.MANUAL`. Workflow runs reach this site with `WorkOrigin.AUTOMATIC`, through `console_workflow_preparation.py:1783` and `console_agent_bridge.py:6681`;
  - the workspace is a folder workspace;
  - `is_on_device(resolution.execution_key or resolution.provider, resolution.base_url, app_config)`;
  - every fallback candidate passes `is_on_device` too: the preset targets with their `base_url`, and the plain chain with None, which `is_on_device` resolves from config.
  - It also passes `destination_on_device=functools.partial(is_on_device, app_config=app_config)` (above). One classifier decides everywhere.
- Create: `tldw_chatbook/Utils/secret_egress.py`, the fingerprints. It imports nothing from `Chat` or `UI`, so Agents may use it.
  - `tokens(text: str) -> Iterator[str]`, the one tokenizer both sides use.
    - It treats the escapes `\n`, `\t`, `\r` and `\"` as separators, then splits on whitespace, quotes, backtick, backslash and `=,:;`.
    - It strips surrounding `()[]<>.!?` and drops empty tokens.
    - It also yields:
      - every run of `[A-Za-z0-9_\-+/.~]{8,}` with `.`, `_` and `~` stripped from its ends, and the `/`-separated parts of 8 or more characters of each run. That catches a markdown link, bold, italic and strikethrough, a URL query or path, a tag, `#…`, `{…}` and `key/…`. Stripping only the ends is enough because both sides use the same tokenizer, and it took 3 ms against 30 ms for every dot;
      - the `@`-separated parts of a token that contains `@`.
    - A reviewer's stdlib test found JWTs, `sk-proj-…`, `ghp_`, AWS keys, end-of-sentence values, JSON, YAML, `Bearer` and inline code all pass.
    - So `SECRET_KEY=QUJD…==` yields `QUJD…`.
    - `postgres://app:hunter2x@db/app` yields `hunter2x@db/app` and `hunter2x`.
    - `"\nMIIEv…"` yields `MIIEv…`.
    - `**sk-…**`, `[key](sk-…)` and `?key=sk-…&x=1` yield `sk-…`.
    - `` `sk-abc…` `` yields `sk-abc…`.
  - **What is recorded.** `record_secret_values(name: str, text: str) -> None` extracts values, then fingerprints each **token** of a value that clears its floor. A leading `export ` on a `.env` line is stripped first, so `.envrc` lines are keyed too. A **URL** is a value matching `^[A-Za-z][A-Za-z0-9+.-]*://`, so `APP_KEY=base64:…` is not one:
    - **Keyed lines.** A `.env` line whose key has `KEY`, `APIKEY`, `TOKEN`, `SECRET`, `SECRETKEY`, `PASS`, `PASSWORD`, `PASSWD`, `PWD`, `PRIVATE` or `CREDENTIAL`, each with an optional trailing `S`, as an `_`-delimited word, matched case-insensitively. So `KEYBOARD_LAYOUT` and `TOKENIZER_PATH` do not qualify. The rules are:
      - for a single-piece value, that piece if it has at least 8 characters and is not purely alphabetic under 16. A value is single-piece when splitting it on whitespace, quotes, backtick, backslash and `=,:;` gives one piece. So `DB_PASSWD=Tr0ub4dor&3x` and `P@ssw0rd123` are recorded whole, and those of their `tokens` that clear the same floor, so the one-character `@`-part `P` is not;
      - for a value of several pieces, such as `AWS_KMS_KEY_ID=arn:aws:kms:us-east-1:…`, each token that clears the entropy floor below, so `us-east-1` and an account ID are not recorded;
      - skip empty values;
      - skip placeholders, tested on the whole value before tokenizing: `<…>`, `changeme`, `your_…_here`, runs of `x`;
      - skip, testing the whole value before tokenizing:
        - a URL without credentials, such as `KEYCLOAK_URL=https://…`;
        - a path starting with `/`, `~/` or `./`, such as `GOOGLE_APPLICATION_CREDENTIALS=/home/…/key.json`. Under a keyed name, a value starting with `/` counts as a path only when none of its `/`-parts clears the entropy floor. When it is not a path, and the extension and secret-basename skips below did not already skip it, record the whole value and only those of its tokens that clear the entropy floor, so a keyed directory such as `models--meta-llama--Llama-3.1-8B` is not recorded. A base64 secret can start with `/` (an AWS secret access key is 40 characters of `[A-Za-z0-9+/]`), and skipping it whole would miss about 1.6% of 40-character keyed values in every form. `/etc/ssl/private/server.key`, `/run/secrets/jwt_private` and `/home/alice/.cache/huggingface/token` still record nothing.
          - Accepted false match: a keyed path with a long high-entropy directory still records that directory. The directory may be random (a Hugging Face snapshot sha, a Docker volume id) or a long camelCase name (`VAULT_TOKEN_DIR=/Users/alice/PrivateKeysAndCertificates/vault` records `PrivateKeysAndCertificates`, 3.80 bits per character).
          - A chat that names it then gets a refused hosted send (or fallback or sub-agent call) that offers "Send anyway…", the switcher warning, a summary moved to the main model or failed, a refused workflow or research call with no override, and a withheld MCP message. Forget clears it until the next by-name read of that file;
        - a file name ending in a known lowercase extension (`json`, `pem`, `key`, `p12`, `p8`, `pfx`, `pub`, `der`, `jks`, `asc`, `gpg`, `crt`, `cer`, `txt`, `yaml`, `yml`, `toml`, `ini`, `cfg`, `conf`), such as `GOOGLE_APPLICATION_CREDENTIALS=service-account.json`;
        - a value whose basename passes `is_secret_file_name` (Task 3; `SECRET_FILE_NAMES` holds folded names) or, folded the same way, starts with `.env`, such as `SSH_KEY_NAME=id_ed25519` or `SECRETS_FILE=.env.production`.

        A password that merely ends in another extension, such as `Tr0ub4dor.abc` or `hunter2.admin`, is still recorded.
    - **URLs with credentials.** Under any key, a value that is a URL with userinfo records the `tokens` of its password (`urlsplit`) that clear the keyed floor, after the same placeholder test (so `postgres://u:your_password_here@db/app`, quoted from setup docs, records nothing), and of its username that clear the entropy floor below. So `app_user`, `postgres_admin` and `x-access-token` are not recorded, and `ghp_…` (4.14 bits per character) is. The chat side already yields a URL's bare parts, so a changed host or port still matches.
      - Recorded: `DATABASE_URL=postgres://app:hunter2x@db/app`, `REDIS_URL=redis://:pw…@redis:6379`, and a token used as the username, such as `https://ghp_…@github.com/…` or a Sentry DSN.
      - Not recorded: weak defaults, such as `postgres://postgres:postgres@localhost:5432/app` and `mysql://root:password@db/app`. So `psql postgresql://postgres@localhost/mydb` in a chat never matches.
    - **Private-key body lines** of at least 16 characters, so a short last line such as `Ow==` is not.
    - **The entropy floor.** A token qualifies when it has at least 20 characters, Shannon entropy of at least 3.5 bits per character (3.0 for an all-hex token, because a random 32-hex Sentry key falls under 3.5 about 18% of the time), and a longest segment between `-_./:+~` of at least 12 characters.
      - The segment rule leaves out model ids and names: `meta-llama/Meta-Llama-3.1-8B-Instruct` and `Qwen/Qwen2.5-Coder-32B-Instruct-GGUF` (longest segment 8), `acme-corp-production-uploads` (10), `my-service-account-prod.json` (7).
      - It keeps `ghp_…` (36), an AWS secret (23), Slack (24) and Stripe (24) tokens, and a JWT signature (27).
      - A token matching `(?:.*/)?[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}`, case-insensitively, never clears the entropy floor. So `projects/<uuid>/x`, which does not end in one, is still recorded whole. UUIDs are common non-secret ids (`AZURE_TENANT_ID`, `PROJECT_ID`, a KMS key ARN), and about 4% of them fall under 3.5 bits anyway. A UUID secret under a keyed name (`HEROKU_API_KEY=<uuid>`) is recorded whole by the single-piece rule.
      - The segment rule's cost, for a random base64url token reaching it (non-keyed, several-piece or a URL username): missed 14.8% of the time at 20 characters, 6.1% at 24, 2.0% at 32 and 0.53% at 40. A base64 value containing `/` is missed in the `key/…` and URL-path forms when none of its `/`-parts clears its floor. At 40 characters that happens about 14% of the time for a non-keyed value; a keyed one is recorded whole by the single-piece rule unless it starts with `/` and none of its `/`-parts clears the floor. That residual is about 0.21% of keyed 40-character values containing `/` (0.61% at 32, 1.3% at 24), and the keyed `key/…` form misses 0.22% at 40.
    - any other value: tokens that clear the entropy floor, of a value that, tested whole before tokenizing, is not a URL without credentials and not a path starting with `/`, `~/` or `./`. So `TOKENIZER_PATH=/models/meta-llama/Meta-Llama-3.1-8B-Instruct/tokenizer.json`, `MODEL_PATH=…gguf` and a Hugging Face model URL record nothing; the path skip also covers paths whose directory names are long enough to clear the segment rule.

    So these are never matched:
    - `APP_NAME=pacman-game`;
    - `PORT=8080`;
    - `DB_PASSWORD=postgres`;
    - `ADMIN_PASS=admin`;
    - `API_KEY=`;
    - `API_URL=http://localhost:3000`;
    - `DATABASE_URL=postgres://localhost:5432/app`.

    And these are:
    - `OPENAI_API_KEY=sk-…`;
    - padded base64;
    - a credentialed `DATABASE_URL` or `REDIS_URL`.
  - **How it is stored.** Each fingerprint is `hmac.digest(salt, token, "sha256")` paired with `name`. They go to `console_secret_reads.json` in the user data directory, written atomically under a lock (`atomic_write_json(..., mode=0o600, privacy_safe_log=True)`, as `llamacpp_profiles.py:540` does; its default mode is 0o644). The file never holds a value.
    - The salt is random per profile and sits beside them, so a weak value could be guessed offline. The file is therefore **intentionally excluded** from backups. Declare it the way `ProjectIndexCacheDeclaration` is declared, in `Workspaces/recovery.py::recovery_adapters` (:15), which `install_adapters` already loads. In `backlog/docs/backup-recovery-owner-inventory.md`, give it an owner row and its own review label (`test_every_installed_backup_owner_has_its_own_review_label`), and give the new `atomic_write_json` call its source-census row (`test_every_persistence_source_symbol_has_reviewed_owner_row`).
    - The fingerprints are held in memory with a set of their token lengths. Each `matching_names` call first stats `console_secret_reads.json` and reloads it when its `(st_ino, st_mtime_ns, st_size)` changed; an atomic replace always changes `st_ino`. A missing file, never written or removed by Forget, is an empty record and clears memory. So another process, such as the external MCP server (:543), sees values recorded after it started, and a Forget.
  - **Matching.** `matching_names(texts: Iterable[str]) -> tuple[str, ...]`.
    - After that stat, it returns `()` when nothing is recorded, the fast path. Stat first, then the fast path: in the other order a process that started before any read would keep an empty set and never match.
    - Otherwise it collects the `tokens` of every text into a `set`, keeps those whose length is a recorded length, hashes them with `hmac.digest`, and returns the names found.
    - Measured on a 200k-character history: about 36k tokens, about 1,100 unique, about 1 ms to hash. A naive `hmac.new(...).digest()` per token took 724 ms.
    - Mark it with this comment:

      ```python
      # ponytail: whole-token values only; a value containing whitespace, a quote, backtick, backslash or =,:; (common in generated passwords: DB_PASSWORD=k9#Lm:2x;Qp=7vR!x records nothing), or an encoded or paraphrased one, is not caught. Upgrade: substring fingerprints.
      ```
  - `accept(destination: tuple[str, str], names: tuple[str, ...])` and `accepted(destination, names) -> bool`, in memory under a lock. A restart forgets them, so the next send asks again.
  - `forget_all() -> None`, behind a palette command "Forget secret values seen on this machine" (`UI/console_command_provider.py`). It is for a false match that would otherwise come back after every restart. The next by-name read records again.
- Create: `tldw_chatbook/Chat/console_secret_egress.py`, the destination side.
  - `egress_destination(api_endpoint: str, api_base_url: str | None, app_config) -> tuple[str, str]`: the execution key and the origin of the **effective** endpoint, the one key both the warnings and the check use.
    - The key is normalized first with `resolve_console_provider_identity(api_endpoint)` (`Chat/console_provider_support.py:700`), so the switcher's provider and the execution key `chat_api_call` receives (`console_gateway_payloads.py:63`, :129) give the same key. That matters for `custom`, `custom_2`, `local_llm`, `mlx_lm` and `custom-ep:*`.
    - A `custom-ep:*` key with no pinned URL uses its registry entry's `base_url`, as the gateway does (:4747-4765); identity alone maps it to `custom`. Because this is in `egress_destination`, the switcher's key and the send's key agree when `chosen.base_url` is None.
    - The effective endpoint is `api_base_url` when given. Otherwise it is the lookup the gateway uses (:4752-4765): `effective_provider_endpoint(readiness_key, None, provider_settings)` and `console_provider_settings(readiness_key, …)`, then `console_own_table_endpoint(execution_key, cfg, …)` (`Chat/console_provider_endpoints.py:173`, :459). Both are pure functions over mappings, so a non-Console caller needs only `load_settings()`. `adapter_own_endpoint` alone returns None for `llama_cpp`, `ollama`, `local_ollama`, `vllm`, `local_vllm`, `strata` and `polystrata`, and so would refuse them.
    - So the OpenAI send right after "Switch anyway" (which `chat_api_call` gets with no `api_base_url`, `console_provider_endpoints.py:539-544`) has the same key as the switch.
    - `app_config` comes from `load_settings`, which `Chat_Functions.py:102-104` already imports. Import this module lazily from `Chat_Functions` to avoid a cycle.
  - `is_on_device(api_endpoint, api_base_url, app_config) -> bool`.
    - It normalizes a schemeless loopback first (`read_schemeless_loopback`, `Provider_Contract/provider_endpoint_contract.py:960`; for `llama_cpp`, `normalize_llamacpp_base_url`, gateway :1871-1890), so `localhost:8080` is this machine. A schemeless `0.0.0.0:…` or `[::]:…` is too; `read_schemeless_loopback` does not cover them.
    - Then it tests `egress_class_for_endpoint(...) is ON_DEVICE`, or a host of `0.0.0.0` or `[::]`.
    - With no `api_base_url`, every non-empty configured alias (`api_url`, `base_url`, `api_base_url`), and `adapter_own_endpoint` when it is not None, must be on device too. `adapter_own_endpoint` is None for `llama_cpp`, `ollama`, `vllm` and the others (`console_provider_endpoints.py:416-445`). A handler may read an alias the lookup did not pick (`chat_with_openai` overlays only `api_base_url`), so this fails closed.
    - An unknown endpoint counts as another machine.
  - `payload_texts(messages_payload, system_message) -> Iterator[str]`.
    - It yields every string leaf of every message, so `reasoning_content`, nested parts, tool rows and fence results are covered without a field list.
    - It skips `image_url`, audio and other data parts.
    - It runs `json.loads` on `tool_calls[].function.arguments` and yields that JSON's string leaves, so a multi-line `fs_write` of `.env` is split on its real newlines.
    - It yields `system_message`, and never scans `tools`.
  - `secret_egress_refusal(api_endpoint, api_base_url, messages_payload, system_message, app_config) -> str | None`.
    - It runs `matching_names(payload_texts(...))` first, so an empty record costs no config lookup. It returns None when nothing matches or the destination is on this machine.
    - Otherwise it keeps the names not yet accepted for `egress_destination(...)`, and returns "Not sent to {provider}: this includes the contents of .env, which stays on this machine." when any are left.
- Modify: `tldw_chatbook/Chat/Chat_Functions.py` (2,735 lines, no pin). At the top of `chat_api_call` (:1153), raise `SecretEgressRefusal` when `secret_egress_refusal(...)` returns copy.
- Modify: `tldw_chatbook/LLM_Calls/provider_outcomes.py`. Add `SecretEgressRefusal(ChatBadRequestError, PreEffectPermanentError)` (`ChatBadRequestError` from `Provider_Contract/__init__.py:85`; `PreEffectPermanentError` at `provider_outcomes.py:14`). `Provider_Contract` may not import `LLM_Calls`, and `provider_outcomes` may import `Provider_Contract`. It carries `names` and `destination`, the key of the refused call itself. That call may be a fallback, an auxiliary model or a sub-agent rather than the turn's model. As a `ChatBadRequestError` it is terminal, so nothing retries it (`model_retry.py:37-42`), and the fallback chain does not move on after it.
  - Build it with `status_code=None` and set its `console_copy` when it is built. `REFUSED_STREAM_STATUSES` includes 400 (`refused_stream.py:40`), so a 400 would get "turn Streaming off and send again" appended (:230-244), and a LAN llama.cpp stream would be re-sent without streaming.
- Modify: `tldw_chatbook/Chat/console_provider_gateway.py`, the same check in `stream_llamacpp_chat` (:4986) and `complete_llamacpp_chat` (:5383), after `build_llamacpp_chat_payload` builds the body (:5089-5106, and about :5483 in `complete_llamacpp_chat`). Scan that `payload`, which is what is sent.
  - **The refusal stays intact to the surface with no new branch.** Elsewhere every error is projected through `project_provider_error`, which rebuilds a plain `ChatBadRequestError` (`Provider_Contract/__init__.py:207-213`) and loses `names` and `destination`. Because the refusal is a `PreEffectPermanentError`, the existing `PRE_EFFECT_ERRORS` checks skip that projection:
    - the stream worker's (:7460-7464), so the same object is raised at :7609;
    - `_complete_auxiliary`'s (:5919-5927), which every summary goes through;
    - `_automatic_generation`'s (:1489-1510), which settles the reservation at 0 because nothing was sent.

    Nothing on these paths catches `RuntimeError` broadly: the gateway, the controller, the agent loop, compaction and `Chat_Functions` were checked. The pre-effect route skips the `console_copy` assignment (:7611), which is why the copy is set when the refusal is built.
  - The gateway is at its pin (8,451 of 8,451), so raise the pin by exactly the lines added, with a dated comment.
- Also modify `tldw_chatbook/Agents/agent_service.py` (:7139-7186). It already maps a `PreEffectPermanentError` to `RunTerminationReason.PRE_EFFECT_PERMANENT` (:7176-7179), not `UNKNOWN_EFFECT`, with no edit. It sets the new `RunOutcome.console_secret_egress` beside `console_image_rejection` (:7185), because `_finalize_agent_failure` (controller :27213-27240) sees only the outcome.
  - The field itself lives in `agent_models.py`, mirroring `console_image_rejection` (:1429): `console_secret_egress: SecretEgressRefusal | None = field(default=None, repr=False, compare=False, kw_only=True)`. Import the class under `TYPE_CHECKING` only. `agent_models` is in `agent_runtime_import_footprint.txt` and `LLM_Calls` is not, so a module-level import fails the footprint ratchet.

With those, every route ends in either the warning or this refusal:
  - a summary on a hosted auxiliary model;
  - a surviving sub-agent;
  - a fallback;
  - a retry;
  - a workflow;
  - a research call;
  - retrieval of another chat;
  - a tool-less llama.cpp send to another machine on the LAN.

  Console turns among them offer "Send anyway…" (below). A summary is routed to a model that may receive the names, or fails (below). A workflow or a research call only refuses.
- Create: `tldw_chatbook/Widgets/Console/secret_context_warning_modal.py`, `SecretContextWarningModal(SafeModalDismissMixin, ModalScreen[bool])`, with the `FolderTrustModal` pattern. It dismisses with True for "Switch anyway" (or "Send anyway") and False for Cancel and Escape.
- Modify: `tldw_chatbook/UI/Console_Modules/model_switcher.py` (1,084 lines, no pin), the switcher's `commit` (:769-813). Compute the key synchronously, before `_commit_console_settings_submission_live`, with `egress_destination(chosen.provider, chosen.base_url, load_settings())`. That is the same lookup `chat_api_call` uses, so no async resolution and no deferred commit are needed. For a detected local server (`adopt`), `commit` uses an in-memory `app_config` holding `server.base_url` (:755-763), which `load_settings()` cannot see, so pass `server.base_url` as `api_base_url` there. When `is_on_device` is false for the pick and `matching_names` over the active chat's messages finds names not yet accepted for that key, show the warning.
  - `ConsoleModelPopover` calls `live_committer` synchronously and shows an error unless it gets a `ConsoleSettingsLiveCommit` (`console_model_popover.py:2577-2593`). So `commit` pushes the warning over the popover and raises `SecretContextWarningPending`, defined in `tldw_chatbook/Widgets/Console/console_model_popover.py`.
  - The popover's one new `except` for it clears `_submit_pending` (set at :2575; `_submit` returns early while it is set, :2511) and leaves the popover open.
  - On "Switch anyway", call `accept` and resubmit through `popover._submit(action)`. Then `dismiss_safe_once(ConsoleSettingsCommittedSubmission…)` runs, `_apply_console_model_popover_result` applies the pick, and the durability admission is released (`model_switcher.py:800-805`). Calling `commit()` from the modal callback would skip all three.
  - On Cancel, the popover stays open with the current model unchanged.
- Create: `tldw_chatbook/UI/Console_Modules/secret_egress_prompt.py`, "Send anyway…". This replaces a composer preflight. A preflight runs before the send's projection exists, and it never sees what a mid-run step adds, such as Library RAG.
  - **Where it hooks.** Beside the three existing `image_refusal_hint` calls (`console_chat_controller.py:26494` and :27238; `console_agent_reply.py:1100`), and impersonate's `except Exception:` (:19860), bound `as exc`. `ImpersonateResult` holds only `text`, `reason` and `detail` (:3185-3197), so no new field is needed there. Summaries have no hook (below). When the failure carries a `SecretEgressRefusal`, directly or as `RunOutcome.console_secret_egress`, the controller calls one new bridge slot, `offer_secret_egress(session_id, message_id | None, refusal)`. The controller reaches the UI only through bridge slots (:4515-4560). Declare the slot in `Chat/console_runtime.py:917` and wire it in `UI/Console_Modules/wiring.py:3944`.
  - The slot shows the modal (title "Send .env to OpenAI?", button "Send anyway") for the refusal's own `destination` and `names`. So a refused fallback names the fallback, never the local main model.
  - It does so only for the active session, because `retry_message` refuses another (:18513-18518). For another session it notifies "Not sent to {provider}: open that chat to allow it."
  - The failed row stores no category (`mark_message_failed`, `console_chat_store.py:17321-17394`) and `MessageMetadata` has no base URL, so the modal keys on the refusal itself, not on the row.
  - On yes:
    - call `accept(refusal.destination, refusal.names)`;
    - if a failed row exists, run the existing Retry (`retry_message`, `console_chat_controller.py:18490`);
    - otherwise notify "Allowed for {provider} until Chatbook restarts. Try again." A failed regenerate restores the prior content (:17362-17372), and continue and impersonate leave no row either.
  - Cancel leaves the turn failed with "Not sent to {provider}: this includes the contents of .env, which stays on this machine."
  - This covers every Console main-model route, and a model on another machine reached without the switcher, such as a Settings or Persona change, in every workspace.
  - Pins: the controller (28,980 of 28,980) and `wiring.py` (4,062 of 4,062) rise by exactly their call lines, with dated comments. `console_runtime.py` (7,186 of 7,222) and `console_agent_reply.py` (1,169 of 1,199) have headroom.
- Modify: `_auxiliary_compaction_resolution` (`console_chat_controller.py:3525`). It already falls back to the main model when the auxiliary model isn't ready.
  - Give it a `session_id` parameter; it has no session or messages today. All three callers have `session_id` in scope (`console_chat_controller.py:19184` and :19689; `console_context_compaction.py:3316`). The compaction caller's change stays on its existing argument line, so that file's pin (4,214 of 4,214) does not move.
  - Key both models the way preparation does: `egress_destination(res.execution_key or res.provider, res.base_url, load_settings())`, and `is_on_device` with the same arguments. Scan what compaction sends, using the superset the controller already builds. Call `durable = self._durable_context_snapshots(session_id)` (controller :23086) first; when it is None, use the fallback below; otherwise call `self._manual_planning_snapshots(session_id, durable)` (:23265), which iterates `durable` and would raise on None. Only `_manual_planning_snapshots` fills `tool_calls`, projecting continuation rounds into assistant `tool_calls` rows and `role="tool"` rows (:23317-23345). Turn the `DurableMessageSnapshot` rows (`content` and `tool_calls`, `console_context_compaction.py:220-238`) into wire messages with `_snapshot_wire_message` (:1667-1686; the controller already imports from that module, :193) and read them with `payload_texts`. An `fs_write` of `.env` keeps its content in `tool_calls` after a restart. The note-span summary (:19689) sends the span's `m.content` (:19697-19700). Those are active-path rows (`_note_span_messages`), already inside the superset, so no extra scan is needed.
    - When either method returns None at runtime (an unsaved chat, a row not yet persisted, a changed continuation), scan the store's `ConsoleChatMessage.content` and `tool_output_full` instead. That is still safe, because `chat_api_call` refuses anything it misses; the cost of a miss is a failed summary rather than one on the main model.
    - Do not scan `thinking` (a `ThinkingEnvelope`) or `tool_diff`: compaction never sends them, so scanning them only moves summaries to the main model needlessly.
  - When the auxiliary model is not on this machine and `matching_names` over those texts finds a name not yet accepted for it, choose the main model up front if that model may receive the names: it is on this machine, or the names are accepted for its destination. A local chat's compaction then never sends the value, and no refuse-then-retry is needed.
  - Otherwise the summary is refused and fails with its existing copy (controller :19451, :19734); nothing is sent. The user's next main-model send is refused too and offers "Send anyway…". Once that is accepted, summaries use the main model.
  - The few controller lines count in the same dated pin raise as "Send anyway…".
- Modify: `tldw_chatbook/Widgets/Console/folder_trust_modal.py` and `gather_folder_trust_facts`.
  - The "Hidden from the assistant" line shows only for a destination not on this machine, so `on_device: bool` returns to `FolderTrustFacts`, computed the way `secret_on_device` is.
  - For an on-device destination, the line reads "Secret files such as .env are opened only when asked by name, and never sent to a model on another machine without asking."
- Keep Task 3's worktree hiding root until `_retire_agent_worktree`, because the worktree outlives the run. Every folder root and its worktrees stay hiding roots.
- Modify ADRs, with dated notes:
  - `backlog/decisions/174-workspace-binding-exclusions.md`: the per-call by-name exception;
  - `backlog/decisions/317-...md`: the egress check, the warning, and that localhost counts as this machine. Also the accepted gaps:
    - an armed `shell_exec`, or a filesystem MCP tool the user added, that reads a secret is not recorded;
    - a value containing whitespace, a quote, backtick, backslash or `=,:;` (common in generated passwords: `DB_PASSWORD=k9#Lm:2x;Qp=7vR!x` records nothing), or an encoded or paraphrased value, is not caught;
    - `/generate-image` puts the latest user message into a remote image prompt (`console_generate_image.py:397-447`);
    - remote TTS of a reply;
    - a local model can put a value into its own web or MCP tool arguments;
    - conversation indexing with a hosted embeddings model (`Embeddings/embeddings_wrapper.py`; conversations are a RAG source).
- Modify the external MCP server's conversation reads where messages are read, not the `server.py` wrappers. `export_conversation` (server :946) calls `self.tools.get_conversation_history` directly (`MCP/tools.py:609`), and the prompts `summarize_conversation` and `generate_document` (server :1055, :1064) put message text into what the client receives. The read sites are `MCP/tools.py:257` and :571 (which covers export), `MCP/resources.py:69`, and `MCP/prompts.py:65` and :131. An external client may be a hosted model, so withhold a message that `matching_names` flags, and put a placeholder in its place: "[withheld: contains the contents of .env]".
- Modify: `Docs/User_Guide/console/agent-runs-and-tools.md`, "Folder trust". Say:
  - what a model on this machine can do with secret files;
  - that a model on another machine never sees them;
  - what the warning means, that saying yes lasts until Chatbook restarts, and the Forget command;
  - that a local proxy or tunnel counts as this machine;
  - the accepted gaps.
- Test:
  - `Tests/Chat/test_console_folder_secret_by_name.py` (new)
  - `Tests/Chat/test_console_secret_egress.py` (new)
  - `Tests/UI/test_console_secret_context_warning.py` (new)
  - `Tests/Chat/test_console_folder_secret_hiding.py`
  - `Tests/UI/test_console_folder_trust_modal.py`
  - `Tests/Chat/test_console_compaction_live_session.py` (its `_cheap_auxiliary(_selection, main)` stub at :470 gains `session_id`)
  - `Tests/Architecture/test_backup_owner_inventory.py`
- Also modify:
  - `tldw_chatbook/Agents/agent_models.py` (`AgentConfig.secret_on_device`, `RunOutcome.console_secret_egress`);
  - `tldw_chatbook/Chat/console_context_compaction.py` (one argument at :3316);
  - `tldw_chatbook/Chat/console_chat_controller.py`, `Chat/console_agent_reply.py` and `Chat/console_runtime.py` (the hooks and the slot);
  - `tldw_chatbook/UI/Console_Modules/wiring.py`;
  - `tldw_chatbook/Widgets/Console/console_model_popover.py` (`SecretContextWarningPending` and its `except`);
  - `tldw_chatbook/MCP/tools.py`, `MCP/resources.py` and `MCP/prompts.py`;
  - `tldw_chatbook/Workspaces/recovery.py`;
  - `backlog/docs/backup-recovery-owner-inventory.md`.

**Interfaces:**
- Consumes:
  - Task 3's root sets, stale mark and `FolderTrustFacts`;
  - `resolve_console_provider_identity`, `effective_provider_endpoint`, `console_own_table_endpoint` and `read_schemeless_loopback`;
  - `WorkOrigin`.
- Produces:
  - `allow_secret_path_for_call(path: Path) -> ContextManager[None]` in `Utils/sensitive_paths`;
  - `egress_class_for_endpoint(base_url: str | None) -> ConsoleEgressClass` in `Chat/console_library_destination`;
  - in `Utils/secret_egress`:
    - `tokens(text: str) -> Iterator[str]`;
    - `record_secret_values(name: str, text: str) -> None`;
    - `matching_names(texts: Iterable[str]) -> tuple[str, ...]`;
    - `accept(destination: tuple[str, str], names: tuple[str, ...]) -> None`;
    - `accepted(destination: tuple[str, str], names: tuple[str, ...]) -> bool`;
    - `forget_all() -> None`;
  - in `Chat/console_secret_egress`:
    - `egress_destination(api_endpoint: str, api_base_url: str | None, app_config) -> tuple[str, str]`;
    - `is_on_device(api_endpoint: str, api_base_url: str | None, app_config) -> bool`;
    - `payload_texts(messages_payload, system_message: str | None) -> Iterator[str]`;
    - `secret_egress_refusal(api_endpoint: str, api_base_url: str | None, messages_payload, system_message: str | None, app_config) -> str | None`;
  - `AgentService` per-run `secret_on_device: bool`, default False, and ctor `destination_on_device: Callable[[str, str | None], bool] | None = None`;
  - `SecretEgressRefusal(ChatBadRequestError, PreEffectPermanentError)` in `LLM_Calls/provider_outcomes`, carrying `names: tuple[str, ...]` and `destination: tuple[str, str]`;
  - `_auxiliary_compaction_resolution(self, main_selection, main_resolution, session_id: str)`;
  - `RunOutcome.console_secret_egress: SecretEgressRefusal | None`;
  - the bridge slot `offer_secret_egress(session_id: str, message_id: str | None, refusal: SecretEgressRefusal) -> None`;
  - `SecretContextWarningPending(Exception)` in `Widgets/Console/console_model_popover`;
  - `SecretContextWarningModal`.

- [ ] **Step 1: Write the failing by-name tests** in `Tests/Chat/test_console_folder_secret_by_name.py`. Use a real registry, a real `WorkspaceToolExecutor` reached through `_invoke` (so a lost thread binding fails the test) and a `tmp_path` folder workspace.
  - `test_local_run_opens_and_writes_a_secret_by_name`: `fs_read` of `.env` reads it and `fs_write` of `.env` succeeds. The values read and written are fingerprinted under their root-relative names, and no `outside_instruction_scope` warning is raised.
  - `test_listing_and_search_hide_secrets_after_an_allowed_read`: in the same run, after the read, `fs_list`, `fs_grep`, `grep_files` and git leave `.env` out. A parallel `fs_grep` started during the read does too.
  - `test_by_name_exception_never_lifts_location_rules`: a path under `~/.ssh` stays refused.
  - `test_remote_run_cannot_open_a_secret_by_name`.
  - `test_automatic_run_cannot_open_a_secret_by_name`: `WorkOrigin.AUTOMATIC`.
  - `test_at_reference_hides_secrets`, and the external scan.
  - `test_named_workspace_reads_are_unchanged`.
  - `test_local_main_run_with_no_base_url_is_on_device`: a localhost resolution whose `config.base_url` is None, from Console preparation.
  - `test_local_worktree_child_of_a_remote_parent_cannot_open_a_secret`, and `test_local_child_with_a_remote_fallback_cannot_open_a_secret`.

  Run them and confirm they fail.

- [ ] **Step 2: Implement the per-call allowance, the classification and the preparation wiring, and regenerate the bundle.** In Task 3's `test_console_folder_secret_hiding.py`, `test_hiding_does_not_depend_on_the_provider` becomes `test_only_on_device_runs_open_by_name`. Run Step 1's tests, that file, `Tests/Tools/test_git_tool_sensitive_paths.py` and `Tests/Tools/test_remote_worker_bundle.py`.
  Expected: PASS.

- [ ] **Step 3: Write the failing egress tests** in `Tests/Chat/test_console_secret_egress.py`, through `chat_api_call` with a stub handler:
  - **Values.** These are matched:
    - `OPENAI_API_KEY=sk-…`;
    - a private key's body line;
    - a credentialed `DATABASE_URL`;
    - `https://ghp_…@github.com/o/r.git`;
    - `DB_PASSWD=Tr0ub4dor&3x` and `ADMIN_PASSWORD=P@ssw0rd123`;
    - `export PASSWORD=hunter2x`, as in an `.envrc`;
    - `APP_KEY=base64:<44 characters>`, a Laravel app key;
    - `ADMIN_PASSWORD=Tr0ub4dor.abc`;
    - `AWS_SECRET_ACCESS_KEY=/<39 base64 characters>`, a fixed value whose only `/` is its first character, so the test does not depend on chance;
    - a fixed 32-hex Sentry key whose entropy is between 3.0 and 3.5, as a DSN username;
    - `API_KEY=<uuid>`.

    These are not:
    - `APP_NAME=pacman-game`;
    - `PORT=8080`;
    - `API_URL=http://localhost:3000`;
    - `DATABASE_URL=postgres://localhost:5432/app`;
    - `DB_PASSWORD=postgres`;
    - `ADMIN_PASS=admin`;
    - `API_KEY=`;
    - `API_KEY=<API_KEY_HERE>`;
    - `KEYBOARD_LAYOUT=us-international`;
    - `TOKENIZER_PATH=/models/tok.json`;
    - `HF_MODEL_ID=meta-llama/Meta-Llama-3.1-8B-Instruct`, `MODEL=Qwen/Qwen2.5-Coder-32B-Instruct-GGUF` and `S3_BUCKET=acme-corp-production-uploads`;
    - `AZURE_TENANT_ID=<uuid>`;
    - `SSH_KEY_NAME=id_ed25519`, `SECRETS_FILE=.env.production` and `SECRETS_FILE=.ENV.custom`;
    - `DATABASE_URL=postgres://u:your_password_here@db/app`;
    - `SECRET_KEY_FILE=/etc/ssl/private/server.key`, `JWT_KEY_PATH=/run/secrets/jwt_private` and `TOKEN_CACHE=/home/alice/.cache/huggingface/token`. The last tests the keyed path rule itself: it has no listed extension or secret name;
    - `HF_TOKEN_DIR=/home/u/.cache/huggingface/hub/models--meta-llama--Llama-3.1-8B/snapshots/<fixed 40-hex sha>`, with no extension: a chat containing `models--meta-llama--Llama-3.1-8B` does not match (the sha does);
    - `HF_TOKEN_PATH=/home/u/.cache/huggingface/hub/models--x--y/snapshots/<fixed 40-hex sha>/config.json`, which the extension skip leaves out entirely, so a chat containing the sha does not match;
    - the `@`-part `P` of `ADMIN_PASSWORD=P@ssw0rd123`, so a chat containing the word "P" never matches;
    - `TOKENIZER_PATH=/models/meta-llama/Meta-Llama-3.1-8B-Instruct/tokenizer.json`, and a Hugging Face model URL;
    - `GOOGLE_APPLICATION_CREDENTIALS=service-account.json`;
    - `AWS_KMS_KEY_ID=arn:aws:kms:us-east-1:123456789012:key/…` records neither `us-east-1` nor the account ID;
    - the usernames `app_user`, `postgres_admin` and `x-access-token` of credentialed URLs;
    - `KEYCLOAK_URL=https://auth.example.com`;
    - a private key's last line `Ow==`;
    - `DATABASE_URL=postgres://postgres:postgres@localhost:5432/app` and `mysql://root:password@db/app`;
    - `MODEL_PATH=/models/llama.gguf` and `GOOGLE_APPLICATION_CREDENTIALS=/home/u/key.json`.

    `console_secret_reads.json` never contains a value.
  - **Tokens.** A value is found when it appears in each of these forms:
    - padded base64;
    - a quoted credentialed URL;
    - inline code;
    - after `Bearer `;
    - inside a fenced block;
    - inside the JSON `tool_calls` arguments of a multi-line `fs_write` of `.env`;
    - in a markdown link, bold, italic (`*…*` and `_…_`) or strikethrough;
    - in a URL query or path, and after `key/`, using a value without `/` for these two forms;
    - in a tag;
    - JSON-escaped after `\n`;
    - a credentialed URL's password after the host or port changes.
  - **Scanned parts.** A value in `reasoning_content` or a tool row is found. An `image_url` part is not scanned. Nothing is scanned while nothing is recorded.
  - **Speed.** A 200k-character history with a non-empty record is checked in under 100 ms. Mark the test local-only, because CI load varies.
  - **What the user sees.** A refused Console turn shows the refusal copy and the modal, not "bad request". A refused hosted fallback under a local main model names the fallback. A refused regenerate, with no failed row, says "Try again" after yes.
  - **MCP.** Conversation history, export and the `summarize_conversation` prompt each withhold a flagged message.
  - **Effect reason.** A refused agent call is reported as `PRE_EFFECT_PERMANENT`, not `UNKNOWN_EFFECT`, and carries `console_secret_egress`.
  - **Impersonate.** A refused impersonate shows the modal and, after yes, says "Try again".
  - **Transport.** A refused generic stream reaches the controller as a `SecretEgressRefusal` with its names and destination. A streamed hosted send gets no "turn Streaming off" hint, and a LAN llama.cpp stream is not re-sent without streaming.
  - **Inactive session.** A refusal on a session that is not active notifies instead of showing the modal.
  - **Refused routes.** A request to a hosted provider that quotes a recorded value is refused, with the copy above, for each of these:
    - a Console fresh send;
    - a manual summary when the auxiliary and main models are both on another machine and nothing was accepted. It fails with the existing summary copy, and nothing is sent;
    - a surviving sub-agent messaged after the read;
    - a plain-chain fallback;
    - a workflow;
    - a research call;
    - a tool-less regenerate to `llama_cpp` at `http://192.168.1.20:8080`, through `stream_llamacpp_chat` and `complete_llamacpp_chat`.
  - **Not refused.** A local send that quotes it is not refused. This is the regression that matters most: the local chat must keep working. Test it with `api_base_url` given, and with it None for each of `llama_cpp`, `ollama`, `local_ollama`, `vllm`, `local_vllm`, `strata` and `polystrata` configured on localhost, with `http://0.0.0.0:11434`, and with a schemeless `localhost:8080` for `llama_cpp`. The same key comes from the switcher's provider and from the execution key for `custom`, `custom_2`, `local_llm`, `mlx_lm` and a `custom-ep:*` endpoint.
  - **Persistence and acceptance.**
    - The fingerprints survive a restart (a fresh module state).
    - A deleted or rotated file's old values, and a retired worktree's, still match.
    - With a hosted auxiliary model and a local main model, a summary of a chat that quotes a recorded value runs on the main model, and nothing goes to the auxiliary. With both hosted, it runs on the main model once the names are accepted for the main model's destination.
    - A refused workflow call settles its reservation at 0.
    - A second process holding the record (the MCP server), started with no record file, sees a value recorded after it started, and a Forget.
    - After "Switch anyway" to OpenAI, the next send, which `chat_api_call` gets with no `api_base_url`, passes for the accepted names only.
    - `forget_all` clears every match.

- [ ] **Step 4: Write the failing warning tests** in `Tests/UI/test_console_secret_context_warning.py`.
  - **Copy.** The title is "Send .env to OpenAI?". The text is "This chat includes the contents of .env and backend/.env.local, read while using a model on this machine. If you switch, they're sent to OpenAI with the rest of the chat. To leave them behind, start a new chat." The buttons are "Switch anyway" and "Cancel". With more than three files, it names three and says "and N more".
  - `test_switching_to_a_remote_model_warns_when_the_chat_holds_secrets`: Cancel keeps the current model; Switch anyway commits, and the next send goes through.
  - `test_forked_chat_warns_too`: content-based, so no copy is needed.
  - `test_switching_without_secrets_in_context_does_not_warn`.
  - `test_switching_to_another_local_model_does_not_warn`, including a detected local server.
  - `test_send_anyway_on_a_refused_turn_accepts_and_retries`, in a named workspace as well as a folder one: after a Settings change to a hosted model, the refused turn shows the modal, and yes retries and passes.
  - `test_switch_anyway_resubmits_and_cancel_keeps_the_popover_open`.
  - `test_markup_in_file_names_renders_literally`.

- [ ] **Step 5: Implement `Utils/secret_egress`, `console_secret_egress`, `SecretEgressRefusal` and its copy, the `chat_api_call` and llama.cpp checks, the Forget command, the modal, the switcher warning, the `offer_secret_egress` slot and "Send anyway…", the compaction choice, MCP withholding and the record reload.** Run Steps 3-4, `Tests/Architecture/test_backup_owner_inventory.py`, `Tests/Architecture/test_agents_chat_boundary.py` and the size ratchet.
  Expected: PASS.

- [ ] **Step 6: The trust prompt line.** `test_hidden_secrets_line_when_secret_files_exist` becomes `test_hidden_secrets_line_only_for_another_machine`. The line shows when `on_device` is false and `hidden` is not empty; for an on-device destination, the by-name line shows instead. Restore `on_device`.

- [ ] **Step 7: Update the ADRs (dated) and the User Guide.**

- [ ] **Step 8: Run the pre-push gate, then commit.**

```bash
git add tldw_chatbook/ Tests/ backlog/decisions/ backlog/docs/ Docs/User_Guide/
git status --short   # nothing left unstaged, and nothing staged that this task did not change
git commit -m "feat(console): local models open folder secrets by name; one egress check keeps them on this machine (TASK-<id>)"
```

---

### Task 4: Reads without prompts, and "Open folder…" in the palette (PR 4)

**Files:**
- Create: `tldw_chatbook/Agents/folder_trust_policy.py`. It holds the pure lift.
- Modify: `tldw_chatbook/Chat/console_turn_context.py`. `ConsoleTurnExecutionContext` gains `consent_destination` (validated in `__post_init__`).
- Modify: `tldw_chatbook/Chat/console_chat_controller.py`, `_finalize_turn_execution_context` (:21602 on dev `a475cb983f`). It passes `consent_destination=dispatch_destination(resolution)`: +1 line, with the import inside the existing deferred-import pattern. The controller has no headroom: raise its pin by exactly 1, with a dated comment.
- Modify: `tldw_chatbook/Chat/console_provider_composition.py:658-662`. `_resolve_state` applies the lift before `persona_floor_state`.
- Create: `tldw_chatbook/UI/Console_Modules/folder_open.py`.
- Modify: `tldw_chatbook/UI/console_command_provider.py:118-135`, adding two palette entries.
- Create: `backlog/decisions/<next free number>-permissions-by-folder-trust.md`, plus a README row. The highest ADR on dev `a475cb983f` is 431.
- Modify:
  - `Docs/User_Guide/console/sessions-tabs-workspaces.md`, adding folder workspaces and Open folder…;
  - `Docs/User_Guide/console/agent-runs-and-tools.md`, adding reads without prompts.
- Test:
  - `Tests/Agents/test_folder_trust_policy.py` (new)
  - `Tests/Chat/test_console_folder_read_lift.py` (new)
  - `Tests/UI/test_console_folder_open.py` (new)
  - `Tests/UI/test_command_palette_providers.py`

**Interfaces:**
- Consumes:
  - Task 1: `find_or_create_folder_workspace`, `convert_to_folder_workspace`, `FolderOpenOutcome`, `is_folder_workspace`, `folder_binding`.
  - Task 2: `FOLDER_READ_TOOL_NAMES`, `FOLDER_GIT_READ_TOOL_NAMES`.
  - Task 3: `dispatch_destination`, `workspace_consent_remembered`.
- Produces:
  - `ConsoleTurnExecutionContext.consent_destination: tuple[str, str | None] | None = None`.
  - `folder_trust_policy.folder_trust_state(state: EffectiveToolState, tool_name: str, *, lifted_names: frozenset[str]) -> EffectiveToolState`. It returns `dataclasses.replace(state, state="allow")` only when **all** of these hold:
    - `tool_name in lifted_names`;
    - `state.state == "ask"`;
    - `state.origin == "global_default"` (a server-level or per-tool Ask wins; a profile-wide Ask on the folder's own `ws-<id>` profile is lifted; Q2);
    - `not state.config_changed`;
    - `not state.risk_floored`.

    Otherwise it returns `state` unchanged. `EffectiveToolState` is defined in `MCP/permission_store.py` (:2365 on dev `a475cb983f`).
  - `folder_open.open_folder(screen) -> None` and `folder_open.use_chat_folder_for_building(screen) -> None`.

- [ ] **Step 1: Write the failing policy tests** in `Tests/Agents/test_folder_trust_policy.py`.

```python
LIFT = frozenset({"fs_read"})
def test_default_ask_read_is_lifted():
    assert folder_trust_state(EffectiveToolState("ask", "global_default", False, False), "fs_read", lifted_names=LIFT).state == "allow"
def test_explicit_tool_ask_beats_folder_trust():
    assert folder_trust_state(EffectiveToolState("ask", "tool_override", False, False), "fs_read", lifted_names=LIFT).state == "ask"
def test_server_level_ask_beats_folder_trust():
    assert folder_trust_state(EffectiveToolState("ask", "server_default", False, False), "fs_read", lifted_names=LIFT).state == "ask"
def test_changed_definition_is_not_lifted(): ...   # config_changed=True stays ask
def test_off_stays_off_and_edits_are_never_lifted(): ...  # "deny"/"off" unchanged; fs_write not in LIFT
```

  Check the `EffectiveToolState` constructor order against its definition (`MCP/permission_store.py:2365` on dev `a475cb983f`: `state, origin, config_changed, risk_floored`).

- [ ] **Step 2: Run them, confirm they fail, implement `folder_trust_policy.py`, and run them again.**
  Run `ptest Tests/Agents/test_folder_trust_policy.py`.
  Expected: FAIL first, then PASS.

- [ ] **Step 3: Write the failing composition tests** in `Tests/Chat/test_console_folder_read_lift.py`. Use a real permission store and registry.
  - `test_trusted_folder_reads_do_not_ask`: `fs_list`/`fs_read`/`fs_glob`/`fs_grep` resolve to allow, and `fs_write` resolves to ask.
  - `test_untrusted_destination_gets_no_lift`.
  - `test_named_workspace_gets_no_lift`.
  - `test_lift_needs_the_folder_as_root`. When `project_root` is None (scratch), there is no lift.
  - `test_excluded_and_sensitive_paths_still_refuse_after_the_lift`. In a folder workspace trusted for a model on another machine, call `fs_read` on `.env` (the secret rule), on a user-excluded file (ADR-174) and on `.netrc` (the sensitive-name rule), and expect the protected-path refusal each time.
  - `test_persona_confirmation_still_floors_a_lifted_read`.
  - `test_git_reads_lift_only_in_a_repo`.
  - `test_external_mcp_fs_calls_are_unaffected`. The same `fs_read` resolved through `MCP/permission_store.resolve_effective_state` outside Console composition stays ask.

- [ ] **Step 4: Add `consent_destination` to the turn context, pass `dispatch_destination(resolution)` from `_finalize_turn_execution_context`, then implement the lift in `_compose_local_provider`.**
  - Compute `lifted_names` **once per run**, before `_resolve_state`. It is non-empty only when all of these hold:
    - `turn_context` and `turn_context.consent_destination` are present;
    - `project_root is not None`;
    - `is_folder_workspace(registry, ws)`;
    - `folder_binding(registry, ws)` resolves to `project_root`;
    - `workspace_consent_remembered(registry, ws, *turn_context.consent_destination)`.
  - In that case `lifted_names` is `FOLDER_READ_TOOL_NAMES`, plus `FOLDER_GIT_READ_TOOL_NAMES` when `(project_root / ".git").exists()`.
  - The session's workspace comes from `self.store.sessions()` by `session_id`.
  - `_resolve_state` becomes `persona_floor_state(folder_trust_state(state, hub.name, lifted_names=lifted_names), persona_policy, hub.name)`.

- [ ] **Step 5: Run the lift suites.** Run `ptest Tests/Chat/test_console_folder_read_lift.py Tests/Chat/test_turn_context_posture.py Tests/Chat/test_console_workspace_folder_note_contract.py`.
  Expected: PASS.

- [ ] **Step 6: Write the failing palette tests** in `Tests/UI/test_console_folder_open.py` and `Tests/UI/test_command_palette_providers.py`.
  - `test_palette_lists_open_folder_and_use_for_building` covers the labels "Console: Open folder…" and "Console: Use this chat's folder for building".
  - `test_open_folder_switches_the_console_to_the_folder_workspace`:
    - stub the picker result with a tmp folder;
    - assert `registry.get_active_workspace` (or the equivalent) is the folder workspace;
    - assert `screen._workspace.activate_workspace_id` was called with its id.
  - `test_open_folder_restore_offer_restores_then_opens`.
  - `test_open_folder_overlap_offers_open_or_convert`.
  - `test_refused_path_notifies_without_markup`.
  - `test_use_chat_folder_refuses_a_multi_folder_workspace_with_a_reason`.

- [ ] **Step 7: Implement `folder_open.py` and the palette entries.**
  - **Picker.** `open_folder(screen)` pushes `EnhancedSelectDirectory(title="Open folder", context="console_open_folder")` (`Widgets/enhanced_file_picker.py:2580`; precedent `UI/Voice_Cloning_Window.py:709`).
  - **Callback.** It runs `find_or_create_folder_workspace` in a worker thread, then acts on the outcome:
    - **`created`/`opened`:** call `screen._workspace.activate_workspace_id(id)` (`UI/Console_Modules/workspace.py:2201`), which does the whole registry, session, controller, rail and native-UI switch. Then notify "Opened {name}." with `markup=False`.
    - **`restore_offer`:** show `ChoiceModal` (`UI/Workflows_Modules/library.py:44`) with the choices "Restore and open" / "Cancel". Restore calls `registry.unarchive_workspace(id)` and then activates.
    - **`overlap`:** show `ChoiceModal` with "Open “{name}”", plus "Use it for building" when `convertible`, plus "Cancel". "Use it for building" calls `convert_to_folder_workspace` and then activates.
    - **`refused`:** notify the message, warning severity, with `markup=False`.
  - **Palette entries.** Add the two tuples to `ConsoleCommandProvider._commands` with lambda callbacks: `lambda: open_folder(screen)`. Keep the import deferred, like the module's other imports. This keeps `chat_screen.py` untouched.
  - **Help text:**
    - "Open a folder to build in; Chatbook sets up a workspace for it";
    - "Turn this chat's one-folder workspace into a folder for building".
  - **Use this chat's folder.** `use_chat_folder_for_building` reads the active session's workspace and calls `convert_to_folder_workspace`. On refusal, it notifies the reason: "This workspace has more than one folder.", "This workspace has an SSH folder." or "The Default workspace can't be used for building.".

- [ ] **Step 8: Run the Task 4 suites, then the broader Console set.**
  Run `ptest Tests/UI/test_console_folder_open.py Tests/UI/test_command_palette_providers.py Tests/Agents/test_folder_trust_policy.py Tests/Chat/test_console_folder_read_lift.py`.
  Then run `ptest Tests/Chat/ -x -q -p no:randomly`; on a timeout, scope it to `-k "console and (tool or project or turn_context)"`.
  Expected: PASS.

- [ ] **Step 9: Write the ADR "Permissions by folder trust"** (next free number). Record:
  - the lift and its exact conditions (Interfaces above);
  - that it lives only in Console composition, so external MCP clients and other workspaces are unaffected;
  - that exclusions, the sensitive-path denylist and the secret-name rule (Task 3) still refuse lifted reads for a model on another machine (for a run the user started whose every model is on this machine, Task 3b lets a by-name secret read through, lifted like any other read);
  - that it resolves TASK-47901 for folder workspaces;
  - that slice 2's undo gate and grant floor will extend this ADR.

  Then add the README row. Recheck the number against `origin/dev` before pushing.

- [ ] **Step 10: Update the User Guide.**
  - In `sessions-tabs-workspaces.md`: what a folder workspace is, how Open folder… finds or creates one, what happens on overlap, and that adding a second folder makes it ordinary.
  - In `agent-runs-and-tools.md`: in a trusted folder, listing and reading files there no longer ask; edits still do.

- [ ] **Step 11: Run the pre-push gate, then commit.**

```bash
git add tldw_chatbook/Agents/folder_trust_policy.py tldw_chatbook/Chat/console_turn_context.py \
  tldw_chatbook/Chat/console_chat_controller.py tldw_chatbook/Chat/console_provider_composition.py \
  tldw_chatbook/UI/Console_Modules/folder_open.py tldw_chatbook/UI/console_command_provider.py \
  Tests/ backlog/decisions/ Docs/User_Guide/
git commit -m "feat(console): reads without prompts in a trusted folder; palette Open folder (TASK-<id>)"
```

---

## Self-review

**Spec coverage (slice 1):**

| Spec item | Where it's covered |
|---|---|
| Migration (§2) | Task 1, Steps 1-4 |
| Find-or-create, overlap, conversion, names | Task 1, Steps 5-7 |
| No Persona; own profile | Task 1, Steps 5, 8-9 |
| Startup jobs skip folders | Task 1, Step 8 (binding); Task 2, Step 8 (runs) |
| Root always the folder | Task 1, Steps 10-11, within correction 6's limit |
| Leaving folder mode | Task 1, the Step 3 trigger |
| Tool set; scratch tools hidden; promotion trimmed; minimum window | Task 2 (the window refusal is gated on TASK-47843) |
| Trust keyed per folder + provider and merged with TASK-47859 | Task 3, Steps 3, 8 |
| Secret files hidden from runs that can reach a model on another machine | Task 3, Steps 3 and 4b (from every run); Task 3b (local runs open them by name) |
| A warning before a chat holding one is switched to another machine | Task 3b, Steps 4-5 |
| No route sends a secret's values to another machine without a yes (summaries, sub-agents, fallbacks, retries, workflows, retrieval, tool-less llama.cpp) | Task 3b, Steps 3 and 5 (`chat_api_call` and the two llama.cpp transports) |
| A refused turn offers "Send anyway…"; a palette command forgets every recorded value | Task 3b, Steps 4-5 |
| The external MCP server withholds a conversation message that holds a recorded value | Task 3b, Steps 3 and 5 |
| Fallback and sub-agent enforcement | Task 3, Steps 9-10 |
| Git and size checks | Moved to slice 2 by correction 2 |
| Reads without prompts and the new ADR | Task 4, Steps 1-5, 9 |
| Palette "Open folder…" and "Use this chat's folder for building" | Task 4, Steps 6-7 |
| Edits ask with the TASK-47887 preview | Unchanged cards; the preview arrives with TASK-47887 |
| External MCP unaffected | Task 4, Step 3 |
| "Indexes are off" | Already true (correction 7) |
| Mode scope, chip, Accept edits, undo gate | Slice 2, out of scope |

**Type consistency:**
- `FolderOpenOutcome.status` values match Task 4's switch.
- `dispatch_destination` returns `tuple[str, str | None]` everywhere it is used: the preflight, consent, `folder_destination_refusal` and `consent_destination`.
- `run_folder_send_preflight` returns `str | None` in Tasks 1, 2 and 3.
- `folder_binding` returns `WorkspaceRuntimeBinding | None` in Tasks 1, 3 and 4.

**Proportion:** code blocks are limited to test assertions, the migration statements and the dispatch hook. Bodies are left to the implementer wherever the signature and tests determine them.
