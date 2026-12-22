# Design Spec: Console Irreversible "One-Way Door" Permission Floor (TASK-45712)

- **Task:** `backlog/tasks/task-45712 - Add-irreversible-one-way-door-floor-to-Console-permissions-and-hooks.md`
- **ADR:** `backlog/decisions/419-console-one-way-door-permission-floor.md` (amends `ADR-325` and `ADR-345`)
- **Status:** Approved

## 1. Goals & Non-Goals

### Goals
- Define and enforce a non-bypassable **one-way door** safety floor across Console permissions, workspace permission profiles, session grants, approval cards, and `PreToolUse` hooks.
- Ensure irreversible actions (destructive deletes, git force-push / hard-reset / clean / remote push, database `DROP`/`TRUNCATE`/unguarded `DELETE`, external sends/publishes, and MCP tools flagged `destructiveHint=True` or tagged/named as destructive) always pause for explicit per-call human confirmation (`approve_once` / `deny`) unless already denied by policy or hooks.
- Clearly explain one-way-door status in Console approval cards and in Settings → Tools & MCP → Permissions / Inspector.
- Preserve existing approval ergonomics for reversible actions (`fs_read`, `fs_write`, `fs_edit`, `git status`/`diff`/`commit`, reversible MCP tools), keep `SCHEMA_VERSION = 1`, add **0** boot-path modules (`687/688`), and respect all module-size ratchets.

### Non-Goals
- Do not change hardline shell denials in `Tools/raw_cli_executor.py` (`rm -rf /`, `mkfs`, `dd` to block devices, `shutdown`, fork bombs continue to hard-refuse before approval).
- Do not bump `mcp_permissions.json` `SCHEMA_VERSION` or modify `HubTool` dataclass fields / `_HUB_TOOL_CONSTRUCTION_ANCHOR`.
- Do not add `"allow"` decisions to `PreToolUse` hooks (hooks stay strictly deny-only).

## 2. Architecture & Component Contracts

### 2.1 Single Source of Truth Classifier (`tldw_chatbook/MCP/one_way_door.py`)
Pure, lazily imported module (zero Textual/UI imports, zero top-level import from boot-path modules):
- Data model:
  - `OneWayDoorCategory = Literal["destructive_tool", "destructive_delete", "git_irreversible", "database_destructive", "external_publish_or_send"]`
  - `OneWayDoorMatch(frozen=True)`: `category: OneWayDoorCategory`, `reason: str`, `scope: Literal["tool", "invocation"]`, `label: str`
- Static helpers (matching `permission_store.ONE_WAY_DOOR_TAGS`):
  - `classify_tool_one_way_door(server_key: str, tool_name: str, tags: Sequence[str] = (), *, source: str = "") -> OneWayDoorMatch | None`
    - Matches if `set(tags) & ONE_WAY_DOOR_TAGS` (`"destructive"`, `"irreversible"`), OR `(server_key, tool_name) in ONE_WAY_DOOR_TOOLS`, OR external MCP tool (`source in {"local", "server"}` and `server_key != "local:__local__"`) whose lowercased name matches a high-confidence destructive/external-send pattern (`delete_`, `remove_`, `purge_`, `drop_`, `destroy_`, `truncate_`, `force_push`, `publish_`, `send_email`, `send_message`, `post_tweet`, `create_release`) AND `"read_only"` / `"readonly"` is not in `tags`.
  - `classify_shell_command_one_way_door(command: str) -> OneWayDoorMatch | None`
    - Reuses `_split_simple_commands`, `_strip_wrappers`, `_basename` from `Tools/raw_cli_executor.py`.
    - Inspects nested shell strings (`sh`/`bash`/`zsh`/`dash`/`ksh`/`fish -c`/`-lc` up to depth 3) and `xargs` targets (`xargs [opts] <cmd>`).
    - Skips `git` global flags (`-C`, `--git-dir`, `--work-tree`, `-c`, `--namespace`, `--exec-path`) before resolving git subcommands.
    - Classifies:
      - `destructive_delete`: `rm` with `-r`/`-R`/`-f`/`--recursive`/`--force`; `shred`, `wipe`, `srm`; `find ... -delete`.
      - `git_irreversible`: `git push` (force/delete/mirror or remote publish), `git reset --hard`, `git clean` with `-f`/`--force`, `git branch -D`, `git checkout -- .`, `git restore --worktree`.
      - `database_destructive`: SQL `DROP TABLE|DATABASE|SCHEMA|INDEX|VIEW`, `TRUNCATE TABLE`, or unguarded `DELETE FROM <ident>` without `WHERE` inside command args.
      - `external_publish_or_send`: `gh pr merge`, `gh release create|delete`, `gh repo delete`, `npm publish`, `twine upload`, `cargo publish`, `gem push`, `docker push`, `docker system|volume|image prune`, `docker rm -f`, `kubectl delete|apply`, `terraform destroy|apply`, `aws s3 rm|rb`, non-loopback `curl`/`http` mutating requests (`-X POST|PUT|DELETE|PATCH`, `-d`/`--data*`/`-F`/`--upload-file`), `sendmail`/`mail`.
  - `classify_invocation_one_way_door(server_key: str, tool_name: str, args: Mapping[str, Any] | None = None, *, tags: Sequence[str] = (), source: str = "") -> OneWayDoorMatch | None`
    - Checks Layer A (`classify_tool_one_way_door`) first.
    - For `shell_exec` / `raw_shell` / `raw_cli`, runs `classify_shell_command_one_way_door(args.get("command", ""))`.
    - For non-read-only tools with string SQL/command args (`sql`, `query`, `statement`, `command`, `cmd`), checks `database_destructive` SQL patterns (and shell patterns for `command`/`cmd` on shell-capable tools).
  - `one_way_door_call_fingerprint(tool_name: str, args: Mapping[str, Any] | None) -> str`: canonical SHA-256 hex digest binding a single-use per-`call_id` stamp to the exact post-hook arguments.
  - `format_one_way_door_warning(match: OneWayDoorMatch) -> str` and `ONE_WAY_DOOR_OPTIONS = ("approve_once", "deny")`.

### 2.2 Catalog & Permission Store (`hub_tool_catalog.py`, `permission_store.py`, `permission_prompt_reducer.py`)
- `MCP/hub_tool_catalog.py`:
  - Helper `_annotation_tags(raw_tool)` returns `("destructive",)` when `isinstance(annotations, Mapping) and annotations.get("destructiveHint") is True and annotations.get("readOnlyHint") is not True`.
  - In `local_tools_from_record` and `server_tools_from_inventory`, prepend `_annotation_tags(raw_tool)` before any server capability tags and deduplicate before capping at 5 tags (so `"destructive"` is never evicted).
- `MCP/permission_store.py`:
  - Define `ONE_WAY_DOOR_TAGS = frozenset({"destructive", "irreversible"})` (zero new top-level imports).
  - Add `one_way_door: bool = False` field (default `False` for full backwards compatibility) on `EffectiveToolState`.
  - Add `is_tool_one_way_door(tool)` helper (checks `ONE_WAY_DOOR_TAGS`, `ALWAYS_ASK_TOOLS` stays separate or intersects cleanly, plus external destructive name check without importing heavy modules).
  - In `resolve_effective_state`, `resolve_builtin_state`, `resolve_effective_state_by_key`: when tool-level one-way-door holds, set `one_way_door = True`; if `state == "allow"` (regardless of `origin`, including explicit `tool_override`, named profile, or `builtin_default`), floor to `state = "ask", risk_floored = True, one_way_door = True`. `state == "deny"` stays `deny` (with `one_way_door = True` metadata preserved for Settings visibility).
  - In `arg_rule_allows`: return `False` when tool is Layer-A one-way-door OR invocation matches Layer-B one-way-door (lazy import).
- `MCP/permission_prompt_reducer.py`:
  - Exclude tools with `state.one_way_door` or `ONE_WAY_DOOR_TAGS` from "Always allow" suggestions (`"one-way-door-floor"`).

### 2.3 Provider Gates, Per-Call Single-Use Stamps, Hooks & Preauthorization
- **`Agents/raw_shell_tool_provider.py`:**
  - In `pending_gate_for`: after hardline check and explicit `deny` check, run `classify_shell_command_one_way_door(request.command)`. When matched:
    - Bypass `model_session_granted` (NEVER auto-approve via session grant!).
    - Emit `options=("approve_once", "deny")`, `reason="one_way_door"`, `requires_individual_review=True`, `warning=format_one_way_door_warning(match)`.
  - In `invoke`: check `classify_shell_command_one_way_door(request.command)` on the final post-hook command. When matched:
    - Refuse `model_session_granted` fallback! Require a popped per-`call_id` stamp whose recorded command/args fingerprint matches the final command (and downgrade any non-`approve_once` verdict without granting session approval!).
- **`Agents/mcp_tool_provider.py`:**
  - Add per-call single-use stamp store `self._one_way_door_stamps: dict[tuple[str, str], tuple[str, str]]` keyed by `(run_id, call_id)` -> `(verdict, args_fingerprint)`.
  - In `pending_gate_for`: evaluate `classify_invocation_one_way_door(...)` on final `args`. When matched and not `deny`:
    - Ignore `state.state == "allow"`, `_is_session_approved_safe`, and `_arg_rule_allows_safe`.
    - Emit `options=("approve_once", "deny")`, `reason="one_way_door"`, `requires_individual_review=True`, `warning=format_one_way_door_warning(match)`.
  - In `_invoke_locked`: evaluate `classify_invocation_one_way_door(...)` on final `args`. When matched:
    - Check kill switch and explicit `deny` first.
    - Pop from `_one_way_door_stamps` by `(run_id, call_id)` and verify `args_fingerprint` matches (never accept name-shared `_stamps`, `state == "allow"`, `_is_session_approved_safe`, or `_arg_rule_allows_safe`).
    - In `_apply_verdict`: for a one-way-door call, coerce `approve_session`/`always_allow`/`allow_matching` to `approve_once` without persisting any standing grant.
- **`Agents/local_tool_provider.py` (keep ≤ 5558 lines):**
  - Extend existing `ALWAYS_ASK_TOOLS` per-call checks via compact helper delegation to `one_way_door.py` so one-way-door local calls ignore session/arg-rule/allow grants, narrow options to `("approve_once", "deny")`, set `requires_individual_review=True`, coerce standing verdicts to `approve_once`, and use per-`call_id` + fingerprint single-use stamps.
- **`Agents/builtin_tool_gate.py`:**
  - Add `_one_way_door_stamps` keyed by `(run_id, call_id)` + fingerprint; in `check_detailed` / `stamp`, enforce the same one-way-door floor (ignoring `state == "allow"`, `is_session_approved`, and name-shared `_stamps`, never persisting standing grants).
- **`Chat/console_interrupt_rounds.py` (keep ≤ 6298 lines):**
  - Thread per-`call_id` one-way-door stamps for MCP, local, raw-shell, and builtin calls when `pending.reason == "one_way_door"` so mixed batches stamp one-way-door calls strictly by `(run_id, call_id, args_fingerprint)`.
- **`Agents/agent_runtime.py`:**
  - In `_phase_review`: if `deps.is_tool_call_preauthorized(call)` returns `True`, verify via `one_way_door.classify_invocation_one_way_door` (lazy) that the final post-hook call is NOT a one-way door before exempting it from review.

### 2.4 Approval Card & Settings Permissions UI (AC #3)
- **`Chat/approval_presentation.py`:**
  - Ensure `reason == "one_way_door"` forces `requires_review = True` (disabling `bulk_once`) and withholds standing scope choices with explicit copy (`"Irreversible one-way door action: explicit per-call confirmation is always required."`).
- **`Widgets/Chat_Widgets/chat_approval_card.py`:**
  - Add `"one_way_door": " · one-way door"` to `_REASON_SUFFIXES` and `"one_way_door": "Irreversible one-way door action — explicit per-call confirmation is always required; standing grants do not apply."` to `_REASON_COPY`.
  - Fix `_options_for_row`: intersect `_RAW_SHELL_DECISION_OPTIONS` with `call.get("options")` (or honor narrowed `("approve_once", "deny")`) whenever `options` is provided, so raw-shell one-way-door rows never display "All shell · session".
  - Update `_default_decision_for_row`: return `"deny"` when `call.get("reason") == "one_way_door"` (as well as raw shell).
- **`UI/MCP_Modules/mcp_permissions_mode.py` (keep ≤ 1680 lines) & `UI/MCP_Modules/mcp_inspector.py` (keep ≤ 4174 lines):**
  - Update `_LEGEND_TEXT` and `format_tool_state_label` in `mcp_permissions_mode.py` to badge `effective.one_way_door` (`⛨ one-way door`).
  - Update `_risk_floored_notice(effective)` in `mcp_inspector.py` to explain the one-way-door floor clearly whenever `effective.one_way_door` is True.

## 3. Verification Strategy
- Unit tests (`Tests/MCP/test_one_way_door.py`): taxonomy classification across local, shell/git/SQL/external-send, MCP annotations/tags/names, nested `sh -c`/`xargs`/`git -C` wrappers, reversible non-regression (`fs_read`/`fs_write`/`fs_edit`/`git commit`/`git status`), `resolve_effective_state` / `resolve_builtin_state` / `arg_rule_allows` / `permission_prompt_reducer` / `hub_tool_catalog` tag preservation before the 5-tag cap.
- Integration tests (`Tests/Agents/test_one_way_door_enforcement.py`): prove wildcard/profile `allow`, workspace assistant defaults (`ADR-325`), session grants (`approve_session` & raw-shell `model_session_granted`), same-turn sibling batch stamps, `PreToolUse` hooks (legacy `"allow"` ignored, v2 `updated_input` smuggling a one-way-door command re-classified at review & dispatch, `deny` still wins), and `is_tool_call_preauthorized` CANNOT bypass the floor; reversible calls retain existing ergonomics.
- UI tests (`Tests/UI/test_one_way_door_ui.py`): mounted `ChatApprovalCard` (`one_way_door` label, reason copy, narrowed `approve_once`/`deny` options, default `"deny"`, `bulk_once` disabled) and Settings → Tools & MCP → Permissions / Inspector (`format_tool_state_label`, legend, `_risk_floored_notice`).
- Ratchets & budgets: `test_app_import_weight.py -k module_count` (`687/688`), `test_module_size_ratchet.py`, `test_screen_size_ratchet.py`, `test_layer_direction.py`, `suppression_gate.py`, `ruff check`, `check_backlog_task_files.py`.
