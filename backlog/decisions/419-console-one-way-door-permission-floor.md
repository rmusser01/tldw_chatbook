# ADR-419: Console Irreversible "One-Way Door" Permission Floor

> Renumbered from ADR-387 to ADR-416 on 2026-12-20 when unstacking PR #4233 onto `dev` (ADR-387 was taken by `387-background-database-notes.md`), then from ADR-416 to ADR-419 on 2026-12-22 ahead of queued PRs #4318 (`ADR-416`), #4331 (`ADR-417`), and #4207 (`ADR-418`).

- **Status:** Accepted
- **Date:** 2026-12-14
- **Task:** [TASK-45712](../tasks/task-45712%20-%20Add-irreversible-one-way-door-floor-to-Console-permissions-and-hooks.md)
- **Design:** [Console One-Way Door Permission Floor Design](../../Docs/superpowers/specs/2026-12-14-console-one-way-door-floor-design.md)
- **Amends:** [ADR-325](325-workspace-assistant-defaults.md) (workspace permission profiles & persona policy rules), [ADR-345](345-console-run-hooks.md) (Console run hooks)
- **Related:** [ADR-163](163-expanded-console-hook-runtime.md) (v2 hook `updated_input` transforms), [ADR-240](240-retire-mcp-destination-into-settings-tools-mcp.md) (Settings → Tools & MCP), [ADR-300](300-local-agent-tool-permission-boundary.md) (local tool permission boundary), [ADR-317](317-console-project-instruction-local-state-and-preflight.md) (project instructions never grant permission)

## Context

Under ADR-325, workspace permission profiles, global/server defaults, explicit tool overrides, and in-memory session approvals let users streamline routine tool calls, while `HIGH_RISK_TAGS` (`mutates`, `process`) only floor *inherited* `allow` grants and leave explicit `tool_override: "allow"`, in-memory `approve_session`, and raw-shell `model_session_granted` able to auto-approve subsequent calls. Meanwhile, `MCP/client.py` parses MCP tool `annotations` (`destructiveHint`, `readOnlyHint`, `openWorldHint`), yet `MCP/hub_tool_catalog.py` drops them before permission resolution. Under ADR-345 / ADR-163, `PreToolUse` hooks are deny-only, and v2 hooks can rewrite tool arguments via `updated_input`.

As a result, broad session or workspace "Allow always" grants can still silently auto-approve high-impact, irreversible actions ("one-way doors") such as recursive/forced file deletes, `git push --force`, `git reset --hard`, database `DROP`/`TRUNCATE`, or external publishes/sends, and same-turn name-keyed approval stamps can leak across sibling calls of the same tool in one batch.

## Decision

Introduce a single, non-bypassable **one-way door safety floor** across Console permissions, workspace profiles, session approvals, approval batches, and hooks.

### 1. Two-Layer Classification Taxonomy (Single Source of Truth)

- **Layer A — Tool-Level (static, visible in Settings → Tools & MCP → Permissions without call arguments):**
  1. **Tags (`ONE_WAY_DOOR_TAGS`):** `frozenset({"destructive", "irreversible"})` owned in `tldw_chatbook/MCP/permission_store.py` (adding zero boot-path modules under ADR-097).
  2. **MCP annotation propagation:** `tldw_chatbook/MCP/hub_tool_catalog.py` propagates explicit MCP `annotations.get("destructiveHint") is True` (when `readOnlyHint` is not `True`) into `HubTool.tags` as `"destructive"`, placed before the 5-tag cap so verbose server tag lists cannot evict it, while keeping `HubTool`'s dataclass shape and `_HUB_TOOL_CONSTRUCTION_ANCHOR` unchanged.
  3. **Explicit registry & external destructive MCP verb patterns (`tldw_chatbook/MCP/one_way_door.py`):** Explicit `ONE_WAY_DOOR_TOOLS` entries plus high-confidence destructive/external-publish tool-name prefixes on non-read-only external MCP servers (`source in {"local", "server"}` excluding `local:__local__` reversible local tools) when not tagged read-only (e.g., `delete_*`, `remove_*`, `purge_*`, `drop_*`, `destroy_*`, `truncate_*`, `force_push*`, `publish_*`, `send_email*`, `send_message*`). Reversible local tools (`fs_write`, `fs_edit`, `fs_patch`, `fs_mkdir`, `git_status`, `git_diff`, `git_log`, `git_blame`, `git_branches`, `web_*`, `note_*`, `library_*`, `todo_*`, `ask_user`) are NOT classified as one-way doors at tool level.
- **Layer B — Invocation-Level (evaluated on FINAL post-`PreToolUse`-hook arguments):**
  Implemented in lazily imported `tldw_chatbook/MCP/one_way_door.py`:
  1. **Shell / CLI invocations (`shell_exec`):** Reuses `Tools/raw_cli_executor.py`'s quote-aware `_split_simple_commands`, `_strip_wrappers`, and `_basename` (with bounded recursion into `sh`/`bash`/`zsh`/`dash`/`ksh`/`fish -c` and `xargs` targets, plus `git` global flag skipping such as `git -C <dir>`) to classify:
     - `destructive_delete`: `rm` with recursive/force flags (`-r`, `-R`, `-f`, `--recursive`, `--force`), `shred`, `wipe`, `srm`, `find ... -delete` (hardline catastrophic deletes like `rm -rf /` remain hard-denied first by `hardline_violation`).
     - `git_irreversible`: `git push` (external remote publish or `--force`/`-f`/`--force-with-lease`/`--delete`/`--mirror`), `git reset --hard`, `git clean` with `-f`/`--force`, `git branch -D`, `git checkout -- .`, `git restore --worktree`.
     - `database_destructive`: SQL DDL/DML (`DROP TABLE|DATABASE|SCHEMA|INDEX|VIEW`, `TRUNCATE TABLE`, or unguarded `DELETE FROM <table>` without `WHERE`) in shell command tokens or SQL tool arguments (`sql`, `query`, `statement`).
     - `external_publish_or_send`: `gh pr merge`, `gh release create|delete`, `gh repo delete`, `npm publish`, `twine upload`, `cargo publish`, `gem push`, `docker push`, `docker system|volume|image prune`, `kubectl delete|apply`, `terraform destroy|apply`, `aws s3 rm|rb`, non-loopback `curl`/`http` mutating sends (`-X POST|PUT|DELETE|PATCH`, `-d`/`--data*`/`-F`/`--upload-file`), `sendmail`/`mail`.
  2. **Argument-level inspection for non-shell tools:** Inspects string SQL/command parameters (`sql`, `query`, `statement`, `command`, `cmd`) on non-read-only tools for `database_destructive` statements.

### 2. Strict Precedence & Non-Bypassability Guarantee

Fixed evaluation order (extends ADR-325 §2 and ADR-345):

`hardline deny / config gates / ephemeral restrictions / ADR-317 binding access / kill switch / explicit deny (profile, default, persona allowed=False, or PreToolUse hook deny) → one-way-door floor (ask per call) → normal profile grant / session grant / arg-rule / persona ask-floor / call caps`

Concrete invariants:
1. **Never weakens `deny`:** Explicit `deny`, kill switch, hardline shell refusal, persona `allowed=False`, and `PreToolUse` hook `deny` always prevail over the one-way-door floor.
2. **Floors every standing `allow`:** `resolve_effective_state`, `resolve_builtin_state`, and `resolve_effective_state_by_key` downgrade ANY `allow` (`tool_override`, `server_default`, `global_default`, `builtin_default`, any named workspace profile) on a Layer-A one-way-door tool to `state="ask"` with `one_way_door=True, risk_floored=True`. `SCHEMA_VERSION` remains `1`.
3. **Ignores standing session and arg-rule grants:** `arg_rule_allows` returns `False` unconditionally for one-way-door tools/invocations; `permission_prompt_reducer` excludes them from "Always allow" suggestions; providers (`MCPToolProvider`, `LocalToolProvider`, `RawShellToolProvider`, `BuiltinToolGate`) ignore `is_session_approved` and `model_session_granted` for classified one-way-door calls and coerce any `approve_session`/`always_allow`/`allow_matching` verdict to `approve_once` without persisting any standing grant.
4. **Per-call single-use authorization & no bulk approval:** One-way-door approval rows restrict options to `("approve_once", "deny")`, set `requires_individual_review=True` (disabling batch "Approve all once" / `bulk_once`), default to `"deny"`, and require a **popped per-`call_id` + canonical-args-digest single-use stamp** at dispatch time so sibling calls of the same tool in one turn cannot piggyback on a name-shared stamp.
5. **Hooks & preauthorization:** `PreToolUse` hooks (legacy & v2) remain strictly deny-only and cannot emit `"allow"`. Because v2 `PreToolUse` `transform` hooks can rewrite arguments via `updated_input`, Layer-B classification MUST execute on the final post-hook arguments at BOTH review (`pending_gate_for`) AND dispatch (`invoke()` / `check_detailed()`). `is_tool_call_preauthorized` cannot exempt a classified one-way-door call.

### 3. Transparency in Console & Settings UI

- Console approval cards (`ChatApprovalCard`) explicitly badge one-way-door rows (`· one-way door`), display the matched category/reason, restrict choices to `Approve once` / `Deny`, and default selection to `Deny`.
- Settings → Tools & MCP → Permissions (`MCPPermissionsMode`, `MCPInspector`) clearly badge Layer-A one-way-door tools in the matrix and legend and explain in the inspector why standing grants cannot auto-approve them.

## Alternatives Considered

- **Extending `HIGH_RISK_TAGS` to block all explicit `tool_override` and session grants:** Rejected. `HIGH_RISK_TAGS` covers routine reversible mutations (`fs_write`, `fs_edit`, `fs_mkdir`) where users rely on workspace/session approval ergonomics (AC #4). Separating reversible high-risk writes from irreversible one-way doors preserves workflow velocity while closing the destructive/external-effect blast radius.
- **Adding a new `annotations` field to `HubTool` and bumping `permission_store.SCHEMA_VERSION`:** Rejected. `HubTool` is guarded by `_HUB_TOOL_CONSTRUCTION_ANCHOR`, and bumping `SCHEMA_VERSION` triggers the corrupt-file `.bak` wipe policy (ADR-325). Propagating `"destructive"` into `HubTool.tags` before the 5-tag cap is strictly additive and preserves both invariants.
- **Top-level import of `one_way_door.py` from `permission_store.py`:** Rejected. `permission_store.py` sits on the ADR-097 boot import path (currently `687/688` modules). Keeping the two-string `ONE_WAY_DOOR_TAGS` constant in `permission_store.py` and lazily importing `one_way_door.py` at invocation/UI time preserves zero boot-import overhead.

## Consequences

- Irreversible tool calls across local, shell/git, builtin, and MCP providers always pause for explicit per-call confirmation (or deny if policy forbids), even under wildcard/profile/session auto-allow grants or post-hook argument transforms.
- Reversible actions (`fs_read`, `fs_write`, `fs_edit`, `git status/diff/commit`, unannotated reversible MCP tools) keep existing approval and session-grant ergonomics intact.
- Future irreversible local tools or command families register in one module (`tldw_chatbook/MCP/one_way_door.py`) and automatically inherit the non-bypassable floor across all providers and UI surfaces.
