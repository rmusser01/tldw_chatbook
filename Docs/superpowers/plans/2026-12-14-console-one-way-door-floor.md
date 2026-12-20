# TASK-45712 Implementation Plan: Console Irreversible "One-Way Door" Permission Floor

```text
ADR required: yes
ADR path: backlog/decisions/416-console-one-way-door-permission-floor.md
Reason: Establishes a new cross-module security boundary (non-bypassable one-way door floor) amending ADR-325 (workspace permission profiles and persona policy rules) and ADR-345 (Console run hooks), defining taxonomy, precedence, and per-call single-use stamp invariants.
```

> **Worktree:** `/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.worktrees/task-45712-one-way-door-floor`
> **Branch:** `feat/task-45712-one-way-door-floor` (branched from `feat/task-45705-lint-suppression-hardening`)
> **Python invocation rule:** Always invoke pytest/python from the worktree root with `PYTHONPATH=.` using `/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.venv/bin/pytest`.
> **Design spec:** `Docs/superpowers/specs/2026-12-14-console-one-way-door-floor-design.md`

---

## Task 1: One-Way Door Classifier, MCP Annotation Propagation & Permission Store Floor (ACs #1–#2)

**Files:**
- Create: `tldw_chatbook/MCP/one_way_door.py`
- Modify: `tldw_chatbook/MCP/hub_tool_catalog.py`
- Modify: `tldw_chatbook/MCP/permission_store.py`
- Modify: `tldw_chatbook/MCP/permission_prompt_reducer.py`
- Create: `Tests/MCP/test_one_way_door.py`

**Steps:**
1. **TDD — Create `Tests/MCP/test_one_way_door.py`:**
   - Layer-A tool classification: `ONE_WAY_DOOR_TAGS` (`destructive`, `irreversible`), MCP `annotations.destructiveHint=True` propagated by `local_tools_from_record` and `server_tools_from_inventory` (including when 5+ other capability tags exist — `"destructive"` must not be evicted by the 5-tag cap, and `readOnlyHint=True` overrides), external MCP destructive verb patterns (`delete_*`, `drop_*`, `purge_*`, `publish_*`, `send_email*`), and reversible local tools (`fs_read`, `fs_write`, `fs_edit`, `fs_patch`, `fs_mkdir`, `git_status`, `git_diff`, `git_log`, `note_*`, `library_*`) NOT flagged.
   - Layer-B shell & argument classification: `rm -rf ./src`, `sudo rm -r foo`, `sh -c "rm -rf bar"`, `xargs rm -rf`, `find . -delete`, `git push --force`, `git -C repo push -f`, `git push origin main`, `git reset --hard`, `git clean -fd`, `git branch -D feat`, `sqlite3 app.db "DROP TABLE users;"`, `psql -c "TRUNCATE TABLE logs;"`, `gh pr merge 1`, `npm publish`, `kubectl delete pod x`, `terraform destroy`, `curl -X POST https://api.example.com/send`, SQL args (`{"sql": "DROP TABLE t"}`) — while `git status`, `git diff`, `git add .`, `git commit -m "rm -rf docs"`, `ls -la`, `pytest`, `curl http://127.0.0.1:8000/health`, `SELECT * FROM t` are NOT flagged.
   - Permission store floor: `resolve_effective_state`, `resolve_builtin_state`, `resolve_effective_state_by_key` floor `tool_override: "allow"`, `server_default: "allow"`, `global_default: "allow"`, and named workspace profile `"allow"` → `state="ask", one_way_door=True, risk_floored=True`, while explicit `deny` stays `deny`; `arg_rule_allows` returns `False`; `build_permission_prompt_report` excludes one-way-door tools from "Always allow" suggestions; `SCHEMA_VERSION == 1` unchanged.
   - Verify `one_way_door.py` has zero UI imports and is NOT imported at top level by `permission_store.py` or `hub_tool_catalog.py`.
2. **Implement** `tldw_chatbook/MCP/one_way_door.py`, update `hub_tool_catalog.py`, `permission_store.py`, and `permission_prompt_reducer.py`.
3. **Verify:**
   - `Tests/MCP/test_one_way_door.py`, existing `Tests/MCP/test_permission_store*.py` / `test_hub_tool_catalog*.py`, `Tests/Performance/test_app_import_weight.py -k module_count` (must stay ≤ 687/688!), `test_layer_direction.py`, `suppression_gate.py`, `ruff check`.

---

## Task 2: Runtime Enforcement Across Providers, Per-Call Stamps, Hooks & Preauthorization (ACs #2, #4)

**Files:**
- Modify: `tldw_chatbook/Agents/raw_shell_tool_provider.py`
- Modify: `tldw_chatbook/Agents/mcp_tool_provider.py`
- Modify: `tldw_chatbook/Agents/local_tool_provider.py` (strictly ≤ 5558 lines!)
- Modify: `tldw_chatbook/Agents/builtin_tool_gate.py`
- Modify: `tldw_chatbook/Chat/console_interrupt_rounds.py` (strictly ≤ 6298 lines!)
- Modify: `tldw_chatbook/Agents/agent_runtime.py`
- Create: `Tests/Agents/test_one_way_door_enforcement.py`

**Steps:**
1. **Implement provider & runtime enforcement:**
   - `RawShellToolProvider`: classify `request.command` in `pending_gate_for` (bypassing `model_session_granted`, setting `options=("approve_once", "deny")`, `reason="one_way_door"`, `requires_individual_review=True`, `warning=format_one_way_door_warning(match)`) and in `invoke` (refusing `model_session_granted` fallback for one-way-door commands, verifying popped per-`call_id` stamp matches final command fingerprint, never granting session approval from a one-way-door verdict).
   - `MCPToolProvider`: classify on final `args` in `pending_gate_for` and `_invoke_locked`; ignore `allow` / `is_session_approved` / `arg_rule_allows`; emit `options=("approve_once", "deny")`, `reason="one_way_door"`, `requires_individual_review=True`, `warning=...`; require popped per-`(run_id, call_id)` + `args_fingerprint` stamp in `_invoke_locked`; coerce `approve_session`/`always_allow`/`allow_matching` verdicts to `approve_once` without persisting grants.
   - `LocalToolProvider` (staying ≤ 5558 lines): delegate to `one_way_door.py` at existing per-call-only seams so one-way-door invocations ignore session/allow/arg-rule grants, narrow options to `("approve_once", "deny")`, set `requires_individual_review=True`, coerce standing verdicts to `approve_once`, and use per-`call_id` + fingerprint single-use stamps.
   - `BuiltinToolGate`: enforce the same one-way-door floor and popped per-`call_id` + fingerprint single-use stamp in `check_detailed` / `stamp`.
   - `console_interrupt_rounds.py` (staying ≤ 6298 lines): thread per-`call_id` + fingerprint single-use stamps for one-way-door rows across providers.
   - `agent_runtime.py`: in `_phase_review`, never exempt a call via `is_tool_call_preauthorized` if `classify_invocation_one_way_door` matches the final post-hook call.
2. **Create `Tests/Agents/test_one_way_door_enforcement.py`:**
   - Prove wildcard/profile `allow` + workspace assistant default profile (`ADR-325`), session `approve_session`, raw-shell `model_session_granted`, and same-turn sibling batch stamps CANNOT auto-approve one-way-door invocations across `RawShellToolProvider`, `MCPToolProvider`, `LocalToolProvider`, and `BuiltinToolGate`.
   - Prove explicit `deny` (profile, persona `allowed=False`, and `PreToolUse` hook `deny`) still hard-denies one-way-door calls.
   - Prove legacy `PreToolUse` `{"decision": "allow"}` is ignored and v2 `PreToolUse` `updated_input` rewriting a benign command (`echo hi` → `git push --force`) is caught at review AND dispatch and cannot execute without per-call confirmation.
   - Prove `is_tool_call_preauthorized` cannot exempt a one-way-door call.
   - Prove reversible calls (`fs_write`, `git status`, reversible MCP tool) preserve existing session/profile auto-allow ergonomics.
3. **Verify:**
   - `Tests/Agents/test_one_way_door_enforcement.py`, `Tests/MCP/test_one_way_door.py`, `test_module_size_ratchet.py`, `test_layer_direction.py`, `suppression_gate.py`, `ruff check`.

---

## Task 3: Approval Card & Settings → Tools & MCP → Permissions UI Labeling (AC #3)

**Files:**
- Modify: `tldw_chatbook/Chat/approval_presentation.py`
- Modify: `tldw_chatbook/Widgets/Chat_Widgets/chat_approval_card.py`
- Modify: `tldw_chatbook/UI/MCP_Modules/mcp_permissions_mode.py` (strictly ≤ 1680 lines!)
- Modify: `tldw_chatbook/UI/MCP_Modules/mcp_inspector.py` (strictly ≤ 4174 lines!)
- Create: `Tests/UI/test_one_way_door_ui.py`

**Steps:**
1. **Update approval presentation & card:**
   - `Chat/approval_presentation.py`: ensure `reason == "one_way_door"` enforces `requires_review = True` (disabling `bulk_once`) and provides clear withheld-scope copy.
   - `Widgets/Chat_Widgets/chat_approval_card.py`: add `"one_way_door"` to `_REASON_SUFFIXES` and `_REASON_COPY`; fix `_options_for_row` so raw-shell rows honor narrowed `call["options"]` (`approve_once` / `deny` only); default `"one_way_door"` rows to `"deny"` in `_default_decision_for_row`.
2. **Update Settings → Tools & MCP → Permissions & Inspector (zero ratchet growth):**
   - `UI/MCP_Modules/mcp_permissions_mode.py` (≤ 1680 lines): badge `one_way_door` tools clearly in `_LEGEND_TEXT` and `format_tool_state_label` (`⛨ one-way door`).
   - `UI/MCP_Modules/mcp_inspector.py` (≤ 4174 lines): update `_risk_floored_notice(effective)` so `effective.one_way_door` renders an explicit one-way-door explanation (`One-way door floor: irreversible actions always require explicit per-call confirmation; profile, wildcard, session, and exact-input grants cannot auto-approve this tool.`).
3. **Create `Tests/UI/test_one_way_door_ui.py`:**
   - Mounted `ChatApprovalCard` tests for MCP and raw-shell one-way-door rows: verifies `· one-way door` badge, reason explanation line, warning copy, narrowed options (`Approve once` / `Deny` only — no session/always allow), default selection `"deny"`, and `bulk_once` disabled in a mixed batch with a reversible tool.
   - Settings → Tools & MCP → Permissions tests: `format_tool_state_label`, `_LEGEND_TEXT`, and `MCPInspector._risk_floored_notice` for tool-level one-way-door rows (including when explicit `tool_override="allow"` is stored).
4. **Verify:**
   - `Tests/UI/test_one_way_door_ui.py`, `test_module_size_ratchet.py`, `test_screen_size_ratchet.py`, `test_design_token_governance.py`, `test_app_import_weight.py -k module_count`, `ruff check`, `suppression_gate.py`.

---

## Task 4: Full Verification Matrix & Backlog Closeout (ACs #1–#4)

**Files:**
- Modify: `backlog/tasks/task-45712 - Add-irreversible-one-way-door-floor-to-Console-permissions-and-hooks.md`

**Steps:**
1. Run full verification matrix:
   - `Tests/MCP/test_one_way_door.py`
   - `Tests/Agents/test_one_way_door_enforcement.py`
   - `Tests/UI/test_one_way_door_ui.py`
   - Targeted existing regression suites (`Tests/MCP/test_permission_store*.py`, `Tests/MCP/test_hub_tool_catalog*.py`, `Tests/Agents/test_raw_shell_tool_provider*.py`, `Tests/Agents/test_run_hooks*.py`, `Tests/UI/test_chat_approval_card*.py`, `Tests/UI/test_mcp_permissions_mode*.py`)
   - `Tests/Performance/test_app_import_weight.py -k module_count` (must stay ≤ 687/688)
   - `Tests/Architecture/test_layer_direction.py`, `test_module_size_ratchet.py`, `test_screen_size_ratchet.py`, `Tests/lint/suppression_gate.py`, `scripts/check_backlog_task_files.py`, `scripts/check_ui_pr_gate_census.py`, `ruff check`.
2. Close `backlog/tasks/task-45712*.md` (`status: Done`, ACs `#1`–`#4` checked, link `ADR-416`, spec, plan, and exact verification counts).
