# ADR-405 — Workspace Console run budgets

Accepted 2026-12-13 for TASK-659.3. Extends [ADR-415](415-console-helper-limits.md) and uses the named workspace boundary in [ADR-325](325-workspace-assistant-defaults.md).

Store individual overrides in the local profile under `[console.workspace_budgets."<workspace ID>"]`. Use literal IDs so renames preserve settings. Keep agent behavior in the same atomic settings write as general limits. Putting these values on the workspace record would split that transaction across SQLite and TOML and couple local spending preferences to workspace data.

Only the seven editable run limits participate. A missing or invalid entry inherits the corresponding general value. Zero retains the field's existing meaning. The global context and built-in Default workspace always use general settings. Clearing an override restores inheritance even after the general value changes.

The Settings scope selector edits a draft without activating a workspace. The preview uses the draft's effective values. Admission and execution use the chat's workspace ID. A later settings change can narrow an admitted budget but cannot raise it. Existing helper, planning and tool restrictions continue to apply.
