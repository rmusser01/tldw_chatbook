# ADR-406 — Coordinate Console turn and step limits

Accepted 2026-12-13 for TASK-659.5. Extends [ADR-405](405-workspace-console-run-budgets.md) and [ADR-415](415-console-helper-limits.md).

For N model turns, reserve three steps for each preceding single-tool round and one step for the final reply. The minimum is `3 × (N − 1) + 1`. The existing 199,999-step storage ceiling allows 66,667 such turns. Multiple tool calls in a round consume more steps. Other budgets can still end a run earlier.

Replace TASK-18600’s advisory warning with a save error for incompatible edits. Validate the final General pair and affected editable workspaces together after resolving inheritance. Keep the draft and name the conflicting scope. Automatically raising steps would weaken a deliberate limit. Silently saving fewer turns would lose the requested setting.

Older profiles and hand edits may still contain conflicting values. Keep the configured inputs visible and cap effective turns to what the steps support. Resolve workspace overrides first so extra workspace steps can accommodate the original General turn count. Use the effective count in the helper estimate. Leave unrelated edits available and never rewrite the file during resolution. Engine defaults and separate admission ceilings remain unchanged.
