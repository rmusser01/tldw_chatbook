# TASK-659.5 — Coordinate Console model turns and steps

ADR required: yes
ADR path: backlog/decisions/406-console-turn-and-step-limits.md
Reason: Replace the warning-only policy in TASK-18600 with a coordinated save rule and a conservative runtime fallback after ADR-405 inheritance.

1. Reproduce incompatible turn and step budgets at runtime and in an 80×24 Settings save journey.
2. Share the single-tool step calculation. Apply it to the final resolved Console budget without changing the engine defaults.
3. Validate changed General and workspace pairs including inheritance and cleared overrides. Keep rejected drafts editable and show the attainable provider-turn estimate.
4. Document examples and verify targeted runtime, UI, performance, security and lint checks.
