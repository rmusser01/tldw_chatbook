# Console helper limits — TASK-659.2

ADR required: yes
ADR path: backlog/decisions/415-console-helper-limits.md
Reason: The Console exposes existing runtime limits as saved settings.

1. Exercise helper defaults, invalid settings, zero launches and budget narrowing. Wire the settings through config and the Console budget resolver.
2. Exercise editing, reverting and saving in Settings. Extend the existing fields and use the staged values for a live estimate.
3. Check the next run, fleet restrictions, keyboard layout, documentation and static analysis.
