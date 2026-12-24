# ADR-422 — Console helper limits and provider turns

Renumbering-Provenance: Originally ADR-384. Renumbered to ADR-412 to avoid a collision with 384-research-studio-files.md. Renumbered from ADR-412 to ADR-415 after 412-studio-artifact-history.md landed on dev. Renumbered from ADR-415 to ADR-422 after 415-calendar-local-caldav-import.md landed on dev.

Accepted 2026-12-13 for TASK-659.2. Extends [ADR-134](134-fleet-admission-and-automatic-work-budgets.md).

Use the existing Console run budget for two settings. The nonnegative integer `agent_max_subagents` defaults to 2 launches per primary run. Zero disables launches. The positive integer `agent_max_subagent_result_chars` defaults to 4,000 characters per helper result before combined tool limits. Both are general settings under `[console]` and apply when building the next budget.

Keep launch counts independent of concurrent slots. Reusing the fleet size would permit unlimited sequential replacements and would confuse inline execution with disabling helpers. Children still have no spawn quota. Existing admission, automatic work and result limits may narrow the configured budgets.

When several background helpers finish together, each result keeps the limit recorded for that helper at launch. A single default for the whole notice could expose more text than the user selected for an earlier run.

Show the staged worst case for ordinary model turns as turns × (1 + launches). Each helper has its own token budget. Retries, wrap-up calls and later runs can add requests, so this figure cannot predict a bill or cap all requests.
