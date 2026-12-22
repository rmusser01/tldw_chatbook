# ADR-423 — Show the main agent’s latest request tools in Console Access

Renumbering-Provenance: Originally ADR-409. Renumbered to ADR-413 to avoid a collision with 409-studio-linked-presentations.md. Renumbered from ADR-413 to ADR-416 after 413-research-studio-snapshot-sync.md landed on dev. Renumbered from ADR-416 to ADR-423 after 416-calendar-console-agent-tools.md landed on dev.

Status: Accepted for TASK-659.6

A catalog preview can include tools the main agent never sees. The first request can also become outdated when `load_tools` replaces the working set. Keep the context meter’s first-request count and extend [ADR-424](424-console-effective-access.md) with a separate read-only view.

At dispatch, report just the runtime and catalog names assembled for the main agent, after filtering, for both native and fenced calls. This describes the request Chatbook prepared. It cannot establish provider receipt or authorize execution. Ignore helper calls and isolate observer failures from dispatch.

Publish immutable names to the UI loop for the same live chat admission only. Discard them at stream teardown. Distinguish direct replies, empty requests and missing observations. Hide names when the global switch blocks model tools or its state is unavailable. Never persist names or fetch schemas for this display.

[ADR-104](104-token-budgeted-agent-tool-disclosure.md) replaced the fixed active-tool count described in TASK-659. A user-set count cannot bound schema cost. Keep token-based disclosure and explain discovery where offered. Settings continues to own limits and permissions.
