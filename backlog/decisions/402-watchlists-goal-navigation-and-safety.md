# ADR-402 · Watchlists navigation and safety

Accepted 2026-12-11 · TASK-46172 · amends ADR-042 and ADR-018

Keep Read, Sources, Activity and Briefings as the top level. Preserve section identifiers, numeric routes and existing navigation contexts. Activity groups runs, rules, the local inbox and overview. On narrow terminals the center shows the list until the user opens a story, then the story until Back. Keep stable multi-pane reading elsewhere. A single mixed queue would force reading order to change for incoming operational failures.

Local writes must name their scope. Use the committed reader query and high water boundary for mark-read, serialize undo with the accepted write and keep undo session-local. Expose ignored items and explicit arrival filters without a new persisted visit tracker. Use existing ownership, status, membership and cadence fields. Make irreversible dependencies visible. Address changes require a new identity if existing history cannot safely follow. Never imply an item status creates Library content, or stage or send content without an explicit user gesture.

Use existing local selection, notification and run records for previews and evidence. Eligibility, stored cadence and running scheduler are distinct. Keep ADR-019 execution ownership, ADR-307 membership, policy checks and backend isolation. No new scheduler, database schema, implicit transfers or cross-owner fallback. Revisit persistence or destination contracts separately if needed.
