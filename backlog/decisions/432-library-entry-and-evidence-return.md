# ADR-432. Library entry and evidence return

**Status** Accepted 2026-12-11 for TASK-46128 and TASK-46129. Drafted as ADR-376, renumbered on 2026-12-22 because that number belongs to the Writing destination.

## Decision

Keep specialist owners, direct route names, pane preferences and editor guards. Offer a task-oriented entry as an optional view over existing actions and recent items. Keep the existing default during validation. Scope Find to actual supported sources. RAG Answer and staging are explicit actions. Preserve the existing Library keyboard grammar, including evidence selection.

A successful evidence open may offer one transient return to the initiating search in the same Library instance. Reuse its existing state. Carry only the minimum identity and presentation information necessary to validate and restore the view. Invalidate on unrelated navigation or authority change. A dialog that covers the screen is not navigation and keeps the return. Re-enter via normal guards. Never resubmit a query, regenerate an answer or transfer across owners to reconstruct a view.

## Alternatives and consequences

A durable global back stack would retain sensitive queries across sessions and complicate focus and authority changes. Replacing existing routes would break learned paths. Universal search and a second document pane require separate entitlement and usability work. This design keeps existing stores, type-specific actions and source gates. Restoration is best effort if results change.

Related decisions include ADR-212, ADR-299 and ADR-371.
