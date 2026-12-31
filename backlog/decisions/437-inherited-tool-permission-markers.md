# ADR-437 Inherited tool permission markers

Accepted 2026-12-31 for TASK-71838. Extends ADR-325 and ADR-167.

## Context

An explicit Allow carries the approved tool definition hash. A workspace can inherit that Allow. Writing a change marker into the workspace instead leaves no state for strict validation and breaks every subsequent profile binding.

## Decision

Record a definition change on the grant that supplied the verdict. A stale observation cannot recreate a removed grant. Keep strict inspection read-only and keep schema 1.

During Tool Pack setup, inspect the original permission document under the existing write fence. Only repair the old writer's state-less true markers in named local profiles, including entries with exact-input rules. Preserve those rules. Mark an inherited explicit Allow for review. Keep any more restrictive policy in force and require review if an Allow now comes from a broader default. Never infer a new Allow from a marker. Skip unrelated damage, lifecycle-managed entries and stores awaiting recovery review. Publish once through the existing atomic writer only when the complete result passes strict validation.

## Consequences

All profiles sharing a changed grant require review until the user approves the definition again. A permission marker carries no Persona identity. Existing workspace backfill and explicit opt-out rules continue to govern assignments. Relaxing validation would hide damaged entries. Resetting profiles would discard denials and user approvals.
