# ADR-373: Preserve Personal Context purge proof across storage upgrades

Status: Proposed for the current-dev integration
Date: 2026-12-04
Task: TASK-33000.45

## Decision

Use one new canonical schema version above the two incoming versions. Verify
the exact source schema, not just its version number, before migration. Carry
forward both the purge fence and named-account key custody. The named account
in profile metadata is a lookup hint; purge must authenticate the owning key
and its deletion target separately. Missing proof or an unsupported protector
cannot authorize deletion or an acknowledgment.

Keep the installation purge registry authoritative during restore and
rollback. Until the recovery owner can preserve and validate that proof in
both directions under the installation lock, refuse a replacement that would
overwrite a journaled fence. Ordinary installations with verified absence of
purge proof can still restore.

Production startup can provision before ordinary Personal Context admission
when there is no prior purge lifecycle, receipt directory, or SQLite sidecar,
and each participating database is absent or recognizable as pre-purge.
Accept the released v8 and native-custody dev v9 canonical catalogs only when
they contain no destroyed or advanced-generation profile, and the current
dev v9 Sync layout with no purge controls. Never initialize missing proof
for an installation with a prior lifecycle lock or a purge-aware database.

## Context

The released v8 lineage split. Both branches assigned v9 to different
catalogs, and the purge branch added authenticated custody in v10. Current dev
also restores the runtime Sync database, which the purge branch uses as the
installation registry. An older restored copy must not silently re-admit a
writer or make a completed purge look unstarted.

## Alternatives considered

- Reuse v9 or v10 for both catalogs: the marker cannot establish which
  ownership rules were applied.
- Treat the archive's registry as current proof: older or foreign backups
  cannot establish this installation's current deletion state.

## Consequences

Migration and restore must fail closed on ambiguous custody or incompatible
proof. Existing ADR-102, ADR-126, and ADR-190 continue to govern authority,
restoration, and receipt custody respectively.
