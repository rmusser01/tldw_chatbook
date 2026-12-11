"""Current Notes runtime construction delegated by the application service owner."""

from __future__ import annotations

from . import app_service_wiring as owner


def construct_notes_sync_runtime_owner(self) -> "owner.NotesSyncRuntimeOwner":
    """Build the application-owned lasting-sync runtime (TASK-21108).

    Named ``_construct_`` rather than the house ``_build_`` prefix on
    purpose: ``Tests/Notes/test_notes_sync_cutover.py`` fences the cutover
    keywords by matching call names that END WITH
    ``build_notes_sync_runtime_owner``, and a ``_build_...`` wrapper would
    register as a second such call and defeat the fence.

    Moved out of ``__init__`` so `Notes/notes_sync_runtime` and
    `Notes/notes_sync_legacy` leave the app import closure; the body is
    the one this app has always run, including the TASK-21112 start gate.
    Construction resolves paths through checked configuration reads;
    callers preparing a screen must keep that work off the UI loop.
    ``NotesDeviceStateStore`` only records the path here; construction
    does not open or create its database.

    Returns:
        NotesSyncRuntimeOwner: The unstarted runtime owner.
    """
    from .Notes.notes_sync_legacy import (  # noqa: PLC0415
        legacy_sync_directory_configured,
    )
    from .Notes.notes_sync_runtime import (  # noqa: PLC0415
        build_notes_sync_legacy_migrator,
        build_notes_sync_runtime_owner,
    )

    # TASK-21249: THE single read point for every value the owner is
    # built from. All of them are captured HERE — inside the construct,
    # under the property's lock — and flow only into the build call
    # below; nothing is re-read at start() or at use time. That is what
    # makes "moving the property's first access" (TASK-21247 gated the
    # boot read; the Library screen reads it at its own mount) unable to
    # change WHAT the owner is built with: whenever construction fires,
    # it reads the same slots, once, atomically.
    notes_sync_state_path = owner.get_notes_sync_state_db_path()
    local_user_id = self.notes_user_id
    app_config = self.app_config
    notes_sync_watcher_interval, notes_sync_watcher_max_interval = (
        owner.get_notes_sync_watcher_intervals(app_config)
    )
    notes_sync_migrator = build_notes_sync_legacy_migrator(
        database_path=notes_sync_state_path,
        legacy_connection=lambda: self.chachanotes_db.get_connection(),
        settings=app_config,
        note_scope_id=owner.ScopeType.LOCAL_NOTE.value,
        file_notes_binding=self._notes_sync_file_notes_binding,
        private_paths=(notes_sync_state_path, owner.get_chachanotes_db_path()),
    )
    return build_notes_sync_runtime_owner(
        notes_scope_service=self._notes_sync_scope_service,
        cutover_admitted=True,
        # Read live here (the restart-cutover fence pins this shape):
        # the sole-process flag is read once, at construction, under the
        # property's lock -- part of the same single read point above.
        profile_process_is_sole=self._instance_lock_status.acquired,
        database_path=notes_sync_state_path,
        migrate_legacy=notes_sync_migrator,
        file_notes_binding=self._notes_sync_file_notes_binding,
        local_user_id=local_user_id,
        recovery_capacity_bytes=owner.get_notes_sync_recovery_capacity_bytes(
            app_config
        ),
        # TASK-21112 boot gate: start only on actual configuration — the
        # legacy [notes] sync-directory key (one-time migration path) or
        # a configured root in the state DB already on disk. The
        # read-only roots probe never opens or creates the database for
        # write; a zero-profile boot therefore creates no notes-sync
        # state at all, and — TASK-21240 — neither does the EMPTY store
        # an abandoned first-time setup leaves behind re-arm this gate.
        # First-time setup (review_setup) force-starts the runtime on
        # demand. On Python 3.12 Path.exists() RAISES PermissionError
        # (pathlib no longer swallows EACCES); on a sandboxed profile
        # that deliberately rides the gate's fail-open path — one full
        # start attempt, which is the safe direction and is memoized.
        start_evidence=(
            lambda settings=app_config, state_path=notes_sync_state_path: (
                legacy_sync_directory_configured(settings)
                or owner._notes_sync_state_db_has_configured_roots(state_path)
            )
        ),
        watcher_interval_seconds=notes_sync_watcher_interval,
        watcher_max_interval_seconds=notes_sync_watcher_max_interval,
    )
