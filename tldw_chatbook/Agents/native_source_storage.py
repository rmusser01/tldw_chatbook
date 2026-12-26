"""Original storage selection for one Console submit and its native agent tree."""

from __future__ import annotations

import inspect
from contextlib import ExitStack, contextmanager
from pathlib import Path

from tldw_chatbook.app_services import (
    read_mcp_service,
    read_workspace_registry,
)
from .activation import (
    OriginalSourceChanged,
    _sources,
    captured_sources,
    execution,
)
from tldw_chatbook.DB.base_db import _OPERATION_OWNERS, operation_owned_connection
from tldw_chatbook.Utils.filesystem_identity import capture_directory_chain


@contextmanager
def _retained_source_stack(tree, databases):
    """Retain the original tree until native scopes and handles return.

    A database whose operation this thread already owns (an outer
    ``operation_owned_connection``, per thread like the handles) is not checked
    here: a handle opened inside belongs to that owner, which closes it when it
    ends. That covers a nested activation, including one inside ``asyncio.run``
    on a fleet child's thread.
    """
    owned = getattr(_OPERATION_OWNERS, "ids", ())
    locals_and_handles = []
    for database in dict.fromkeys(db for db in databases if db is not None):
        if id(database) in owned or getattr(database, "is_memory_db", False):
            continue
        namespace = vars(database)
        local = namespace.get("_local") or namespace.get("_thread_local")
        if local is not None:
            locals_and_handles.append((local, getattr(local, "conn", None)))
    cleanup = [False]
    body_error = None
    with tree.retain_source_scope(_cleanup_state=cleanup):
        try:
            with ExitStack() as stack:
                try:
                    yield stack
                except BaseException as error:
                    body_error = error
                    raise
        except BaseException as error:
            if error is body_error and all(
                getattr(local, "conn", None) is original
                for local, original in locals_and_handles
            ):
                cleanup[0] = True
            raise
        else:
            if not all(
                getattr(local, "conn", None) is original
                for local, original in locals_and_handles
            ):
                raise RuntimeError("original source database handle did not return")
            cleanup[0] = True


def _config_state(config):
    """A cheap key that moves with every save, reload and config path change.

    A forced reload installs a config without a new generation, so the install
    count is part of the key.
    """
    return config.current_config_identity(), config._CONFIG_CACHE_INSTALLS


def _config_storage(config):
    """Where the config readers get keeps the profile's data and agent output.

    The loader waits for a write to finish, and serves its fallback when the
    file cannot be loaded.
    """
    setting = config.profile_paths.setting
    try:
        values = config.load_cli_config_and_ensure_existence()
        return (
            config._storage_selection(values),
            setting(values, "tools", "file_sandbox_root"),
            setting(values, "skills", "script_scratch_root"),
        )
    except (ValueError, OSError):
        return object()  # Unreadable: equal to nothing, so a change counts as a move.


class _AgentSources:
    def __init__(self, controller, runtime, bridge, session, configuration):
        from tldw_chatbook import config

        self.controller, self.runtime, self.bridge = controller, runtime, bridge
        self.app, self.store, self.session = controller.app, controller.store, session
        self.configuration = configuration
        self.config_state = _config_state(config)
        self.config_storage = _config_storage(config)
        self.persistence = self.store.persistence
        self.registry = read_workspace_registry(self.app)
        self.databases = (
            bridge._db,
            getattr(self.persistence, "db", None),
            getattr(self.registry, "db", None),
        )
        self.database_paths = tuple(
            getattr(db, "db_path", None) for db in self.databases
        )
        self.mcp = read_mcp_service(self.app)
        if self.mcp is not None and getattr(self.mcp, "_permission_store", None) is None:
            from tldw_chatbook.MCP.console_snapshot import unbound_console_sources

            if unbound_console_sources(self.mcp):
                # TASK-41900: an unbound store is no MCP source (TASK-40714)
                # and no binding can prove its permission store. The turn's
                # kill-switch and tool-state readers still create that store
                # lazily, so select it before the turn pins it below.
                self.mcp.permission_store  # noqa: B018 - the property selects it
        self.permission = getattr(self.mcp, "_permission_store", None)
        self.permission_path = getattr(self.permission, "path", None)
        self.prospective_mcp_store = self.prospective_mcp_identity = None
        self.prospective_permission_path = None
        self.native_permission_publication = None
        if self.mcp is not None and self.permission is None:
            from tldw_chatbook.MCP.console_snapshot import _source_identity
            from tldw_chatbook.MCP.local_store import LocalMCPStore
            from tldw_chatbook.MCP.unified_control_plane_service import (
                UnifiedMCPControlPlaneService,
            )

            local = getattr(self.mcp, "local_service", None)
            store = getattr(local, "store", None)
            if (
                type(self.mcp) is UnifiedMCPControlPlaneService
                and type(store) is LocalMCPStore
            ):
                self.prospective_mcp_store = store
                self.prospective_mcp_identity = _source_identity(store)
                self.prospective_permission_path = Path(
                    getattr(store, "_recovery_original_path", store.path)
                ).with_name("mcp_permissions.json")
        self.scratch_manager = controller._scratch_spaces
        self.scratch = configuration.scratch_space
        self.workspace_id = session.workspace_id
        self.incarnation = session.incarnation_id
        self.sources = tuple(
            dict.fromkeys((*captured_sources(None), *_sources(bridge)))
        )
        workspace_path = self.database_paths[2]
        if workspace_path is not None and not self.databases[2].is_memory_db:
            from tldw_chatbook.Backup_Recovery.profile_paths import lexical_path

            self.sources = tuple(
                dict.fromkeys(
                    (
                        *self.sources,
                        ("db.workspaces", lexical_path(workspace_path)),
                    )
                )
            )
        self.root = self.root_identity = None
        self.writer = self.writer_state = self.bound = None

    def _check_original_sources(self):
        from tldw_chatbook import config

        self._check_original_bindings()
        # A save that leaves storage where it is changes later turns only: this
        # turn keeps the settings it captured (TASK-49480). Refusing it here
        # held the turn's claim until restart, and every later send with it.
        state = _config_state(config)
        if state == self.config_state:
            return
        if (
            state[0][1] != self.config_state[0][1]
            or _config_storage(config) != self.config_storage
        ):
            raise OriginalSourceChanged("original agent storage source changed")
        self.config_state = state

    def _check_original_bindings(self):
        tree = getattr(self, "ordinary_tree", None)
        tree_retained = tree is not None and tree.has_admitted_members()
        prepared = getattr(self, "workflow_preparation", None)
        retained = tree_retained or (
            prepared is not None
            and prepared.source is self
            and prepared in self.runtime._workflow_preparations
            and prepared._source_scope is not None
        )
        # An ordinary tree with admitted members passes this check after its
        # session closed, so its members can return and release the claim
        # (TASK-41311); a replaced session never matches. This check does not
        # gate effects after the close: each effect's own check does
        # (``OrdinaryTurn.check`` refuses a closed session).
        session = self.store._sessions.get(
            self.session.id, self.session if tree_retained else None
        )
        if (
            self.controller._hooks_v2_runtime is not self.runtime
            or self.controller._agent_bridge is not self.bridge
            or self.runtime._agent_bridge is not self.bridge
            or self.runtime._chat_controller is not self.controller
            or self.runtime._chat_store is not self.store
            or self.controller.app is not self.app
            or self.controller.store is not self.store
            or session is not self.session
            or self.session.incarnation_id != self.incarnation
            or self.session.workspace_id != self.workspace_id
            or (self.controller._disposed or self.runtime._disposed)
            and not retained
            or self.store.persistence is not self.persistence
            or self.bridge._db is not self.databases[0]
            or self.persistence.db is not self.databases[1]
            or read_workspace_registry(self.app)
            is not self.registry
            or getattr(self.registry, "db", None) is not self.databases[2]
            or tuple(getattr(db, "db_path", None) for db in self.databases)
            != self.database_paths
            or read_mcp_service(self.app) is not self.mcp
            or getattr(self.mcp, "_permission_store", None) is not self.permission
            or getattr(self.permission, "path", None) != self.permission_path
            or self.controller._scratch_spaces is not self.scratch_manager
        ):
            raise OriginalSourceChanged("original agent storage source changed")

    def check_memory(self):
        self._check_original_sources()
        if self.writer is not None:
            self._check_writer(self.writer)

    def _allowed_roots(self):
        from tldw_chatbook.Tools.workspace_file_roots import (
            allowed_file_roots,
            run_workspace,
        )

        authority = self.configuration.project_authority
        bindings = authority.options if authority is not None else ()
        workspace_id = (
            authority.workspace_id
            if authority is not None
            else self.configuration.provider_selection.workspace_context.active_workspace_id
        )
        with run_workspace(
            workspace_id,
            read_binding_ids=tuple(b.binding_id for b in bindings),
            write_binding_ids=tuple(b.binding_id for b in bindings if b.allow_write),
            binding_authority=bindings,
        ):
            return allowed_file_roots(
                write=True,
                sandbox_root=self.scratch.root,
                _selection=(self.registry, workspace_id),
            )

    def prepare(self):
        from .scratch_admission import native_prepared_scratch

        self.check_memory()
        if self.scratch is None:
            raise OriginalSourceChanged("original agent scratch source unavailable")
        with self.activate(), self.scratch_manager.lease(self.scratch):
            roots = self._allowed_roots()
            self.root = roots[1] if len(roots) > 1 else roots[0]
            self.root_identity = capture_directory_chain(self.root)
            extra = []
            if self.root != self.scratch.root or not native_prepared_scratch(
                self.scratch_manager, self.scratch, self.session.id
            ):
                extra.append(("agents.history", self.root))
            if self.permission_path is not None:
                extra.append(("mcp.permissions", Path(self.permission_path)))
            elif self.prospective_permission_path is not None:
                extra.append(("mcp.permissions", self.prospective_permission_path))
            self.sources = tuple(dict.fromkeys((*self.sources, *extra)))
        self.check_memory()

    @contextmanager
    def activate(self):
        self.check_memory()
        tree = getattr(self, "ordinary_tree", None)
        scope = (
            original_retained_source_stack(tree, self.databases)
            if tree is not None and self.root_identity is not None
            else ExitStack()
        )
        with scope as stack:
            from .execution_capacity import bind_ordinary_tree

            stack.enter_context(bind_ordinary_tree(tree))
            stack.enter_context(execution(sources=self.sources))
            for db in dict.fromkeys(db for db in self.databases if db is not None):
                stack.enter_context(operation_owned_connection(db))
            if self.root_identity is not None:
                if tree is None:
                    stack.enter_context(self.scratch_manager.lease(self.scratch))
                if (
                    self.root == self.scratch.root
                    and ("agents.history", self.root) not in self.sources
                ):
                    from .scratch_admission import check_prepared_scratch

                    if tree is not None and (
                        tree.source is not self
                        or tree.configuration.scratch_space is not self.scratch
                    ):
                        raise RuntimeError("original agent scratch source changed")
                    check_prepared_scratch(
                        self.scratch_manager, self.scratch, self.session.id
                    )
                self.check_storage()
            self.check_memory()
            yield

    def bind_writer(self, writer):
        from tldw_chatbook.Agents.run_log import RunLogWriter

        if self.writer is not None:
            raise RuntimeError("original agent writer already selected")
        self.writer = writer
        self.writer_state = (
            RunLogWriter,
            writer._dir_name,
            writer._access_scope,
            writer._on_bound,
        )
        writer._console_storage_source = self
        self.writer_root(writer)

    def check_storage(self):
        if (
            capture_directory_chain(self.root) != self.root_identity
            or self.root not in self._allowed_roots()
        ):
            raise OriginalSourceChanged("original agent log root changed")
        if (
            self.bound is not None
            and capture_directory_chain(self.bound[1]) != self.bound[2]
        ):
            raise OriginalSourceChanged("original agent log binding changed")

    def _check_writer(self, writer):
        writer_class, directory, scope, on_bound = self.writer_state
        if (
            writer is not self.writer
            or inspect.getattr_static(writer, "_console_storage_source", None)
            is not self
            or type(writer) is not writer_class
            or writer._explicit_root != self.root
            or writer._dir_name != directory
            or writer._access_scope is not scope
            or writer._on_bound is not on_bound
            or writer.log_dir != (self.bound[1] if self.bound is not None else None)
        ):
            raise OriginalSourceChanged("original agent log writer changed")

    def writer_root(self, writer):
        self._check_original_sources()
        self._check_writer(writer)
        return self.root

    def writer_bound(self, writer, run_id, root, directory):
        self.writer_root(writer)
        expected = (
            self.root
            / (
                self.writer_state[1]
                if self.writer_state[1].startswith(".")
                else "." + self.writer_state[1]
            )
            / run_id
        )
        if self.bound is not None or root != self.root or directory != expected:
            raise OriginalSourceChanged("original agent log binding changed")
        identity = capture_directory_chain(directory)
        if identity.canonical_root != directory:
            raise OriginalSourceChanged("original agent log binding changed")
        self.bound = (run_id, directory, identity)


NativeAgentSources = _AgentSources
STORAGE_SOURCE_CLASS = _AgentSources


def console_writer_source(writer: object) -> _AgentSources | None:
    """Recognize only a writer bound by the original Console submit source."""
    source = inspect.getattr_static(writer, "_console_storage_source", None)
    if source is None:
        return None
    if type(source) is not _AgentSources or source.writer is not writer:
        raise OriginalSourceChanged("original agent writer source changed")
    source.writer_root(writer)
    return source


def original_retained_source_stack(tree, databases):
    """Retain the actual originating tree through native storage scope return."""
    from .ordinary_tree import require_original_ordinary_turn

    require_original_ordinary_turn(tree)
    return _retained_source_stack(tree, databases)
