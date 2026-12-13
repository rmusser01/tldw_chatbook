"""Settings enrollment for manual sync of native personal libraries."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import stat
from threading import Lock
from typing import TYPE_CHECKING

from .reading_contract import FEATURE, ROUTE, check_scope, portable_id
from .reading_exchange import ReadingTransport, exchange

if TYPE_CHECKING:
    from .automatic_reading import LibrarySchedule
    from .automatic_research import ResearchSchedule


class ReadingUnavailable(RuntimeError):
    """Safe, content-free message for the Settings surface."""


def _digest(*parts):
    return sha256(
        json.dumps(parts, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def _profile_dict(value):
    return (
        value
        if isinstance(value, dict)
        else value.model_dump(mode="json", exclude_unset=True)
    )


def _check_capability(profile, feature=FEATURE):
    caps = profile.get("capabilities") or {}
    encryption = caps.get("encryption") or {}
    if (
        (caps.get("compatibility_flags") or {}).get(feature) is not True
        or encryption.get("ready") is not True
        or encryption.get("policy") != "server_trusted_v1"
    ):
        raise ReadingUnavailable(
            "This home does not support the selected feature with server-trusted sync."
        )


async def remote_target(
    client, *, device_id, allow_bootstrap=False, check=lambda: None, feature=FEATURE
):
    """Resolve a registered Chatbook and its authenticated default personal dataset."""
    from ..tldw_api.sync_schemas import SyncV2ProfileBootstrapRequest

    check()
    profile = _profile_dict(await client.get_sync_v2_profile(device_id=device_id))
    check()
    _check_capability(profile, feature)
    user = profile.get("user_id")
    if not isinstance(user, str) or not user.strip():
        raise ReadingUnavailable("The home could not identify the signed-in account.")
    device = profile.get("device") or {}
    if (
        device.get("device_id") != device_id
        or device.get("registered") is not True
        or device.get("client_type") != "chatbook"
    ):
        raise ReadingUnavailable(
            "The home could not verify this enrolled Chatbook device."
        )
    if (
        allow_bootstrap
        and profile.get("profile_bootstrapped") is False
        and not profile.get("dataset")
        and not profile.get("active_dataset_id")
    ):
        request = SyncV2ProfileBootstrapRequest(
            device_id=device_id, requested_domains=[], client_instance={feature: True}
        )
        profile = _profile_dict(await client.bootstrap_sync_v2_profile(request))
        check()
        _check_capability(profile, feature)
    dataset = profile.get("dataset") or {}
    identity = dataset.get("dataset_id")
    device = profile.get("device") or {}
    if (
        profile.get("user_id") != user
        or profile.get("profile_bootstrapped") is not True
        or not isinstance(identity, str)
        or not identity.strip()
        or identity != profile.get("active_dataset_id")
        or dataset.get("scope") != "personal"
        or dataset.get("default_personal") is not True
        or dataset.get("client_family") != "chatbook"
        or dataset.get("encryption_policy") != "server_trusted_v1"
        or device.get("device_id") != device_id
        or device.get("registered") is not True
        or device.get("client_type") != "chatbook"
    ):
        raise ReadingUnavailable(
            "The personal dataset or its registered device has changed."
        )
    return user, identity


async def remote_selection(
    transport, identity, *, enable=False, owner_epoch=None, route=ROUTE
):
    """Return the Collections store incarnation and this device's product selection."""
    if enable:
        identity = {**identity, "owner_epoch": portable_id(owner_epoch)}
        reply = await transport.request("POST", route + "/enable", json=identity)
    else:
        reply = await transport.request("GET", route + "/readiness", params=identity)
    check_scope(reply, identity)
    selected = reply.get("selected")
    if type(selected) is not bool or (enable and not selected):
        raise ValueError("Invalid sync selection")
    return portable_id(reply.get("owner_epoch")), selected


@contextmanager
def reading_run_lock(database: Path, *, prompts: bool = False, owner_id: str | None = None):
    """Serialize exchange across processes. The OS releases the lock after a crash."""
    import portalocker
    from ..Backup_Recovery.profile_paths import PRODUCT_SYNC_LOCK_SUFFIXES
    from ..Utils.private_paths import open_private_lock_stream

    owner = owner_id or ("db.prompts.primary" if prompts else "db.library_collections")
    path = database.with_name(f"{database.name}.{PRODUCT_SYNC_LOCK_SUFFIXES[owner]}")
    with open_private_lock_stream(path) as file:
        try:
            portalocker.lock(file, portalocker.LOCK_EX | portalocker.LOCK_NB)
        except portalocker.exceptions.LockException:
            raise ReadingUnavailable(
                "Another sync is using this library."
            ) from None
        try:
            yield
        finally:
            portalocker.unlock(file)


def _file_identity(store):
    if store is None or store.is_memory_db:
        raise ReadingUnavailable("Sync requires an on-disk library and enrollment.")
    path = Path(store.db_path)
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ReadingUnavailable("The local database has changed.")
    return [str(path), info.st_dev, info.st_ino]


def _session(context, revision):
    return _digest(
        revision,
        context.active_server_id,
        context.base_url,
        context.target.authority_scope_id,
        context.auth_method,
        context.auth_token,
    )


@dataclass(frozen=True, repr=False)
class ReadingAction:
    server: str
    principal: str
    workspace: str | None
    enrollment: str
    revision: str
    device: str
    source: str
    session: str
    selected: dict | None
    feature: str = FEATURE

    @property
    def scope(self):
        return dict(
            server_profile_id=self.server,
            authenticated_principal_id=self.principal,
            workspace_scope=self.workspace,
        )


@dataclass(frozen=True, repr=False)
class ReadingContentAction:
    """Consent for the specific content selection observed before a dialog opens."""

    bookmarks: ReadingAction
    selected: bool
    review: bool = False

    @property
    def server(self) -> str:
        return self.bookmarks.server


class ReadingSyncControl:
    """Capture a single Settings action, then recheck it at every network and owner boundary."""

    def __init__(self, app):
        self.app = app
        self._reading_poll_lock = Lock()
        self.last_automatic_reading: tuple[str, str] | None = None
        self.last_automatic_collections: tuple[str, str] | None = None
        self._prompt_poll_lock = Lock()
        self.last_automatic_prompts: tuple[str, str] | None = None
        self._research_poll_lock = Lock()
        self.last_automatic_research: tuple[str, str] | None = None

    def capture_automatic_reading(self) -> LibrarySchedule:
        """Preview the precise Reading List selection for this device."""
        from .automatic_reading import capture

        return capture(self)

    def configure_automatic_reading(self, schedule: LibrarySchedule) -> str:
        """Apply a confirmed start or stop without exchanging records."""
        from .automatic_reading import configure

        return configure(self, schedule)

    async def poll_automatic_reading(self) -> str | None:
        """Exchange the approved Reading List off the application loop."""
        from .automatic_reading import poll

        return await asyncio.to_thread(poll, self)

    def capture_automatic_collections(self) -> LibrarySchedule:
        """Preview the separate editable personal collections approval."""
        from .automatic_reading import capture_library

        return capture_library(self, "personal_collections")

    def configure_automatic_collections(self, schedule: LibrarySchedule) -> str:
        """Confirm recurring personal collection sync on this installation."""
        from .automatic_reading import configure

        return configure(self, schedule, product="personal_collections")

    async def poll_automatic_collections(self) -> str | None:
        """Exchange editable collections independently of the Reading List."""
        from .automatic_reading import poll

        return await asyncio.to_thread(poll, self, product="personal_collections")

    def capture_automatic_prompts(self) -> LibrarySchedule:
        """Preview recurring transfers of saved prompts and recipes."""
        from .automatic_reading import capture_library

        return capture_library(self, "prompts")

    def configure_automatic_prompts(self, schedule: LibrarySchedule) -> str:
        """Start or stop recurring sync for this Prompt Library."""
        from .automatic_reading import configure

        return configure(self, schedule, product="prompts")

    async def poll_automatic_prompts(self) -> str | None:
        """Check the enrolled Prompt Library without blocking the UI."""
        from .automatic_reading import poll

        return await asyncio.to_thread(poll, self, product="prompts")

    def capture_automatic_research(self) -> ResearchSchedule:
        """Describe the current owned workspace selection for Settings."""
        from .automatic_research import capture

        return capture(self)

    def configure_automatic_research(self, schedule: ResearchSchedule) -> str:
        """Start or stop the confirmed schedule without exchanging content."""
        from .automatic_research import configure

        return configure(self, schedule)

    async def poll_automatic_research(self) -> str | None:
        """Check for local and home edits without blocking the application."""
        from .automatic_research import poll

        return await asyncio.to_thread(poll, self)

    def _product_store(self, feature):
        from .personal_collection_contract import FEATURE as collections_feature
        from .prompt_contract import FEATURE as prompts_feature
        from .workspace_contract import FEATURE as workspace_feature

        from .research_studio_contract import FEATURE as studio_feature
        from .research_studio_files import FEATURE as studio_files_feature
        from .research_chat_contract import DETAILS_FEATURE, FEATURE as research_chat_feature
        from .research_quick_note_contract import FEATURE as quick_notes_feature
        from .research_source_contract import FEATURE as sources_feature

        if feature in (
            workspace_feature,
            sources_feature,
            quick_notes_feature,
            research_chat_feature,
            DETAILS_FEATURE,
            studio_feature,
            studio_files_feature,
        ):
            db = getattr(self.app.workspace_registry_service, "db", None)
            if db is None:
                raise ReadingUnavailable("The local workspace library is unavailable.")
            return "db.workspaces", "db.workspaces", db
        if feature == prompts_feature:
            try:
                db = self.app.prompts_db
            except AttributeError:
                db = None
            if db is None:
                raise ReadingUnavailable("The local Prompt Library is unavailable.")
            return "db.prompts.primary", "db.prompts.primary", db
        if feature not in (FEATURE, collections_feature):
            raise ReadingUnavailable("This sync feature is unavailable.")
        try:
            repo = self.app.collections_capture_repository
        except AttributeError:
            repo = None
        if repo is None:
            raise ReadingUnavailable("The local Collections library is unavailable.")
        return "db.library_collections", repo.authority_key, repo.db

    def capture(self, *, feature: str = FEATURE):
        return self._capture_profile(feature)[0]

    def _capture_profile(
        self, feature: str, *, local_status: bool = False
    ) -> tuple[ReadingAction, dict]:
        from ..Backup_Recovery.activation import replacement_data_identity
        from ..runtime_policy.server_event_scope import (
            event_principal_id_from_active_context,
        )
        from ..Workspaces.registry_service import DEFAULT_WORKSPACE_ID

        app = self.app
        runtime, revision = app.runtime_policy.snapshot()
        if runtime.active_source != "server" or not runtime.active_server_id:
            raise ReadingUnavailable("Activate your home server in Settings first.")
        context = app.server_context_provider.get_active_context()
        principal = event_principal_id_from_active_context(context)
        if (
            not principal
            or context.active_server_id != runtime.active_server_id
            or (not local_status and runtime.server_reachability == "unreachable")
            or runtime.server_auth_state in {"auth_required", "session_invalid"}
        ):
            raise ReadingUnavailable("Sync needs an authenticated home server.")
        workspace = app.workspace_registry_service.get_active_workspace()
        workspace = workspace.workspace_id if workspace is not None else None
        if workspace not in (None, DEFAULT_WORKSPACE_ID):
            raise ReadingUnavailable(
                "Switch to the Default workspace to sync this personal library."
            )
        state = app.sync_state_repository
        if not state.is_durable:
            raise ReadingUnavailable("Sync needs an on-disk enrollment.")
        profile = (
            state.get_sync_v2_profile_state(
                server_profile_id=context.active_server_id,
                authenticated_principal_id=principal,
                workspace_scope=workspace,
            )
            or {}
        )
        metadata = profile.get("dry_run_metadata") or {}
        if (
            profile.get("profile_mode") != "local_first_sync"
            or metadata.get("enrollment_only") is not True
            or metadata.get("encryption_policy") != "server_trusted_v1"
            or not profile.get("device_id")
            or not profile.get("dataset_id")
            or not profile.get("updated_at")
        ):
            raise ReadingUnavailable(
                "Set up personal Manual Sync for this server in Switch Source / Server."
            )
        _, authority, db = self._product_store(feature)
        source = _digest(
            context.active_server_id,
            context.base_url,
            context.target.authority_scope_id,
            principal,
            workspace,
            authority,
            _file_identity(db),
            _file_identity(state),
            replacement_data_identity(),
        )
        session = _session(context, revision)
        selection = metadata.get(feature)
        if selection is not None and (
            not isinstance(selection, dict) or selection.get("source") != source
        ):
            raise ReadingUnavailable(
                "The library or stored consent has changed. Review the personal enrollment."
            )
        return ReadingAction(
            context.active_server_id,
            principal,
            workspace,
            profile["dataset_id"],
            profile["updated_at"],
            profile["device_id"],
            source,
            session,
            selection,
            feature,
        ), metadata

    def _check(self, action):
        if self.capture(feature=action.feature) != action:
            raise ReadingUnavailable(
                "The active library, enrollment, or account changed. Review Settings again."
            )

    def _bookmark_owner(self, action, selection, check):
        from ..Library.reading_bookmark_owner import ReadingBookmarkOwner

        binding = self.home_binding(action, selection)
        return ReadingBookmarkOwner(
            self.app.collections_capture_repository, binding, check
        )

    def home_binding(self, action, selection):
        """Identify this product owner's authenticated home across installations."""
        context = self.app.server_context_provider.get_active_context()
        return _digest(
            action.server,
            context.base_url,
            context.target.authority_scope_id,
            action.principal,
            selection["user"],
            selection["dataset"],
            selection["owner_epoch"],
        )

    def _content_owner(self, action, bookmarks):
        from ..Library.reading_content_owner import ReadingContentOwner
        from ..Library.reading_content_targets import NativeReadingTargets

        app = self.app
        selection = action.selected
        try:
            notes_db = app.chachanotes_db
        except AttributeError:
            notes_db = None
        try:
            media_db = app.media_db
        except AttributeError:
            media_db = None
        targets = NativeReadingTargets(
            notes_db,
            media_db,
            server=action.server,
            principal=action.principal,
            dataset=selection["dataset"],
            note_authority=bookmarks.authority,
            media_authority=bookmarks.authority,
        )
        key = _digest(
            *(
                selection[name]
                for name in (
                    "source",
                    "user",
                    "dataset",
                    "owner_epoch",
                    "enrollment",
                    "device",
                    "revision",
                )
            )
        )
        try:
            copy_store = app.collections_offline_store
        except AttributeError:
            copy_store = None
        return ReadingContentOwner(
            bookmarks,
            key,
            targets=targets,
            copy_store=copy_store,
        )

    def capture_content(self, *, review: bool = False) -> ReadingContentAction:
        action = self.capture()
        if action.selected is None:
            raise ReadingUnavailable(
                "Enable Reading List bookmarks on this device first."
            )
        bookmarks = self._bookmark_owner(
            action, action.selected, lambda: self._check(action)
        )
        selected = self._content_owner(action, bookmarks).selected()
        if review and not selected:
            raise ReadingUnavailable(
                "Enable Reading List content and run a sync before reviewing changes."
            )
        return ReadingContentAction(action, selected, review)

    def capture_personal_collections(self, *, review: bool = False):
        from .personal_collection_contract import FEATURE as personal_feature
        return self._library_action(personal_feature, "personal collections", review)

    def capture_prompts(self, *, review: bool = False):
        from .prompt_contract import FEATURE as prompts_feature
        return self._library_action(prompts_feature, "prompts and recipes", review)

    def capture_workspaces(self, *, review: bool = False):
        from .workspace_contract import FEATURE as workspace_feature
        return self._library_action(workspace_feature, "owned workspaces", review)

    def capture_research_sources(self, *, review: bool = False):
        from .research_source_control import capture_research_sources

        return capture_research_sources(self, review=review)

    def capture_research_studio_files(self, *, review: bool = False):
        from .research_studio_control import capture_studio

        return capture_studio(self, review=review, files=True)

    def capture_research_studio(self, *, review: bool = False):
        from .research_studio_control import capture_studio

        return capture_studio(self, review=review)

    def capture_research_chat_details(self, *, review: bool = False):
        from .research_chat_control import capture_research_chat

        return capture_research_chat(self, review=review, details=True)

    def capture_research_chat(self, *, review: bool = False):
        from .research_chat_control import capture_research_chat

        return capture_research_chat(self, review=review)

    def capture_quick_notes(self, *, review: bool = False):
        from .research_quick_note_control import capture_quick_notes

        return capture_quick_notes(self, review=review)

    def _library_action(self, feature, label, review):
        from .personal_collection_control import LibraryProductAction

        action = self.capture(feature=feature)
        if review and action.selected is None:
            raise ReadingUnavailable(f"Enable {label} and sync before reviewing changes.")
        return LibraryProductAction(action, review)

    async def perform(self, action, *, decision=None, admit=None):
        from ..Backup_Recovery.activation import execution_scope
        from .reading_content_contract import FEATURE as content_feature
        from .personal_collection_control import (
            LibraryProductAction,
            perform_library_product,
        )
        from . import (
            personal_collection_contract,
            prompt_contract,
            research_chat_contract,
            research_chat_details,
            research_quick_note_contract,
            research_source_contract,
            research_studio_contract,
            research_studio_transfer,
            workspace_contract,
        )
        from ..runtime_policy.bootstrap import build_runtime_api_client

        from .research_studio_control import ResearchStudioAction

        content = action if isinstance(action, ReadingContentAction) else None
        personal = action if isinstance(action, LibraryProductAction) else None
        if content is not None:
            action = content.bookmarks
        elif personal is not None:
            action = personal.enrollment
        app = self.app
        state = app.sync_state_repository
        with ExitStack() as stack:
            stack.enter_context(
                app.manual_sync_control_service._producer_lifetime.operation()
            )
            self._check(action)
            owner_id, _, db = self._product_store(action.feature)
            for owners, store in (
                (("config", "runtime.sync_state", owner_id), db),
                (("config", "runtime.sync_state"), state),
            ):
                if not stack.enter_context(
                    execution_scope(owners, Path(store.db_path))
                ):
                    raise ReadingUnavailable(
                        "Backup recovery has paused sync for this library."
                    )
            stack.enter_context(reading_run_lock(Path(db.db_path), owner_id=owner_id))
            if admit is not None and not admit():
                raise ReadingUnavailable("Automatic sync approval changed.")
            context = app.server_context_provider.get_active_context()

            def check():
                if isinstance(personal, ResearchStudioAction):
                    personal.require_current(self)
                else:
                    self._check(action)
                actions = (
                    ("sync.v2.dry_run.server", "sync.v2.profile.bootstrap.server")
                    if action.selected is None
                    else (
                        "sync.v2.restore_manifest.observe.server",
                        "sync.v2.restore.pull.server",
                        "sync.v2.push.server",
                    )
                )
                for action_id in actions:
                    app.server_sync_service._enforce(action_id)

            if _session(context, app.runtime_policy.snapshot()[1]) != action.session:
                raise ReadingUnavailable("The signed-in account has changed.")
            check()
            client = build_runtime_api_client(
                endpoint_url=context.base_url,
                auth_method=context.auth_method,
                auth_token=context.auth_token,
            )
            try:
                transport = ReadingTransport(client)
                user, dataset = await remote_target(
                    client,
                    device_id=action.device,
                    allow_bootstrap=action.selected is None,
                    check=check,
                    feature=content_feature if content is not None else action.feature,
                )
                identity = {"device_id": action.device, "dataset_id": dataset}
                protocols = (
                    personal_collection_contract,
                    prompt_contract,
                    workspace_contract,
                    research_source_contract,
                    research_quick_note_contract,
                    research_chat_contract,
                    research_chat_details,
                    research_studio_contract,
                    research_studio_transfer,
                )
                protocol = next((item for item in protocols if item.FEATURE == action.feature), None)
                if personal is not None and protocol is None:
                    raise ReadingUnavailable("This personal library cannot use the selected exchange.")
                route = protocol.ROUTE if protocol is not None else ROUTE
                epoch, selected = await remote_selection(
                    transport, identity, route=route
                )
                check()
                selection = dict(
                    source=action.source,
                    user=user,
                    dataset=dataset,
                    owner_epoch=epoch,
                    enrollment=action.enrollment,
                    device=action.device,
                    revision=action.revision,
                )
                if personal is not None:
                    source_owner = None
                    if protocol is research_source_contract:
                        from .research_source_control import research_source_owner

                        source_owner, check = stack.enter_context(
                            research_source_owner(self, personal, selection, check)
                        )
                    elif protocol in (research_chat_contract, research_chat_details):
                        from .research_chat_control import research_chat_owner

                        source_owner, check = stack.enter_context(
                            research_chat_owner(self, personal, selection, check)
                        )
                    elif protocol in (research_studio_contract, research_studio_transfer):
                        from .research_studio_control import studio_owner

                        source_owner, check = studio_owner(
                            self, personal, selection, check
                        )
                    elif protocol is research_quick_note_contract:
                        from .research_quick_note_control import quick_note_owner

                        source_owner, check = stack.enter_context(
                            quick_note_owner(self, personal, selection, check)
                        )
                    return await perform_library_product(
                        protocol,
                        self,
                        personal,
                        transport,
                        identity,
                        selection,
                        selected,
                        check,
                        decision,
                        source_owner=source_owner,
                    )
                owner = self._bookmark_owner(action, selection, check)
                if action.selected is None:
                    if not owner.can_bind():
                        raise ReadingUnavailable(
                            "This local Reading List is already linked to a different home."
                        )
                    if not selected:
                        new_epoch, _ = await remote_selection(
                            transport, identity, enable=True, owner_epoch=epoch
                        )
                        check()
                        if new_epoch != epoch:
                            raise ReadingUnavailable(
                                "The home Reading List was replaced during enrollment."
                            )
                    owner.bind()
                    if not state.select_reading_bookmarks(
                        **action.scope,
                        dataset_id=action.enrollment,
                        device_id=action.device,
                        enrollment_revision=action.revision,
                        selection=selection,
                        authorize=check,
                    ):
                        raise ReadingUnavailable(
                            "The personal enrollment changed during confirmation."
                        )
                    return "Reading List bookmarks enabled. Choose Sync Reading List bookmarks to exchange them."
                if selection != action.selected or not selected:
                    raise ReadingUnavailable(
                        "The home Reading List or its selection changed. Sync is paused."
                    )
                if content is not None:
                    from .reading_content_control import perform_content

                    return await perform_content(
                        content,
                        owner,
                        self._content_owner(action, owner),
                        transport,
                        identity,
                        epoch,
                        check,
                        decision=decision,
                    )
                result = await exchange(
                    owner, transport, **identity, owner_epoch=epoch, check=check
                )
                counts = owner.local_only_counts()
                extras = sum(counts.values())
                return (
                    f"Sent {result.sent}, received {result.received}, held for review {result.held}. "
                    f"Chatbook counted {extras} local-only entries. "
                    f"The home counted {result.home_local_only} skipped bookmarks, searches, highlights or Note links."
                )
            finally:
                await client.close()
