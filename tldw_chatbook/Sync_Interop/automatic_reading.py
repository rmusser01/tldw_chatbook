"""Independent timer approvals for the Reading List, personal collections and Prompt Library."""

from __future__ import annotations

import asyncio
from contextlib import ExitStack
from dataclasses import dataclass
import stat
from typing import TYPE_CHECKING, Literal

from ..DB.base_db import operation_owned_connection
from .sync_state_repository import automatic_profile_reads
from .personal_collection_contract import FEATURE as PERSONAL
from .prompt_contract import FEATURE as PROMPTS
from .reading_contract import FEATURE
from .reading_control import (
    ReadingAction,
    ReadingContentAction,
    ReadingUnavailable,
    _digest,
    _file_identity,
    _session,
)

if TYPE_CHECKING:
    from .reading_control import ReadingSyncControl


Product = Literal["reading", "personal_collections", "prompts"]
_LABEL = {
    "reading": "Reading List",
    "personal_collections": "personal collection",
    "prompts": "prompt",
}


@dataclass(frozen=True, repr=False)
class LibrarySchedule:
    """A preview bound to one product and its exact native selection."""

    enrollment: ReadingAction
    content: bool
    target: str | None
    grant: str | None

    @property
    def product(self) -> Product:
        if self.enrollment.feature == PROMPTS:
            return "prompts"
        if self.enrollment.feature == PERSONAL:
            return "personal_collections"
        return "reading"

    @property
    def label(self) -> str:
        return _LABEL[self.product]

    @property
    def server(self) -> str:
        return self.enrollment.server

    @property
    def active(self) -> bool:
        return self.target is not None and self.grant == self.target


def _content_stores(control: ReadingSyncControl) -> tuple:
    app = control.app
    try:
        copies = app.collections_offline_store
    except AttributeError:
        copies = None
    if copies is None or copies.repository is not app.collections_capture_repository:
        raise ReadingUnavailable("The Reading List offline store is unavailable.")
    root = copies.authority_root
    info = root.lstat()
    if not stat.S_ISDIR(info.st_mode):
        raise ReadingUnavailable("The Reading List offline store has changed.")
    try:
        notes_db = app.chachanotes_db
    except AttributeError:
        notes_db = None
    try:
        media_db = app.media_db
    except AttributeError:
        media_db = None
    return (
        copies.authority_fingerprint,
        str(root),
        info.st_dev,
        info.st_ino,
        _file_identity(notes_db),
        _file_identity(media_db),
    )


def capture(control: ReadingSyncControl) -> LibrarySchedule:
    """Read native content consent without enabling either selection."""
    parent, metadata = control._capture_profile(FEATURE, local_status=True)
    selected = parent.selected
    if not selected:
        raise ReadingUnavailable("Enable Reading List bookmarks on this device first.")
    if (
        selected.get("device") != parent.device
        or selected.get("enrollment") != parent.enrollment
        or selected.get("revision") != parent.revision
    ):
        raise ReadingUnavailable("Review Reading List enrollment for this device.")
    grant = metadata.get("automatic_reading")
    try:
        content = control.capture_content()
        if content.bookmarks != parent:
            raise ReadingUnavailable(
                "Reading List enrollment changed. Review it again."
            )
        stores = _content_stores(control) if content.selected else None
    except (OSError, ReadingUnavailable):
        # Local revocation remains possible when the home or file store is offline.
        if grant is not None:
            return LibrarySchedule(parent, False, None, grant)
        raise ReadingUnavailable(
            "Check the home connection and selected libraries before starting Reading List sync."
        ) from None
    context = control.app.server_context_provider.get_active_context()
    target = _digest(
        "automatic_reading",
        selected,
        _session(context, None),
        content.selected,
        stores,
    )
    return LibrarySchedule(parent, content.selected, target, grant)


def capture_library(control: ReadingSyncControl, product: Product) -> LibrarySchedule:
    """Check the profile and the selection in the product's own database."""
    if product == "reading":
        return capture(control)
    from .personal_collection_control import _selection_key

    prompts = product == "prompts"
    feature = PROMPTS if prompts else PERSONAL
    label = "prompts and recipes" if prompts else "personal collections"
    parent, metadata = control._capture_profile(feature, local_status=True)
    selected = parent.selected
    if not selected:
        raise ReadingUnavailable(f"Enable {label} on this device first.")
    key = f"automatic_{product}"
    grant = metadata.get(key)
    try:
        if (
            selected.get("device") != parent.device
            or selected.get("enrollment") != parent.enrollment
            or selected.get("revision") != parent.revision
            or not all(selected.get(key) for key in ("user", "dataset", "owner_epoch"))
        ):
            raise ReadingUnavailable(f"Review your {label} enrollment.")
        binding = control.home_binding(parent, selected)
        selection_key = _selection_key(selected, feature)

        def check():
            control._check(parent)

        if prompts:
            from ..Prompt_Management.prompt_sync import PromptSync

            owner = PromptSync(control.app.prompts_db, binding, selection_key, check)
            authority = "db.prompts.primary"
        else:
            from ..Library.personal_collections import PersonalCollections

            library = PersonalCollections(control.app.collections_capture_repository)
            owner = library.for_sync(binding, selection_key, check)
            authority = library.authority
        if not owner.selected():
            raise ReadingUnavailable(f"Review your {label} enrollment.")
    except (OSError, ReadingUnavailable):
        if grant is not None:
            return LibrarySchedule(parent, False, None, grant)
        raise ReadingUnavailable(
            f"Check the home connection and {label} enrollment before starting sync."
        ) from None

    context = control.app.server_context_provider.get_active_context()
    target = _digest(
        key,
        authority,
        owner.binding,
        owner.selection_key,
        _session(context, None),
    )
    return LibrarySchedule(parent, False, target, grant)


def configure(
    control: ReadingSyncControl,
    schedule: LibrarySchedule,
    *,
    product: Product = "reading",
) -> str:
    """Revalidate the Settings preview before changing only this device's grant."""
    parent = schedule.enrollment
    label = _LABEL[product]
    app = control.app
    with app.manual_sync_control_service._producer_lifetime.operation():
        changed = app.sync_state_repository.set_automatic_library(
            product=product,
            **parent.scope,
            device_id=parent.device,
            dataset_id=parent.enrollment,
            enrollment_revision=parent.revision,
            target=schedule.target if schedule.grant is None else None,
            authorize=lambda: capture_library(control, product) == schedule,
        )
    if not changed:
        raise ReadingUnavailable("Sync settings changed. Review them again.")
    if product == "prompts":
        control.last_automatic_prompts = None
    elif product == "personal_collections":
        control.last_automatic_collections = None
    else:
        control.last_automatic_reading = None
    if schedule.grant is not None:
        return f"Automatic {label} sync stopped. Manual sync is still available."
    return (
        f"Automatic {label} sync is on. The next check will exchange your selections."
    )


def poll(control: ReadingSyncControl, *, product: Product = "reading") -> str | None:
    """Keep the worker and its database handles inside the recovery barrier."""
    prompts = product == "prompts"
    lock = control._prompt_poll_lock if prompts else control._reading_poll_lock
    if not lock.acquire(blocking=False):
        return None
    try:
        app = control.app
        with ExitStack() as stack:
            stack.enter_context(
                app.manual_sync_control_service._producer_lifetime.operation()
            )
            stack.enter_context(automatic_profile_reads(app.sync_state_repository))
            if not app.sync_state_repository.has_automatic_product(product):
                return None
            def read_repo():
                try:
                    return app.prompts_db if prompts else app.collections_capture_repository
                except AttributeError:
                    return None

            repo = read_repo()
            if repo is None:
                return None
            stack.enter_context(
                operation_owned_connection(app.workspace_registry_service.db)
            )
            if prompts:
                # PromptsDatabase owns a separate thread-local connection cache.
                from ..DB.Prompts_DB import PromptsDatabase

                if not isinstance(repo, PromptsDatabase) or repo.is_memory_db:
                    return None
                if getattr(repo._local, "conn", None) is None:
                    stack.callback(repo.close_connection)
            else:
                stack.enter_context(operation_owned_connection(repo.db))
            try:
                schedule = capture_library(control, product)
            except ReadingUnavailable:
                return None
            if not schedule.active:
                return None
            if schedule.content:
                stack.enter_context(operation_owned_connection(app.chachanotes_db))
                stack.enter_context(operation_owned_connection(app.media_db))

            def approved() -> bool:
                return (
                    app.reading_bookmark_sync is control
                    and read_repo() is repo
                    and capture_library(control, product) == schedule
                )

            from .personal_collection_control import LibraryProductAction

            parent = schedule.enrollment
            action: ReadingAction | ReadingContentAction | LibraryProductAction
            if product != "reading":
                action = LibraryProductAction(parent)
            elif schedule.content:
                # Content already exchanges its parents with bookmark review enabled.
                action = ReadingContentAction(parent, True)
            else:
                action = parent
            try:
                result = asyncio.run(control.perform(action, admit=approved))
            except Exception:
                # Network exceptions can include private URLs, filenames or credentials.
                label = {
                    "reading": "Reading List",
                    "personal_collections": "Personal collections",
                    "prompts": "Prompt Library",
                }[product]
                result = f"{label} unavailable. Will retry."
            if not approved() or schedule.target is None:
                return None
            if prompts:
                control.last_automatic_prompts = (schedule.target, result)
            elif product == "personal_collections":
                control.last_automatic_collections = (schedule.target, result)
            else:
                control.last_automatic_reading = (schedule.target, result)
            return result
    finally:
        lock.release()
