"""One app-owned entry point for Buddy management from any primary destination."""

from __future__ import annotations

import asyncio
import contextlib
import time
from dataclasses import replace
from typing import Any

from tldw_chatbook.Persona_Buddy.interaction import (
    BuddyBinding,
    BuddyInteractionPreferences,
    parse_preferences,
    serialize_preferences,
)


def _review_buddy_import(library: Any, archive_path: str) -> Any:
    """Review a lexically validated path on the worker, retaining no-follow checks."""
    import stat
    from pathlib import Path

    from tldw_chatbook.Persona_Visual.importer import PersonaVisualImportError

    path = Path(archive_path)
    # This preflight supplies recovery copy only. The review below independently
    # pins/revalidates the file, so a successful stat never grants read authority.
    try:
        entry = path.lstat()
    except FileNotFoundError:
        raise ValueError(
            "Buddy pack not found. Check the filename and download location."
        ) from None
    except OSError:
        raise ValueError(
            "Could not read the Buddy pack. Check file access permissions and retry."
        ) from None
    if not stat.S_ISREG(entry.st_mode) or entry.st_nlink != 1:
        raise ValueError(
            "Choose a regular file copied to this device, not a folder or linked file."
        )
    try:
        return library.review_archive(path)
    except PersonaVisualImportError as exc:
        message = {
            "persona_visual_import_invalid": (
                "This file is not a valid native Buddy pack. Download the .tldw-persona-vpack "
                "again using GitHub's Download raw file button, then retry."
            ),
            "persona_visual_import_unsupported": (
                "This pack uses an unsupported format or renderer. Choose a native "
                ".tldw-persona-vpack compatible with this Chatbook version."
            ),
            "persona_visual_import_stale": "The pack changed during import. Finish downloading it, then retry.",
            "persona_visual_import_cancelled": "Buddy import was cancelled. Retry when ready.",
        }.get(
            exc.category,
            "Could not read the Buddy pack. Check file access permissions and retry.",
        )
        raise ValueError(message) from exc
    except Exception as exc:
        raise ValueError(
            "Could not read the Buddy pack. Check the path and file access permissions, then retry."
        ) from exc


def _buddy_publication_error(exc: Exception, *, staged: bool) -> ValueError:
    """Translate publication failures into path-free, route-specific recovery."""
    if isinstance(exc, ValueError) and str(exc) in {
        "buddy_source_changed",
        "persona_visual_authority_changed",
    }:
        if staged:
            return ValueError(
                "The Petdex source changed before installation. Start a fresh review."
            )
        return ValueError(
            "The Buddy pack changed during import. Finish downloading it, then "
            "retry Apply to start a fresh review."
        )
    subject = "The reviewed Buddy" if staged else "The Buddy pack"
    return ValueError(
        f"{subject} could not be installed. Check profile storage permissions and "
        "free space, then retry."
    )


def _settings_save_error(*, imported: bool, restored: bool) -> ValueError:
    """Describe settings recovery after optional artwork publication."""
    if imported and restored:
        return ValueError(
            "Buddy was installed. Could not save Buddy settings. Your previous "
            "settings were retained. Retry Apply in this form, or reopen Buddy "
            "management to verify the installed Buddy before importing again."
        )
    if imported:
        return ValueError(
            "Buddy was installed, but settings changed elsewhere while saving. "
            "Reopen Buddy management to verify the installed Buddy and current "
            "settings before importing again."
        )
    if restored:
        return ValueError(
            "Could not save Buddy settings. Your previous settings are retained; retry."
        )
    return ValueError(
        "Buddy settings changed elsewhere while saving. Cancel and reopen to review "
        "the current selection."
    )


class BuddyManagementCoordinator:
    """Own staged-management application and scope; never own Console execution."""

    def __init__(
        self, app: Any, *, controller: Any = None, library: Any = None
    ) -> None:
        self.app = app
        self._controller = controller
        self._library = library
        self.preferences = parse_preferences(
            app.app_config.get("buddy_interaction", {})
        )
        self._apply_lock = asyncio.Lock()
        self._opening = False
        self._modal: Any = None
        self._scope_timer: Any = None
        self._scope_reconcile_fingerprint: tuple[Any, ...] | None = None
        self._scope_configured = "buddy_interaction" in app.app_config
        self._promotion_pending = False
        self._promotion_retry_after = 0.0

    @property
    def controller(self) -> Any:
        if self._controller is None:
            self._controller = self.app.ensure_persona_buddy_controller()
        if self._controller is None:
            raise ValueError("Buddy storage is unavailable. Check the active profile.")
        return self._controller

    @property
    def library(self) -> Any:
        if self._library is None:
            from tldw_chatbook.config import get_user_data_dir
            from tldw_chatbook.Persona_Buddy.library import BuddyLibrary

            db = getattr(self.app, "chachanotes_db", None)
            if db is None:
                raise ValueError(
                    "Buddy storage is unavailable. Check the active profile."
                )
            personas = getattr(self.app, "local_character_persona_service", None)
            self._library = BuddyLibrary(
                db,
                get_user_data_dir(),
                persona_reader=(
                    personas.get_persona_profile if personas is not None else None
                ),
            )
        return self._library

    def request_open(self, *, initial_import_path: str = "") -> None:
        """Open at most one management surface through an app-owned worker."""
        if self._opening or (self._modal is not None and self._modal.is_mounted):
            return
        self._opening = True
        self.app.run_worker(
            self._open(initial_import_path=initial_import_path),
            group="buddy-management-open",
            exclusive=True,
        )

    def request_visibility(self, action: str) -> None:
        """Control the independent Buddy without a Persona selection."""
        if action == "manage":
            self.request_open()
        elif action in {"show", "close", "disable"}:
            self.app.run_worker(
                self._set_visibility(action), group="buddy-visibility", exclusive=False
            )

    async def _set_visibility(self, action: str) -> None:
        async with self._apply_lock:
            controller = self.controller
            previous = controller.current_preferences()
            if action == "show" and previous.selection is None:
                self.request_open()
                return
            changes = (
                {"enabled": True, "open": True}
                if action == "show"
                else {"open": False}
                if action == "close"
                else {"enabled": False}
            )
            revision = controller.apply_preferences_patch(**changes)
            try:
                if not await controller.persist_preferences_revision(revision):
                    raise ValueError("Could not save Buddy visibility. Retry.")
            except Exception:  # noqa: BLE001 - keep current settings on storage failure
                controller.rollback_preferences_revision(revision, previous)
                self.app.notify(
                    "Could not save Buddy visibility. Retry.", severity="error"
                )
                return
            from tldw_chatbook.Persona_Buddy.preferences import (
                serialize_persona_buddy_preferences,
            )

            self.app.app_config["persona_buddy"] = serialize_persona_buddy_preferences(
                controller.current_preferences()
            )
            self.reconcile_scope()
            pending = self.app.reconcile_persona_buddy_view()
            if asyncio.iscoroutine(pending):
                await pending

    def request_interaction(self) -> None:
        """Open the explicitly followed target without selecting a Console tab."""
        binding = self.preferences.binding
        if binding is None:
            self.request_open()
        elif binding.kind == "conversation":
            from .buddy_conversation import open_buddy_conversation

            open_buddy_conversation(self.app, binding)
        else:
            from .buddy_workspace import open_buddy_workspace

            open_buddy_workspace(self.app, binding)

    async def _open(self, *, initial_import_path: str = "") -> None:
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        from tldw_chatbook.Widgets.Persona_Widgets.buddy_management_modal import (
            BuddyManagementChoice,
            BuddyManagementModal,
        )

        try:
            controller = self.controller
            # Selection/startup publication has its own authority. Merely opening
            # this form lists installed content and never imports or seeds it.
            buddies = await asyncio.to_thread(
                run_finite_local_worker, self.library.list_buddies
            )
            personas = await asyncio.to_thread(
                run_finite_local_worker, self._persona_choices
            )
            targets = await self._target_choices()
            saved = controller.current_preferences()
            buddy_id = getattr(saved.selection, "buddy_id", None)
            selected_buddy = (
                await asyncio.to_thread(
                    run_finite_local_worker, self.library.get_buddy, buddy_id
                )
                if buddy_id
                else None
            )

            async def artwork_page(offset: int) -> tuple[tuple[str, str], ...]:
                page = await asyncio.to_thread(
                    run_finite_local_worker,
                    self.library.list_buddies,
                    limit=100,
                    offset=offset,
                )
                return tuple((record.name, record.id) for record in page)

            initial = BuddyManagementChoice(
                enabled=saved.enabled and saved.open,
                buddy_id=buddy_id,
                binding=self._binding_for_form(targets),
                animated=self.preferences.animated,
                speak_responses=self.preferences.speak_responses,
                width=saved.geometry.width,
                height=saved.geometry.height,
                import_path=initial_import_path,
            )
            revision = controller.snapshot().preferences_generation
            imports: dict[str, str] = {}

            async def commit(choice: Any) -> None:
                nonlocal revision
                try:
                    await self.apply_choice(
                        choice,
                        expected_revision=revision,
                        imports=imports,
                        staged_review=self._modal.staged_review,
                        authority_guard=lambda: (
                            authority()
                            and controller.snapshot().preferences_generation == revision
                        ),
                    )
                except ValueError as exc:
                    if getattr(exc, "buddy_retry_revision", None) is not None:
                        revision = exc.buddy_retry_revision
                    raise
                self.app.notify("Buddy settings applied.")
                try:
                    pending = self.app.reconcile_persona_buddy_view()
                    if asyncio.iscoroutine(pending):
                        await pending
                except Exception:  # noqa: BLE001 - settings already saved
                    self.app.notify(
                        "Buddy settings saved, but the view could not refresh. Try Show Buddy again.",
                        severity="warning",
                    )

            self._modal = BuddyManagementModal(
                buddies=tuple((record.name, record.id) for record in buddies),
                targets=targets,
                personas=personas,
                initial=initial,
                preview=self._preview,
                apply=commit,
                import_petdex=self._review_petdex,
                create_character=self._review_character
                if getattr(self.app, "local_character_persona_service", None)
                is not None
                else None,
                artwork_page=artwork_page,
                selected_buddy=(selected_buddy.name, selected_buddy.id)
                if selected_buddy
                else None,
            )
            authority = self._management_authority(self._modal)
            self.app.push_screen(self._modal, self._closed)
        except Exception:  # noqa: BLE001 - app boundary keeps storage faults out of the message pump
            self.app.notify(
                "Could not open the Buddy library. Check the active profile and retry.",
                severity="error",
            )
        finally:
            self._opening = False

    def _management_authority(self, modal: Any, *, selection: bool = False) -> Any:
        """Retain exact local destination and optionally the staged source selection."""
        from pathlib import Path

        from textual.widgets import Input, Select

        from tldw_chatbook.config import get_user_data_dir

        db = getattr(self.app, "chachanotes_db", None)
        service = getattr(self.app, "local_character_persona_service", None)
        scope = getattr(self.app, "character_persona_scope_service", None)
        scope_local = getattr(scope, "local_service", None)
        root = Path(get_user_data_dir())
        library = self.library
        selected = (
            (
                modal.query_one("#buddy-artwork", Select).value,
                modal.query_one("#buddy-import", Input).value,
            )
            if selection
            else None
        )

        def current() -> bool:
            return bool(
                modal.is_mounted
                # TASK-47106: navigation dismisses the modal without committing
                # a safe dismiss, and removal drops the selection read below.
                and not (modal._pruning or modal._closing)
                and not modal._safe_dismiss_committed
                and self._modal is modal
                and db is not None
                and library.db is db
                and library.profile_root == root
                and getattr(self.app, "chachanotes_db", None) is db
                and getattr(self.app, "local_character_persona_service", None)
                is service
                and getattr(self.app, "character_persona_scope_service", None) is scope
                and getattr(scope, "local_service", None) is scope_local
                and Path(get_user_data_dir()) == root
                and (
                    not selection
                    or selected
                    == (
                        modal.query_one("#buddy-artwork", Select).value,
                        modal.query_one("#buddy-import", Input).value,
                    )
                )
            )

        return current

    async def _review_petdex(self, modal: Any) -> Any:
        """Validate prepared native bytes, then retain only immutable data and source guard."""
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from tldw_chatbook.Petdex.review import drain_thread
        from tldw_chatbook.Widgets.Persona_Widgets.petdex_import_review import (
            PetdexImportReviewDialog,
        )

        current = self._management_authority(modal, selection=True)
        revision = self.controller.snapshot().preferences_generation

        def review_current() -> bool:
            return (
                current()
                and self.controller.snapshot().preferences_generation == revision
            )

        if not review_current():
            raise ValueError("Profile changed.")
        result = await self.app.push_screen_wait(
            PetdexImportReviewDialog(
                authority_guard=review_current,
                config=self.app.app_config,
                independent=True,
            )
        )
        if result is None:
            return None
        if not review_current() or not await drain_thread(
            run_finite_local_worker, result.source.is_current
        ):
            raise ValueError("Source or profile changed.")
        with TemporaryDirectory(prefix="buddy-petdex-review-") as folder:
            archive = Path(folder) / "reviewed.tldw-persona-vpack"
            await drain_thread(archive.write_bytes, result.archive)
            review = await drain_thread(
                run_finite_local_worker, self.library.review_archive, archive
            )
            if not review_current() or not await drain_thread(
                run_finite_local_worker, result.source.is_current
            ):
                raise ValueError("Source or profile changed.")
            # The temporary archive has been validated completely. Its immutable
            # bytes are now owned by this snapshot; original Petdex source remains
            # the publication authority after temporary-file cleanup.
            return replace(review, _guard=result.source.is_current)

    async def _review_character(self, modal: Any, buddy_id: str) -> None:
        """Explicitly publish from a saved independent owner without applying this form."""
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        from tldw_chatbook.Character_Chat.buddy_conversion import suggest_buddy_mappings
        from tldw_chatbook.Persona_Visual.snapshot import read_saved_buddy
        from tldw_chatbook.Petdex.review import drain_thread
        from tldw_chatbook.Widgets.Persona_Widgets.buddy_character_review import (
            BuddyCharacterReviewDialog,
        )

        current = self._management_authority(modal, selection=True)
        revision = self.controller.snapshot().preferences_generation

        def review_current() -> bool:
            return (
                current()
                and self.controller.snapshot().preferences_generation == revision
            )

        if not review_current():
            raise ValueError("Profile or selection changed.")
        library = self.library
        snapshot = await drain_thread(
            run_finite_local_worker,
            read_saved_buddy,
            library.repository,
            None,
            library.profile_root,
            buddy_id=buddy_id,
        )
        rows = await drain_thread(run_finite_local_worker, suggest_buddy_mappings, snapshot)
        if not review_current() or not await drain_thread(
            run_finite_local_worker, snapshot.is_current
        ):
            raise ValueError("Source or profile changed.")
        if not review_current():
            raise ValueError("Profile or selection changed.")
        await self.app.push_screen_wait(
            BuddyCharacterReviewDialog(
                snapshot,
                rows,
                db=library.db,
                local_service=self.app.local_character_persona_service,
                profile_root=library.profile_root,
                authority_guard=review_current,
                config=self.app.app_config,
                allow_open_console=False,
            )
        )

    def _persona_choices(self) -> tuple[tuple[str, str], ...]:
        service = getattr(self.app, "local_character_persona_service", None)
        if service is None:
            return ()
        rows = []
        offset = 0
        while True:
            page = service.list_persona_profiles(
                active_only=True, limit=100, offset=offset
            )
            rows.extend(
                (str(row.get("name") or "Unnamed Persona"), str(row["id"]))
                for row in page
            )
            if len(page) < 100:
                return tuple(rows)
            offset += len(page)

    def _runtime_sessions(self) -> tuple[Any, ...]:
        runtime = getattr(self.app, "console_runtime", None)
        store = getattr(runtime, "chat_store", None)
        return tuple(store.sessions()) if store is not None else ()

    async def _saved_binding_metadata(
        self, binding: BuddyBinding
    ) -> dict[str, Any] | None:
        """Recognize an unloaded saved owner without constructing execution services."""
        if (
            binding.kind != "conversation"
            or not binding.conversation_id
            or binding.ephemeral
        ):
            return None
        runtime = getattr(self.app, "console_runtime", None)
        service = getattr(self.app, "local_chat_conversation_service", None)
        if service is None:
            return None

        def has_loaded_slot() -> bool:
            return any(
                row.id == binding.target_id
                or row.persisted_conversation_id == binding.conversation_id
                for row in self._runtime_sessions()
            )

        if has_loaded_slot():
            return None
        db = getattr(service, "db", None)
        memory_db = getattr(db, "is_memory_db", False)

        def read() -> dict[str, Any] | None:
            try:
                record = service.get_conversation_metadata(binding.conversation_id)
                if (
                    record
                    and record.get("id") == binding.conversation_id
                    and not record.get("deleted")
                    and record.get("runtime_backend", "local") == "local"
                ):
                    return record
                return None
            except Exception:  # noqa: BLE001 - unavailable owners stay unselectable
                return None
            finally:
                if not memory_db:
                    close = getattr(db, "close_connection", None)
                    if callable(close):
                        close()

        record = read() if memory_db else await asyncio.to_thread(read)
        if (
            getattr(self.app, "console_runtime", None) is not runtime
            or getattr(self.app, "local_chat_conversation_service", None) is not service
            or has_loaded_slot()
        ):
            return None
        return record

    def _binding_for_form(self, targets: tuple[Any, ...]) -> BuddyBinding | None:
        """Match a restored/first-saved conversation while preserving stale-slot guards."""
        binding = self.preferences.binding
        if binding is None or binding.kind != "conversation":
            return binding
        session = binding.resolve_session(self._runtime_sessions())
        if session is not None:
            for target in targets:
                if target.binding.resolve_session((session,)) is session:
                    return target.binding
        return binding

    async def _promote_saved_binding(self, expected: BuddyBinding) -> bool:
        """Persist a first-save identity only while that exact pin still owns settings."""
        async with self._apply_lock:
            if (
                self.preferences.binding != expected
                or expected.ephemeral
                or expected.conversation_id
            ):
                return False
            session = expected.resolve_session(self._runtime_sessions())
            if session is None or not session.persisted_conversation_id:
                return False
            promoted = replace(
                self.preferences, binding=BuddyBinding.for_session(session)
            )
            encoded = serialize_preferences(promoted)
            revision = self.controller.snapshot().preferences_generation
            saved = await self.controller.persist_preferences_revision(
                revision, extra_sections={"buddy_interaction": encoded}
            )
            if not saved:
                raise ValueError(
                    "Could not save the Buddy’s conversation link. It will retry while this app is open."
                )
            self.preferences = promoted
            self.app.app_config["buddy_interaction"] = dict(encoded)
            return True

    async def _finish_binding_promotion(self, expected: BuddyBinding) -> None:
        try:
            await self._promote_saved_binding(expected)
        except Exception:  # noqa: BLE001 - failed preference I/O must not affect a conversation
            self._promotion_retry_after = time.monotonic() + 30.0
            self.app.notify(
                "Could not save the Buddy’s conversation link. It will retry while this app is open.",
                severity="warning",
            )
        finally:
            self._promotion_pending = False

    def _persona_label(self, persona_id: str | None) -> str:
        if not persona_id:
            return "None"
        service = getattr(self.app, "local_character_persona_service", None)
        try:
            row = service.get_persona_profile(persona_id) if service else None
            if not row or row.get("deleted"):
                return "Unavailable"
            return str(row.get("name") or "Unnamed Persona")
        except Exception:  # noqa: BLE001 - display-only lookup degrades independently
            return "Unavailable"

    def _workspace_persona_label(self, workspace: Any) -> str:
        from tldw_chatbook.Workspaces.assistant_defaults import (
            resolve_effective_assistant_default,
        )

        service = getattr(self.app, "local_character_persona_service", None)
        try:
            effective = resolve_effective_assistant_default(
                workspace.assistant_defaults,
                service.get_persona_profile if service else lambda _: None,
            )
            if effective.status == "available":
                return effective.label or "Unnamed Persona"
            return (
                "Unavailable (new conversations use None)"
                if effective.status == "unavailable"
                else "None"
            )
        except Exception:  # noqa: BLE001 - display-only lookup cannot prevent management
            return "Unavailable (new conversations use None)"

    async def _target_choices(self) -> tuple[Any, ...]:
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        from tldw_chatbook.Widgets.Persona_Widgets.buddy_management_modal import (
            BuddyTargetChoice,
        )
        from tldw_chatbook.Workspaces.models import DEFAULT_WORKSPACE_ID

        runtime = getattr(self.app, "console_runtime", None)
        controller = getattr(runtime, "chat_controller", None)
        targets = []
        for session in self._runtime_sessions():
            if session.runtime_backend != "local":
                continue
            busy = (
                controller is not None
                and not controller.run_state_for(session.id).is_send_allowed
            )
            is_character = session.assistant_kind == "character"
            targets.append(
                BuddyTargetChoice(
                    f"conversation:{session.id}",
                    f"Conversation: {session.title} · {session.id[:8]}",
                    BuddyBinding.for_session(session),
                    current_persona=await asyncio.to_thread(
                        run_finite_local_worker,
                        self._persona_label,
                        session.assistant_id
                        if session.assistant_kind == "persona"
                        else None,
                    ),
                    persona_editable=not busy and not is_character,
                    persona_unavailable_reason=(
                        "Wait for this conversation’s current run to finish before changing its Persona."
                        if busy
                        else "This conversation uses a character. Manage its character settings in Console."
                        if is_character
                        else ""
                    ),
                )
            )
        binding = self.preferences.binding
        if binding is not None and binding.kind == "conversation":
            record = await self._saved_binding_metadata(binding)
            if record is not None:
                targets.append(
                    BuddyTargetChoice(
                        f"conversation:{binding.target_id}",
                        f"Conversation: {record.get('title') or 'Untitled'} · {binding.conversation_id[:8]}",
                        binding,
                        current_persona=await asyncio.to_thread(
                            run_finite_local_worker,
                            self._persona_label,
                            record.get("assistant_id")
                            if record.get("assistant_kind") == "persona"
                            else None,
                        ),
                        persona_editable=False,
                        persona_unavailable_reason=(
                            "Open this conversation with Buddy or Console before changing its Persona."
                        ),
                    )
                )
        registry = getattr(self.app, "workspace_registry_service", None)
        if registry is not None:
            workspaces = await asyncio.to_thread(registry.list_workspaces)
            for workspace in workspaces:
                authority = str(
                    getattr(workspace.authority, "value", workspace.authority)
                )
                if (
                    workspace.archived
                    or workspace.workspace_id == DEFAULT_WORKSPACE_ID
                    or authority != "local-only"
                ):
                    continue
                targets.append(
                    BuddyTargetChoice(
                        f"workspace:{workspace.workspace_id}",
                        f"Workspace: {workspace.name}",
                        BuddyBinding(
                            kind="workspace", target_id=workspace.workspace_id
                        ),
                        current_persona=await asyncio.to_thread(
                            run_finite_local_worker,
                            self._workspace_persona_label,
                            workspace,
                        ),
                    )
                )
        return tuple(targets)

    async def _preview(self, buddy_id: str, state: str) -> Any:
        from rich.text import Text

        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        from tldw_chatbook.Persona_Buddy.rendering import prepare_persona_buddy_frame

        def render() -> Any:
            resolution = self.library.resolve_preview(
                buddy_id, state=state, reduced_motion=True
            )
            if not resolution.frames:
                return Text("No preview is available for this expression.")
            return prepare_persona_buddy_frame(
                resolution.frames[0],
                resolution_cache_identity=resolution.cache_identity,
                cols=24,
                lines=10,
            ).renderable

        return await asyncio.to_thread(run_finite_local_worker, render)

    def _closed(self, choice: Any) -> None:
        self._modal = None
        if choice is not None:
            self.app.run_worker(
                self._apply_and_report(choice),
                group="buddy-management-apply",
                exclusive=False,
            )

    async def _apply_and_report(self, choice: Any) -> None:
        try:
            await self.apply_choice(choice)
        except ValueError as exc:
            # TASK-34400: exception text is not ours; a markup toast can exit the app.
            self.app.notify(str(exc), severity="error", markup=False)
        except Exception:  # noqa: BLE001 - app boundary keeps storage faults out of the message pump
            self.app.notify(
                "Could not finish applying Buddy settings. Reopen Buddy settings to review the current selection and retry.",
                severity="error",
            )
        else:
            self.app.notify("Buddy settings applied.")
            pending = self.app.reconcile_persona_buddy_view()
            if asyncio.iscoroutine(pending):
                await pending

    async def _validate_binding(self, binding: BuddyBinding | None) -> Any:
        if binding is None:
            return None
        if binding.kind == "conversation":
            session = binding.resolve_session(self._runtime_sessions())
            if session is None:
                if await self._saved_binding_metadata(binding) is not None:
                    # Presentation changes need only the saved owner. Returning no
                    # live session keeps Persona assignment behind its existing gate.
                    return None
                raise ValueError(
                    "The bound conversation is unavailable. Open it in Console or choose another target."
                )
            return session
        registry = getattr(self.app, "workspace_registry_service", None)
        workspace = (
            await asyncio.to_thread(registry.get_workspace, binding.target_id)
            if registry
            else None
        )
        if (
            workspace is None
            or workspace.archived
            or str(getattr(workspace.authority, "value", workspace.authority))
            != "local-only"
        ):
            raise ValueError(
                "The bound workspace is unavailable. Choose another target."
            )
        return workspace

    async def apply_choice(
        self,
        choice: Any,
        *,
        expected_revision: int | None = None,
        imports: dict[str, str] | None = None,
        staged_review: Any = None,
        authority_guard: Any = None,
    ) -> None:
        """Validate, publish requested artwork, then batch preference persistence.

        Import failure cannot change selection. A failed preference write rolls back
        only this exact in-memory revision, preserving any newer user changes.

        Args:
            choice: Staged artwork, binding, Persona and presentation choices.
                Import paths accept absolute or current-home-relative local paths
                with optional matching outer quotes.
            expected_revision: Preference generation observed by the caller; a
                changed generation blocks applying stale choices.
            imports: Optional dialog-scoped map of normalized lexical paths to
                already installed Buddy IDs. Retain it across retries after a
                settings-write failure to reuse the installed artwork copy.
            staged_review: Optional immutable Petdex snapshot owned by this dialog.
                A native import path takes precedence over this staged review.
            authority_guard: UI-thread check for the original profile and dialog.
                Revalidated by publication before committing private files and rows.

        Raises:
            ValueError: A selection or binding is invalid or stale; the import
                path is missing, unsafe or unreadable; pack validation or source
                revalidation fails; artwork installation, preference persistence
                or the requested Persona assignment fails. Messages describe
                recovery without exposing private paths or raw backend errors.
        """
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        from tldw_chatbook.Persona_Buddy.preferences import BuddySelection
        from tldw_chatbook.Widgets.Persona_Widgets.buddy_management_modal import (
            PERSONA_UNCHANGED,
        )

        async with self._apply_lock:

            def require_current() -> None:
                if authority_guard is not None and not authority_guard():
                    raise ValueError(
                        "Profile or selection changed. Cancel and reopen Buddy management."
                    )
                if (
                    expected_revision is not None
                    and self.controller.snapshot().preferences_generation
                    != expected_revision
                ):
                    raise ValueError(
                        "Buddy settings changed elsewhere. Cancel and reopen to review the current selection before applying."
                    )

            require_current()
            target = await self._validate_binding(choice.binding)
            if choice.persona_choice != PERSONA_UNCHANGED:
                # Admission runs before artwork publication or preference mutation.
                from tldw_chatbook.Chat.console_persona_assignment import (
                    prepare_buddy_persona_assignment,
                )

                assignment = prepare_buddy_persona_assignment(
                    self.app, choice.binding, target, choice.persona_choice
                )
            else:
                assignment = None
            selected_id = choice.buddy_id
            imported_artwork = False
            if staged_review is not None and not choice.import_path:
                from tldw_chatbook.Petdex.review import drain_thread

                imported_artwork = True
                key = "review:" + staged_review.source_sha256
                selected_id = imports.get(key) if imports is not None else None
                if selected_id is None:
                    guarded = replace(
                        staged_review,
                        _guard=lambda: (
                            staged_review.is_current()
                            and (
                                authority_guard is None
                                or self.app.call_from_thread(authority_guard)
                            )
                        ),
                    )
                    try:
                        record = await drain_thread(
                            run_finite_local_worker,
                            self.library.publish_review,
                            guarded,
                        )
                    except Exception as exc:
                        raise _buddy_publication_error(exc, staged=True) from exc
                    selected_id = record.id
                    if imports is not None:
                        imports[key] = selected_id
                elif (
                    await drain_thread(
                        run_finite_local_worker, self.library.get_buddy, selected_id
                    )
                    is None
                ):
                    raise ValueError(
                        "Imported Buddy was removed. Start a fresh review."
                    )
            elif choice.import_path:
                from tldw_chatbook.Utils.input_validation import (
                    validate_buddy_import_path,
                )

                imported_artwork = True
                archive_path = await asyncio.to_thread(
                    validate_buddy_import_path, choice.import_path
                )
                require_current()
                selected_id = imports.get(archive_path) if imports is not None else None
                if selected_id is None:
                    review = await asyncio.to_thread(
                        run_finite_local_worker,
                        _review_buddy_import, self.library, archive_path
                    )
                    require_current()
                    try:
                        from tldw_chatbook.Petdex.review import drain_thread

                        guarded = replace(
                            review,
                            _guard=lambda: (
                                review.is_current()
                                and (
                                    authority_guard is None
                                    or self.app.call_from_thread(authority_guard)
                                )
                            ),
                        )
                        record = await drain_thread(
                            run_finite_local_worker,
                            self.library.publish_review,
                            guarded,
                        )
                    except Exception as exc:
                        raise _buddy_publication_error(exc, staged=False) from exc
                    selected_id = record.id
                    if imports is not None:
                        imports[archive_path] = selected_id
                elif (
                    await asyncio.to_thread(
                        run_finite_local_worker, self.library.get_buddy, selected_id
                    )
                    is None
                ):
                    raise ValueError(
                        "The imported Buddy was removed. Cancel and reopen to import it again."
                    )
            elif selected_id is not None:
                record = await asyncio.to_thread(
                    run_finite_local_worker, self.library.get_buddy, selected_id
                )
                if record is None:
                    raise ValueError(
                        "Selected artwork is unavailable. Choose another Buddy or import its pack."
                    )
            # I/O above can outlive a deleted or repurposed target.
            await self._validate_binding(choice.binding)
            require_current()
            controller = self.controller
            previous = controller.current_preferences()
            selected = (
                BuddySelection(selected_id)
                if selected_id is not None
                else previous.selection
            )
            if choice.enabled and selected is None:
                raise ValueError("Choose artwork before enabling the Buddy.")
            interaction = BuddyInteractionPreferences(
                binding=choice.binding,
                animated=choice.animated,
                speak_responses=choice.speak_responses,
            )
            encoded = serialize_preferences(interaction)
            revision = controller.apply_preferences_patch(
                enabled=choice.enabled,
                open=choice.enabled or previous.open,
                selection=selected,
                geometry=replace(
                    previous.geometry, width=choice.width, height=choice.height
                ),
            )
            try:
                saved = await controller.persist_preferences_revision(
                    revision, extra_sections={"buddy_interaction": encoded}
                )
            except Exception as exc:
                restored = controller.rollback_preferences_revision(revision, previous)
                error = _settings_save_error(
                    imported=imported_artwork, restored=restored
                )
                if restored:
                    error.buddy_retry_revision = (
                        controller.snapshot().preferences_generation
                    )
                raise error from exc
            if not saved:
                restored = controller.rollback_preferences_revision(revision, previous)
                error = _settings_save_error(
                    imported=imported_artwork, restored=restored
                )
                if restored:
                    error.buddy_retry_revision = (
                        controller.snapshot().preferences_generation
                    )
                raise error
            self.preferences = interaction
            self._scope_configured = True
            self.app.app_config["buddy_interaction"] = dict(encoded)
            from tldw_chatbook.Persona_Buddy.preferences import (
                serialize_persona_buddy_preferences,
            )

            self.app.app_config["persona_buddy"] = serialize_persona_buddy_preferences(
                controller.current_preferences()
            )
            controller.invalidate_profile()
            self.start_scope_tracking()
            if assignment is not None:
                # This is a separate assistant-domain commit, never hidden inside
                # artwork selection. Its own version guard retains the old Persona
                # on failure and reports the exact partial Apply outcome.
                try:
                    await assignment.apply()
                except Exception as exc:
                    error = ValueError(
                        "Buddy settings were saved, but the Persona changed or could not be saved. Your staged Persona choice is retained; review it and retry."
                    )
                    error.buddy_retry_revision = revision
                    raise error from exc

    def start_scope_tracking(self) -> None:
        """Resume persisted scope when an enabled Buddy first becomes visible."""
        self.reconcile_scope()
        if self._scope_timer is None and hasattr(self.app, "set_interval"):
            self._scope_timer = self.app.set_interval(0.5, self.reconcile_scope)

    def stop_scope_tracking(self) -> None:
        """Stop the periodic scope reconcile once no Buddy presentation remains.

        One final reconcile settles speech/sink state for the closed
        presentation; ``start_scope_tracking`` re-arms on the next Buddy view.
        Callers already holding the presentation lock cannot race a concurrent
        ``reconcile`` re-arm.
        """
        timer = self._scope_timer
        if timer is None:
            return
        self._scope_timer = None
        try:
            self.reconcile_scope()
        except Exception:  # noqa: BLE001 -- teardown must always stop the timer
            pass
        finally:
            with contextlib.suppress(Exception):
                timer.stop()

    def reconcile_scope(self) -> None:
        """Filter trusted lifecycle events and replay current state after a rebind."""
        if not self._scope_configured:
            return
        speech = getattr(self.app, "buddy_speech_coordinator", None)
        runtime = getattr(self.app, "console_runtime", None)
        binding = self.preferences.binding
        sessions = self._runtime_sessions()
        presentation_flags: tuple[bool, bool] | None = None
        if speech is not None or self.preferences.speak_responses:
            presentation = self.controller.current_preferences()
            presentation_flags = (presentation.enabled, presentation.open)
        # Cheap no-op gate: scope depends only on the binding, the speech and
        # presentation flags, and the live session set. Runtime object identity
        # covers rebinding replays; persisted ids cover session promotion.
        # Promotion retries are deadline-driven and bypass the gate.
        fingerprint = (
            runtime,
            binding,
            self.preferences.speak_responses,
            speech is not None,
            presentation_flags,
            tuple(
                # Review fix: scope-affecting attributes ride the tuple --
                # resolve/includes read runtime_backend, the conversation
                # binding revision, ephemerality, and workspace, so an
                # in-place change of any of them (a live slot re-bound to
                # another conversation, a workspace move, a backend flip)
                # must reopen the gate; id/persisted alone missed those.
                (
                    session.id,
                    session.persisted_conversation_id,
                    getattr(session, "conversation_binding_revision", None),
                    getattr(session, "ephemeral", None),
                    getattr(session, "runtime_backend", None),
                    getattr(session, "workspace_id", None),
                )
                for session in sessions
            ),
        )
        promotion_due = bool(
            binding is not None
            and binding.kind == "conversation"
            and binding.conversation_id is None
            and not binding.ephemeral
            and not self._promotion_pending
            and time.monotonic() >= self._promotion_retry_after
        )
        if fingerprint == self._scope_reconcile_fingerprint and not promotion_due:
            return
        self._scope_reconcile_fingerprint = fingerprint
        if presentation_flags is not None:
            from .buddy_speech import ensure_buddy_speech

            enabled, open_ = presentation_flags
            ensure_buddy_speech(self.app).configure(
                binding,
                self.preferences.speak_responses and enabled and open_,
            )
        if runtime is None:
            return
        controller = getattr(runtime, "chat_controller", None)
        if controller is None:
            return
        if binding is None:
            selected = ()
        elif binding.kind == "conversation":
            resolved = binding.resolve_session(sessions)
            selected = (resolved,) if resolved is not None else ()
            if (
                resolved is not None
                and resolved.persisted_conversation_id
                and not binding.ephemeral
                and binding.conversation_id is None
                and not self._promotion_pending
                and time.monotonic() >= self._promotion_retry_after
            ):
                self._promotion_pending = True
                self.app.run_worker(
                    self._finish_binding_promotion(binding),
                    group="buddy-binding-promotion",
                    exclusive=False,
                    exit_on_error=False,
                )
        else:
            selected = tuple(
                session for session in sessions if binding.includes(session)
            )
        sink = runtime.persona_buddy_sink
        changed = sink.set_scope(
            session_ids=frozenset(session.id for session in selected),
            conversation_ids=frozenset(
                session.persisted_conversation_id
                for session in selected
                if session.persisted_conversation_id
            ),
        )
        if changed:
            for session in selected:
                sink.run_state(
                    session.id, controller.run_state_for(session.id).status, replay=True
                )
                for kind in (
                    "approval",
                    "skill_install",
                    "skill_script",
                    "question",
                    "worktree_merge",
                ):
                    for payload in controller._interrupt_host.session_round_payloads(
                        kind, session.id
                    ):
                        request_id = payload.get("request_id") or payload.get(
                            "round_id"
                        )
                        if request_id:
                            sink.approval_round(
                                session.id, str(request_id), pending=True
                            )


def get_buddy_management(app: Any) -> BuddyManagementCoordinator:
    """Lazily compose the one app-owned Buddy interaction/management coordinator."""
    coordinator = getattr(app, "_buddy_management", None)
    if coordinator is None:
        coordinator = BuddyManagementCoordinator(app)
        app._buddy_management = coordinator
    return coordinator


def open_buddy_management(app: Any) -> None:
    """Shared composer-menu and floating-Buddy settings action."""
    get_buddy_management(app).request_open()


def open_buddy_interaction(app: Any) -> None:
    """Shared click/keyboard action on the current floating Buddy."""
    get_buddy_management(app).request_interaction()
