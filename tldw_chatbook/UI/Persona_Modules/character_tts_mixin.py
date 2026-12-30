"""Voice-profile loading, assignment and editing for Roleplay characters.

Moved verbatim out of ``PersonasScreen`` to keep that file under its size limit.
The screen keeps the state these methods read, the presentation publisher and the
``@on`` handler: Textual registers decorated handlers only on its own classes, so
one on this plain mixin would never run.
"""

from __future__ import annotations

import asyncio
import dataclasses
from typing import TYPE_CHECKING, Any
from uuid import UUID

from tldw_chatbook.Constants import TAB_STTS
from tldw_chatbook.TTS import (
    CharacterRef,
    LoadedCharacterTTSAssignment,
    LoadedTTSProfile,
    ProfileRepositoryError,
    TTSProfileAvailabilitySnapshot,
    TTSProfileDraft,
    TTSProfilePageSnapshot,
)
from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen
from tldw_chatbook.UI.stts_profile_library import (
    TTSProfileEditorModal,
    profile_action_error_copy,
)
from tldw_chatbook.Widgets.Persona_Widgets.personas_character_tts_widget import (
    CharacterTTSPresentationState,
    CharacterTTSProfileSuggestion,
    _character_tts_availability_map,
    _character_tts_presentation_from_snapshot,
    _character_tts_profile_tokens,
)
from tldw_chatbook.Widgets.Persona_Widgets.personas_state import (
    PersonasWorkbenchState,
    _CharacterTTSAuthorityUnavailable,
    _CharacterTTSControlSnapshot,
    _CharacterTTSMixedSnapshot,
)

_CHARACTER_TTS_WORKER_GROUP = "personas-character-tts"
_CHARACTER_TTS_LOADING_COPY = "Loading voice profiles…"
_CHARACTER_TTS_DISABLED_COPY = "Save/reopen before assigning."
_CHARACTER_TTS_CHANGED_COPY = "Voice profiles changed; reselect to retry."


class CharacterTTSMixin:
    """The selected character's voice-profile controls, for ``PersonasScreen``."""

    if TYPE_CHECKING:
        # What the host screen provides.
        app: Any
        app_instance: Any
        is_mounted: bool
        run_worker: Any
        state: PersonasWorkbenchState
        _character_tts_presentation: CharacterTTSPresentationState
        _character_tts_profile_suggestion: CharacterTTSProfileSuggestion | None
        _character_tts_request_generation: int
        _character_tts_snapshot: _CharacterTTSControlSnapshot | None
        _selected_server_character: tuple[str, dict[str, Any]] | None

        def _active_server_target(self) -> str | None: ...

        def _clear_character_tts_profile_suggestion(self) -> None: ...

        def _notify(self, message: str, severity: str = ...) -> None: ...

        def _publish_character_tts_presentation(
            self, state: CharacterTTSPresentationState
        ) -> None: ...

    def _disable_character_tts_controls(
        self,
        status: str = _CHARACTER_TTS_DISABLED_COPY,
    ) -> None:
        self._character_tts_snapshot = None
        self._publish_character_tts_presentation(
            CharacterTTSPresentationState.disabled(status)
        )

    def _invalidate_character_tts_controls(
        self,
        status: str = _CHARACTER_TTS_DISABLED_COPY,
    ) -> None:
        self._character_tts_request_generation += 1
        self._disable_character_tts_controls(status)

    def _character_tts_request_is_current(
        self,
        request_generation: int,
        character_id: str,
        runtime_source: str,
    ) -> bool:
        """Return whether one population request still owns the visible character."""

        return (
            self.is_mounted
            and request_generation == self._character_tts_request_generation
            and self.state.active_mode == "characters"
            and self.state.selected_entity_kind == "character"
            and self.state.selected_entity_id == character_id
            and self.state.runtime_source == runtime_source
        )

    async def _resolve_character_tts_authority(
        self,
        request_generation: int,
        character_id: str,
        runtime_source: str,
    ) -> tuple[CharacterRef, str | None, object | None]:
        """Resolve exact local/server authority without guessing identity."""
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker

        if not self._character_tts_request_is_current(
            request_generation,
            character_id,
            runtime_source,
        ):
            raise _CharacterTTSAuthorityUnavailable
        if runtime_source == "local":
            db = getattr(self.app_instance, "chachanotes_db", None)
            get_local_authority_id = getattr(db, "get_local_authority_id", None)
            if not callable(get_local_authority_id):
                raise _CharacterTTSAuthorityUnavailable
            try:
                authority_id = await asyncio.to_thread(
                    run_finite_local_worker, get_local_authority_id
                )
                character_ref = CharacterRef(
                    source="local",
                    authority_id=authority_id,
                    character_id=character_id,
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                raise _CharacterTTSAuthorityUnavailable from None
            if not self._character_tts_request_is_current(
                request_generation,
                character_id,
                runtime_source,
            ):
                raise _CharacterTTSAuthorityUnavailable
            return character_ref, None, None

        if runtime_source != "server":
            raise _CharacterTTSAuthorityUnavailable
        expected_server_id = self._active_server_target()
        selected = self._selected_server_character
        if (
            expected_server_id is None
            or selected is None
            or selected[0] != expected_server_id
            or str(selected[1].get("id")) != character_id
        ):
            raise _CharacterTTSAuthorityUnavailable
        provider = getattr(self.app_instance, "server_context_provider", None)
        capture_context = getattr(
            provider,
            "capture_character_authority_context",
            None,
        )
        context_is_current = getattr(
            provider,
            "is_character_authority_context_current",
            None,
        )
        resolver = getattr(provider, "resolve_character_authority_id", None)
        if (
            not callable(capture_context)
            or not callable(context_is_current)
            or not callable(resolver)
        ):
            raise _CharacterTTSAuthorityUnavailable
        try:
            capture = capture_context(expected_server_id=expected_server_id)
            if context_is_current(capture) is not True:
                raise _CharacterTTSAuthorityUnavailable
            authority_id = await resolver(
                expected_server_id=expected_server_id,
                context_capture=capture,
            )
            character_ref = CharacterRef(
                source="server",
                authority_id=authority_id,
                character_id=character_id,
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            raise _CharacterTTSAuthorityUnavailable from None
        if (
            not self._character_tts_request_is_current(
                request_generation,
                character_id,
                runtime_source,
            )
            or self._active_server_target() != expected_server_id
        ):
            raise _CharacterTTSAuthorityUnavailable
        try:
            context_still_current = context_is_current(capture) is True
        except Exception:
            raise _CharacterTTSAuthorityUnavailable from None
        if not context_still_current:
            raise _CharacterTTSAuthorityUnavailable
        return character_ref, expected_server_id, capture

    def _character_tts_snapshot_context_is_current(
        self,
        snapshot: _CharacterTTSControlSnapshot,
    ) -> bool:
        if not self._character_tts_request_is_current(
            snapshot.request_generation,
            snapshot.character_id,
            snapshot.runtime_source,
        ):
            return False
        if snapshot.runtime_source == "local":
            return snapshot.expected_server_id is None
        if (
            snapshot.runtime_source != "server"
            or self._active_server_target() != snapshot.expected_server_id
            or snapshot.server_context_capture is None
        ):
            return False
        provider = getattr(self.app_instance, "server_context_provider", None)
        context_is_current = getattr(
            provider,
            "is_character_authority_context_current",
            None,
        )
        try:
            return (
                callable(context_is_current)
                and context_is_current(snapshot.server_context_capture) is True
            )
        except Exception:
            return False

    async def _character_tts_authority_context_is_current(
        self,
        snapshot: _CharacterTTSControlSnapshot,
    ) -> bool:
        """Revalidate exact authority before publishing or using a snapshot."""
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker

        if not self._character_tts_snapshot_context_is_current(snapshot):
            return False
        if snapshot.runtime_source == "server":
            return True
        db = getattr(self.app_instance, "chachanotes_db", None)
        get_local_authority_id = getattr(db, "get_local_authority_id", None)
        if not callable(get_local_authority_id):
            return False
        try:
            authority_id = await asyncio.to_thread(run_finite_local_worker, get_local_authority_id)
        except asyncio.CancelledError:
            raise
        except Exception:
            return False
        return (
            self._character_tts_snapshot_context_is_current(snapshot)
            and type(authority_id) is str
            and authority_id == snapshot.character_ref.authority_id
        )

    async def _character_tts_profile_service(self) -> Any:
        loader = getattr(
            self.app_instance,
            "_ensure_tts_profile_service",
            None,
        )
        if not callable(loader):
            raise RuntimeError("profile service unavailable")
        service = await loader()
        if service is None:
            raise RuntimeError("profile service unavailable")
        return service

    _character_tts_availability_map = staticmethod(_character_tts_availability_map)

    async def _load_character_tts_snapshot(
        self,
        request_generation: int,
        character_id: str,
        runtime_source: str,
    ) -> _CharacterTTSControlSnapshot | None:
        (
            character_ref,
            expected_server_id,
            capture,
        ) = await self._resolve_character_tts_authority(
            request_generation,
            character_id,
            runtime_source,
        )
        service = await self._character_tts_profile_service()
        if not self._character_tts_request_is_current(
            request_generation,
            character_id,
            runtime_source,
        ):
            return None

        assigned = await service.get_assigned_profile(character_ref)
        page = await service.list_profiles(search=None, offset=0)
        if (
            type(assigned) is not LoadedCharacterTTSAssignment
            or type(page) is not TTSProfilePageSnapshot
            or assigned.repository_generation != page.repository_generation
        ):
            raise _CharacterTTSMixedSnapshot
        if not self._character_tts_request_is_current(
            request_generation,
            character_id,
            runtime_source,
        ):
            return None

        page_availability = await service.observe_availability(page)
        if type(page_availability) is not TTSProfileAvailabilitySnapshot:
            raise _CharacterTTSMixedSnapshot
        availability_by_id = self._character_tts_availability_map(
            page,
            page_availability,
        )
        loaded_profiles = [
            LoadedTTSProfile(
                repository_generation=page.repository_generation,
                profile=profile,
            )
            for profile in page.profiles
        ]

        suggestion = self._character_tts_profile_suggestion
        if (
            suggestion is not None
            and suggestion.repository_generation != page.repository_generation
        ):
            self._clear_character_tts_profile_suggestion()
            suggestion = None
        if suggestion is not None and all(
            loaded.profile.profile_id != suggestion.profile_id
            for loaded in loaded_profiles
        ):
            try:
                suggested_loaded = await service.get_profile(suggestion.profile_id)
                if (
                    type(suggested_loaded) is not LoadedTTSProfile
                    or suggested_loaded.repository_generation
                    != page.repository_generation
                    or suggested_loaded.profile.profile_id != suggestion.profile_id
                    or suggested_loaded.profile.revision != suggestion.profile_revision
                ):
                    self._clear_character_tts_profile_suggestion()
                else:
                    suggested_page = TTSProfilePageSnapshot(
                        repository_generation=page.repository_generation,
                        profiles=(suggested_loaded.profile,),
                        total=1,
                    )
                    suggested_availability = await service.observe_availability(
                        suggested_page
                    )
                    if (
                        type(suggested_availability)
                        is not TTSProfileAvailabilitySnapshot
                        or suggested_availability.configuration_revision
                        != page_availability.configuration_revision
                        or suggested_availability.catalog_revision
                        != page_availability.catalog_revision
                    ):
                        self._clear_character_tts_profile_suggestion()
                    else:
                        availability_by_id.update(
                            self._character_tts_availability_map(
                                suggested_page,
                                suggested_availability,
                            )
                        )
                        loaded_profiles.append(suggested_loaded)
            except asyncio.CancelledError:
                raise
            except Exception:
                self._clear_character_tts_profile_suggestion()

        current = assigned.snapshot
        assignment_count: int | None = None
        if current is not None:
            if current.assignment.character_ref != character_ref:
                raise _CharacterTTSMixedSnapshot
            matching = next(
                (
                    loaded
                    for loaded in loaded_profiles
                    if loaded.profile.profile_id == current.profile.profile_id
                ),
                None,
            )
            if matching is not None and matching.profile != current.profile:
                raise _CharacterTTSMixedSnapshot
            if matching is None:
                matching = LoadedTTSProfile(
                    repository_generation=page.repository_generation,
                    profile=current.profile,
                )
                assigned_page = TTSProfilePageSnapshot(
                    repository_generation=page.repository_generation,
                    profiles=(current.profile,),
                    total=1,
                )
                assigned_availability = await service.observe_availability(
                    assigned_page
                )
                if type(assigned_availability) is not TTSProfileAvailabilitySnapshot:
                    raise _CharacterTTSMixedSnapshot
                if (
                    assigned_availability.configuration_revision
                    != page_availability.configuration_revision
                    or assigned_availability.catalog_revision
                    != page_availability.catalog_revision
                ):
                    raise _CharacterTTSMixedSnapshot
                availability_by_id.update(
                    self._character_tts_availability_map(
                        assigned_page,
                        assigned_availability,
                    )
                )
                loaded_profiles.append(matching)
            assignment_count = await service.assignment_count(matching)
            if type(assignment_count) is not int or assignment_count < 0:
                raise _CharacterTTSMixedSnapshot

        if (
            assigned.repository_generation != page.repository_generation
            or page_availability.repository_generation != page.repository_generation
            or len(availability_by_id) != len(loaded_profiles)
            or not self._character_tts_request_is_current(
                request_generation,
                character_id,
                runtime_source,
            )
        ):
            if not self._character_tts_request_is_current(
                request_generation,
                character_id,
                runtime_source,
            ):
                return None
            raise _CharacterTTSMixedSnapshot
        availability = tuple(
            availability_by_id[loaded.profile.profile_id] for loaded in loaded_profiles
        )
        snapshot = _CharacterTTSControlSnapshot(
            request_generation=request_generation,
            runtime_source=runtime_source,
            character_id=character_id,
            character_ref=character_ref,
            repository_generation=page.repository_generation,
            loaded_profiles=tuple(loaded_profiles),
            availability=availability,
            current=current,
            assignment_count=assignment_count,
            configuration_revision=page_availability.configuration_revision,
            catalog_revision=page_availability.catalog_revision,
            expected_server_id=expected_server_id,
            server_context_capture=capture,
        )
        if not await self._character_tts_authority_context_is_current(snapshot):
            return None
        return snapshot

    _character_tts_presentation_from_snapshot = staticmethod(_character_tts_presentation_from_snapshot)

    def _validated_character_tts_suggestion(
        self,
        snapshot: _CharacterTTSControlSnapshot,
    ) -> UUID | None:
        """Return an exact fresh, assignable suggestion or clear it."""

        suggestion = self._character_tts_profile_suggestion
        if suggestion is None:
            return None
        loaded = next(
            (
                item
                for item in snapshot.loaded_profiles
                if item.profile.profile_id == suggestion.profile_id
            ),
            None,
        )
        availability = next(
            (
                item
                for item in snapshot.availability
                if item.profile_id == suggestion.profile_id
            ),
            None,
        )
        if (
            snapshot.repository_generation != suggestion.repository_generation
            or loaded is None
            or loaded.repository_generation != suggestion.repository_generation
            or loaded.profile.revision != suggestion.profile_revision
            or availability is None
            or availability.state == "unavailable"
            or availability.dependency.reason != "none"
        ):
            self._clear_character_tts_profile_suggestion()
            return None
        return suggestion.profile_id

    async def _character_tts_refresh_worker(
        self,
        request_generation: int,
        character_id: str,
        runtime_source: str,
    ) -> None:
        """Build and publish one coherent character profile snapshot."""

        for attempt in range(2):
            try:
                snapshot = await self._load_character_tts_snapshot(
                    request_generation,
                    character_id,
                    runtime_source,
                )
            except asyncio.CancelledError:
                raise
            except _CharacterTTSAuthorityUnavailable:
                if self._character_tts_request_is_current(
                    request_generation,
                    character_id,
                    runtime_source,
                ):
                    self._disable_character_tts_controls()
                return
            except _CharacterTTSMixedSnapshot:
                if attempt == 0:
                    continue
                if self._character_tts_request_is_current(
                    request_generation,
                    character_id,
                    runtime_source,
                ):
                    self._disable_character_tts_controls(_CHARACTER_TTS_CHANGED_COPY)
                return
            except Exception as error:
                if self._character_tts_request_is_current(
                    request_generation,
                    character_id,
                    runtime_source,
                ):
                    self._disable_character_tts_controls(
                        profile_action_error_copy(error)
                    )
                return
            if snapshot is None:
                return
            if self._character_tts_snapshot_context_is_current(snapshot):
                self._character_tts_snapshot = snapshot
                self._publish_character_tts_presentation(
                    self._character_tts_presentation_from_snapshot(
                        snapshot,
                        self._validated_character_tts_suggestion(snapshot),
                    )
                )
            return

    def _queue_character_tts_refresh(self) -> None:
        """Invalidate prior work and load the selected saved character."""

        self._character_tts_request_generation += 1
        request_generation = self._character_tts_request_generation
        self._character_tts_snapshot = None
        character_id = self.state.selected_entity_id
        runtime_source = self.state.runtime_source
        if (
            not self.is_mounted
            or self.state.active_mode != "characters"
            or self.state.selected_entity_kind != "character"
            or type(character_id) is not str
            or not character_id
            or runtime_source not in {"local", "server"}
        ):
            self._publish_character_tts_presentation(
                CharacterTTSPresentationState.disabled()
            )
            return
        self._publish_character_tts_presentation(
            CharacterTTSPresentationState.disabled(_CHARACTER_TTS_LOADING_COPY)
        )
        self.run_worker(
            self._character_tts_refresh_worker(
                request_generation,
                character_id,
                runtime_source,
            ),
            group=_CHARACTER_TTS_WORKER_GROUP,
            exclusive=True,
            exit_on_error=False,
        )

    _character_tts_profile_tokens = staticmethod(_character_tts_profile_tokens)

    def _publish_character_tts_action_error(
        self,
        snapshot: _CharacterTTSControlSnapshot,
        error: BaseException,
    ) -> None:
        if not self._character_tts_snapshot_context_is_current(snapshot):
            return
        self._publish_character_tts_presentation(
            dataclasses.replace(
                self._character_tts_presentation,
                status=profile_action_error_copy(error),
            )
        )

    def _navigate_to_speech(
        self,
        *,
        preset: object | None = None,
    ) -> None:
        context: dict[str, object] = {"view": "playground"}
        if preset is not None:
            context["profile_preset"] = preset
        self.app.post_message(NavigateToScreen(TAB_STTS, context))

    async def _character_tts_assignment_worker(
        self,
        action: str,
        profile_id: UUID | None,
        snapshot: _CharacterTTSControlSnapshot,
    ) -> None:
        if not await self._character_tts_authority_context_is_current(snapshot):
            return
        current_assignment = (
            None if snapshot.current is None else snapshot.current.assignment
        )
        try:
            service = await self._character_tts_profile_service()
            if not await self._character_tts_authority_context_is_current(snapshot):
                return
            if action == "assign" and profile_id is not None:
                tokens = self._character_tts_profile_tokens(snapshot, profile_id)
                if (
                    tokens is None
                    or tokens[1].state == "unavailable"
                    or tokens[1].dependency.reason != "none"
                ):
                    return
                loaded, _availability = tokens
                await service.set_assignment(
                    snapshot.character_ref,
                    loaded,
                    current_assignment,
                )
            else:
                if current_assignment is None or (
                    profile_id is not None
                    and profile_id != current_assignment.profile_id
                ):
                    return
                await service.detach_assignment(
                    current_assignment,
                    snapshot.repository_generation,
                )
        except asyncio.CancelledError:
            raise
        except Exception as error:
            if isinstance(error, ProfileRepositoryError) and error.code in {
                "conflict",
                "stale",
            }:
                if self._character_tts_snapshot_context_is_current(snapshot):
                    self._notify(
                        "Voice assignment changed; refreshed current state.",
                        "warning",
                    )
                    self._queue_character_tts_refresh()
                return
            self._publish_character_tts_action_error(snapshot, error)
            return
        if self._character_tts_snapshot_context_is_current(snapshot):
            self._queue_character_tts_refresh()

    async def _character_tts_preview_worker(
        self,
        profile_id: UUID,
        snapshot: _CharacterTTSControlSnapshot,
    ) -> None:
        tokens = self._character_tts_profile_tokens(snapshot, profile_id)
        if tokens is None or not await self._character_tts_authority_context_is_current(
            snapshot
        ):
            return
        try:
            service = await self._character_tts_profile_service()
            if not await self._character_tts_authority_context_is_current(snapshot):
                return
            preset = service.preview_preset(*tokens)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            self._publish_character_tts_action_error(snapshot, error)
            return
        if await self._character_tts_authority_context_is_current(snapshot):
            self._navigate_to_speech(preset=preset)

    async def _character_tts_edit_worker(
        self,
        profile_id: UUID,
        snapshot: _CharacterTTSControlSnapshot,
    ) -> None:
        tokens = self._character_tts_profile_tokens(snapshot, profile_id)
        if tokens is None or not await self._character_tts_authority_context_is_current(
            snapshot
        ):
            return
        loaded, _availability = tokens
        try:
            service = await self._character_tts_profile_service()
            count = snapshot.assignment_count
            if count is None:
                count = await service.assignment_count(loaded)
            if (
                type(count) is not int
                or count < 0
                or not await self._character_tts_authority_context_is_current(snapshot)
            ):
                return
            draft = await self.app.push_screen_wait(
                TTSProfileEditorModal(
                    loaded,
                    assignment_count=count,
                    mode="edit",
                )
            )
            if (
                draft is None
                or type(draft) is not TTSProfileDraft
                or not await self._character_tts_authority_context_is_current(snapshot)
            ):
                return
            await service.update_profile(loaded, draft)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            if isinstance(error, ProfileRepositoryError) and error.code in {
                "conflict",
                "stale",
            }:
                if self._character_tts_snapshot_context_is_current(snapshot):
                    self._notify(
                        "Voice profile changed; refreshed current state.",
                        "warning",
                    )
                    self._queue_character_tts_refresh()
                return
            self._publish_character_tts_action_error(snapshot, error)
            return
        if self._character_tts_snapshot_context_is_current(snapshot):
            self._queue_character_tts_refresh()
