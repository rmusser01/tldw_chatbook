"""Controller-owned Console character policy and avatar orchestration.

The controller owns picker projection, session handoff, active identity, card
retrieval, request snapshots, resolution/cache policy, invalidation, and
stale-result arbitration.  It intentionally has no screen or DOM handle; the
framework worker/modal edges and final Textual mutation remain named callbacks.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import replace
from functools import partial
from typing import Any, Literal

from loguru import logger
from tldw_chatbook.Utils.input_validation import escape_markup

from ...Character_Chat.visual_identity import normalize_expression_key
from ...Chat.character_expression_playback import (
    expression_image_size,
    expression_motion_enabled,
)
from ...Chat.console_chat_models import CONSOLE_GLOBAL_WORKSPACE_ID
from ...Chat.console_expression_state import (
    CharacterEmoteHistoryIdentity,
    resolve_console_expression_selection,
    resolve_console_expression_state,
)
from ...Chat.console_image_view import (
    resolve_react_character_expressions,
    resolve_show_character_avatar,
)
from ...Widgets import Console as console_widgets

__getattr__ = console_widgets.__getattr__
from tldw_chatbook.Utils.character_display_text import sanitize_character_display_label
from .session import (
    _canonical_card_character_id,
    _character_session_prompt_seed,
    _console_global_user_display_name,
)

_EXPRESSION_SPEC_CACHE_MAX = 16

ActorScope = tuple[str, str, str]
AvatarRequestSource = Literal["idle", "operational", "explicit", "historical", "manual"]
AvatarRequest = tuple[
    ActorScope | None,
    str,
    str | None,
    int,
    str | None,
    bool,
    bool,
    str | None,
    AvatarRequestSource,
    str | None,
    CharacterEmoteHistoryIdentity | None,
    bool,
    str,
    int,
    int | None,
]


class ConsoleCharacterController:
    """Own non-DOM character policy, identity, and avatar decisions."""

    def __init__(
        self,
        *,
        app_config_accessor: Callable[[], Mapping[str, Any]],
        chat_store_accessor: Callable[[], Any | None],
        active_native_session_accessor: Callable[[], Any | None],
        current_conversation_id_accessor: Callable[[], str | None],
        character_db_accessor: Callable[[], Any | None],
        ensure_chat_store: Callable[[], Any],
        provider_readiness_config_accessor: Callable[[], Mapping[str, Any]],
        default_session_settings: Callable[[], Any],
        set_active_workspace_for_session: Callable[[str], None],
        swap_session_character: Callable[..., bool],
        sync_temporary_chip: Callable[[], None],
        sync_native_chat_ui: Callable[[], Awaitable[None]],
        notify: Callable[..., None],
        actor_scope_accessor: Callable[[], ActorScope | None],
        manual_reaction_key: Callable[[ActorScope], str | None],
        resolve_visual_identity: Callable[[ActorScope, str, str | None], Any | None],
        resolve_historical_visual_identity: Callable[
            [ActorScope, CharacterEmoteHistoryIdentity], Any | None
        ],
        ensure_console_image_view: Callable[[], tuple[Any, Any]],
        console_image_default_mode: Callable[[], str | None],
        is_mounted: Callable[[], bool],
        render_character_avatar: Callable[..., Awaitable[None]],
        speech_presentation: Callable[[], Any | None],
        render_radio: Callable[..., None],
    ) -> None:
        self._app_config_accessor = app_config_accessor
        self._chat_store_accessor = chat_store_accessor
        self._active_native_session_accessor = active_native_session_accessor
        self._current_conversation_id_accessor = current_conversation_id_accessor
        self._character_db_accessor = character_db_accessor
        self._ensure_chat_store = ensure_chat_store
        self._provider_readiness_config_accessor = provider_readiness_config_accessor
        self._default_session_settings = default_session_settings
        self._set_active_workspace_for_session = set_active_workspace_for_session
        self._swap_session_character = swap_session_character
        self._sync_temporary_chip = sync_temporary_chip
        self._sync_native_chat_ui = sync_native_chat_ui
        self._notify = notify
        self._actor_scope_accessor = actor_scope_accessor
        self._manual_reaction_key = manual_reaction_key
        self._resolve_visual_identity = resolve_visual_identity
        self._resolve_historical_visual_identity = resolve_historical_visual_identity
        self._ensure_console_image_view = ensure_console_image_view
        self._console_image_default_mode = console_image_default_mode
        self._is_mounted = is_mounted
        self._render_character_avatar = render_character_avatar
        self._speech_presentation = speech_presentation
        self._render_radio = render_radio

        self._active_character_avatar: dict | None = None
        self._active_character_avatar_name: str | None = None
        self._last_console_avatar_scope: Any | None = None
        self._last_console_avatar_request_key: Any | None = None
        # TASK-22204: the most recently BUILT avatar request; the staleness
        # fence compares against it instead of re-deriving the world (see
        # `_request_is_current`).
        self._latest_built_request: AvatarRequest | None = None
        self._last_painted_request: AvatarRequest | None = None
        self._avatar_refresh_generation = 0
        self._console_expression_spec_cache: dict[tuple[str, ...], dict] = {}
        self._character_emote_cursor_by_session: dict[str, int] = {}
        self._character_emote_lock = asyncio.Lock()
        self._character_emote_explicit_by_session: dict[str, tuple[str, str]] = {}

    def _live_config(self) -> Mapping[str, Any]:
        return self._app_config_accessor() or {}

    def _console_character_picker_options(
        self,
    ) -> tuple[console_widgets.ConsoleCharacterOption, ...]:
        """Read selectable character cards (worker thread; never raises)."""
        from .character import ConsoleCharacterOption

        db = self._character_db_accessor()
        if db is None:
            return ()
        try:
            cards = db.list_character_cards(limit=500)
        except Exception:
            logger.opt(exception=True).warning("Character picker: list failed.")
            return ()
        options: list[console_widgets.ConsoleCharacterOption] = []
        for card in cards or ():
            card_id = _canonical_card_character_id(card.get("id"))
            name = str(card.get("name") or "").strip()
            if card_id is None or not name:
                continue
            options.append(
                ConsoleCharacterOption(
                    character_id=card_id,
                    name=name,
                    description=str(card.get("description") or "")[:200],
                )
            )
        return tuple(options)

    def _current_console_rail_conversation_id(self) -> str | None:
        """Return the conversation scope used only for rail persistence."""
        native_session = self._active_native_session_accessor()
        if native_session is not None:
            conversation_id = getattr(
                native_session,
                "persisted_conversation_id",
                None,
            )
            return str(conversation_id) if conversation_id else None
        return self._current_conversation_id_accessor()

    def _current_console_rail_character_id(self) -> int | None:
        """Return the active native session's local character id, if any."""
        native_session = self._active_native_session_accessor()
        if native_session is None:
            return None
        return native_session.local_character_id()

    def _current_console_rail_character_name(self) -> str | None:
        """Return the active native session's character name, if any."""
        native_session = self._active_native_session_accessor()
        if native_session is None:
            return None
        name = getattr(native_session, "character_name", None)
        return str(name) if name else None

    def _fetch_character_card_for_avatar(self, character_id: int) -> dict | None:
        """Fetch one character card off-thread, failing soft on DB errors."""
        db = self._character_db_accessor()
        if db is None:
            return None
        try:
            return db.get_character_card_by_id(int(character_id))
        except Exception:
            logger.opt(exception=True).debug("avatar: character fetch failed")
            return None

    async def _apply_console_character_choice_async(
        self,
        choice: console_widgets.ConsoleCharacterChoice,
        *,
        expected_key: Any = None,
        required_database: Any = None,
        commit_is_current: Callable[[], bool] | None = None,
    ) -> None:
        """Apply a picked character to this session or a fresh one."""
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        if expected_key is None:
            card = await asyncio.to_thread(
                run_finite_local_worker,
                self._fetch_character_card_for_avatar, choice.character_id
            )
        else:
            from ...Character_Chat.character_conversation_navigation import (
                ResolvedLocalCharacterKey,
            )

            def admission_is_current() -> bool:
                return (
                    isinstance(expected_key, ResolvedLocalCharacterKey)
                    and expected_key.character_id == choice.character_id
                    and required_database is not None
                    and self._character_db_accessor() is required_database
                    and commit_is_current is not None
                    and commit_is_current()
                )

            if not admission_is_current():
                return

            def fetch_exact() -> dict | None:
                try:
                    if (
                        required_database.get_local_authority_id()
                        != expected_key.data_authority_id
                    ):
                        return None
                    result = required_database.get_character_card_by_id(
                        expected_key.character_id
                    )
                    return (
                        result
                        if required_database.get_local_authority_id()
                        == expected_key.data_authority_id
                        else None
                    )
                except Exception:  # noqa: BLE001 - reject unavailable retained storage
                    return None

            from ...Chat.console_preparation_reads import run_preparation_read
            from ...DB.base_db import operation_owned_connection
            from ...DB.ChaChaNotes_DB import CharactersRAGDB

            if type(required_database) is CharactersRAGDB and not required_database.is_memory_db:
                def owned_fetch():
                    from ...Backup_Recovery.participants import core_operation

                    with (
                        operation_owned_connection(required_database),
                        core_operation(required_database),
                    ):
                        return fetch_exact()

                card = await run_preparation_read(
                    owned_fetch, creator=self, session_id=None, reads=set(),
                    require_current=lambda: None,
                )
            else:
                card = await asyncio.to_thread(run_finite_local_worker, fetch_exact)
            if not admission_is_current():
                return
        if card is None:
            display_name = (
                sanitize_character_display_label(
                    choice.name,
                    max_characters=180,
                )
                or "that character"
            )
            self._notify(
                f"Could not load {escape_markup(display_name)}.",
                severity="error",
            )
            return

        store = self._ensure_chat_store()
        global_name = _console_global_user_display_name(
            self._provider_readiness_config_accessor()
        )
        if choice.placement == "new" or store.active_session_id is None:
            effective_name = global_name
        else:
            effective_name = store.presentation_context(
                store.active_session_id,
                global_name,
            ).user_name
        seed = _character_session_prompt_seed(
            card,
            choice.name,
            user_name=effective_name,
        )
        display_name = (
            sanitize_character_display_label(seed.name, max_characters=180)
            or "that character"
        )
        notification_name = escape_markup(display_name)
        if choice.placement == "new":
            settings = replace(
                self._default_session_settings(),
                system_prompt=seed.system_prompt,
            )
            session = store.create_session(
                title=f"Chat with {seed.name}",
                workspace_id=CONSOLE_GLOBAL_WORKSPACE_ID,
                settings=settings,
                runtime_backend="local",
                assistant_kind="character",
                assistant_id=str(choice.character_id),
                assistant_authority_id=(
                    expected_key.data_authority_id if expected_key is not None else None
                ),
                character_id=choice.character_id,
                character_name=seed.name,
            )
            try:
                store.seed_character_roleplay(
                    session.id,
                    system_template=seed.system_template,
                    greeting_template=seed.greeting_template,
                    global_default=global_name,
                )
            except Exception:
                logger.opt(exception=True).warning(
                    "Character picker: roleplay template seed failed; continuing."
                )
            self._set_active_workspace_for_session(session.id)
            store.switch_session(session.id)
            self._sync_temporary_chip()
            self._notify(f"Started a new chat with {notification_name}.")
        else:
            if not self._swap_session_character(
                store,
                choice.character_id,
                seed,
                global_default=global_name,
            ):
                return
            self._notify(f"This chat now uses {notification_name}.")
        await self._sync_native_chat_ui()
        await self._refresh_active_character_avatar_if_scope_changed()

    def _read_character_speech(self):
        """Read only this local profile/session/character's issued observation."""
        speech = self._speech_presentation()
        snapshot = speech.read() if speech is not None else None
        store = self._chat_store_accessor()
        if snapshot is None or store is None:
            return None
        owner = snapshot.owner
        if (
            owner.scope_token is not self._character_db_accessor()
            or owner.session_id != store.active_session_id
            or owner.session_epoch != store.active_session_epoch()
            or owner.character_id is None
            or owner.character_id != self._current_console_rail_character_id()
        ):
            return None
        return snapshot

    @staticmethod
    def _read_performance(db, resolution):
        """Read one local source attachment off-thread, including absent identity."""
        if (
            db is None
            or resolution.actor_kind != "character"
            or not resolution.image_bytes
        ):
            return None, "performance=absent"
        getter = getattr(db, "get_character_portrait_performance", None)
        if not callable(getter):
            return None, "performance=absent"
        from ...Character_Chat.portrait_performance import (
            PortraitPerformanceRecord,
            source_from_resolution,
        )

        source = source_from_resolution(resolution)
        record = getter(
            character_id=source.character_id, expression_key=source.expression_key
        )
        if not isinstance(record, PortraitPerformanceRecord):
            return None, "performance=absent"
        stamp = f"performance={record.revision}:{record.active}"
        if record.active and record.source == source:
            return record, stamp
        return None, stamp

    def _current_request(self) -> AvatarRequest:
        config = self._live_config()
        store = self._chat_store_accessor()
        actor = self._actor_scope_accessor()
        session_id = getattr(store, "active_session_id", None) if store else None
        react = resolve_react_character_expressions(config)
        explicit_message_id, explicit_state = (
            self._character_emote_explicit_by_session.get(session_id, (None, None))
        )
        # TASK-22204: fetch the transcript snapshot ONCE and share it across
        # both resolutions below. `messages_for_session` replace-copies every
        # message (after folding live stream buffers), and this method runs on
        # the 0.2 s sync tick; the pre-22204 shape re-fetched it here twice
        # and again inside every `_request_is_current` fence check. The empty
        # snapshot on failure resolves idle exactly like the resolver's own
        # fetch-and-fail-soft path.
        messages: Sequence[Any] = ()
        if react and store is not None and session_id is not None:
            try:
                messages = store.messages_for_session(session_id)
            except Exception:
                messages = ()
        speech = self._read_character_speech()
        if (
            react
            and speech is not None
            and speech.state in {"preparing", "playing", "paused"}
        ):
            replay = next(
                (m for m in messages if m.id == speech.owner.message_id), None
            )
            if replay is not None:
                messages = (replay,)
        selection = resolve_console_expression_selection(
            store,
            session_id,
            react_enabled=react,
            explicit_message_id=explicit_message_id,
            explicit_state=explicit_state,
            messages=messages,
        )
        state = selection.state
        if selection.source in {"idle", "operational"}:
            # Retained from PR #2020: for non-explicit, non-historical sources
            # the legacy resolver still owns the state string (this call is
            # also the seam the avatar tests monkeypatch to drive states). It
            # now reuses the snapshot instead of re-copying the transcript --
            # over one snapshot the two resolutions are provably identical for
            # these sources, because the explicit parameters only alter the
            # streaming+matching branch (source "explicit").
            state = resolve_console_expression_state(
                store, session_id, react_enabled=react, messages=messages
            )
        manual = self._manual_reaction_key(actor) if actor else None
        source: AvatarRequestSource = selection.source
        history_identity = selection.history_identity
        message_id = selection.message_id
        if manual is not None:
            state = "idle"
            source = "manual"
            history_identity = None
            message_id = None
        request: AvatarRequest = (
            actor,
            state,
            manual,
            id(store),
            session_id,
            react,
            resolve_show_character_avatar(config),
            self._current_console_rail_character_name(),
            source,
            message_id,
            history_identity,
            expression_motion_enabled(config, react=react, manual=manual is not None),
            self._console_image_default_mode() or "pixels",
            id(self._character_db_accessor()),
            store.active_session_epoch() if store is not None else None,
        )
        self._latest_built_request = request
        return request

    async def _consume_character_emote_events(self) -> bool:
        """Advance the active feed and paint each eligible live beat in order."""

        async with self._character_emote_lock:
            store = self._chat_store_accessor()
            session_id = getattr(store, "active_session_id", None) if store else None
            if store is None or not isinstance(session_id, str) or not session_id:
                return False
            cursor = self._character_emote_cursor_by_session.get(session_id, 0)
            try:
                events = store.character_emote_events_after(session_id, cursor)
            except (AttributeError, KeyError, TypeError, ValueError):
                return False
            painted = False
            for event in events:
                self._character_emote_cursor_by_session[session_id] = event.sequence
                selection = resolve_console_expression_selection(
                    store,
                    session_id,
                    react_enabled=resolve_react_character_expressions(
                        self._live_config()
                    ),
                    explicit_message_id=event.message_id,
                    explicit_state=event.state,
                )
                if selection.source != "explicit":
                    continue
                self._character_emote_explicit_by_session[session_id] = (
                    event.message_id,
                    event.state,
                )
                actor = self._actor_scope_accessor()
                if actor is not None and self._manual_reaction_key(actor) is None:
                    await self._refresh_avatar_request(force=True)
                    painted = True
            return painted

    def _request_is_current(self, request: AvatarRequest) -> bool:
        """Race fence: is ``request`` still the newest built avatar request?

        TASK-22204: compares against the most recently built request instead
        of re-entering `_current_request` (which re-copied the whole
        transcript per check -- 4-6 copies per repainting 0.2 s tick).
        Source/content freshness remains tick-bound. Cheap profile, actor,
        session, manual and motion facts are rechecked directly, so a blocked
        source lookup cannot paint into a newly selected context. No transcript
        snapshot, image decode or database read belongs in this fence.
        """
        store = self._chat_store_accessor()
        config = self._live_config()
        actor = self._actor_scope_accessor()
        manual = self._manual_reaction_key(actor) if actor else None
        react = resolve_react_character_expressions(config)
        return (
            request == self._latest_built_request
            and self._is_mounted()
            and request[13] == id(self._character_db_accessor())
            and request[0] == actor
            and request[2] == manual
            and request[4]
            == (getattr(store, "active_session_id", None) if store else None)
            and request[14]
            == (store.active_session_epoch() if store is not None else None)
            and request[5] == react
            and request[6] == resolve_show_character_avatar(config)
            and request[11]
            == expression_motion_enabled(config, react=react, manual=manual is not None)
            and request[12] == (self._console_image_default_mode() or "pixels")
        )

    def _invalidate_actor(self, actor_kind: str, actor_id: str) -> None:
        # TASK-22204: the actor's cached identities are no longer
        # trustworthy, so neither is any paint still in flight -- drop the
        # fence baseline; the forced refresh that always follows this call
        # rebuilds it and repaints fresh.
        self._latest_built_request = None
        actor_tokens = (f"actor_kind={actor_kind}", f"actor_id={actor_id}")

        def belongs_to_actor(identity: tuple[str, ...]) -> bool:
            return all(token in identity for token in actor_tokens)

        for identity in tuple(self._console_expression_spec_cache):
            if belongs_to_actor(identity):
                self._console_expression_spec_cache.pop(identity, None)
        active_identity = (
            self._active_character_avatar.get("resolution_cache_identity", ())
            if self._active_character_avatar is not None
            else ()
        )
        if belongs_to_actor(tuple(active_identity)):
            self._active_character_avatar = None
        previous_actor = (
            self._last_console_avatar_scope[0]
            if isinstance(self._last_console_avatar_scope, tuple)
            and self._last_console_avatar_scope
            else None
        )
        if (
            isinstance(previous_actor, tuple)
            and len(previous_actor) == 3
            and previous_actor[1:] == (actor_kind, actor_id)
        ):
            self._last_console_avatar_scope = None
            self._last_console_avatar_request_key = None

    def invalidate_refresh_scope(self) -> None:
        """Force the next tick to repaint after the rail becomes visible."""
        self._last_console_avatar_scope = None
        self._last_console_avatar_request_key = None

    async def _paint(
        self,
        request: AvatarRequest,
        spec: dict | None,
        *,
        name: str | None,
        manual_label: str | None,
        generation: int | None = None,
    ) -> None:
        if not self._request_is_current(request) or (
            generation is not None and generation != self._avatar_refresh_generation
        ):
            return
        if (
            spec is not None
            and spec.get("animation_bytes")
            and self._active_character_avatar is not None
            and self._active_character_avatar.get("animation_bytes")
            and self._last_painted_request == request
            and self._active_character_avatar.get("resolution_cache_identity")
            == spec.get("resolution_cache_identity")
        ):
            return
        if spec is not None:
            spec = dict(
                spec,
                animate=request[11] and not spec.get("suppress_motion", False),
                mode=request[12],
                read_speech=self._read_character_speech,
            )
        self._last_painted_request = request
        self._active_character_avatar = spec
        self._active_character_avatar_name = name

        def is_current() -> bool:
            return (
                self._request_is_current(request)
                and (
                    generation is None or generation == self._avatar_refresh_generation
                )
                and self._active_character_avatar is spec
                and self._active_character_avatar_name == name
            )

        await self._render_character_avatar(
            spec=spec,
            name=name,
            manual_label=manual_label,
            is_current=is_current,
        )

    def sync_radio(self) -> None:
        """Project only this character's owned snapshot, without I/O or a timer."""
        config = self._live_config()
        scope = self._actor_scope_accessor()
        self._render_radio(
            self._read_character_speech(),
            show=resolve_show_character_avatar(config),
            motion=expression_motion_enabled(
                config,
                react=resolve_react_character_expressions(config),
                manual=bool(scope and self._manual_reaction_key(scope)),
            ),
        )

    async def _refresh_active_character_avatar_if_scope_changed(
        self,
        *,
        force: bool = False,
        invalidate_actor: tuple[str, str] | None = None,
    ) -> None:
        """Consume live beats, then resolve one race-fenced avatar request."""
        self.sync_radio()
        if invalidate_actor is not None:
            self._invalidate_actor(*invalidate_actor)
            force = True

        painted_live_event = await self._consume_character_emote_events()
        if painted_live_event:
            return
        await self._refresh_avatar_request(force=force)

    async def _refresh_avatar_request(self, *, force: bool = False) -> None:
        """Resolve and apply the current immutable avatar request."""
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker

        if force:
            self._avatar_refresh_generation += 1
        if not resolve_show_character_avatar(self._live_config()):
            self._active_character_avatar = None
            self._active_character_avatar_name = None
            self._last_console_avatar_scope = None
            self._last_console_avatar_request_key = None
            # TASK-22204: this early return never rebuilds the request, so
            # drop the fence baseline explicitly -- any paint still in flight
            # from before the avatar was hidden must fail its fence check.
            self._latest_built_request = None
            return

        refresh_generation = self._avatar_refresh_generation
        request = self._current_request()

        def current_request() -> bool:
            return (
                refresh_generation == self._avatar_refresh_generation
                and self._request_is_current(request)
            )

        actor_scope, state, manual_key = request[:3]
        source = request[8]
        history_identity = request[10]
        scope = (actor_scope, state, manual_key)
        request_key = (*scope, source, history_identity, request[9], *request[11:])
        if not force and request_key == self._last_console_avatar_request_key:
            return
        self._last_console_avatar_scope = scope
        self._last_console_avatar_request_key = request_key
        name = request[7]
        manual_label = (
            manual_key.rsplit(":", 1)[-1].replace("_", " ").replace("-", " ").title()
            if manual_key
            else None
        )

        if actor_scope is None:
            await self._paint(
                request,
                None,
                name=name,
                manual_label=manual_label,
                generation=refresh_generation,
            )
            return
        _session_id, actor_kind, actor_id = actor_scope
        resolution_state = state
        resolver: Callable[[], Any | None] | None
        if source == "historical" and history_identity is not None:
            if self._resolve_historical_visual_identity is None:
                resolver = None
            else:
                resolver = partial(
                    self._resolve_historical_visual_identity,
                    actor_scope,
                    history_identity,
                )
        else:
            if source == "explicit":
                resolution_state = normalize_expression_key(state) or state
            resolver = partial(
                self._resolve_visual_identity,
                actor_scope,
                resolution_state,
                manual_key,
            )
        try:
            resolution = (
                await asyncio.to_thread(
                    run_finite_local_worker, resolver
                ) if resolver is not None else None
            )
        except Exception:  # noqa: BLE001 -- the 0.2s sync tick must fail soft.
            logger.debug("avatar: expression resolution failed")
            resolution = None
        if not current_request():
            return
        exact_required = source in {"explicit", "historical"}
        exact_available = (
            resolution is not None
            and resolution.image_bytes is not None
            and (
                resolution.resolution_source == "history_immutable"
                if source == "historical"
                else resolution.asset_id is not None
                and resolution.resolved_expression_key == resolution_state
            )
        )
        suppress_performance = exact_required and not exact_available
        if suppress_performance:
            if self._active_character_avatar is not None:
                if self._active_character_avatar.get("performance") is not None:
                    poster = dict(
                        self._active_character_avatar,
                        performance=None,
                        suppress_motion=True,
                    )
                    await self._paint(
                        request,
                        poster,
                        name=name,
                        manual_label=manual_label,
                        generation=refresh_generation,
                    )
                return
            resolution_state = "idle"
            resolver = partial(
                self._resolve_visual_identity, actor_scope, resolution_state, None
            )
            try:
                resolution = await asyncio.to_thread(run_finite_local_worker, resolver)
            except Exception:  # noqa: BLE001 -- base portrait fallback is fail-soft.
                logger.debug("avatar: base resolution failed")
                return
        if resolution is None:
            return
        database = self._character_db_accessor()
        try:
            performance, performance_stamp = await asyncio.to_thread(
                run_finite_local_worker,
                self._read_performance,
                database,
                resolution,
            )
        except Exception:  # noqa: BLE001 - optional attachment failure keeps the source poster.
            logger.debug("avatar: portrait performance unavailable")
            performance, performance_stamp = None, "performance=unavailable"
        if not current_request():
            return
        if suppress_performance:
            performance, performance_stamp = None, "performance=source-unavailable"
        identity = (
            *resolution.cache_identity,
            f"local-profile={id(database)}",
            performance_stamp,
        )
        cached = self._console_expression_spec_cache.get(identity)
        if cached is not None:
            await self._paint(
                request,
                cached,
                name=name,
                manual_label=manual_label,
                generation=refresh_generation,
            )
            return

        _, cache = self._ensure_console_image_view()
        mode = self._console_image_default_mode() or "pixels"
        key = "visual-identity:" + "|".join(identity)
        spec = {
            "actor_kind": actor_kind,
            "actor_id": actor_id,
            "state": state,
            "name": name,
            "mode": mode,
            "pil": None,
            "pixels": None,
            "manual_expression_key": manual_key,
            "suppress_motion": suppress_performance,
            "resolution_cache_identity": identity,
        }
        if actor_kind == "character":
            spec["character_id"] = int(actor_id)
        try:
            if resolution.image_bytes and (
                resolution.is_animated or performance is not None
            ):
                # Keep only immutable bytes and header geometry here. The
                # disposable widget owns bounded frame buffers, never the
                # transcript image cache or the expression-spec LRU.
                size = await asyncio.to_thread(
                    expression_image_size, resolution.image_bytes
                )
                if not current_request():
                    return
                current = (
                    await asyncio.to_thread(
                        run_finite_local_worker, resolver
                    ) if resolver is not None else None
                )
                if (
                    not current_request()
                    or current is None
                    or current.cache_identity != resolution.cache_identity
                ):
                    return
                spec["animation_bytes"] = resolution.image_bytes
                spec["performance"] = performance
                # task-16/F13: playback reuses the resolver's decode via this
                # content identity instead of seek/loading every frame again.
                spec["decode_identity"] = resolution.decode_identity
                spec["image_size"] = size
                if resolution_state != "idle" or manual_key is not None:
                    neutral = await asyncio.to_thread(
                        run_finite_local_worker,
                        self._resolve_visual_identity, actor_scope, "idle", None
                    )
                    if not current_request():
                        return
                    if neutral is not None and neutral.cache_identity != identity:
                        spec["animation_fallback_bytes"] = neutral.image_bytes
                        spec["animation_fallback_identity"] = neutral.decode_identity
                await self._paint(
                    request,
                    spec,
                    name=name,
                    manual_label=manual_label,
                    generation=refresh_generation,
                )
                return
            if resolution.image_bytes:
                ok = await asyncio.to_thread(cache.prepare, key, resolution.image_bytes)
                if not current_request():
                    return
                if ok:
                    spec["pil"] = cache.get_pil(key)
                current = (
                    await asyncio.to_thread(
                        run_finite_local_worker, resolver
                    ) if resolver is not None else None
                )
                if (
                    not current_request()
                    or current is None
                    or current.cache_identity != resolution.cache_identity
                ):
                    return
        except Exception:  # noqa: BLE001 -- sync-tick avatar decode is fail-soft.
            logger.opt(exception=True).debug("avatar: expression decode failed")
            if not current_request():
                return
            # A transient codec/header failure must not become a stable cache hit.
            # Clear the tick key so the unchanged identity retries next sync pass.
            self._last_console_avatar_request_key = None
            await self._paint(
                request,
                spec,
                name=name,
                manual_label=manual_label,
                generation=refresh_generation,
            )
            return
        if not current_request():
            return
        self._console_expression_spec_cache[identity] = spec
        while len(self._console_expression_spec_cache) > _EXPRESSION_SPEC_CACHE_MAX:
            del self._console_expression_spec_cache[
                next(iter(self._console_expression_spec_cache))
            ]
        await self._paint(
            request,
            spec,
            name=name,
            manual_label=manual_label,
            generation=refresh_generation,
        )


__getattr__ = console_widgets.__getattr__
