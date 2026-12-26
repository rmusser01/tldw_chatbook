"""P3c Task 1: active-character rail accessors on ``ChatScreen``.

Resolves the active character ONLY off the live native Console session
(``_active_native_console_session().character_id`` / ``.character_name`` --
#754 sets these at Start-Chat, on DB-resume, and on screen-state restore);
never from the legacy ``app.current_chat_*`` reactives (the documented
Console<->Library split-brain -- see
``Tests/UI/test_console_dictionaries_attach.py``).

Uses the same ``_bare_console_screen`` pattern as
``Tests/UI/test_console_native_chat_flow.py``: builds a native-console
screen shell directly (bypassing ``ChatScreen.__init__``, which requires a
mounted Textual app), so these are plain, fast unit-level checks rather than
a full pilot-driven screen.
"""

import asyncio
import threading
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import get_args
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from PIL import Image as PILImage
from textual.app import ComposeResult
from textual.widgets import Static

import tldw_chatbook.UI.Console_Modules.session as session_module

# Harness apps load the consolidated widget CSS the real app loads
# (TASK-15450); without it the widgets under test mount unstyled.
from Tests.UI.consolidated_css import BUNDLED_STYLESHEET, ConsolidatedCSSApp
from Tests.UI.console_fixture_ownership import owned_console_apps  # noqa: F401
from Tests.UI.console_rail_section_helpers import open_rail_section
from Tests.UI.pump_probe import completed_console_sync, until
from Tests.UI.test_console_native_chat_flow import _configure_native_ready_console
from Tests.UI.test_destination_shells import _build_test_app, _wait_for_selector
from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import (
    ConsoleHarness,
)
from tldw_chatbook.Character_Chat.visual_identity import (
    VisualIdentityPublicationResult,
    VisualIdentityResolution,
)
from tldw_chatbook.Character_Chat.emote_directives import (
    CharacterEmoteAssetReference,
    CharacterEmoteRunSnapshot,
)
from tldw_chatbook.Chat.console_chat_store import ConsoleChatSession, ConsoleChatStore
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.UI.Console_Modules.character import ConsoleCharacterController
import tldw_chatbook.UI.Console_Modules.character as character_module
from tldw_chatbook.UI.Console_Modules.retrieval import ConsoleRetrievalController
from tldw_chatbook.UI.Console_Modules.session import (
    CharacterSessionPromptSeed,
    ConsoleSessionController,
)
from tldw_chatbook.UI.Screens.chat_screen import ChatScreen
from tldw_chatbook.UI.Screens.personas_screen import PersonasScreen
from tldw_chatbook.Widgets.Console.console_image_viewer_modal import ClickableAvatarBox
from tldw_chatbook.Widgets.Console.console_reaction_picker_modal import (
    ConsoleReactionPickerModal,
    ReactionOption,
)

pytestmark = pytest.mark.bootstrap_profile


async def _refresh_avatar(screen, **kwargs) -> None:
    """Refresh the active avatar; return once idle with a current request.

    The Console's own sync refreshes it too. One that already claimed the
    repaint makes this call return before anything is painted. And when the
    saved display mode loads during the call, its paint is dropped as outdated
    and the next sync paints instead. Nothing awaits between the first check
    and the call. This does not prove a paint: some requests paint nothing.
    """
    character = screen._character

    def idle() -> bool:
        return not screen._console_sync_in_progress

    def done() -> bool:
        newest = character._latest_built_request
        return idle() and (newest is None or character._request_is_current(newest))

    assert await until(idle, 10)
    await character._refresh_active_character_avatar_if_scope_changed(**kwargs)
    assert await until(done, 10), character._latest_built_request


async def _avatar_fit_settled(screen, left_rail, monkeypatch) -> None:
    """Return once one more layout pass finds nothing left to fit.

    A resize still due counts as a new source, so a pass the caller runs next
    would apply it. Nothing awaits after the last pass here. The Console's own
    chat-list refresh stays stopped: changed rows would call for another fit.
    """

    def geometry():
        return (
            left_rail.character_avatar_box,
            left_rail._character_avatar_controls_geometry,
            # A pass that flips this returns before it measures the controls.
            left_rail.query_one("PortraitRadio").has_class("voice-compact"),
        )

    bounded = screen.query_one("#console-bounded-section-character")
    body = screen.query_one("#console-rail-section-body-character")
    holder = screen.query_one("#console-character-avatar", ClickableAvatarBox)
    browser = screen.query_one("#console-character-context")
    context = screen._character_context
    monkeypatch.setattr(context, "refresh", AsyncMock())

    def settled() -> bool:
        if context.state.loading or browser._render_tasks:
            return False
        if (
            tuple(holder.outer_size) != left_rail.character_avatar_box
            or bounded.desired_content_lines != body.virtual_region_with_margin.height
        ):
            # Not laid out or not measured yet: a pass would fit stale sizes.
            # The rail can leave redrawn rows unmeasured (TASK-49831), so ask.
            left_rail.request_allocation_reconcile()
            return False
        before = geometry()
        left_rail._reconcile_character_avatar_geometry()
        return before[0] is not None and geometry() == before

    assert await until(settled, 10), geometry()


def _avatar_png(color: tuple[int, int, int]) -> bytes:
    output = BytesIO()
    PILImage.new("RGB", (32, 32), color).save(output, format="PNG")
    return output.getvalue()


def test_avatar_request_source_types_manual_at_the_display_override_boundary() -> None:
    source_type = getattr(character_module, "AvatarRequestSource", None)

    assert source_type is not None
    assert set(get_args(source_type)) == {
        "idle",
        "operational",
        "explicit",
        "historical",
        "manual",
    }


def _resolution(
    character_id: int,
    *,
    requested: str,
    manual: str | None,
    source: str,
    identity_suffix: str,
    image: bytes | None,
) -> VisualIdentityResolution:
    return VisualIdentityResolution(
        actor_kind="character",
        actor_id=str(character_id),
        requested_expression_key=requested,
        manual_expression_key=manual,
        resolved_expression_key=manual or requested,
        pack_id=1,
        pack_version_id=1,
        asset_id=1,
        expression_id=None,
        storage_source="builtin",
        storage_relpath=None,
        content_type="image/png" if image else None,
        is_animated=False,
        resolution_source=source,
        fallback_reason="none",
        cache_identity=(
            "visual-identity-v1",
            "actor_kind=character",
            f"actor_id={character_id}",
            f"requested={requested}",
            f"manual={manual or ''}",
            f"source={source}",
            identity_suffix,
        ),
        image_bytes=image,
    )


def _bare_console_screen(store: ConsoleChatStore) -> ChatScreen:
    """Build a screen shell around the real character-controller seam."""
    screen = ChatScreen.__new__(ChatScreen)
    screen._retrieval = object.__new__(ConsoleRetrievalController)
    screen._retrieval._capture_console_staged_rag = AsyncMock()
    screen._retrieval._current_conversation_id = lambda: (
        screen._character._current_console_rail_conversation_id()
    )

    def active_session():
        active_id = store.active_session_id
        return next(
            (session for session in store.sessions() if session.id == active_id),
            None,
        )

    screen._character = ConsoleCharacterController(
        app_config_accessor=lambda: {},
        chat_store_accessor=lambda: store,
        active_native_session_accessor=active_session,
        current_conversation_id_accessor=lambda: None,
        character_db_accessor=lambda: None,
        ensure_chat_store=lambda: store,
        provider_readiness_config_accessor=lambda: {},
        default_session_settings=lambda: SimpleNamespace(),
        set_active_workspace_for_session=lambda _session_id: None,
        swap_session_character=lambda *_args, **_kwargs: False,
        sync_temporary_chip=lambda: None,
        sync_native_chat_ui=AsyncMock(),
        notify=lambda *_args, **_kwargs: None,
        actor_scope_accessor=lambda: None,
        manual_reaction_key=lambda _scope: None,
        resolve_visual_identity=lambda *_args: None,
        resolve_historical_visual_identity=lambda *_args: None,
        ensure_console_image_view=lambda: (None, None),
        console_image_default_mode=lambda: None,
        is_mounted=lambda: False,
        render_character_avatar=AsyncMock(),
        speech_presentation=lambda: None,
        render_radio=lambda *_args, **_kwargs: None,
    )
    return screen


def _store_with_session(session: ConsoleChatSession) -> ConsoleChatStore:
    store = ConsoleChatStore()
    store.restore_state(
        sessions=[session],
        messages_by_session={session.id: []},
        active_session_id=session.id,
    )
    return store


def test_current_console_rail_character_id_reads_active_session():
    session = ConsoleChatSession(
        id="session-a",
        runtime_backend="local",
        assistant_kind="character",
        assistant_id="7",
        character_id=7,
        character_name="Ada",
    )
    screen = _bare_console_screen(_store_with_session(session))

    assert screen._character._current_console_rail_character_id() == 7
    assert screen._character._current_console_rail_character_name() == "Ada"


def test_current_console_rail_character_id_none_for_generic_session():
    session = ConsoleChatSession(id="session-a")
    screen = _bare_console_screen(_store_with_session(session))

    assert screen._character._current_console_rail_character_id() is None
    assert screen._character._current_console_rail_character_name() is None


def test_p3c_leaves_dictionary_scope_ids_unchanged():
    """Pin: P3c must NOT make ``_active_console_dictionary_scope_ids``
    character-aware -- that would change the dictionary/world-book "what's
    in play" content it feeds. ``character_id`` stays ``None`` there even
    for a character-bound native session.
    """
    session = ConsoleChatSession(
        id="session-a",
        runtime_backend="local",
        assistant_kind="character",
        assistant_id="7",
        character_id=7,
        character_name="Ada",
        persisted_conversation_id="conv-1",
    )
    screen = _bare_console_screen(_store_with_session(session))

    conversation_id, character_id = (
        screen._retrieval._active_console_dictionary_scope_ids()
    )
    assert conversation_id == "conv-1"
    assert character_id is None


# --- P3c Task 2: config-gated "Character" rail section ----------------------
#
# `_build_character_avatar_widget` is a T2 stub -- it only renders the
# text/empty state from a cache spec; T3 extends it with real image
# rendering. The rail section itself composes reading only
# `self._active_character_avatar` / `_active_character_avatar_name`, which
# T2 always seeds empty in `__init__` -- T3 wires the real active-character
# lookup that fills them. So the "with character" fixture below only needs
# to exercise the default-config (`show_character_avatar` True) path, not an
# actually character-bound session.


def test_build_character_avatar_widget_empty_state_no_spec():
    """TASK-23194: with no character, the avatar area says nothing.

    `#console-character-name` already renders "No character in this chat".
    The placeholder used to render the SAME sentence directly above it, so
    the rail spent two of its scarcest rows saying one thing twice. The
    widget stays mounted -- callers query its id -- but paints nothing.
    """
    screen = _bare_console_screen(ConsoleChatStore())
    widget = screen._build_character_avatar_widget(None)
    assert str(widget.renderable) == ""
    assert widget.styles.display == "none"


def test_build_character_avatar_widget_spec_without_image():
    screen = _bare_console_screen(ConsoleChatStore())
    widget = screen._build_character_avatar_widget(
        {"character_id": 7, "name": "Ada", "pil": None, "pixels": None}
    )
    assert str(widget.renderable) == "no avatar"


def test_build_character_avatar_widget_pixels_failure_falls_back_to_text(monkeypatch):
    """FIX A: `_build_character_avatar_widget` must NEVER raise, even when the
    ``rich_pixels`` build fails. It is reached from
    ``_render_character_avatar_into_section``, which runs outside
    ``_refresh_active_character_avatar_if_scope_changed``'s try/except -- and
    that refresh itself must never raise into the 0.2s Console sync poll. A
    decode/build failure here must degrade to the same text placeholder as
    the no-image case, not propagate.
    """
    from PIL import Image as PILImage

    from tldw_chatbook.Utils import mosaic_render

    def _boom(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(mosaic_render, "mosaic_from_image", _boom)

    screen = _bare_console_screen(ConsoleChatStore())
    spec = {
        "character_id": 7,
        "name": "Ada",
        "mode": "pixels",  # skip the graphics branch, hit the pixels fallback
        "pil": PILImage.new("RGB", (32, 32), (200, 10, 10)),
        "pixels": None,
    }

    widget = screen._build_character_avatar_widget(spec)  # must not raise

    assert isinstance(widget, Static)
    assert str(widget.renderable) == "no avatar"


@pytest_asyncio.fixture
async def console_screen_with_character():
    """Mounted Console screen under the default config (avatar rail on)."""
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)
    async with host.run_test(size=(180, 48)) as pilot:
        screen = host.screen_stack[-1]
        await _wait_for_selector(screen, pilot, "#console-rail-section-header-details")
        yield screen


def _set_chat_images_setting(app, key: str, value) -> None:
    """Set a `[chat.images]` value where the shipping app actually reads it.

    task-15270. These tests used to assign ``app.app_config["chat"]``
    wholesale, which only worked against the old three-key test config:
    `console_image_view._chat_images_config` prefers the RAW TOML nested
    under ``COMPREHENSIVE_CONFIG_RAW`` whenever the snapshot carries it --
    and every real `load_settings()` snapshot does -- falling back to the top
    level only when it does not. So the same edit in the shipping app would
    have been ignored, and these tests were pinning the fallback shape rather
    than the one a user has. Write both, raw nest first.
    """
    raw = app.app_config.setdefault("COMPREHENSIVE_CONFIG_RAW", {})
    raw.setdefault("chat", {}).setdefault("images", {})[key] = value
    app.app_config.setdefault("chat", {}).setdefault("images", {})[key] = value


@pytest_asyncio.fixture
async def console_screen_avatar_off():
    """Mounted Console screen with ``chat.images.show_character_avatar`` off."""
    app = _build_test_app()
    _configure_native_ready_console(app)
    _set_chat_images_setting(app, "show_character_avatar", False)
    host = ConsoleHarness(app)
    async with host.run_test(size=(180, 48)) as pilot:
        screen = host.screen_stack[-1]
        await _wait_for_selector(screen, pilot, "#console-rail-section-header-details")
        yield screen


@pytest_asyncio.fixture
async def console_screen_generic():
    """Mounted Console screen, default config, generic (no-character) session."""
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)
    async with host.run_test(size=(180, 48)) as pilot:
        screen = host.screen_stack[-1]
        await _wait_for_selector(screen, pilot, "#console-rail-section-header-details")
        yield screen


@pytest.mark.asyncio
async def test_character_section_composes_when_config_on(
    console_screen_with_character,
):
    screen = (
        console_screen_with_character  # config default -> show_character_avatar True
    )
    assert screen.query("#console-rail-section-body-character")  # section present
    assert screen.query("#console-character-name")


@pytest.mark.asyncio
async def test_character_section_remains_when_avatar_config_off(
    console_screen_avatar_off,
):
    # The image preference cannot remove the Character navigation surface.
    screen = console_screen_avatar_off
    assert screen.query("#console-rail-section-body-character")
    assert screen.query("#console-character-identity")
    assert screen.query_one("#console-character-avatar-frame").styles.display == "none"


@pytest.mark.asyncio
async def test_character_section_empty_state_for_generic_session(
    console_screen_generic,
):
    screen = console_screen_generic
    identity = screen.query_one("#console-character-identity")
    assert "No current character" in str(identity.renderable)
    assert not screen.query_one("#console-character-name").display


@pytest.mark.asyncio
async def test_initial_and_recomposed_avatar_caption_treat_rich_tags_as_literal(
    console_screen_with_character,
):
    screen = console_screen_with_character
    raw_initial = "Nyx\n\t\x00[/broken]"
    screen._active_character_avatar_name = raw_initial

    await screen.recompose()
    initial = screen.query_one("#console-character-name", Static)
    initial_visual = initial.visual
    assert initial._render_markup is False
    assert initial_visual.plain == "Nyx ?[/broken]"
    assert "\n" not in initial_visual.plain
    assert "\t" not in initial_visual.plain

    raw_recomposed = "Lady\t[bold]Nyx[/bold]"
    screen._active_character_avatar_name = raw_recomposed
    await screen.recompose()
    recomposed = screen.query_one("#console-character-name", Static)
    assert recomposed._render_markup is False
    assert recomposed.visual.plain == "Lady [bold]Nyx[/bold]"
    assert screen._active_character_avatar_name == raw_recomposed


# --- P3c Task 3: avatar cache + scope-guarded off-thread refresh + render ---
#
# Real screen + real ``CharactersRAGDB``: only a real DB round-trip proves
# `_refresh_active_character_avatar_if_scope_changed` genuinely decodes the
# stored character-card image bytes into the cache (a fake DB can't catch a
# broken `get_character_card_by_id(...)["image"]` read, and a fake cache
# can't catch a broken `ConsoleImageRenderCache.prepare` call).


@pytest.fixture
def avatar_db(tmp_path):
    db = CharactersRAGDB(tmp_path / "console_character_avatar.db", "test-client")
    yield db
    db.close_connection()


@pytest_asyncio.fixture
async def console_screen_with_db(avatar_db, request):
    """Mounted Console screen wired to a real ``CharactersRAGDB``."""
    app = _build_test_app()
    _configure_native_ready_console(app)
    request.getfixturevalue("owned_console_apps")(app.console_runtime, avatar_db)
    app.chachanotes_db = avatar_db
    host = ConsoleHarness(app)
    async with host.run_test(size=(180, 48)) as pilot:
        screen = host.screen_stack[-1]
        await _wait_for_selector(screen, pilot, "#console-rail-section-header-details")
        # TASK-23193 ships Character closed; these tests read its geometry.
        # Let the reopened body finish its allocation pass before yielding --
        # a body that is open but not yet laid out still measures 0 columns.
        await open_rail_section(screen, pilot, "character")
        for _ in range(10):
            if screen.query_one(
                "#console-rail-section-body-character"
            ).content_size.width:
                break
            await pilot.pause(0.1)
        yield app, screen, avatar_db


@pytest_asyncio.fixture
async def console_screen_with_db_and_pilot(avatar_db, request):
    """Mounted real Character rail plus Pilot for post-refresh geometry checks."""

    class CharacterGeometryHarness(ConsoleHarness):
        """Load the same app-tier bundle that owns production rail geometry."""

        CSS_PATH = str(BUNDLED_STYLESHEET)

    app = _build_test_app()
    _configure_native_ready_console(app)
    request.getfixturevalue("owned_console_apps")(app.console_runtime, avatar_db)
    app.chachanotes_db = avatar_db
    _set_chat_images_setting(app, "default_render_mode", "pixels")
    host = CharacterGeometryHarness(app)
    async with host.run_test(size=(180, 72)) as pilot:
        screen = host.screen_stack[-1]
        await _wait_for_selector(screen, pilot, "#console-rail-section-header-details")
        # TASK-23193 ships Character closed; these tests measure its geometry.
        await open_rail_section(screen, pilot, "character")
        yield app, screen, avatar_db, pilot


@pytest_asyncio.fixture
async def console_screen_with_db_avatar_off(avatar_db, request):
    """Mounted Console screen wired to a real DB, with the avatar rail
    section config-off (``chat.images.show_character_avatar = False``).
    """
    app = _build_test_app()
    _configure_native_ready_console(app)
    request.getfixturevalue("owned_console_apps")(app.console_runtime, avatar_db)
    app.chachanotes_db = avatar_db
    _set_chat_images_setting(app, "show_character_avatar", False)
    host = ConsoleHarness(app)
    async with host.run_test(size=(180, 48)) as pilot:
        screen = host.screen_stack[-1]
        await _wait_for_selector(screen, pilot, "#console-rail-section-header-details")
        yield app, screen, avatar_db


def _set_active_console_character(screen, character_id, character_name) -> None:
    """Bind the active native Console session to a character (or clear it)."""
    session = screen._session._active_native_console_session()
    assert session is not None, "no active native Console session"
    session.character_id = character_id
    session.character_name = character_name
    session.runtime_backend = "local"
    session.assistant_authority_id = None
    if type(character_id) is int and character_id > 0:
        session.assistant_kind = "character"
        session.assistant_id = str(character_id)
    else:
        session.assistant_kind = "generic"
        session.assistant_id = "console"


@pytest.mark.asyncio
async def test_refresh_populates_avatar_cache_and_mounts(console_screen_with_db):
    app, screen, db = console_screen_with_db
    from PIL import Image as PILImage
    from io import BytesIO

    buf = BytesIO()
    PILImage.new("RGB", (32, 32), (200, 10, 10)).save(buf, format="PNG")
    char_id = db.add_character_card({"name": "Ada", "image": buf.getvalue()})
    _set_active_console_character(screen, char_id, "Ada")

    await _refresh_avatar(screen)
    assert screen._active_character_avatar is not None
    assert screen._active_character_avatar.get("character_id") == char_id
    assert (
        screen._active_character_avatar.get("pil") is not None
        or screen._active_character_avatar.get("pixels") is not None
    )

    # FIX B: prove the widget actually landed in the DOM (not just the
    # cached spec dict) right after the refresh awaits the mount.
    holder = screen.query_one("#console-character-avatar")
    mounted_ids = {child.id for child in holder.children}
    assert "console-character-avatar-image" in mounted_ids

    # unchanged scope -> no re-fetch (spy the DB fetch)
    calls = []
    orig = screen._character._fetch_character_card_for_avatar
    screen._character._fetch_character_card_for_avatar = lambda cid: (
        calls.append(cid),
        orig(cid),
    )[1]
    await _refresh_avatar(screen)
    assert calls == []  # scope guard short-circuits before any fetch


@pytest.mark.asyncio
async def test_refresh_clears_avatar_for_generic_session(console_screen_with_db):
    app, screen, db = console_screen_with_db
    _set_active_console_character(screen, None, None)
    await _refresh_avatar(screen)
    assert screen._active_character_avatar is None


@pytest.mark.asyncio
async def test_refresh_never_raises_on_bad_image(console_screen_with_db):
    app, screen, db = console_screen_with_db
    char_id = db.add_character_card({"name": "Bad", "image": b"not-an-image"})
    _set_active_console_character(screen, char_id, "Bad")
    await _refresh_avatar(screen)  # must not raise
    # decode failed -> empty/text spec, name still set
    assert screen._active_character_avatar_name == "Bad"


@pytest.mark.asyncio
async def test_refresh_never_raises_when_mount_fails(
    console_screen_with_db, monkeypatch
):
    """Whole-branch review, FIX 1: `_render_character_avatar_into_section`'s
    ``holder.mount(...)`` runs outside `_refresh_active_character_avatar_if_
    scope_changed`'s own try/except, at two call sites, and that refresh runs
    unconditionally on every 0.2s Console sync tick -- some worker dispatch
    sites run with ``exit_on_error=True``, so an escaping mount failure (e.g.
    a transient layout race on a session-switch/resume tick) could crash the
    app. The refresh must never raise even when the mount itself blows up.
    """
    app, screen, db = console_screen_with_db
    from PIL import Image as PILImage
    from io import BytesIO

    buf = BytesIO()
    PILImage.new("RGB", (32, 32), (200, 10, 10)).save(buf, format="PNG")
    char_id = db.add_character_card({"name": "Ada", "image": buf.getvalue()})
    _set_active_console_character(screen, char_id, "Ada")

    holder = screen.query_one("#console-character-avatar")

    async def _boom(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(holder, "mount", _boom)

    await _refresh_avatar(screen)  # must not raise


# --- P3c Task 4: wire the refresh into the Console sync tick -----------------
#
# Unlike `test_refresh_populates_avatar_cache_and_mounts` above (which calls
# `_refresh_active_character_avatar_if_scope_changed` directly), this proves
# the wire: the real Console sync entrypoint `_sync_native_console_chat_ui`
# -- the same tick that already refreshes the dictionary/world-book "what's
# in play" summaries -- also refreshes the character avatar.


@pytest.mark.asyncio
async def test_sync_tick_refreshes_avatar(console_screen_with_db):
    app, screen, db = console_screen_with_db
    from PIL import Image as PILImage
    from io import BytesIO

    buf = BytesIO()
    PILImage.new("RGB", (32, 32), (200, 10, 10)).save(buf, format="PNG")
    char_id = db.add_character_card({"name": "Ada", "image": buf.getvalue()})
    _set_active_console_character(screen, char_id, "Ada")

    # A coalesced call returns False while an earlier sync owns the screen.
    # Observe completion through the same real entrypoint before reading pixels.
    await completed_console_sync(screen)

    assert screen._active_character_avatar is not None
    assert screen._active_character_avatar_name == "Ada"
    name = screen.query_one("#console-character-name")
    assert "Ada" in str(name.renderable)


@pytest.mark.asyncio
async def test_avatar_caption_projects_raw_character_name_to_one_line(
    console_screen_with_db,
):
    _app, screen, db = console_screen_with_db
    raw_name = "Nyx\n\tAdmin\x00[/bold]"
    char_id = db.add_character_card({"name": raw_name})
    _set_active_console_character(screen, char_id, raw_name)

    await _refresh_avatar(screen)

    caption = screen.query_one("#console-character-name")
    assert str(caption.renderable) == "Nyx Admin?[/bold]"
    assert screen._active_character_avatar_name == raw_name
    assert screen._session._active_native_console_session().character_name == raw_name


# --- Whole-branch review fixes (P3c) -----------------------------------------


@pytest.mark.asyncio
async def test_refresh_skips_db_fetch_when_config_off(
    console_screen_with_db_avatar_off,
):
    """Whole-branch review, FIX 2: per the spec's Error-handling section,
    `_refresh_active_character_avatar_if_scope_changed` must early-return
    when `resolve_show_character_avatar(...)` is False -- the rail section
    isn't even composed in that case, so the off-thread DB fetch + PIL
    decode must not run at all.
    """
    app, screen, db = console_screen_with_db_avatar_off
    from PIL import Image as PILImage
    from io import BytesIO

    buf = BytesIO()
    PILImage.new("RGB", (32, 32), (200, 10, 10)).save(buf, format="PNG")
    char_id = db.add_character_card({"name": "Ada", "image": buf.getvalue()})
    _set_active_console_character(screen, char_id, "Ada")

    calls = []
    orig = screen._character._fetch_character_card_for_avatar
    screen._character._fetch_character_card_for_avatar = lambda cid: (
        calls.append(cid),
        orig(cid),
    )[1]

    await _refresh_avatar(screen)

    assert calls == []  # config-off short-circuits before any DB fetch
    assert screen._active_character_avatar is None


@pytest.mark.asyncio
async def test_refresh_repopulates_after_config_toggle_off_then_on(
    console_screen_with_db,
):
    """Qodo #782-3 regression: the config-off branch clears the cache AND must
    invalidate the scope guard, otherwise re-enabling the feature without
    changing the active character hits the scope-equality early-return and the
    Character section sticks in the empty state forever.
    """
    app, screen, db = console_screen_with_db
    from PIL import Image as PILImage
    from io import BytesIO

    buf = BytesIO()
    PILImage.new("RGB", (32, 32), (10, 180, 60)).save(buf, format="PNG")
    char_id = db.add_character_card({"name": "Ada", "image": buf.getvalue()})
    _set_active_console_character(screen, char_id, "Ada")

    # (1) feature on (default): populates + records scope (char_id,)
    await _refresh_avatar(screen)
    assert screen._active_character_avatar is not None

    # (2) toggle off: clears the cache AND invalidates the scope guard
    _set_chat_images_setting(app, "show_character_avatar", False)
    await _refresh_avatar(screen)
    assert screen._active_character_avatar is None
    assert screen._last_console_avatar_scope is None  # guard invalidated

    # (3) toggle back on, SAME character: must repopulate (was stuck empty pre-fix)
    _set_chat_images_setting(app, "show_character_avatar", True)
    await _refresh_avatar(screen)
    assert screen._active_character_avatar is not None
    assert screen._active_character_avatar.get("character_id") == char_id


# --- P3d-1 Task 3: reactive avatar scope (character_id, state) --------------
#
# Widens the P3c `(character_id,)` scope guard to `(character_id, state)` so
# the avatar swaps as the character thinks/speaks/errors, and adds a
# per-state decode cache so revisiting a state already seen this session is
# served instantly.


@pytest.mark.asyncio
async def test_avatar_swaps_across_expression_states(
    console_screen_with_db, monkeypatch
):
    app, screen, db = console_screen_with_db
    from PIL import Image as PILImage
    from io import BytesIO

    def _png(color):
        buf = BytesIO()
        PILImage.new("RGB", (32, 32), color).save(buf, format="PNG")
        return buf.getvalue()

    char_id = db.add_character_card({"name": "Ada", "image": _png((10, 10, 10))})
    db.set_character_expression_image(char_id, "speaking", _png((0, 200, 0)))
    _set_active_console_character(screen, char_id, "Ada")

    # Drive the derived state directly (the pure resolver is unit-tested separately);
    # here we assert the refresh reacts to the state it computes.
    import tldw_chatbook.UI.Console_Modules.character as cs

    state_box = {"v": "idle"}
    monkeypatch.setattr(
        cs, "resolve_console_expression_state", lambda *a, **k: state_box["v"]
    )

    state_box["v"] = "idle"
    await _refresh_avatar(screen)
    assert screen._active_character_avatar is not None
    assert screen._last_console_avatar_scope[0][2] == str(char_id)
    assert screen._last_console_avatar_scope[1:] == ("idle", None)

    state_box["v"] = "speaking"
    await _refresh_avatar(screen)
    assert screen._last_console_avatar_scope[1:] == ("speaking", None)

    # Revisiting a state is served from the per-state cache (no re-decode).
    assert (
        screen._active_character_avatar["resolution_cache_identity"]
        in screen._console_expression_spec_cache
    )


def _arm_live_emotes(screen, character_id: int, *states: str):
    store = screen._console_chat_controller.store
    session_id = store.active_session_id
    assistant = store.append_message(
        session_id,
        role=ConsoleMessageRole.ASSISTANT,
        content="",
    )
    store.begin_character_emote_capture(
        assistant.id,
        CharacterEmoteRunSnapshot(
            actor_id=character_id,
            pack_id=11,
            pack_version_id=13,
            states=tuple(states),
            assets=tuple(
                CharacterEmoteAssetReference(
                    state=state,
                    expression_key=(
                        state if state in {"happy", "sad"} else f"custom:{state}"
                    ),
                    asset_id=index,
                )
                for index, state in enumerate(states, start=17)
            ),
        ),
    )
    store.append_stream_chunk(
        assistant.id,
        "".join(f"Emote: {state}\n" for state in states),
    )
    return store, assistant


@pytest.mark.asyncio
async def test_live_emote_feed_paints_every_event_in_stream_order(
    console_screen_with_db,
):
    _app, screen, db = console_screen_with_db
    character_id = db.add_character_card({"name": "Ada"})
    _set_active_console_character(screen, character_id, "Ada")
    store, assistant = _arm_live_emotes(screen, character_id, "happy", "sad")
    painted_states: list[str] = []

    def resolve(_scope, state, _manual):
        return _resolution(
            character_id,
            requested=state,
            manual=None,
            source="pack_explicit",
            identity_suffix=f"sha256={state}",
            image=_avatar_png((20, 30, 40)),
        )

    async def render(**kwargs):
        painted_states.append(kwargs["spec"]["state"])

    screen._character._resolve_visual_identity = resolve
    screen._character._render_character_avatar = render

    await _refresh_avatar(screen)

    assert painted_states == ["happy", "sad"]
    events = store.character_emote_events_after(store.active_session_id, 0)
    assert (
        screen._character._character_emote_cursor_by_session[store.active_session_id]
        == events[-1].sequence
    )
    assert screen._character._character_emote_explicit_by_session[
        store.active_session_id
    ] == (assistant.id, "sad")


@pytest.mark.asyncio
async def test_manual_override_advances_live_emote_feed_without_repainting(
    console_screen_with_db,
):
    _app, screen, db = console_screen_with_db
    character_id = db.add_character_card({"name": "Ada"})
    _set_active_console_character(screen, character_id, "Ada")
    actor_scope = screen._session._current_visual_identity_actor_scope()
    screen._session._set_manual_reaction(actor_scope, "custom:relief")
    screen._character._resolve_visual_identity = lambda _scope, state, manual: (
        _resolution(
            character_id,
            requested=state,
            manual=manual,
            source="pack_manual",
            identity_suffix="sha256=manual",
            image=_avatar_png((60, 70, 80)),
        )
    )
    await _refresh_avatar(screen)
    original_identity = screen._active_character_avatar["resolution_cache_identity"]
    render = AsyncMock()
    screen._character._render_character_avatar = render
    store, assistant = _arm_live_emotes(screen, character_id, "happy", "sad")

    await _refresh_avatar(screen)

    render.assert_not_awaited()
    assert (
        screen._active_character_avatar["resolution_cache_identity"]
        == original_identity
    )
    assert screen._character._character_emote_explicit_by_session[
        store.active_session_id
    ] == (assistant.id, "sad")
    assert (
        screen._character._character_emote_cursor_by_session[store.active_session_id]
        == store.character_emote_events_after(store.active_session_id, 0)[-1].sequence
    )


@pytest.mark.parametrize("failure", ("missing", "raises"))
@pytest.mark.asyncio
async def test_unavailable_live_explicit_asset_retains_current_portrait(
    console_screen_with_db,
    failure,
):
    _app, screen, db = console_screen_with_db
    character_id = db.add_character_card({"name": "Ada"})
    _set_active_console_character(screen, character_id, "Ada")

    def resolve(_scope, state, manual):
        if state == "custom:smug":
            if failure == "raises":
                raise RuntimeError("resolver unavailable")
            return replace(
                _resolution(
                    character_id,
                    requested=state,
                    manual=manual,
                    source="card_portrait",
                    identity_suffix="sha256=fallback",
                    image=_avatar_png((90, 90, 90)),
                ),
                pack_id=None,
                pack_version_id=None,
                asset_id=None,
            )
        return _resolution(
            character_id,
            requested=state,
            manual=manual,
            source="pack_operational",
            identity_suffix="sha256=base",
            image=_avatar_png((30, 30, 30)),
        )

    screen._character._resolve_visual_identity = resolve
    await _refresh_avatar(screen)
    original_identity = screen._active_character_avatar["resolution_cache_identity"]
    render = AsyncMock()
    screen._character._render_character_avatar = render
    _arm_live_emotes(screen, character_id, "smug")

    await _refresh_avatar(screen)

    render.assert_not_awaited()
    assert (
        screen._active_character_avatar["resolution_cache_identity"]
        == original_identity
    )


@pytest.mark.asyncio
async def test_completed_history_restores_one_final_identity_without_replaying_beats(
    console_screen_with_db,
):
    _app, screen, db = console_screen_with_db
    character_id = db.add_character_card({"name": "Ada"})
    _set_active_console_character(screen, character_id, "Ada")
    store, assistant = _arm_live_emotes(screen, character_id, "happy", "sad")
    store.mark_message_complete(assistant.id)
    history_calls = []

    def resolve_history(_scope, identity):
        history_calls.append(identity)
        return _resolution(
            character_id,
            requested=identity.expression_key,
            manual=None,
            source="history_immutable",
            identity_suffix=f"asset_id={identity.asset_id}",
            image=_avatar_png((100, 110, 120)),
        )

    painted_states: list[str] = []

    async def render(**kwargs):
        painted_states.append(kwargs["spec"]["state"])

    screen._character._resolve_historical_visual_identity = resolve_history
    screen._character._resolve_visual_identity = lambda *_args: (_ for _ in ()).throw(
        AssertionError("history must not walk the current resolver")
    )
    screen._character._render_character_avatar = render

    await _refresh_avatar(screen)

    assert painted_states == ["sad"]
    assert {identity.expression_key for identity in history_calls} == {"sad"}
    assert screen._character._character_emote_explicit_by_session == {}
    assert (
        screen._character._character_emote_cursor_by_session[store.active_session_id]
        == store.character_emote_events_after(store.active_session_id, 0)[-1].sequence
    )


@pytest.mark.asyncio
async def test_expression_state_falls_back_to_idle_image(
    console_screen_with_db, monkeypatch
):
    app, screen, db = console_screen_with_db
    from PIL import Image as PILImage
    from io import BytesIO

    buf = BytesIO()
    PILImage.new("RGB", (32, 32), (5, 5, 5)).save(buf, format="PNG")
    char_id = db.add_character_card(
        {"name": "Ada", "image": buf.getvalue()}
    )  # idle image only
    _set_active_console_character(screen, char_id, "Ada")
    import tldw_chatbook.UI.Console_Modules.character as cs

    monkeypatch.setattr(
        cs, "resolve_console_expression_state", lambda *a, **k: "thinking"
    )

    await _refresh_avatar(screen)  # no thinking image -> idle image
    assert (
        screen._active_character_avatar is not None
    )  # rendered the idle fallback, did not crash
    assert screen._last_console_avatar_scope[1:] == ("thinking", None)


# --- P3d-1 Task 3 review fixes ------------------------------------------------


@pytest.mark.asyncio
async def test_expression_spec_cache_is_bounded(console_screen_with_db, monkeypatch):
    """Review FIX 1: ``_console_expression_spec_cache`` is written on every
    new ``(character_id, state)`` decode and never evicted -- over a long
    session visiting many characters this retains unbounded ``PILImage.Image``
    references (the ``_console_image_cache`` render LRU does NOT protect this
    cache, since the spec dicts hold their own independent PIL references).
    Visit 6 characters x 3 states each (18 distinct scopes, more than the
    16-entry cap) and assert the cache never grows past the cap.
    """
    app, screen, db = console_screen_with_db
    from PIL import Image as PILImage
    from io import BytesIO

    def _png(color):
        buf = BytesIO()
        PILImage.new("RGB", (32, 32), color).save(buf, format="PNG")
        return buf.getvalue()

    char_ids = [
        db.add_character_card({"name": f"Char{i}", "image": _png((i * 10, 10, 10))})
        for i in range(6)
    ]

    import tldw_chatbook.UI.Console_Modules.character as cs

    state_box = {"v": "idle"}
    monkeypatch.setattr(
        cs, "resolve_console_expression_state", lambda *a, **k: state_box["v"]
    )

    for char_id in char_ids:
        _set_active_console_character(screen, char_id, f"Char{char_id}")
        for state in ("idle", "thinking", "speaking"):
            state_box["v"] = state
            await _refresh_avatar(screen)

    assert len(screen._console_expression_spec_cache) <= 16


# --- P3d-1 Task 5: end-to-end integration + fail-soft ------------------------
#
# Regression guards locking the react-off gate and the corrupt-image
# fail-soft path all the way through the real refresh entrypoint (not the
# pure resolver, which is unit-tested separately).


@pytest.mark.asyncio
async def test_react_off_pins_idle_even_when_streaming(
    console_screen_with_db, monkeypatch
):
    """A genuinely "streaming" session (real assistant message, real
    ``store``, no ``resolve_console_expression_state`` monkeypatch -- unlike
    the P3d-1 Task 3 tests above) still resolves to "idle" once
    ``react_character_expressions`` is off, proving the config gate is wired
    all the way through the real refresh entrypoint, not just the pure
    resolver (already locked at the unit level by
    ``Tests/Chat/test_console_expression_state.py::test_react_disabled_pins_idle``).
    """
    app, screen, db = console_screen_with_db
    from PIL import Image as PILImage
    from io import BytesIO
    from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole

    def _png(c):
        b = BytesIO()
        PILImage.new("RGB", (16, 16), c).save(b, format="PNG")
        return b.getvalue()

    char_id = db.add_character_card({"name": "Ada", "image": _png((1, 1, 1))})
    db.set_character_expression_image(char_id, "speaking", _png((0, 255, 0)))
    _set_active_console_character(screen, char_id, "Ada")

    # Put a genuinely-streaming assistant message on the active session so
    # the raw status really would say "streaming" (-> "speaking") if react
    # were on.
    controller = screen._ensure_console_chat_controller()
    session = screen._session._active_native_console_session()
    message = controller.store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content=""
    )
    controller.store.append_stream_chunk(message.id, "partial reply")

    _set_chat_images_setting(app, "react_character_expressions", False)
    # Even though the raw status is "streaming", react-off must pin idle.
    # (resolve_console_expression_state honors react_enabled=False internally.)
    await _refresh_avatar(screen)
    assert screen._last_console_avatar_scope[1:] == ("idle", None)


@pytest.mark.asyncio
async def test_reactive_avatar_never_raises_on_corrupt_expression(
    console_screen_with_db, monkeypatch
):
    app, screen, db = console_screen_with_db
    char_id = db.add_character_card({"name": "Bad"})
    db.set_character_expression_image(char_id, "speaking", b"not-an-image")
    _set_active_console_character(screen, char_id, "Ada")
    import tldw_chatbook.UI.Console_Modules.character as cs

    monkeypatch.setattr(
        cs, "resolve_console_expression_state", lambda *a, **k: "speaking"
    )
    # Must not raise into the sync tick even though the image is corrupt.
    await _refresh_avatar(screen)
    assert screen._last_console_avatar_scope[1:] == ("speaking", None)


@pytest.mark.asyncio
async def test_transient_animated_header_failure_retries_same_identity(
    console_screen_with_db, monkeypatch
):
    from Tests.UI.test_character_expression_avatar import animation

    _app, screen, db = console_screen_with_db
    character_id = db.add_character_card({"name": "Animated"})
    _set_active_console_character(screen, character_id, "Animated")
    identity_suffix = "pack_version_id=1|asset_id=1|sha256=transient"
    resolution = replace(
        _resolution(
            character_id,
            requested="thinking",
            manual=None,
            source="pack_operational",
            identity_suffix=identity_suffix,
            image=animation(),
        ),
        content_type="image/gif",
        is_animated=True,
    )
    resolve_calls = []

    def resolve(*_args):
        resolve_calls.append(None)
        return resolution

    monkeypatch.setattr(screen._session, "_resolve_visual_identity", resolve)
    monkeypatch.setattr(
        character_module,
        "resolve_console_expression_state",
        lambda *_args, **_kwargs: "thinking",
    )
    real_size = character_module.expression_image_size
    size_calls = []

    def transient_size(data):
        size_calls.append(None)
        if len(size_calls) == 1:
            raise OSError("transient decoder failure")
        return real_size(data)

    monkeypatch.setattr(character_module, "expression_image_size", transient_size)

    await _refresh_avatar(screen)
    assert resolution.cache_identity not in screen._console_expression_spec_cache
    await _refresh_avatar(screen)

    assert len(size_calls) == 2
    assert len(resolve_calls) >= 2
    assert screen._active_character_avatar["animation_bytes"] == resolution.image_bytes


@pytest.mark.parametrize(
    ("second_source", "second_identity_suffix"),
    (
        ("pack_operational", "pack_version_id=2|asset_id=9|sha256=bbb"),
        ("card_avatar", "pack_version_id=1|asset_id=1|sha256=aaa"),
    ),
)
@pytest.mark.asyncio
async def test_visual_identity_cache_uses_the_complete_resolution_identity(
    console_screen_with_db,
    monkeypatch,
    second_source,
    second_identity_suffix,
):
    """Version/asset/digest or source-only changes miss after invalidation."""

    _app, screen, db = console_screen_with_db
    character_id = db.add_character_card(
        {"name": "Samira", "image": _avatar_png((1, 1, 1))}
    )
    _set_active_console_character(screen, character_id, "Samira")
    identity = {"value": "pack_version_id=1|asset_id=1|sha256=aaa"}
    source = {"value": "pack_operational"}
    calls: list[str] = []

    def resolve(_scope, requested_state, manual_key):
        calls.append(identity["value"])
        return _resolution(
            character_id,
            requested="thinking",
            manual=manual_key,
            source=source["value"],
            identity_suffix=identity["value"],
            image=_avatar_png((10, len(calls), 20)),
        )

    monkeypatch.setattr(screen._session, "_resolve_visual_identity", resolve)
    monkeypatch.setattr(
        "tldw_chatbook.UI.Console_Modules.character.resolve_console_expression_state",
        lambda *_args, **_kwargs: "thinking",
    )

    await _refresh_avatar(screen)
    first_identity = screen._active_character_avatar["resolution_cache_identity"]
    assert first_identity in screen._console_expression_spec_cache
    assert (character_id, "thinking") not in screen._console_expression_spec_cache

    source["value"] = second_source
    identity["value"] = second_identity_suffix
    await screen._session.invalidate_visual_identity_actor("character", character_id)
    second_identity = screen._active_character_avatar["resolution_cache_identity"]

    assert second_identity != first_identity
    assert first_identity not in screen._console_expression_spec_cache
    assert second_identity in screen._console_expression_spec_cache
    assert len(calls) >= 2


@pytest.mark.asyncio
async def test_personas_publication_targets_mounted_console_cache_before_return(
    console_screen_with_db, monkeypatch
):
    _app, console, _db = console_screen_with_db
    invalidate = AsyncMock()
    monkeypatch.setattr(
        console._session, "invalidate_visual_identity_actor", invalidate
    )
    owner = SimpleNamespace(app=SimpleNamespace(screen_stack=(console,)))
    result = VisualIdentityPublicationResult(
        actor_kind="character",
        actor_id="42",
        old_pack_id=1,
        old_version_id=1,
        new_pack_id=2,
        new_version_id=2,
        version_directory=Path("unused"),
    )

    await PersonasScreen._invalidate_visual_identity_publication(owner, result)

    invalidate.assert_awaited_once_with("character", "42")


@pytest.mark.parametrize(
    "context_change", ("actor", "session", "manual", "state", "config", "store")
)
@pytest.mark.asyncio
async def test_decode_completion_live_fences_every_avatar_request_input(
    console_screen_with_db, monkeypatch, context_change
):
    """B completes before blocked A; no stale request may paint afterward."""

    app, screen, db = console_screen_with_db
    character_id = db.add_character_card(
        {"name": "Samira", "image": _avatar_png((1, 1, 1))}
    )
    _set_active_console_character(screen, character_id, "Samira")
    controller = screen._console_chat_controller
    original_store = controller.store
    state = {"value": "thinking"}

    def expression_state(store, _session_id, *, react_enabled, messages=None):
        # `messages` mirrors the TASK-22204 shared-snapshot kwarg the
        # production caller now passes; this stub keys off the store/flag
        # like before and ignores the snapshot.
        if not react_enabled:
            return "idle"
        if store is not original_store:
            return "speaking"
        return state["value"]

    def resolve(scope, requested_state, manual_key):
        actor_id = int(scope[2])
        return _resolution(
            actor_id,
            requested=requested_state,
            manual=manual_key,
            source="pack_manual" if manual_key else "pack_operational",
            identity_suffix=f"sha256={scope[0]}:{requested_state}:{manual_key or '-'}",
            image=_avatar_png((actor_id % 255, 20, 30)),
        )

    monkeypatch.setattr(
        "tldw_chatbook.UI.Console_Modules.character.resolve_console_expression_state",
        expression_state,
    )
    monkeypatch.setattr(screen._session, "_resolve_visual_identity", resolve)
    _view, cache = screen._ensure_console_image_view()
    original_prepare = cache.prepare
    started = threading.Event()
    release = threading.Event()
    first = {"blocked": False}

    def prepare(cache_key, image_bytes):
        if not first["blocked"]:
            first["blocked"] = True
            started.set()
            assert release.wait(timeout=5)
        return original_prepare(cache_key, image_bytes)

    monkeypatch.setattr(cache, "prepare", prepare)
    painted: list[tuple[str, ...] | None] = []
    original_build = screen._build_character_avatar_widget

    def build(spec, *, box=None, **kwargs):
        painted.append(
            tuple(spec["resolution_cache_identity"]) if spec is not None else None
        )
        return original_build(spec, box=box, **kwargs)

    monkeypatch.setattr(screen, "_build_character_avatar_widget", build)

    stale = asyncio.create_task(
        screen._character._refresh_active_character_avatar_if_scope_changed(force=True)
    )
    assert await asyncio.to_thread(started.wait, 5)
    actor_scope = screen._session._current_visual_identity_actor_scope()
    assert actor_scope is not None
    if context_change == "actor":
        replacement_id = db.add_character_card(
            {"name": "Mira", "image": _avatar_png((2, 2, 2))}
        )
        _set_active_console_character(screen, replacement_id, "Mira")
    elif context_change == "session":
        original_store.create_session(
            session_id="replacement-session",
            character_id=character_id,
            character_name="Samira",
            assistant_kind="character",
            assistant_id=str(character_id),
        )
    elif context_change == "manual":
        screen._session._set_manual_reaction(actor_scope, "custom:relief")
    elif context_change == "state":
        state["value"] = "speaking"
    elif context_change == "config":
        _set_chat_images_setting(app, "react_character_expressions", False)
    else:
        replacement_store = type(
            "ReplacementStore",
            (),
            {
                "active_session_id": original_store.active_session_id,
                # The normal sync worker may run while A is blocked. Preserve
                # the store API while changing the identity under test.
                "__getattr__": lambda _self, name: getattr(original_store, name),
            },
        )()
        controller.store = replacement_store

    await _refresh_avatar(screen, force=True)
    current_identity = tuple(
        screen._active_character_avatar["resolution_cache_identity"]
    )
    current_paint = len(painted)
    release.set()
    await stale
    controller.store = original_store

    assert tuple(screen._active_character_avatar["resolution_cache_identity"]) == (
        current_identity
    )
    # A legitimate geometry reconciliation may rebuild B after release;
    # the invariant is that A's superseded identity never paints again.
    assert all(identity == current_identity for identity in painted[current_paint:])


@pytest.mark.parametrize("blocked_await", ("remove", "mount"))
@pytest.mark.asyncio
async def test_render_awaits_never_resume_a_stale_avatar_paint(
    console_screen_with_db, monkeypatch, blocked_await
):
    """Once B supersedes A, serialized A may not leave stale DOM or labels."""

    _app, screen, db = console_screen_with_db
    character_id = db.add_character_card(
        {"name": "Samira", "image": _avatar_png((1, 1, 1))}
    )
    _set_active_console_character(screen, character_id, "Samira")
    actor_scope = screen._session._current_visual_identity_actor_scope()
    assert actor_scope is not None

    def resolve(_scope, requested_state, manual_key):
        return _resolution(
            character_id,
            requested=requested_state,
            manual=manual_key,
            source="pack_manual" if manual_key else "pack_operational",
            identity_suffix=f"sha256={manual_key or 'automatic'}",
            image=_avatar_png((20 if manual_key else 10, 30, 40)),
        )

    monkeypatch.setattr(screen._session, "_resolve_visual_identity", resolve)
    monkeypatch.setattr(
        "tldw_chatbook.UI.Console_Modules.character.resolve_console_expression_state",
        lambda *_args, **_kwargs: "thinking",
    )
    holder = screen.query_one("#console-character-avatar")
    started = asyncio.Event()
    release = asyncio.Event()
    first = {"blocked": False}
    original_remove = holder.remove_children
    original_mount = holder.mount

    async def remove_children():
        await original_remove()
        if blocked_await == "remove" and not first["blocked"]:
            first["blocked"] = True
            started.set()
            await release.wait()

    async def mount(*widgets, **kwargs):
        await original_mount(*widgets, **kwargs)
        if blocked_await == "mount" and not first["blocked"]:
            first["blocked"] = True
            started.set()
            await release.wait()

    monkeypatch.setattr(holder, "remove_children", remove_children)
    monkeypatch.setattr(holder, "mount", mount)
    builds: list[tuple[str, ...] | None] = []
    original_build = screen._build_character_avatar_widget

    def build(spec, *, box=None, **kwargs):
        builds.append(
            tuple(spec["resolution_cache_identity"]) if spec is not None else None
        )
        return original_build(spec, box=box, **kwargs)

    monkeypatch.setattr(screen, "_build_character_avatar_widget", build)
    name = screen.query_one("#console-character-name", Static)
    reaction = screen.query_one("#console-character-reaction-state", Static)
    original_name_update = name.update
    original_reaction_update = reaction.update
    updates: list[str] = []

    # The painter may pass Static.update's ``layout`` flag: the hidden name
    # caption takes new copy without a layout (TASK-35970).
    def update_name(value, **kwargs):
        updates.append("name")
        return original_name_update(value, **kwargs)

    def update_reaction(value, **kwargs):
        updates.append("reaction")
        return original_reaction_update(value, **kwargs)

    monkeypatch.setattr(name, "update", update_name)
    monkeypatch.setattr(reaction, "update", update_reaction)

    stale = asyncio.create_task(
        screen._character._refresh_active_character_avatar_if_scope_changed(force=True)
    )
    await asyncio.wait_for(started.wait(), timeout=5)
    screen._session._set_manual_reaction(actor_scope, "custom:relief")
    current = asyncio.create_task(
        screen._character._refresh_active_character_avatar_if_scope_changed(force=True)
    )
    await asyncio.sleep(0)
    release.set()
    await asyncio.gather(stale, current)
    current_identity = tuple(
        screen._active_character_avatar["resolution_cache_identity"]
    )

    assert tuple(screen._active_character_avatar["resolution_cache_identity"]) == (
        current_identity
    )
    assert builds[-1] == current_identity
    assert updates[-2:] == ["name", "reaction"]
    assert len(holder.children) == 1


def test_visual_identity_expected_errors_fail_soft(monkeypatch):
    controller = ConsoleSessionController.__new__(ConsoleSessionController)
    controller._visual_identity_db_accessor = object
    scope = ("session-a", "character", "7")

    def expected_error(*_args, **_kwargs):
        raise ValueError("invalid visual identity metadata")

    monkeypatch.setattr(
        "tldw_chatbook.UI.Console_Modules.session.resolve_visual_identity",
        expected_error,
    )
    monkeypatch.setattr(
        "tldw_chatbook.UI.Console_Modules.session.VisualIdentityRepository.get_active_actor_pack",
        expected_error,
    )

    assert controller._resolve_visual_identity(scope, "idle", None) is None
    assert controller._visual_identity_options(scope) == ()


def test_visual_identity_unexpected_programming_errors_propagate(monkeypatch):
    controller = ConsoleSessionController.__new__(ConsoleSessionController)
    controller._visual_identity_db_accessor = object
    scope = ("session-a", "character", "7")

    def programming_error(*_args, **_kwargs):
        raise RuntimeError("programming defect")

    monkeypatch.setattr(
        "tldw_chatbook.UI.Console_Modules.session.resolve_visual_identity",
        programming_error,
    )
    with pytest.raises(RuntimeError, match="programming defect"):
        controller._resolve_visual_identity(scope, "idle", None)

    monkeypatch.setattr(
        "tldw_chatbook.UI.Console_Modules.session.VisualIdentityRepository.get_active_actor_pack",
        programming_error,
    )
    with pytest.raises(RuntimeError, match="programming defect"):
        controller._visual_identity_options(scope)


@pytest.mark.asyncio
async def test_late_avatar_load_never_overwrites_a_new_manual_reaction(
    console_screen_with_db, monkeypatch
):
    """Load A, publish B, finish B then A: A must never be applied."""

    _app, screen, db = console_screen_with_db
    character_id = db.add_character_card(
        {"name": "Samira", "image": _avatar_png((1, 1, 1))}
    )
    _set_active_console_character(screen, character_id, "Samira")
    actor_scope = screen._session._current_visual_identity_actor_scope()
    assert actor_scope is not None
    started = threading.Event()
    release = threading.Event()
    first = {"blocked": False}

    def resolve(_scope, requested_state, manual_key):
        if manual_key is None and not first["blocked"]:
            first["blocked"] = True
            started.set()
            assert release.wait(timeout=5)
        return _resolution(
            character_id,
            requested="thinking",
            manual=manual_key,
            source="pack_manual" if manual_key else "pack_operational",
            identity_suffix=f"sha256={manual_key or 'automatic'}",
            image=_avatar_png((200, 20 if manual_key else 10, 10)),
        )

    monkeypatch.setattr(screen._session, "_resolve_visual_identity", resolve)
    monkeypatch.setattr(
        "tldw_chatbook.UI.Console_Modules.character.resolve_console_expression_state",
        lambda *_args, **_kwargs: "thinking",
    )

    stale = asyncio.create_task(
        screen._character._refresh_active_character_avatar_if_scope_changed()
    )
    assert await asyncio.to_thread(started.wait, 5)
    screen._session._set_manual_reaction(actor_scope, "custom:relief")
    screen._last_console_avatar_scope = None
    current = asyncio.create_task(
        screen._character._refresh_active_character_avatar_if_scope_changed()
    )
    await current
    # The Console's own sync may have claimed B: let whichever has it paint.
    assert await until(lambda: screen._active_character_avatar is not None, 4)
    release.set()
    await stale
    # The sync may hold A instead: let it finish, or an overwrite goes unseen.
    assert await until(lambda: not screen._console_sync_in_progress, 4)

    assert screen._active_character_avatar["manual_expression_key"] == "custom:relief"
    assert (
        "manual=custom:relief"
        in screen._active_character_avatar["resolution_cache_identity"]
    )


@pytest.mark.asyncio
async def test_console_reaction_picker_selects_and_clears_session_override(
    console_screen_with_db, monkeypatch
):
    _app, screen, db = console_screen_with_db
    character_id = db.add_character_card(
        {"name": "Samira", "image": _avatar_png((20, 20, 20))}
    )
    _set_active_console_character(screen, character_id, "Samira")
    option = ReactionOption("custom:relief", "Relief", "image/webp", False)
    monkeypatch.setattr(
        session_module,
        "_visual_identity_options_for_db",
        lambda _db, _scope: (option,),
    )
    await screen.recompose()

    screen.query_one("#console-character-reaction-open").press()
    for _ in range(50):
        await asyncio.sleep(0.01)
        modal = screen.app.screen
        if (
            isinstance(modal, ConsoleReactionPickerModal)
            and modal.is_mounted
            and modal.query("#console-reaction-picker-select")
        ):
            break
    assert isinstance(screen.app.screen, ConsoleReactionPickerModal)
    first_modal = screen.app.screen
    screen.app.screen.query_one("#console-reaction-picker-select").press()
    for _ in range(50):
        await asyncio.sleep(0.01)
        if screen.app.screen is screen:
            break

    actor_scope = screen._session._current_visual_identity_actor_scope()
    assert actor_scope is not None
    for _ in range(50):
        await asyncio.sleep(0.01)
        if screen._session._manual_reaction_key(actor_scope) == "custom:relief":
            break
    assert screen._session._manual_reaction_key(actor_scope) == "custom:relief"
    for _ in range(50):
        await asyncio.sleep(0.01)
        if "Relief (manual)" in str(
            screen.query_one("#console-character-reaction-state").renderable
        ):
            break
    assert "Relief (manual)" in str(
        screen.query_one("#console-character-reaction-state").renderable
    )

    for _ in range(50):
        await asyncio.sleep(0.01)
        if screen.app.screen is screen:
            break
    assert screen.app.screen is screen
    screen.query_one("#console-character-reaction-open").press()
    for _ in range(50):
        await asyncio.sleep(0.01)
        if (
            isinstance(screen.app.screen, ConsoleReactionPickerModal)
            and screen.app.screen is not first_modal
            and screen.app.screen.is_mounted
        ):
            break
    modal = screen.app.screen
    assert isinstance(modal, ConsoleReactionPickerModal)
    modal.query_one("#console-reaction-picker-clear").press()
    for _ in range(50):
        await asyncio.sleep(0.01)
        if screen.app.screen is screen:
            break

    assert screen._session._manual_reaction_key(actor_scope) is None
    for _ in range(50):
        await asyncio.sleep(0.01)
        if "Automatic" in str(
            screen.query_one("#console-character-reaction-state").renderable
        ):
            break
    assert "Automatic" in str(
        screen.query_one("#console-character-reaction-state").renderable
    )


@pytest.mark.asyncio
async def test_invalid_reaction_selection_preserves_prior_override_and_reports_error(
    console_screen_with_db, monkeypatch
):
    app, screen, db = console_screen_with_db
    character_id = db.add_character_card(
        {"name": "Samira", "image": _avatar_png((20, 20, 20))}
    )
    _set_active_console_character(screen, character_id, "Samira")
    actor_scope = screen._session._current_visual_identity_actor_scope()
    assert actor_scope is not None
    screen._session._set_manual_reaction(actor_scope, "custom:relief")
    monkeypatch.setattr(
        session_module,
        "_visual_identity_options_for_db",
        lambda _db, _scope: (
            ReactionOption("neutral", "Neutral", "image/webp", False),
        ),
    )
    notifications: list[tuple[str, str | None]] = []
    monkeypatch.setattr(
        app,
        "notify",
        lambda message, severity=None, **_kwargs: notifications.append(
            (message, severity)
        ),
    )

    await screen._session._select_console_reaction(
        ReactionOption("custom:alarm", "Alarm", "image/webp", False)
    )

    assert screen._session._manual_reaction_key(actor_scope) == "custom:relief"
    assert notifications == [("That reaction is no longer available.", "error")]


@pytest.mark.asyncio
async def test_successful_session_close_clears_only_that_sessions_reactions(
    console_screen_with_db,
):
    _app, screen, _db = console_screen_with_db
    store = screen._ensure_console_chat_store()
    session = store.ensure_session(title="Samira")
    scope = (session.id, "character", "7")
    survivor = ("other-session", "character", "7")
    screen._session._set_manual_reaction(scope, "custom:relief")
    screen._session._set_manual_reaction(survivor, "custom:alarm")

    await screen._session._close_console_session_tab(session.id)

    assert screen._session._manual_reaction_key(scope) is None
    assert screen._session._manual_reaction_key(survivor) == "custom:alarm"


@pytest.mark.asyncio
async def test_failed_session_close_preserves_reaction_override(
    console_screen_with_db, monkeypatch
):
    _app, screen, _db = console_screen_with_db
    store = screen._ensure_console_chat_store()
    session = store.ensure_session(title="Samira")
    scope = (session.id, "character", "7")
    screen._session._set_manual_reaction(scope, "custom:relief")
    runtime = screen._session._console_runtime_accessor()
    monkeypatch.setattr(
        runtime,
        "close_session",
        AsyncMock(side_effect=RuntimeError("close failed")),
    )

    with pytest.raises(RuntimeError, match="close failed"):
        await screen._session._close_console_session_tab(session.id)

    assert screen._session._manual_reaction_key(scope) == "custom:relief"


@pytest.mark.asyncio
async def test_successful_actor_replacement_clears_old_actor_override(
    console_screen_with_db, monkeypatch
):
    _app, screen, _db = console_screen_with_db
    store = screen._ensure_console_chat_store()
    session = store.ensure_session(title="Old")
    object.__setattr__(session, "runtime_backend", "local")
    object.__setattr__(session, "assistant_kind", "character")
    object.__setattr__(session, "assistant_id", "7")
    object.__setattr__(session, "character_id", 7)
    old_scope = (session.id, "character", "7")
    screen._session._set_manual_reaction(old_scope, "custom:relief")
    monkeypatch.setattr(
        store,
        "swap_session_character_roleplay",
        lambda *_args, **_kwargs: (session, None, True),
    )

    assert screen._session._swap_console_session_character(
        store,
        8,
        CharacterSessionPromptSeed("New", "", "", "", ""),
        global_default="User",
    )

    assert screen._session._manual_reaction_key(old_scope) is None


# ---- task-1661: rail-derived avatar box + hugging holder ----


@pytest.mark.parametrize(
    ("source_size", "available_box", "expected_box"),
    (
        ((8, 8), (40, 30), (40, 20)),
        ((8, 32), (40, 30), (15, 30)),
        ((32, 8), (40, 30), (40, 5)),
        ((1200, 300), (30, 30), (30, 4)),
        ((300, 1200), (30, 30), (15, 30)),
        ((600, 600), (30, 30), (30, 15)),
    ),
)
def test_character_avatar_fit_expands_or_shrinks_preserving_aspect(
    source_size,
    available_box,
    expected_box,
):
    """Character art uses the available box regardless of source resolution."""

    from tldw_chatbook.UI.Console_Modules.character_avatar_layout import (
        fit_character_avatar_cell_box,
    )

    image = PILImage.new("RGB", source_size, (20, 40, 60))

    assert fit_character_avatar_cell_box(image, *available_box) == expected_box


@pytest.mark.parametrize(
    ("source_size", "available_box"),
    (
        ((1200, 300), (30, 30)),
        ((300, 1200), (30, 30)),
        ((600, 600), (30, 30)),
        ((8, 8), (40, 30)),
    ),
)
def test_character_avatar_graphics_and_mosaic_paths_share_the_fitted_cell_box(
    source_size,
    available_box,
):
    """The shared contain box must also be the fallback mosaic's real grid."""

    from tldw_chatbook.UI.Console_Modules.character_avatar_layout import (
        fit_character_avatar_cell_box,
    )
    from tldw_chatbook.UI.Screens.chat_screen import (
        _character_avatar_fallback_renderable,
    )
    from tldw_chatbook.Utils.mosaic_render import explicit_cell_size

    image = PILImage.new("RGB", source_size, (20, 40, 60))
    fitted_box = fit_character_avatar_cell_box(image, *available_box)

    renderable = _character_avatar_fallback_renderable(
        image,
        box_cols=fitted_box[0],
        box_lines=fitted_box[1],
    )

    assert explicit_cell_size(renderable) == fitted_box


def test_character_avatar_fit_omits_the_image_when_no_cell_box_remains():
    """Measured controls win when they consume the complete 35-row ceiling."""

    from tldw_chatbook.UI.Console_Modules.character_avatar_layout import (
        fit_character_avatar_cell_box,
    )

    image = PILImage.new("RGB", (600, 600), (20, 40, 60))

    assert fit_character_avatar_cell_box(image, 30, 0) == (0, 0)
    assert fit_character_avatar_cell_box(image, 0, 30) == (0, 0)


@pytest.mark.parametrize(
    ("source_size", "mode"),
    (
        ((300, 1200), "pixels"),
        ((1200, 300), "graphics"),
        ((600, 600), "pixels"),
        ((8, 8), "graphics"),
        ((8, 8), "pixels"),
        ((2400, 2400), "pixels"),
    ),
)
@pytest.mark.asyncio
async def test_character_shapes_and_controls_settle_inside_current_budget(
    console_screen_with_db_and_pilot,
    source_size,
    mode,
    monkeypatch,
):
    """Production CSS contains representative art and all Character controls."""

    from tldw_chatbook.UI.Console_Modules.left_rail import ConsoleLeftRail
    from tldw_chatbook.Widgets.Console.console_bounded_section import (
        ConsoleBoundedSection,
    )

    _app, screen, db, pilot = console_screen_with_db_and_pilot
    # The Console's own chat-list refresh would change the rows under the image
    # and replace the synthetic results below.
    controller = screen._character_context
    monkeypatch.setattr(controller, "refresh", AsyncMock())
    assert await until(lambda: not controller.state.loading, 10)
    output = BytesIO()
    PILImage.new("RGB", source_size, (20, 40, 60)).save(output, format="PNG")
    character_id = db.add_character_card(
        {"name": "A roleplay character", "image": output.getvalue()}
    )
    _set_active_console_character(screen, character_id, "A roleplay character")

    await _refresh_avatar(screen)
    spec = screen._active_character_avatar
    assert spec is not None
    spec["mode"] = mode
    await screen._render_character_avatar_into_section(
        spec=spec,
        name="A roleplay character",
        manual_label=None,
        is_current=lambda: True,
    )
    left_rail = screen.query_one("#console-left-rail", ConsoleLeftRail)
    left_rail.apply_section_open("character", True)
    left_rail.request_allocation_reconcile()
    await pilot.pause()
    await pilot.pause()

    bounded = screen.query_one(
        "#console-bounded-section-character", ConsoleBoundedSection
    )
    body = screen.query_one("#console-rail-section-body-character")
    holder = screen.query_one("#console-character-avatar", ClickableAvatarBox)
    frame = screen.query_one("#console-character-avatar-frame")
    reaction_button = screen.query_one("#console-character-reaction-open")

    def rows():
        return (
            left_rail.character_avatar_box,
            holder.outer_size,
            body.virtual_region_with_margin.height,
            bounded.desired_content_lines,
            bounded.max_content_lines,
        )

    def fits() -> bool:
        """The refitted image is laid out and the section fits its budget."""
        box, held, height, desired, limit = rows()
        return (
            all(box or (0,))
            and tuple(held) == tuple(box)
            and max(height, desired) <= limit
            and not bounded.hint.display
        )

    # The pauses above start the rail's own pass; its first fit can be too tall
    # until the one follow-up lands. Only watch for that: asking for another
    # pass would hide a rail stuck there.
    assert await until(fits, 10), rows()
    assert left_rail.character_avatar_box is not None
    fitted_width, fitted_height = left_rail.character_avatar_box
    assert 0 < fitted_width <= body.content_region.width
    assert 0 < fitted_height <= bounded.max_content_lines
    if source_size == (8, 8):
        assert fitted_width > source_size[0]
        assert fitted_height > source_size[1] // 2
    assert body.virtual_region_with_margin.height <= bounded.max_content_lines
    assert bounded.desired_content_lines <= bounded.max_content_lines
    assert not bounded.hint.display
    assert reaction_button.virtual_region_with_margin.bottom <= (
        body.virtual_region_with_margin.bottom
    )
    assert holder.outer_size.height == left_rail.character_avatar_box[1]
    assert holder.outer_size.width == left_rail.character_avatar_box[0]
    assert (
        abs(
            (holder.region.x * 2 + holder.region.width)
            - (frame.content_region.x * 2 + frame.content_region.width)
        )
        <= 1
    )

    from Tests.UI.test_console_character_context import _resolved
    from tldw_chatbook.UI.Console_Modules.character_context import (
        ConsoleCharacterContextState,
    )

    controller._publish(
        ConsoleCharacterContextState(
            query="needle",
            search_rows=tuple(_resolved(1, f"search-{index}") for index in range(8)),
        )
    )

    def results_fit() -> bool:
        # Works around TASK-49831: the rail measures once per publish, and if
        # the rows mount after that they stay cut off. Drop this ask with the fix.
        left_rail.request_allocation_reconcile()
        results = screen.query(".console-character-search-row")
        return (
            len(results) == 8
            and all(row.outer_size.height for row in results)
            and bounded.desired_content_lines == body.virtual_region_with_margin.height
            and fits()
        )

    assert await until(results_fit, 10), rows()
    assert body.virtual_region_with_margin.height <= bounded.max_content_lines
    assert bounded.desired_content_lines <= bounded.max_content_lines
    assert screen.query_one("#console-character-reaction-open") is reaction_button


@pytest.mark.asyncio
async def test_oversized_character_controls_use_local_scroll_and_keep_offset(
    console_screen_with_db_and_pilot,
):
    """Controls beyond the current budget retain scrolling and their offset."""

    from tldw_chatbook.UI.Console_Modules.left_rail import ConsoleLeftRail
    from tldw_chatbook.Widgets.Console.console_bounded_section import (
        ConsoleBoundedSection,
    )

    _app, screen, db, pilot = console_screen_with_db_and_pilot
    output = BytesIO()
    PILImage.new("RGB", (600, 600), (20, 40, 60)).save(output, format="PNG")
    character_id = db.add_character_card(
        {"name": "A roleplay character", "image": output.getvalue()}
    )
    _set_active_console_character(screen, character_id, "A roleplay character")
    await _refresh_avatar(screen)

    left_rail = screen.query_one("#console-left-rail", ConsoleLeftRail)
    bounded = screen.query_one(
        "#console-bounded-section-character", ConsoleBoundedSection
    )
    # Navigation owns the visible identity; the legacy painter caption is hidden.
    name = screen.query_one("#console-character-identity", Static)
    reaction_button = screen.query_one("#console-character-reaction-open")
    name.styles.height = bounded.max_content_lines + 1
    left_rail.apply_section_open("character", True)
    left_rail.request_allocation_reconcile()
    await pilot.pause()
    await pilot.pause()

    assert left_rail.character_avatar_box == (0, 0)
    assert bounded.desired_content_lines > bounded.max_content_lines
    assert bounded.hint.display
    assert bounded.viewport.max_scroll_y > 0

    reaction_button.focus()
    reaction_button.scroll_visible(animate=False, force=True)
    await pilot.pause()
    retained_offset = bounded.viewport.scroll_y
    assert retained_offset > 0
    assert screen.app.focused is reaction_button

    header = screen.query_one("#console-rail-section-header-character")
    header.focus()
    bounded.viewport.scroll_to(y=retained_offset, animate=False, immediate=True)
    await pilot.pause()
    left_rail.apply_section_open("character", False)
    await pilot.pause()
    left_rail.apply_section_open("character", True)
    left_rail.request_allocation_reconcile()
    await pilot.pause()
    await pilot.pause()

    assert bounded.viewport.scroll_y == min(
        retained_offset,
        bounded.viewport.max_scroll_y,
    )
    assert bounded.hint.display


@pytest.mark.parametrize("recovery_kind", ("missing", "unsupported"))
@pytest.mark.asyncio
async def test_character_recovery_body_stays_natural_and_reachable(
    console_screen_with_db_and_pilot,
    monkeypatch,
    recovery_kind,
):
    """Missing/unsupported art keeps short copy and usable controls."""

    from tldw_chatbook.UI.Console_Modules.left_rail import ConsoleLeftRail
    from tldw_chatbook.Utils import mosaic_render
    from tldw_chatbook.Widgets.Console.console_bounded_section import (
        ConsoleBoundedSection,
    )

    _app, screen, _db, pilot = console_screen_with_db_and_pilot
    spec = None
    if recovery_kind == "unsupported":
        spec = {
            "character_id": 7,
            "name": "Ada",
            "mode": "pixels",
            "pil": PILImage.new("RGB", (64, 64), (20, 40, 60)),
            "pixels": None,
        }

        def fail_render(*_args, **_kwargs):
            raise RuntimeError("unsupported image")

        monkeypatch.setattr(mosaic_render, "mosaic_from_image", fail_render)

    await screen._render_character_avatar_into_section(
        spec=spec,
        name="Ada" if spec is not None else None,
        manual_label=None,
        is_current=lambda: True,
    )
    left_rail = screen.query_one("#console-left-rail", ConsoleLeftRail)
    left_rail.apply_section_open("character", True)
    left_rail.request_allocation_reconcile()
    await pilot.pause()
    await pilot.pause()

    bounded = screen.query_one(
        "#console-bounded-section-character", ConsoleBoundedSection
    )
    body = screen.query_one("#console-rail-section-body-character")
    placeholder = screen.query_one("#console-character-avatar-empty", Static)
    reaction_button = screen.query_one("#console-character-reaction-open")

    # "" is the TASK-23194 no-character case: the name row owns that copy.
    assert str(placeholder.renderable) in {"", "No character in this chat", "no avatar"}
    assert body.virtual_region_with_margin.height < 35
    assert bounded.desired_content_lines < 35
    assert not bounded.hint.display
    left_rail.activate_section("character", reveal_target=reaction_button)
    await pilot.pause()
    await pilot.pause()
    reaction_button.focus()
    reaction_button.scroll_visible(animate=False, force=True, immediate=True)
    await pilot.pause()
    assert screen.app.focused is reaction_button


@pytest.mark.asyncio
async def test_character_geometry_replacement_is_equality_guarded_and_keeps_focus(
    console_screen_with_db_and_pilot,
    monkeypatch,
):
    """One changed box remounts once; the equality follow-up leaves it alone."""

    from tldw_chatbook.UI.Console_Modules.left_rail import ConsoleLeftRail

    _app, screen, db, pilot = console_screen_with_db_and_pilot
    output = BytesIO()
    PILImage.new("RGB", (300, 1200), (20, 40, 60)).save(output, format="PNG")
    character_id = db.add_character_card(
        {"name": "A roleplay character", "image": output.getvalue()}
    )
    _set_active_console_character(screen, character_id, "A roleplay character")
    await _refresh_avatar(screen)

    left_rail = screen.query_one("#console-left-rail", ConsoleLeftRail)
    reaction_button = screen.query_one("#console-character-reaction-open")
    reaction_button.focus()
    await pilot.pause()
    original_builder = left_rail._character_avatar_widget_builder
    assert original_builder is not None
    calls: list[tuple[int, int] | None] = []

    def counted_builder(box=None, **kwargs):
        calls.append(box)
        return original_builder(box, **kwargs)

    monkeypatch.setattr(left_rail, "_character_avatar_widget_builder", counted_builder)
    await _avatar_fit_settled(screen, left_rail, monkeypatch)
    calls.clear()
    left_rail._character_avatar_box = None
    left_rail.request_allocation_reconcile()
    assert await until(lambda: calls, 10)
    await pilot.pause()
    await pilot.pause()
    settled_calls = tuple(calls)
    left_rail.request_allocation_reconcile()
    await pilot.pause()

    assert len(settled_calls) == 1
    assert tuple(calls) == settled_calls
    assert screen.app.focused is reaction_button


@pytest.mark.asyncio
async def test_character_browse_refresh_preserves_reaction_focus_and_mount(
    console_screen_with_db_and_pilot,
):
    """Refreshing saved chats must not remove the independent reaction control."""

    from dataclasses import replace

    _app, screen, _db, pilot = console_screen_with_db_and_pilot
    reaction = screen.query_one("#console-character-reaction-open")
    reaction.focus()
    await pilot.pause()
    controller = screen._character_context
    controller._publish(replace(controller.state, error="Could not load chats"))
    await pilot.pause()

    assert reaction.is_mounted
    assert screen.query_one("#console-character-reaction-open") is reaction
    assert screen.app.focused is reaction


@pytest.mark.asyncio
async def test_character_geometry_epoch_consumes_only_one_followup(
    console_screen_with_db_and_pilot,
    monkeypatch,
):
    """Scrollbar feedback cannot recursively start another fit/remount pass."""

    from tldw_chatbook.UI.Console_Modules.left_rail import ConsoleLeftRail

    _app, screen, db, pilot = console_screen_with_db_and_pilot
    output = BytesIO()
    PILImage.new("RGB", (600, 600), (20, 40, 60)).save(output, format="PNG")
    character_id = db.add_character_card(
        {"name": "A roleplay character", "image": output.getvalue()}
    )
    _set_active_console_character(screen, character_id, "A roleplay character")
    await _refresh_avatar(screen)
    await pilot.pause()

    left_rail = screen.query_one("#console-left-rail", ConsoleLeftRail)
    await _avatar_fit_settled(screen, left_rail, monkeypatch)
    settled_box = left_rail.character_avatar_box
    assert settled_box is not None
    feedback_box = (max(1, settled_box[0] - 1), settled_box[1])
    original_builder = left_rail._character_avatar_widget_builder
    assert original_builder is not None
    builds: list[tuple[int, int] | None] = []

    def counted_builder(box=None, **kwargs):
        builds.append(box)
        return original_builder(box, **kwargs)

    monkeypatch.setattr(left_rail, "_character_avatar_widget_builder", counted_builder)
    monkeypatch.setattr(
        left_rail,
        "_character_avatar_fit_box",
        lambda _cols, _lines: feedback_box,
    )
    left_rail._character_avatar_fit_signature = None
    left_rail._character_avatar_followup_pending = True
    left_rail._reconcile_character_avatar_geometry()

    assert builds == []
    assert left_rail.character_avatar_box == settled_box

    left_rail._reconcile_character_avatar_geometry()

    assert builds == []
    assert left_rail.character_avatar_box == settled_box

    left_rail.invalidate_character_avatar_geometry()
    left_rail._reconcile_character_avatar_geometry()
    await pilot.pause()
    await pilot.pause()

    assert builds == [feedback_box]
    assert left_rail.character_avatar_box == feedback_box


@pytest.mark.asyncio
async def test_character_paint_and_geometry_replacement_are_serialized(
    console_screen_with_db_and_pilot,
    monkeypatch,
):
    """A live expression paint cannot interleave mounts with geometry fitting."""

    from tldw_chatbook.UI.Console_Modules.left_rail import ConsoleLeftRail

    _app, screen, db, pilot = console_screen_with_db_and_pilot
    output = BytesIO()
    PILImage.new("RGB", (300, 1200), (20, 40, 60)).save(output, format="PNG")
    character_id = db.add_character_card(
        {"name": "A roleplay character", "image": output.getvalue()}
    )
    _set_active_console_character(screen, character_id, "A roleplay character")
    await _refresh_avatar(screen)
    await pilot.pause()

    left_rail = screen.query_one("#console-left-rail", ConsoleLeftRail)
    holder = screen.query_one("#console-character-avatar", ClickableAvatarBox)
    spec = screen._active_character_avatar
    assert spec is not None
    target_box = left_rail.character_avatar_box or (10, 10)
    original_mount = holder.mount
    first_mount_waiting = asyncio.Event()
    second_mount_completed = asyncio.Event()
    release_first_mount = asyncio.Event()
    first = True

    async def mount(*widgets, **kwargs):
        nonlocal first
        if first:
            first = False
            first_mount_waiting.set()
            await release_first_mount.wait()
        else:
            await original_mount(*widgets, **kwargs)
            second_mount_completed.set()
            return
        await original_mount(*widgets, **kwargs)

    monkeypatch.setattr(holder, "mount", mount)
    left_rail._character_avatar_fit_generation += 1
    generation = left_rail._character_avatar_fit_generation
    geometry = asyncio.create_task(
        left_rail._replace_character_avatar_for_geometry(generation, target_box)
    )
    await asyncio.wait_for(first_mount_waiting.wait(), timeout=1)
    paint = asyncio.create_task(
        screen._render_character_avatar_into_section(
            spec=spec,
            name="A roleplay character",
            manual_label=None,
            is_current=lambda: True,
        )
    )
    try:
        await asyncio.wait_for(second_mount_completed.wait(), timeout=0.1)
    except TimeoutError:
        pass
    finally:
        release_first_mount.set()
    results = await asyncio.gather(geometry, paint, return_exceptions=True)

    assert not [result for result in results if isinstance(result, Exception)]
    assert len(holder.children) == 1


def test_avatar_box_scales_with_rail_width():
    """A wider rail yields a bigger box, clamped at both ends.

    task-1661: the box was hard-coded 16x8 regardless of rail width, so a
    ~50-column rail showed a 16-column thumb.
    """
    from tldw_chatbook.UI.Screens.chat_screen import (
        CHARACTER_AVATAR_COLS,
        CHARACTER_AVATAR_LINES,
        CHARACTER_AVATAR_MAX_COLS,
        CHARACTER_AVATAR_MAX_LINES,
        character_avatar_box,
    )

    # Unsettled layout (0) falls back to the historical minimum.
    assert character_avatar_box(0) == (CHARACTER_AVATAR_COLS, CHARACTER_AVATAR_LINES)
    # A real rail width scales up...
    cols, lines = character_avatar_box(48)
    assert cols > CHARACTER_AVATAR_COLS and lines > CHARACTER_AVATAR_LINES
    assert lines == round(cols / 2)
    # ...but never past the clamp.
    wide_cols, wide_lines = character_avatar_box(400)
    assert wide_cols == CHARACTER_AVATAR_MAX_COLS
    assert wide_lines <= CHARACTER_AVATAR_MAX_LINES


def test_mosaic_fallback_contains_rather_than_crops(monkeypatch):
    """The non-graphics path must show the whole portrait (user choice).

    task-1661: the fallback baked with fit="cover", cropping the edges;
    graphics uses a contain fit, so the two paths disagreed on framing.

    TASK-22221 moved the renderer itself into ``character_avatar_layout`` so
    the rail's off-loop prerender and this inline fallback share one code
    path -- so this asserts the fit the renderer is actually CALLED with,
    rather than searching one function's source text for a literal.
    """
    from tldw_chatbook.Utils import mosaic_render
    from tldw_chatbook.UI.Screens import chat_screen

    calls: list[dict] = []
    original = mosaic_render.mosaic_from_image

    def recording(image, box_cols, box_lines, **kwargs):
        calls.append(kwargs)
        return original(image, box_cols, box_lines, **kwargs)

    monkeypatch.setattr(mosaic_render, "mosaic_from_image", recording)
    chat_screen._character_avatar_fallback_renderable(
        PILImage.new("RGB", (64, 32), (10, 20, 30)),
        box_cols=12,
        box_lines=6,
    )

    assert calls, "the fallback must reach the shared mosaic renderer"
    assert all(call.get("fit") == "contain" for call in calls), calls


@pytest.mark.asyncio
async def test_avatar_holder_hugs_its_content():
    """The holder must not claim the whole rail section.

    task-1661: ClickableAvatarBox is a bare Container (width/height 1fr),
    so it expanded to fill the rail -- the portrait sat in the corner of a
    tall empty box with the character name pushed to the bottom.
    """
    import inspect

    # The extracted rail now assigns ADR-150 utility classes; both still
    # resolve to auto sizing in the production app-tier stylesheet.
    from tldw_chatbook.UI.Console_Modules.left_rail import ConsoleLeftRail

    src = inspect.getsource(ConsoleLeftRail.compose)
    holder = src.split("avatar_holder = ClickableAvatarBox", 1)[1][:900]
    assert 'avatar_holder.add_class("w-auto")' in holder
    assert 'avatar_holder.add_class("h-auto")' in holder


@pytest.mark.asyncio
async def test_available_cols_measures_the_section_not_the_holder(
    console_screen_with_db_and_pilot,
):
    """Width must come from the rail section body, never the holder.

    task-1661 regression: the holder is ``width: auto`` so it hugs the
    portrait; measuring IT to size the portrait is circular -- it fed the
    previous child's width back in (13 cols observed) and pinned the box
    at the 16-column minimum no matter how wide the rail was.
    """
    app, screen, db, pilot = console_screen_with_db_and_pilot
    from PIL import Image as PILImage
    from io import BytesIO

    buf = BytesIO()
    PILImage.new("RGB", (400, 500), (200, 10, 10)).save(buf, format="PNG")
    cid = db.add_character_card({"name": "Ada", "image": buf.getvalue()})
    _set_active_console_character(screen, cid, "Ada")
    await _refresh_avatar(screen)

    body = screen.query_one("#console-rail-section-body-character")
    holder = screen.query_one("#console-character-avatar")
    # The portrait mounts on a later refresh; until it does the holder is a
    # 1-row placeholder that fills the body rather than hugging a picture.
    for _ in range(40):
        if holder.content_size.height > 1:
            break
        await pilot.pause(0.05)
    measured = screen._character_avatar_available_cols()

    assert measured == body.content_size.width
    # The task-1661 defect was a CIRCULAR measurement: feeding the holder's
    # own width back in pinned the box at the 16-column minimum however wide
    # the rail actually was. Pin that outcome directly rather than asserting
    # holder != body -- after TASK-23193 opened fewer sections by default the
    # Character section has enough vertical room for the portrait to fill the
    # rail's full width legitimately, which makes the two equal with no bug.
    assert measured > 16, (
        f"available cols pinned at the 16-column minimum ({measured}); "
        "the width is being measured circularly again"
    )
    assert holder.content_size.width <= body.content_size.width


@pytest.mark.unit
def test_expanding_the_character_section_reallows_a_rail_width_avatar():
    """Re-opening the collapsed Character section must re-render the avatar.

    A user reported "no character image in the Console" and turned out to
    have the Character rail section COLLAPSED. Clicking it open is the fix
    -- but two mechanisms interact badly on that path:

    * a collapsed body has ``display: none``, so
      ``_character_avatar_available_cols()`` measures 0 and
      ``character_avatar_box(0)`` clamps to the 16-column MINIMUM;
    * ``_refresh_active_character_avatar_if_scope_changed`` early-returns
      while ``(character_id, state)`` is unchanged.

    So an avatar first rendered while collapsed stays pinned at 16 columns
    forever -- exactly the "~50-column rail showing a 16-column portrait"
    defect task-1661 fixed for a different trigger. Toggling the section
    open must invalidate the scope guard so the next sync re-measures.
    """
    from tldw_chatbook.UI.Console_Modules.left_rail import ConsoleLeftRail
    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen, character_avatar_box

    # The sizing half of the trap, in isolation: a hidden body measures 0.
    assert character_avatar_box(0) == (16, 8), "collapsed body clamps to minimum"
    assert character_avatar_box(48)[0] > 16, "an open rail should size larger"

    screen = ChatScreen.__new__(ChatScreen)
    screen._character = ConsoleCharacterController.__new__(ConsoleCharacterController)
    screen._last_console_avatar_scope = (7, "idle")
    applied: list[tuple[str, bool]] = []
    screen._set_console_rail_preference = lambda **kw: applied.append(("pref", True))

    # wave-1 console decomposition, task 3: section-open DOM sync moved onto
    # `ConsoleLeftRail` (`apply_section_open`), so `_toggle_console_rail_
    # section` now reaches it via `self.query_one("#console-left-rail",
    # ConsoleLeftRail)` instead of calling a same-class private method.
    # Retargeted per the screen-decomposition design's testing rule: a test
    # that reaches into a moved private method gets its plumbing retargeted,
    # the assertion stays byte-for-byte.
    class _FakeLeftRail:
        def apply_section_open(self, section_id, section_open):
            applied.append((section_id, section_open))

        def request_allocation_reconcile(self):
            pass

    def _fake_query_one(selector, expect_type=None):
        # Final review finding 5: a wildcard fake here would still pass even
        # if `_toggle_console_rail_section` queried the wrong id or type --
        # assert the selector/type match the real rail's before handing back
        # the fake, so this test still fails if that call site regresses.
        assert selector == "#console-left-rail", selector
        assert expect_type is ConsoleLeftRail, expect_type
        return _FakeLeftRail()

    screen.query_one = _fake_query_one
    screen._current_console_rail_state = lambda: type(
        "S", (), {"character_open": False}
    )()

    screen._toggle_console_rail_section("character")

    assert ("character", True) in applied, "section did not open"
    assert screen._last_console_avatar_scope is None, (
        "opening the Character section must clear the avatar scope guard, or "
        "the portrait stays at the collapsed 16-column size forever"
    )


# --- task-3793: explicit sizing regression pins -----------------------------
#
# The rail's avatar holder is width/height auto (task-1661); a default-width
# (100%) Static inside an auto container resolves to 0x0 under Textual 8.x,
# so the avatar -- and even the no-character placeholder -- mounted but
# painted nothing. That was the Console's "fully broken" character portrait.
# The builder now sets explicit width/height from the baked renderable's
# grid. These mount the builder's REAL output into the production holder
# shape and assert the painted region is non-zero.


class _AvatarHolderApp(ConsolidatedCSSApp):
    """Host mirroring the rail's auto/auto avatar holder (task-1661 shape)."""

    CSS_PATH = str(BUNDLED_STYLESHEET)

    def __init__(
        self,
        screen: ChatScreen,
        spec: dict | None,
        *,
        box: tuple[int, int] | None = None,
    ):
        super().__init__()
        self._avatar_screen = screen
        self._avatar_spec = spec
        self._avatar_box = box

    def compose(self) -> ComposeResult:
        holder = ClickableAvatarBox(id="console-character-avatar")
        holder.add_class("w-auto", "h-auto")
        with holder:
            # Built HERE, inside the active app context: the pixels fallback
            # reads `self.app.no_color` for its monochrome guard, which needs
            # a running app (a bare unit call degrades to the placeholder).
            yield self._avatar_screen._build_character_avatar_widget(
                self._avatar_spec,
                box=self._avatar_box,
            )


@pytest.mark.asyncio
async def test_pixels_avatar_paints_nonzero_region_in_auto_holder():
    """task-3793 regression: the pixels avatar must paint a non-zero region.

    Mounts the real builder output in an auto/auto holder replicating
    ``ClickableAvatarBox`` and asserts the painted region is non-zero with
    the explicit cell size clamped to the avatar box; before the fix the
    default-width Static collapsed to 0x0 and painted nothing.
    """
    from PIL import Image as PILImage

    from tldw_chatbook.UI.Screens.chat_screen import character_avatar_box

    screen = _bare_console_screen(ConsoleChatStore())
    spec = {
        "character_id": 7,
        "name": "Ada",
        "mode": "pixels",  # skip the graphics branch, exercise the mosaic
        "pil": PILImage.new("RGB", (64, 96), (10, 180, 200)),
        "pixels": None,
    }
    app = _AvatarHolderApp(screen, spec)
    async with app.run_test(size=(60, 30)):
        widget = app.query_one("#console-character-avatar-image", Static)
        # Before task-3793 this region was 0x0: mounted, painted nothing.
        assert widget.region.width > 0
        assert widget.region.height > 0
        # Explicit cell size from the mosaic grid, clamped to the avatar box
        # (the fallback box: no rail section body exists in this host).
        box_cols, box_lines = character_avatar_box(0)
        assert 1 <= widget.styles.width.value <= box_cols
        assert 1 <= widget.styles.height.value <= box_lines


@pytest.mark.parametrize("initial_box", (None, (30, 30)))
@pytest.mark.asyncio
async def test_initial_tiny_avatar_fills_box_before_rail_reconciliation(
    initial_box,
):
    """The first paint also enlarges small artwork to its current box."""

    screen = _bare_console_screen(ConsoleChatStore())
    spec = {
        "character_id": 7,
        "name": "Ada",
        "mode": "pixels",
        "pil": PILImage.new("RGB", (8, 8), (10, 180, 200)),
        "pixels": None,
    }
    app = _AvatarHolderApp(screen, spec, box=initial_box)

    async with app.run_test(size=(60, 30)):
        widget = app.query_one("#console-character-avatar-image", Static)
        expected = (16, 8) if initial_box is None else (30, 15)
        assert (widget.region.width, widget.region.height) == expected


@pytest.mark.asyncio
async def test_avatar_placeholder_paints_nonzero_region_in_auto_holder():
    """task-3793 regression: the no-character placeholder must stay visible.

    Same auto/auto holder as the pixels case: the placeholder Static needs
    ``width auto`` so it cannot collapse to 0x0 under Textual 8.
    """
    screen = _bare_console_screen(ConsoleChatStore())
    # TASK-23194 made the NO-CHARACTER placeholder paint nothing (the name
    # row already carries that copy), so exercise the case where the
    # placeholder is genuinely shown -- a character with no image. The 0x0
    # collapse this test guards is a property of the auto/auto holder, not
    # of which string is inside it.
    app = _AvatarHolderApp(
        screen, {"character_id": 7, "name": "Ada", "pil": None, "pixels": None}
    )
    async with app.run_test(size=(60, 30)):
        widget = app.query_one("#console-character-avatar-empty", Static)
        assert str(widget.renderable) == "no avatar"
        # Same 0x0 collapse hit the placeholder; width auto is the guard.
        assert widget.region.width > 0
        assert widget.region.height > 0


@pytest.mark.asyncio
async def test_animated_character_uses_mounted_playback_and_same_asset_mode_change(
    console_screen_with_db_and_pilot,
    tmp_path,
):
    from Tests.UI.test_character_expression_avatar import animation
    from tldw_chatbook.Widgets.Console.character_expression_avatar import (
        CharacterExpressionAvatar,
    )

    app, screen, db, pilot = console_screen_with_db_and_pilot

    async def mounted_avatar():
        previous = None
        for _ in range(100):
            await pilot.pause(0.03)
            candidate = screen.query_one(CharacterExpressionAvatar)
            if candidate is previous and candidate.current_image is not None:
                return candidate
            previous = candidate
        pytest.fail("current Console avatar did not paint")

    store = screen._ensure_console_chat_store()
    store.append_message(
        store.active_session_id, role=ConsoleMessageRole.USER, content="Hello"
    )
    await screen._sync_native_console_chat_ui()
    assert not screen._console_setup_modal_blocking()
    data = animation()
    character_id = db.add_character_card({"name": "Animated", "image": data})
    from tldw_chatbook.Actor_Packs.export import (
        ActorPackExportService,
        write_actor_pack_archive,
    )
    from tldw_chatbook.Actor_Packs.repository import ActorPackRepository
    from tldw_chatbook.Character_Chat.local_character_persona_service import (
        LocalCharacterPersonaService,
    )

    exporter = ActorPackExportService(
        db,
        LocalCharacterPersonaService(db, persona_store_path=tmp_path / "personas.json"),
        ActorPackRepository(db),
    )

    def export_bytes():
        snapshot = exporter.capture_snapshot(
            "character", str(character_id), source="local"
        )
        output = BytesIO()
        write_actor_pack_archive(snapshot, output)
        return output.getvalue()

    original_export = await asyncio.to_thread(export_bytes)
    _set_active_console_character(screen, character_id, "Animated")
    screen._session._active_native_console_session().assistant_authority_id = (
        db.get_local_authority_id()
    )
    await screen._sync_native_console_chat_ui()
    app.app_config.setdefault("appearance", {})["character_expression_mode"] = "dynamic"
    app.app_config.setdefault("console", {})["react_character_expressions"] = True
    await _refresh_avatar(screen, force=True)
    avatar = await mounted_avatar()
    assert len(avatar._prepared.frames) == 2
    # This assertion controls elapsed time explicitly. Stop automatic ticks and
    # drain any in-flight paint before asking for a particular frame.
    assert avatar._timer is not None
    avatar._timer.pause()
    for _ in range(100):
        await pilot.pause(0.01)
        if not avatar._painting:
            break
    assert not avatar._painting
    # Optional product evidence uses the real mounted rail, with a disposable DB.
    import os

    evidence_dir = os.environ.get("TLDW_PLAYBACK_EVIDENCE_DIR")
    if evidence_dir:
        Path(evidence_dir).mkdir(parents=True, exist_ok=True)
        avatar._elapsed_ms = 0
        avatar._last_tick = None
        await avatar._tick()
        await pilot.pause(0.01)
        Path(evidence_dir, "console-dynamic-first.svg").write_text(
            screen.app.export_screenshot()
        )
    avatar._elapsed_ms = 150
    avatar._last_tick = None
    await avatar._tick()
    assert avatar.current_image.getpixel((0, 0)) == (0, 0, 255, 255)
    if evidence_dir:
        await pilot.pause(0.01)
        Path(evidence_dir, "console-dynamic-second.svg").write_text(
            screen.app.export_screenshot()
        )
    await _refresh_avatar(screen)
    assert screen.query_one(CharacterExpressionAvatar) is avatar
    await _refresh_avatar(screen, force=True)
    assert screen.query_one(CharacterExpressionAvatar) is avatar
    app.app_config["appearance"]["character_expression_mode"] = "static"
    await _refresh_avatar(screen)
    static = await mounted_avatar()
    assert static is not avatar
    assert len(static._prepared.frames) == 1
    assert static.current_image.getpixel((0, 0)) == (255, 0, 0, 255)
    if evidence_dir:
        await pilot.pause(0.01)
        Path(evidence_dir, "console-static.svg").write_text(
            screen.app.export_screenshot()
        )
    assert db.get_character_card_by_id(character_id)["image"] == data
    assert await asyncio.to_thread(export_bytes) == original_export


@pytest.mark.asyncio
async def test_character_portrait_grows_and_shrinks_with_terminal(
    console_screen_with_db_and_pilot,
):
    """A tall small portrait fills new rows, then returns to its original size."""
    from Tests.UI.test_console_native_chat_flow import _configure_native_ready_console
    from tldw_chatbook.UI.Console_Modules.left_rail import ConsoleLeftRail

    _app, screen, db, pilot = console_screen_with_db_and_pilot
    _configure_native_ready_console(_app)
    await screen._sync_native_console_chat_ui()
    assert not screen._console_setup_modal_blocking()
    output = BytesIO()
    PILImage.new("RGB", (8, 64), (20, 100, 160)).save(output, format="PNG")
    character_id = db.add_character_card(
        {"name": "Tall portrait", "image": output.getvalue()}
    )
    _set_active_console_character(screen, character_id, "Tall portrait")
    await _refresh_avatar(screen)
    rail = screen.query_one(ConsoleLeftRail)
    sizes = []
    for height in (72, 144, 72):
        await pilot.resize_terminal(180, height)
        for _ in range(12):
            await pilot.pause()
        portrait = screen.query_one("#console-character-avatar-image")
        body = screen.query_one("#console-rail-section-body-character")
        bounded = screen.query_one("#console-bounded-section-character")
        sizes.append(portrait.region.size)
        assert portrait.region.width > 0
        assert body.virtual_region_with_margin.height <= bounded.max_content_lines
        assert abs(portrait.region.width * 4 - portrait.region.height) <= 4
        assert rail.character_avatar_box is not None
    assert sizes[1].height > sizes[0].height
    assert sizes[1].width > sizes[0].width
    assert sizes[2] == sizes[0]


# -- TASK-33620.15.7: the hidden no-character avatar blank -----------------


async def _paint_avatar(screen, spec: dict | None = None) -> None:
    await screen._render_character_avatar_into_section(
        spec=spec, name=None, manual_label=None, is_current=lambda: True
    )


def _avatar_children(screen) -> list:
    return list(screen.query_one("#console-character-avatar").children)


def _is_blank(widget) -> bool:
    return (
        isinstance(widget, Static)
        and widget.id == "console-character-avatar-empty"
        and not widget.display
        and str(widget.content) == ""
    )


@pytest.mark.asyncio
async def test_blank_avatar_repaint_keeps_the_mounted_blank(
    console_screen_with_db, monkeypatch
) -> None:
    """With no character, an expression change re-mounted the same blank."""

    from Tests.UI.test_console_run_tick_layout_requests import _LayoutRequests
    from tldw_chatbook.UI.Console_Modules.left_rail import ConsoleLeftRail

    requests = _LayoutRequests(monkeypatch)
    _app, screen, _db = console_screen_with_db
    await _paint_avatar(screen)
    (blank,) = _avatar_children(screen)
    assert _is_blank(blank)
    with requests.counting() as calls:
        await _paint_avatar(screen)
    assert _avatar_children(screen) == [blank]
    rail = screen.query_one("#console-left-rail", ConsoleLeftRail)
    assert [w for w in calls if w is rail or rail in w.ancestors] == []
    # Positive control: a character without an image is a visible placeholder
    # that replaces the blank, and the blank comes back after it.
    await _paint_avatar(screen, {"character_id": 7})
    (placeholder,) = _avatar_children(screen)
    assert not _is_blank(placeholder)
    await _paint_avatar(screen)
    (again,) = _avatar_children(screen)
    assert _is_blank(again) and again is not blank


@pytest.mark.asyncio
async def test_blank_avatar_decision_waits_for_an_in_flight_replacement(
    console_screen_with_db,
) -> None:
    """The keep-the-blank check runs under the mount lock.

    A replacement already holding the lock removes the blank and is then
    superseded. A blank paint that checked outside the lock saw the blank
    still attached and kept it, so the holder was left with no child at all.
    """

    from tldw_chatbook.UI.Console_Modules.left_rail import ConsoleLeftRail

    _app, screen, _db = console_screen_with_db
    await _paint_avatar(screen)
    assert _is_blank(_avatar_children(screen)[0])
    rail = screen.query_one("#console-left-rail", ConsoleLeftRail)
    holder = screen.query_one("#console-character-avatar")
    async with rail._character_avatar_mount_lock:
        paint = asyncio.create_task(_paint_avatar(screen))
        for _ in range(5):
            await asyncio.sleep(0)
        await holder.remove_children()
    await asyncio.wait_for(paint, timeout=5)
    children = _avatar_children(screen)
    assert len(children) == 1 and _is_blank(children[0]), children
