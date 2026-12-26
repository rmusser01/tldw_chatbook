"""The 0.2s transcript tick skips its message pipeline on an unchanged token."""

from types import SimpleNamespace

import pytest
from textual.css.query import QueryError

from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

pytestmark = pytest.mark.bootstrap_profile


def _screen(store):
    class _SyncScreen(ChatScreen):
        def __init__(self) -> None:  # bare shell; gate collaborators stubbed
            pass

        # Bypass the real property, which routes through the console runtime.
        @property
        def _console_chat_store(self):
            return self.__dict__.get("_test_store")

        @_console_chat_store.setter
        def _console_chat_store(self, value):
            self.__dict__["_test_store"] = value

    screen = _SyncScreen()

    def _no_dom(*_args, **_kwargs):
        raise QueryError("bare shell")

    screen.query_one = _no_dom
    fetches = []
    screen._message = SimpleNamespace(
        _native_console_messages=lambda: (fetches.append(1), [])[1]
    )
    screen._change_review_projection = SimpleNamespace(
        project=lambda messages: messages, revision_key=lambda: ("conv", 1)
    )
    screen._console_chat_store = store
    screen._console_transcript_region_or_none = lambda: None
    screen._console_transcript_sync_ticks = 0
    screen._console_transcript_sync_token = None
    return screen, fetches


async def _run(screen):
    try:
        await screen._sync_native_console_transcript()
    except Exception:  # noqa: BLE001 - later collaborators are not stubbed
        pass  # only passage PAST the gate matters here


@pytest.mark.asyncio
async def test_unchanged_token_skips_the_message_pipeline():
    store = SimpleNamespace(
        active_session_id="s1", display_projection_revision=lambda sid: 7
    )
    screen, fetches = _screen(store)

    await _run(screen)
    assert len(fetches) == 1, "first tick must run the pipeline"

    await _run(screen)
    await _run(screen)
    assert len(fetches) == 1, "unchanged token must skip the pipeline"


@pytest.mark.asyncio
async def test_token_bump_reopens_the_pipeline():
    state = {"rev": 7}
    store = SimpleNamespace(
        active_session_id="s1",
        display_projection_revision=lambda sid: state["rev"],
    )
    screen, fetches = _screen(store)

    await _run(screen)
    state["rev"] += 1
    await _run(screen)
    assert len(fetches) == 2, "a store change must re-run the pipeline"


@pytest.mark.asyncio
async def test_original_attempt_toggle_reopens_the_pipeline():
    """View original attempt changes a screen-owned preview, not the store."""
    store = SimpleNamespace(
        active_session_id="s1", display_projection_revision=lambda sid: 7
    )
    screen, fetches = _screen(store)
    screen._message._console_original_attempt_previews = {}

    await _run(screen)
    await _run(screen)
    assert len(fetches) == 1, "an unchanged preview set must skip the pipeline"
    screen._message._console_original_attempt_previews["m1"] = "original"
    await _run(screen)
    assert len(fetches) == 2, "showing an original attempt must re-run it"


@pytest.mark.asyncio
async def test_speech_state_change_reopens_the_pipeline():
    """A reply that starts or stops being read aloud changes only its header."""
    store = SimpleNamespace(
        active_session_id="s1", display_projection_revision=lambda sid: 7
    )
    screen, fetches = _screen(store)
    screen._message._console_speech_states = {"m1": "playing"}

    await _run(screen)
    await _run(screen)
    assert len(fetches) == 1, "an unchanged speech state must skip the pipeline"
    screen._message._console_speech_states["m1"] = "stopped"
    await _run(screen)
    assert len(fetches) == 2, "a stopped reply must re-run it"


@pytest.mark.asyncio
async def test_image_view_change_reopens_the_pipeline():
    """A decoded image or a view-mode toggle changes no store token."""
    store = SimpleNamespace(
        active_session_id="s1", display_projection_revision=lambda sid: 7
    )
    screen, fetches = _screen(store)
    screen._image = SimpleNamespace(view_revision=0)

    await _run(screen)
    await _run(screen)
    assert len(fetches) == 1, "an unchanged image view must skip the pipeline"
    screen._image.view_revision += 1
    await _run(screen)
    assert len(fetches) == 2, "an image view change must re-run it"


@pytest.mark.asyncio
async def test_delete_arm_reopens_the_pipeline():
    """Arming, re-arming or clearing a row-scoped delete touches no store."""
    store = SimpleNamespace(
        active_session_id="s1", display_projection_revision=lambda sid: 7
    )
    screen, fetches = _screen(store)
    message = screen._message

    await _run(screen)
    message._console_delete_scope = SimpleNamespace(message_id="m1")
    await _run(screen)
    assert len(fetches) == 1, "a scope with no pending id is not armed"
    message._pending_console_delete_message_id = "m1"
    await _run(screen)
    assert len(fetches) == 2, "arming a delete must re-run it"
    await _run(screen)
    assert len(fetches) == 2, "an unchanged arm must skip the pipeline"
    message._console_delete_arm_revision = 1
    await _run(screen)
    assert len(fetches) == 3, "re-arming the same row must re-run it"
    message._pending_console_delete_message_id = None
    await _run(screen)
    assert len(fetches) == 4, "clearing the pending id must re-run it"


def test_delete_arm_shows_only_the_scope_of_the_pending_row():
    from tldw_chatbook.UI.Console_Modules.message import transcript_gate_inputs

    scope = SimpleNamespace(message_id="m1")
    lagging = SimpleNamespace(
        _console_delete_scope=scope, _pending_console_delete_message_id="m2"
    )
    armed = SimpleNamespace(
        _console_delete_scope=scope,
        _pending_console_delete_message_id="m1",
        _console_delete_arm_revision=3,
        _console_original_attempt_previews={"b": "2", "a": "1"},
    )

    assert transcript_gate_inputs(lagging) == ((None, 0), (), ())
    assert transcript_gate_inputs(armed) == ((scope, 3), (("a", "1"), ("b", "2")), ())


@pytest.mark.asyncio
async def test_forced_pass_runs_every_fifteenth_tick():
    store = SimpleNamespace(
        active_session_id="s1", display_projection_revision=lambda sid: 7
    )
    screen, fetches = _screen(store)

    for _ in range(15):
        await _run(screen)
    assert len(fetches) == 2, "ticks 1 and 15 run; ticks 2-14 skip"


@pytest.mark.asyncio
async def test_session_switch_reopens_the_pipeline():
    state = {"session": "s1"}
    store = SimpleNamespace(
        active_session_id=None,
        display_projection_revision=lambda sid: 7,
    )
    store.active_session_id = state["session"]
    screen, fetches = _screen(store)

    await _run(screen)
    state["session"] = "s2"
    store.active_session_id = "s2"
    await _run(screen)
    assert len(fetches) == 2, "switching sessions must re-run the pipeline"


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["trace", "continuation"])
async def test_recovery_changes_are_visible_while_message_pipeline_is_gated(kind):
    from textual.app import ComposeResult
    from textual.widgets import Static

    from Tests.UI.consolidated_css import ConsolidatedCSSApp
    from Tests.UI.test_console_provider_continuation_recovery import _message
    from tldw_chatbook.UI.Console_Modules.provider_continuation_recovery import (
        ProviderContinuationRecoveryCallout,
        ProviderContinuationTranscriptRegion,
        TraceCallRecoveryCallout,
        TraceCallRecoveryState,
    )

    current = {"trace": None, "continuation": None}

    class RecoveryApp(ConsolidatedCSSApp):
        def compose(self) -> ComposeResult:
            yield ProviderContinuationTranscriptRegion(
                session_surface_builder=lambda: Static("transcript"),
                recovery_message_builder=lambda: current["continuation"],
                on_recovery_action=lambda *_: False,
                trace_recovery_state_builder=lambda: current["trace"],
            )

    app = RecoveryApp()
    async with app.run_test(size=(60, 24)) as pilot:
        await pilot.pause()
        region = app.query_one(ProviderContinuationTranscriptRegion)
        card = region.query_one(
            TraceCallRecoveryCallout
            if kind == "trace"
            else ProviderContinuationRecoveryCallout
        )
        assert region.is_mounted and not card.display
        store = SimpleNamespace(
            active_session_id="s1", display_projection_revision=lambda _sid: 7
        )
        screen, fetches = _screen(store)
        screen._console_transcript_region_or_none = lambda: region
        # One completed pass closes the gate: since #3536 the token is stored
        # only after the pipeline finishes, so a pass that raised would leave
        # the gate open and every later tick would re-run the pipeline.
        await screen._sync_native_console_transcript()
        assert fetches == [1]

        current[kind] = (
            TraceCallRecoveryState("held-send") if kind == "trace" else _message()
        )
        await screen._sync_native_console_transcript()
        assert card.display
        current[kind] = None
        await screen._sync_native_console_transcript()
        assert not card.display
        assert fetches == [1], "recovery must not reopen the message pipeline"
