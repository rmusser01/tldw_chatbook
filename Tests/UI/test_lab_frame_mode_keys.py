"""Focus-based mode switching on the Lab frame."""

from __future__ import annotations


import pytest

from textual.widgets import Button

from Tests.app_module_patches import set_app_global
from tldw_chatbook.config import get_cli_setting as _real_get_cli_setting
from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen
from tldw_chatbook.UI.Screens.lab_mode_strip import LAB_MODE_CHIP_IDS
from tldw_chatbook.UI.Screens.llm_screen import LLMScreen
from tldw_chatbook.Widgets.AppFooterStatus import AppFooterStatus
from Tests.UI.app_factory import _build_test_app

#: TASK-32628 admission / TASK-32873 opt-in (same as the other
#: Lab/Evals suites: config getters bind at collection).
pytestmark = pytest.mark.bootstrap_profile


@pytest.fixture(autouse=True)
def _deterministic_models_mount(monkeypatch):
    """Neutralise a pre-existing, unrelated timing hazard this file's
    press/pause sequences are long enough to occasionally hit (found during
    Task 7 review: 3/5 runs failed before this fixture existed).

    1. Splash-screen race. ``SplashScreen.on_mount`` (``splash_screen.py``
       ~295-297) starts a REAL 1.5s wall-clock ``set_timer`` whose callback
       mounts the app's actual default-tab screen regardless of what a test
       has since pushed. Observed directly (via an instrumented, throwaway
       run): it fired mid-test and pushed a brand-new ``ChatScreen`` on top
       of this file's already-pushed ``LLMScreen``, whose own
       ``ConsoleSetupModal`` then auto-focused its action button and stole
       ``app.focused`` out from under an assertion. Forcing
       ``splash_screen.enabled`` False here makes ``TldwCli.compose()``
       (``app.py`` ~5934) skip the splash branch and mount the main UI
       immediately, before any test below ever pushes ``LLMScreen`` -- so
       there is no later auto-transition left to race against. Every other
       section/key still resolves through the real ``get_cli_setting``, so
       this does not change any other test-environment behaviour.
    Args:
        monkeypatch: pytest's monkeypatch fixture; reverts both patches
            automatically at the end of each test.
    """

    def fake_get_cli_setting(section, key=None, default=None):
        if section == "splash_screen" and key == "enabled":
            return False
        return _real_get_cli_setting(section, key, default)

    set_app_global(monkeypatch, "get_cli_setting", fake_get_cli_setting)


async def _models(app):
    screen = LLMScreen(app)
    await app.push_screen(screen)
    return screen


def test_lab_palette_posts_only_bounded_navigation():
    from types import SimpleNamespace

    from tldw_chatbook.app_command_providers import QuickActionsProvider
    from tldw_chatbook.Constants import (
        LIBRARY_NAV_CONTEXT_INGEST,
        TAB_EVALS,
        TAB_LIBRARY,
        TAB_LLM,
        TAB_SETTINGS,
        TAB_STTS,
    )

    sent = []
    provider = SimpleNamespace(
        app=SimpleNamespace(post_message=sent.append, screen=None)
    )
    for key, route, context in (
        ("provider", TAB_SETTINGS, {"category": "providers-models"}),
        ("endpoint", TAB_LLM, {"lab_action": "connect"}),
        ("install", TAB_LLM, {"lab_action": "install"}),
        ("transcribe", TAB_LIBRARY, {LIBRARY_NAV_CONTEXT_INGEST: True}),
        ("dictate", TAB_STTS, {"view": "dictation"}),
        ("generate", TAB_STTS, {"view": "playground"}),
        ("evals", TAB_EVALS, {}),
    ):
        QuickActionsProvider.execute_quick_action(provider, f"lab_{key}")
        message = sent.pop()
        assert isinstance(message, NavigateToScreen)
        assert (message.screen_name, message.screen_context) == (route, context)
        assert not sent


async def _await_focus(pilot, screen, field_id):
    for _ in range(1500):
        if getattr(screen.focused, "id", None) == field_id:
            return
        await pilot.pause(0.02)
    raise AssertionError(f"{field_id} never got focus; {screen.focused!r} has it")


async def _press_action(pilot, screen, button_id):
    """Press a shortcut once the screen's own entry focus has settled.

    Before that, entry focus can land after ``focus()`` and take the Enter.
    """
    for _ in range(1500):
        if screen.focused is not None:
            break
        await pilot.pause(0.02)
    screen.query_one(f"#{button_id}").focus()
    await _await_focus(pilot, screen, button_id)
    await pilot.press("enter")


@pytest.mark.asyncio
async def test_models_connection_and_compact_focus_preserve_endpoint_draft():
    """The connection shortcut must reveal the real field without probing."""
    app = _build_test_app()
    async with app.run_test(size=(80, 24)) as pilot:
        screen = await _models(app)
        await pilot.pause()
        original = screen.rail_layout
        assert screen.lab_compact
        assert screen.lab_header_state().status_label == "Idle"
        assert screen.query_one("#lab-connect").is_on_screen
        await _press_action(pilot, screen, "lab-connect")
        # The provider views mount after the Models body (8c5719b56d).
        await _await_focus(pilot, screen, "llamacpp-existing-url")
        field = screen.query_one("#llamacpp-existing-url")
        assert screen.focused is field
        assert field.is_on_screen
        await pilot.press("a", "left_square_bracket", "right_square_bracket")
        draft = field.value
        assert draft.endswith("a[]")
        await pilot.press("f6")
        assert screen.query_one("#lab-inspector").display
        assert not screen.query_one("#lab-body").display
        await pilot.press("f6")
        assert screen.query_one("#lab-rail").display
        await pilot.press("f6")
        assert screen.focused is field
        # A wide but short terminal shows one pane too.
        for *dimensions, compact in (
            (100, 30, True),
            (120, 40, False),
            (160, 24, True),
            (160, 50, False),
            (200, 29, True),
            (200, 30, False),
            (80, 24, True),
        ):
            await pilot.resize_terminal(*dimensions)
            await pilot.pause()
            assert screen.lab_compact is compact
            assert screen.rail_layout == original
            assert screen.focused is field
            assert field.value == draft
            assert field.is_on_screen


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(80, 24), (200, 50)])
async def test_install_local_focuses_the_chat_model_list(size):
    """Focus must follow the shortcut, also when the list is already mounted."""
    app = _build_test_app()
    async with app.run_test(size=size) as pilot:
        screen = await _models(app)
        await pilot.pause()
        for leave_with in ("installed", None):
            await _press_action(pilot, screen, "lab-install")
            await _await_focus(pilot, screen, "remote-model-query")
            field = screen.query_one("#remote-model-query")
            assert screen.focused is field
            assert field.is_on_screen
            assert screen.llm_window.active_view == "remote"
            if leave_with:
                screen.llm_window.active_view = leave_with
                # Installed takes focus once mounted; let that finish first.
                pane = screen.query_one("#llm-view-installed")
                for _ in range(1500):
                    if screen.focused and pane in screen.focused.ancestors:
                        break
                    await pilot.pause(0.02)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("opener", "field_id"),
    [
        ("open_model_search", "remote-model-query"),
        ("open_existing_connection", "llamacpp-existing-url"),
    ],
)
async def test_a_shortcut_used_while_the_window_builds(monkeypatch, opener, field_id):
    """It must still open its view, and must not focus a pane the user left."""
    from tldw_chatbook.UI.LLM_Management_Window import LLMManagementWindow

    compose = LLMManagementWindow.compose

    def compose_after_shortcut(window):
        # No pane exists yet, so the view watcher has nothing to show.
        getattr(window, opener)()
        yield from compose(window)

    monkeypatch.setattr(LLMManagementWindow, "compose", compose_after_shortcut)
    app = _build_test_app()
    async with app.run_test(size=(80, 24)) as pilot:
        screen = await _models(app)
        await _await_focus(pilot, screen, field_id)
        await pilot.pause()
        assert screen.query_one(f"#{field_id}").is_on_screen
        window = screen.llm_window
        view = window.active_view

        # Replay the late mount while another compact pane is showing.
        screen._show_lab_pane("lab-inspector")
        await pilot.pause()
        window._pending_task_focus = (view, f"#{field_id}")
        window._finish_deferred_view_activation(view)
        for _ in range(1500):
            if window._pending_task_focus is None:
                break
            await pilot.pause(0.02)
        assert window._pending_task_focus is None
        await pilot.pause()
        assert getattr(screen.focused, "id", None) != field_id

        # Choosing another view cancels the request.
        window._pending_task_focus = (view, f"#{field_id}")
        window.active_view = "installed"
        assert window._pending_task_focus is None


class _NavigationProbeLLMScreen(LLMScreen):
    """An ``LLMScreen`` that records ``NavigateToScreen`` instead of letting
    it reach the app's real handler.

    Used only by the test below: it needs a way to prove focus movement
    posts no navigation, and ``event.stop()`` here keeps that a self-
    contained check rather than triggering the app's actual navigation.
    """

    def __init__(self, app_instance):
        super().__init__(app_instance)
        self.navigated: list[str] = []

    def on_navigate_to_screen(self, message: NavigateToScreen) -> None:
        self.navigated.append(message.screen_name)
        message.stop()


@pytest.mark.asyncio
async def test_bracket_moves_focus_along_the_strip_without_navigating():
    """`[`/`]` must move focus only -- Enter on the focused chip is what
    navigates (see ``LabScreen.action_lab_mode_focus``'s docstring).

    ``navigated`` used to be a local list nothing ever appended to, so
    ``assert navigated == []`` passed vacuously regardless of whether
    bracket-key focus movement posted ``NavigateToScreen`` or not. This
    intercepts the message for real via ``_NavigationProbeLLMScreen``.
    """
    app = _build_test_app()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = _NavigationProbeLLMScreen(app)
        await app.push_screen(screen)
        await pilot.pause()
        await pilot.pause()
        screen.query_one(f"#{LAB_MODE_CHIP_IDS[0]}", Button).focus()
        await pilot.pause()

        await pilot.press("right_square_bracket")
        await pilot.pause()

        assert app.focused is not None
        assert app.focused.id == LAB_MODE_CHIP_IDS[1]
        assert screen.navigated == [], "moving focus must not navigate"


@pytest.mark.asyncio
async def test_bracket_wraps_at_both_ends():
    app = _build_test_app()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = await _models(app)
        await pilot.pause()
        await pilot.pause()

        screen.query_one(f"#{LAB_MODE_CHIP_IDS[0]}", Button).focus()
        await pilot.pause()
        await pilot.press("left_square_bracket")
        await pilot.pause()
        assert app.focused.id == LAB_MODE_CHIP_IDS[-1]

        await pilot.press("right_square_bracket")
        await pilot.pause()
        assert app.focused.id == LAB_MODE_CHIP_IDS[0]


@pytest.mark.asyncio
async def test_bracket_starts_from_the_active_chip_when_nothing_is_focused():
    """With focus elsewhere, the first press should land beside the active
    mode rather than jumping to an arbitrary end of the strip."""
    app = _build_test_app()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = await _models(app)
        await pilot.pause()
        await pilot.pause()
        screen.set_focus(None)
        await pilot.pause()

        await pilot.press("right_square_bracket")
        await pilot.pause()

        assert app.focused.id == LAB_MODE_CHIP_IDS[1]


@pytest.mark.asyncio
async def test_the_footer_advertises_the_mode_keys():
    app = _build_test_app()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = await _models(app)
        await pilot.pause()
        await pilot.pause()
        footer = screen.query_one(AppFooterStatus)
        # `shortcut_text` is the assertable surface; AppFooterStatus has no
        # render() of its own. Existing hint tests use the same property.
        assert "←/→ [ ]" in footer.shortcut_text
        # "Move mode focus", not "Switch mode": the action moves focus along
        # the strip and never navigates -- the adjacent `Enter  Go` hint is
        # the half that commits. The footer must not promise otherwise.
        assert "Move mode focus" in footer.shortcut_text
        assert "Switch mode" not in footer.shortcut_text


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["llm", "stts", "evals"])
async def test_a_lab_action_for_the_open_screen_keeps_that_screen(route):
    """Navigating again rebuilt the screen and cancelled a running evaluation."""
    from types import SimpleNamespace

    from textual.command import CommandPalette

    from tldw_chatbook.UI.Navigation.lab_palette_actions import open_lab_action

    action, context = {
        "llm": ("lab_endpoint", {"lab_action": "connect"}),
        "stts": ("lab_dictate", {"view": "dictation"}),
        "evals": ("lab_evals", None),
    }[route]
    shown, applied, sent = [], [], []
    screen = SimpleNamespace(
        screen_name=route,
        show_lab_task=lambda: shown.append(True),
        apply_navigation_context=applied.append,
    )
    palette = CommandPalette()
    for stack in ([screen], [screen, palette]):
        app = SimpleNamespace(
            screen=stack[-1], screen_stack=stack, post_message=sent.append
        )
        assert open_lab_action(app, action)
    assert not sent and len(shown) == 2
    assert applied == ([context] * 2 if context else [])
    # Any other Lab task still navigates.
    other = "lab_evals" if route != "evals" else "lab_dictate"
    assert open_lab_action(app, other) and len(sent) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["llm", "stts", "evals"])
async def test_entry_focus_lands_in_the_task_at_minimum_size(mode):
    from tldw_chatbook.UI.Screens.evals_screen import EvalsScreen
    from tldw_chatbook.UI.Screens.stts_screen import STTSScreen

    app = _build_test_app()
    async with app.run_test(size=(80, 24)) as pilot:
        screen = {"llm": LLMScreen, "stts": STTSScreen, "evals": EvalsScreen}[mode](app)
        await app.push_screen(screen)
        for _ in range(100):
            await pilot.pause(0.02)
            # Models starts on its own task row, directly above the pane.
            region = "lab-model-actions" if mode == "llm" else "lab-body"
            focused = screen.focused
            if (
                focused
                and any(item.id == region for item in focused.ancestors)
                and focused.is_on_screen
            ):
                break
        else:
            pytest.fail(f"focus stayed on {screen.focused}")
        # The in-place palette entries find an open screen by its route name.
        assert screen.screen_name == mode
        # Late controls must not pull focus back once the user has moved it.
        chip = screen.query_one("#lab-mode-strip .is-active", Button)
        chip.focus()
        await pilot.pause()
        if mode != "llm":  # Models has its own row, with nothing to wait for.
            screen._focus_lab_entry(tries=1, parked=focused)
        await pilot.pause(0.3)
        assert screen.focused is chip


@pytest.mark.asyncio
async def test_a_resize_during_a_recompose_is_not_lost():
    from tldw_chatbook.UI.Screens.evals_screen import EvalsScreen

    app = _build_test_app()
    async with app.run_test(size=(160, 50)) as pilot:
        screen = EvalsScreen(app)
        await app.push_screen(screen)
        await pilot.pause(0.5)
        assert not screen.lab_compact
        await screen.query_one("LabWorkbench").remove()
        await pilot.resize_terminal(80, 24)
        for _ in range(100):
            if screen.lab_compact:
                break
            await pilot.pause(0.02)
        assert screen.lab_compact
        # The rebuilt frame opens as one pane, as it would at this size.
        await screen.recompose()
        await pilot.pause(0.3)
        shown = [
            pane
            for pane in ("lab-rail", "lab-body", "lab-inspector")
            if screen.query_one(f"#{pane}").display
        ]
        assert shown == [screen._lab_pane]
