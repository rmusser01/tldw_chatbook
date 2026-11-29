"""TASK-34100.10 AC#7 (review r2, g02-r2-01): a launch with nothing to ask still offers.

The launch holds the project-.SKILLS import offer while the model-list consent
question is open (ADR-020: consent owns that launch; spec 2026-08-17 §5.4).
The mount-time scheduler opens the question whenever no answer is on file. It
cannot yet tell whether any provider has a key: that read happens in the
deferred consent push, so the launch's first paint pays no credential reads.
Since AC#7 the push asks only about providers with a usable key, and with
none it returned without asking or recording. The held offer never ran, and
every launch of a keyless, unconsented profile (a local-only llama.cpp setup,
a first run that exited without saving, a config older than the question)
repeated that, so the .SKILLS offer never appeared.

These boot the real app and run the real mount-time pair:
``_push_initial_screen`` calls ``_schedule_catalog_refresh_then_env_key_notice``,
which defers ``_push_model_catalog_consent_modal``. ``run_test`` is headless,
and both halves skip the question when headless (no user to answer), so each
half runs its real body as a terminal launch would: ``is_headless`` reads False
for the duration of that one synchronous call. They launch with ``--no-splash``
(``_cli_no_splash``), whose post-mount path runs the same ``_push_initial_screen``;
the splash ordering is pinned in test_model_catalog_consent_modal.py.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from types import MethodType
from unittest.mock import MagicMock, PropertyMock, patch

import pytest

from Tests.UI.app_factory import _build_test_app
from tldw_chatbook.config import DEFAULT_CONFIG_FROM_TOML
from tldw_chatbook.LLM_Provider_Catalog.local_llm_provider_catalog_service import (
    StartupRefreshScope,
)
from tldw_chatbook.UI.Screens.home_screen import HomeScreen
from tldw_chatbook.UI.Screens.model_catalog_consent import (
    ModelCatalogConsentModal,
    consent_scope,
)

# Real-app boots read the collection-time config source (the per-test redirect
# trips `raw_source_selection_changed`); the root conftest hands the shared
# bootstrap config.toml back after each test (TASK-36478).
pytestmark = pytest.mark.bootstrap_profile

_PAIR = (
    "_schedule_catalog_refresh_then_env_key_notice",
    "_push_model_catalog_consent_modal",
)


_SETTLE_SECONDS = 30.0  # a boot under machine load; a green run settles in ~2 s


async def _wait_until(pilot, condition: Callable[[], bool], *, context: str) -> None:
    """Poll the running app until ``condition`` holds, then fail."""
    deadline = time.monotonic() + _SETTLE_SECONDS
    while time.monotonic() < deadline:
        if condition():
            return
        await pilot.pause()
        await asyncio.sleep(0.05)
    assert condition(), f"not met within {_SETTLE_SECONDS:.0f} s: {context}"


def _only_these_provider_keys(monkeypatch, **keys: str) -> None:
    """Clear every provider env key, then export ``keys`` (fake values)."""
    for table in DEFAULT_CONFIG_FROM_TOML["api_settings"].values():
        if isinstance(table, dict) and isinstance(table.get("api_key_env_var"), str):
            monkeypatch.delenv(table["api_key_env_var"], raising=False)
    for name, value in keys.items():
        monkeypatch.setenv(name, value)


def _launch(monkeypatch, *, setup_completed: bool = True, **keys: str):
    """A ``--no-splash`` app over Home with only ``keys`` exported.

    The factory stubs ``providers_models`` to ``{}``, which the catalog
    service reads as "no provider lists", so every provider would fall out of
    the startup scope whatever its key. The real loader reads the profile's
    ``[providers]`` table, as a launch does.
    """
    from tldw_chatbook.app import TldwCli

    _only_these_provider_keys(monkeypatch, **keys)
    app = _build_test_app(
        configured_default="home", first_run_setup_completed=setup_completed
    )
    TldwCli._init_providers_models(app)
    assert "OpenAI" in app.providers_models, sorted(app.providers_models)
    app._cli_no_splash = True
    return app


def _run_the_pair_as_a_terminal_launch(app) -> list[tuple[str, object]]:
    """Wrap each half of the pair; record ``(name, return value)`` once it ran."""
    ran: list[tuple[str, object]] = []
    for name in _PAIR:
        real = getattr(type(app), name)

        def run(self, _real=real, _name=name):
            with patch.object(
                type(self), "is_headless", new_callable=PropertyMock, return_value=False
            ):
                result = _real(self)
            ran.append((_name, result))
            return result

        setattr(app, name, MethodType(run, app))
    return ran


def _spy_catalog_refreshes(monkeypatch) -> list[str]:
    """Record every startup catalog pass (Tests/UI already keeps it offline)."""
    from tldw_chatbook.app import TldwCli

    refreshes: list[str] = []

    async def refresh(_app) -> None:
        refreshes.append("refresh")

    monkeypatch.setattr(TldwCli, "_refresh_model_catalogs", refresh)
    return refreshes


def _notices(monkeypatch, app) -> list[str]:
    seen: list[str] = []
    real_notify = app.notify

    def spy(message, *args, **kwargs):
        seen.append(str(message))
        return real_notify(message, *args, **kwargs)

    monkeypatch.setattr(app, "notify", spy)
    return seen


def _consent_modals(app) -> list[object]:
    return [s for s in app.screen_stack if isinstance(s, ModelCatalogConsentModal)]


@pytest.mark.asyncio
async def test_a_keyless_unconsented_launch_still_offers_the_skills_import(
    monkeypatch,
) -> None:
    """The reviewer's probe: consent_pending=True, no modal, no offer, every launch."""
    app = _launch(monkeypatch)
    offer = MagicMock(name="project_skills_offer")
    app._maybe_offer_project_skills_import = offer
    refreshes = _spy_catalog_refreshes(monkeypatch)
    ran = _run_the_pair_as_a_terminal_launch(app)

    async with app.run_test(size=(120, 40)) as pilot:
        await _wait_until(
            pilot,
            lambda: len(ran) == 2 and isinstance(app.screen, HomeScreen),
            context=f"the pair to run over Home; ran={ran}",
        )
        await pilot.pause()

        # The launch held its offer for the question, as designed ...
        assert ran[0] == ("_schedule_catalog_refresh_then_env_key_notice", True)
        assert consent_scope(app) == StartupRefreshScope(public=("OpenRouter",))
        # ... and the push, finding no keyed provider, asked nothing and ran it.
        assert _consent_modals(app) == []
        offer.assert_called_once_with()
        assert refreshes == []
        assert app._startup_model_catalog_consent_required is False


@pytest.mark.asyncio
async def test_an_env_key_outside_the_check_shows_its_notice_and_the_offer(
    monkeypatch,
) -> None:
    """MiniMax keys silence first-run setup but have no startup model-list check.

    So the launch holds both the env-key notice and the .SKILLS offer for a
    question that has no keyed provider to ask about; the push releases both.
    """
    app = _launch(
        monkeypatch, setup_completed=False, MINIMAX_API_KEY="mm-test-consent-launch"
    )
    offer = MagicMock(name="project_skills_offer")
    app._maybe_offer_project_skills_import = offer
    refreshes = _spy_catalog_refreshes(monkeypatch)
    ran = _run_the_pair_as_a_terminal_launch(app)
    notices = _notices(monkeypatch, app)

    async with app.run_test(size=(120, 40)) as pilot:
        await _wait_until(
            pilot,
            lambda: len(ran) == 2 and isinstance(app.screen, HomeScreen),
            context=f"the pair to run over Home; ran={ran}",
        )
        await pilot.pause()

        assert ran[0] == ("_schedule_catalog_refresh_then_env_key_notice", True)
        assert consent_scope(app).keyed == ()
        assert _consent_modals(app) == []
        assert [n for n in notices if "MINIMAX_API_KEY" in n], notices
        offer.assert_called_once_with()
        assert refreshes == []


@pytest.mark.asyncio
async def test_a_keyed_unconsented_launch_asks_and_the_offer_waits(monkeypatch) -> None:
    """The counterpart: with a key, consent owns the launch (one modal per launch)."""
    app = _launch(monkeypatch, OPENAI_API_KEY="sk-test-consent-launch")
    offer = MagicMock(name="project_skills_offer")
    app._maybe_offer_project_skills_import = offer
    refreshes = _spy_catalog_refreshes(monkeypatch)
    ran = _run_the_pair_as_a_terminal_launch(app)

    async with app.run_test(size=(120, 40)) as pilot:
        await _wait_until(
            pilot,
            lambda: isinstance(app.screen, ModelCatalogConsentModal),
            context=f"the consent modal on top; ran={ran}, "
            f"stack={[type(s).__name__ for s in app.screen_stack]}",
        )
        modal = app.screen
        assert ran[0] == ("_schedule_catalog_refresh_then_env_key_notice", True)
        assert "OpenAI" in modal.scope.keyed, modal.scope
        offer.assert_not_called()

        await pilot.press("escape")  # "Don't check"
        await _wait_until(
            pilot,
            lambda: not _consent_modals(app),
            context="the deny answer to dismiss the modal",
        )
        await pilot.pause()

        # The answered question still owned this launch: the offer waits.
        offer.assert_not_called()
        assert refreshes == []
