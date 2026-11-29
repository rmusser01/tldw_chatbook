"""TASK-34100.10 AC#7: the model-list question is asked only about real keys.

Right after Skip, with nothing configured, chatbook asked "Check model lists
online?" and claimed it would use "your configured API keys" for a fixed list
of seven providers. The question now names only the providers the startup
pass would reach with a key (``startup_refresh_scope``) and is not shown when
there are none; then nothing is checked and the held env-key notice shows.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from textual.app import App
from textual.widgets import Static

from Tests.LLM_Provider_Catalog.test_model_auto_refresh import _service
from tldw_chatbook.app import TldwCli
from tldw_chatbook.LLM_Provider_Catalog.local_llm_provider_catalog_service import (
    StartupRefreshScope,
)
from tldw_chatbook.UI.Screens.model_catalog_consent import (
    ModelCatalogConsentModal,
    consent_copy,
    consent_scope,
)


def test_the_copy_names_only_the_keyed_providers() -> None:
    copy = consent_copy(StartupRefreshScope(keyed=("OpenAI", "Anthropic")))

    assert "OpenAI, Anthropic" in copy
    for absent in ("MistralAI", "Moonshot", "OpenRouter", "QwenCloud", "ZAI"):
        assert absent not in copy, copy
    assert "using your API keys" in copy


def test_the_copy_says_when_a_public_list_is_checked_without_a_key() -> None:
    copy = consent_copy(StartupRefreshScope(keyed=("OpenAI",), public=("OpenRouter",)))

    assert "OpenRouter's public model list is checked too" in copy
    assert "no key is sent" in copy


class _ConsentHost(App):
    def __init__(self, modal) -> None:
        super().__init__()
        self._modal = modal

    def on_mount(self) -> None:
        self.push_screen(self._modal)


@pytest.mark.asyncio
async def test_the_modal_renders_the_scope_copy() -> None:
    modal = ModelCatalogConsentModal(StartupRefreshScope(keyed=("OpenAI",)))
    async with _ConsentHost(modal).run_test() as pilot:
        await pilot.pause()
        shown = str(modal.query_one("#model-catalog-consent-copy", Static).render())

    assert "OpenAI" in shown
    assert "Anthropic" not in shown


class _PushHost:
    """Minimal self for the unbound consent push, over the REAL catalog service.

    Review r1 (TEV-g02-01): the push used to be tested against a stub
    ``startup_refresh_scope``, the very seam that decides whether to ask;
    ``consent_scope`` swallows errors into an empty scope (ask nothing), so a
    broken real call would silently never ask and every test stayed green.
    """

    is_headless = False
    # The real release step, as TldwCli has it through FeatureGlueMixin.
    _release_what_the_launch_held = TldwCli._release_what_the_launch_held

    def __init__(self, environ: dict[str, str]) -> None:
        self.local_llm_provider_catalog_service = _service({}, [], environ=environ)
        self.push_screen = MagicMock()
        self._show_pending_env_key_notice = MagicMock()
        self._handle_model_catalog_consent = MagicMock()
        self._startup_model_catalog_consent_required = True
        self._startup_model_catalog_refresh_scheduled = True


@pytest.fixture(autouse=True)
def _settings(monkeypatch) -> None:
    """Default ``[model_catalog]`` settings; keep the read off the real profile."""
    monkeypatch.setattr("tldw_chatbook.config.load_settings", lambda: {})


@pytest.mark.parametrize(
    ("environ", "expected"),
    [
        (
            {"OPENAI_API_KEY": "sk-test"},
            StartupRefreshScope(keyed=("OpenAI",), public=("OpenRouter",)),
        ),
        ({}, StartupRefreshScope(public=("OpenRouter",))),
    ],
)
def test_consent_scope_reads_the_real_service(environ, expected) -> None:
    """The app-side read, end to end over the real service and key gates."""
    assert consent_scope(_PushHost(environ)) == expected


def test_no_keyed_provider_means_no_question_and_the_held_notice_shows() -> None:
    host = _PushHost({})

    TldwCli._push_model_catalog_consent_modal(host)

    host.push_screen.assert_not_called()
    assert host._startup_model_catalog_consent_required is False
    # Review r1 (TEV-g02-02): released, so a later schedule this session
    # (setup adds a key) can still ask instead of returning early.
    assert host._startup_model_catalog_refresh_scheduled is False
    host._show_pending_env_key_notice.assert_called_once_with()


def test_a_keyed_provider_is_asked_about_by_name() -> None:
    scope = StartupRefreshScope(keyed=("OpenAI",), public=("OpenRouter",))
    host = _PushHost({"OPENAI_API_KEY": "sk-test"})

    TldwCli._push_model_catalog_consent_modal(host)

    host.push_screen.assert_called_once()
    modal, callback = host.push_screen.call_args.args
    assert isinstance(modal, ModelCatalogConsentModal)
    assert modal.scope == scope
    assert callback is host._handle_model_catalog_consent
    host._show_pending_env_key_notice.assert_not_called()


# Review r2 (g02-r2-01): the launch holds its .SKILLS offer while the question
# is open. A push that finds no keyed provider asks nothing, so it must make
# the held offer itself, or a keyless, unconsented profile never sees it.


@pytest.mark.parametrize(
    ("after_setup_completion", "held"),
    [(False, True), (True, False)],
    ids=["the-launch-holds-it", "a-setup-release-does-not"],
)
def test_only_the_launch_call_holds_the_skills_offer(
    monkeypatch, after_setup_completion, held
) -> None:
    """A setup that finishes later never makes the launch's offer mid-session."""
    monkeypatch.setattr("tldw_chatbook.app_feature_glue.load_settings", lambda: {})
    host = MagicMock(
        app_config={"first_run": {"setup_completed": True}},
        _startup_model_catalog_refresh_scheduled=False,
    )

    assert TldwCli._schedule_startup_model_catalog_refresh(
        host, after_setup_completion=after_setup_completion, environ={}
    )

    host.call_after_refresh.assert_called_once_with(
        host._push_model_catalog_consent_modal
    )
    assert host._startup_skills_offer_held is held


def test_with_nothing_to_ask_the_push_makes_the_held_offer_once() -> None:
    host = _PushHost({})
    host._startup_skills_offer_held = True
    host._maybe_offer_project_skills_import = MagicMock()

    TldwCli._push_model_catalog_consent_modal(host)

    host.push_screen.assert_not_called()
    host._maybe_offer_project_skills_import.assert_called_once_with()
    assert host._startup_skills_offer_held is False
    # A later keyless release this session (setup finished, still no key).
    TldwCli._push_model_catalog_consent_modal(host)
    host._maybe_offer_project_skills_import.assert_called_once_with()


def test_a_push_the_launch_held_nothing_for_makes_no_offer() -> None:
    host = _PushHost({})
    host._maybe_offer_project_skills_import = MagicMock()

    TldwCli._push_model_catalog_consent_modal(host)

    host._maybe_offer_project_skills_import.assert_not_called()


def test_a_keyed_push_asks_and_the_offer_waits_a_launch() -> None:
    """One modal per launch: the question owns it, as before."""
    host = _PushHost({"OPENAI_API_KEY": "sk-test"})
    host._startup_skills_offer_held = True
    host._maybe_offer_project_skills_import = MagicMock()

    TldwCli._push_model_catalog_consent_modal(host)

    host.push_screen.assert_called_once()
    host._maybe_offer_project_skills_import.assert_not_called()


def test_a_modal_that_cannot_load_still_releases_what_the_launch_held(
    monkeypatch,
) -> None:
    """Code review 2026-11-28: the import-failure return stranded the offer.

    With the modal's module unimportable nothing is asked this launch, as
    with no keyed provider, so the held notice and offer happen now.
    """
    import sys

    monkeypatch.setitem(
        sys.modules, "tldw_chatbook.UI.Screens.model_catalog_consent", None
    )
    host = _PushHost({"OPENAI_API_KEY": "sk-test"})
    host._startup_skills_offer_held = True
    host._maybe_offer_project_skills_import = MagicMock()

    TldwCli._push_model_catalog_consent_modal(host)

    host.push_screen.assert_not_called()
    host._show_pending_env_key_notice.assert_called_once_with()
    host._maybe_offer_project_skills_import.assert_called_once_with()
    assert host._startup_skills_offer_held is False
