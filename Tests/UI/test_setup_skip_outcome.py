"""TASK-34100.10 (AC#7, AC#17): what Skip setup records and where it lands.

Skip dismissed ``{"completed": True, "exit_route": None}``. Completion released
the startup model-list check while no answer was recorded, so "Check model
lists online?" popped up over the screen beneath the wizard (Home, on a first
run), naming seven providers none of which had a key; and because the route
was None the user stayed on Home while Exit setup landed on the Console.

Skip now records the Summary's default answer (consent recorded, automatic
check off) in the same commit as ``setup_completed``, unless an answer is
already on file, and a first run's Skip lands on the Console with its Get
started card. A re-run's Skip still stays on the screen it was opened from.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tldw_chatbook.Constants import TAB_CHAT
from tldw_chatbook.UI.Wizards import first_run_setup_state as wizard_state
from tldw_chatbook.UI.Wizards.first_run_finish_later import skip_setup

_DEFAULT_ANSWER = {"refresh_consent_recorded": True, "auto_refresh_enabled": False}


class _Container(SimpleNamespace):
    """A wizard container stand-in that records its one commit."""

    def __init__(self, *, model_catalog=None, rerun=False) -> None:
        app_config = {}
        if model_catalog is not None:
            app_config["model_catalog"] = model_catalog
        super().__init__(
            app_instance=SimpleNamespace(app_config=app_config),
            rerun=rerun,
            commits=[],
            _draft_mutation_lock=asyncio.Lock(),
            _draft_mutations_terminal=False,
            _dismiss_screen=MagicMock(),
            _show_completion_save_error=MagicMock(),
            is_attached=False,
        )

    async def commit_config(self, settings, *, delete_keys=None):
        self.commits.append((settings, delete_keys))
        return True

    async def _complete_setup_locked(self) -> bool:
        """The real container's completion commit, on this stand-in."""
        from tldw_chatbook.UI.Wizards.FirstRunSetupWizard import SetupWizardContainer

        return await SetupWizardContainer._complete_setup_locked(self)


@pytest.mark.asyncio
async def test_skip_records_the_summary_default_answer_in_its_completion_commit() -> None:
    container = _Container(model_catalog={"refresh_consent_recorded": False})

    await skip_setup(container)

    [(settings, delete_keys)] = container.commits
    assert settings["first_run"][wizard_state.SETUP_COMPLETED_KEY] is True
    assert settings["model_catalog"] == _DEFAULT_ANSWER
    assert delete_keys == wizard_state.build_setup_draft_mutation(None)[1]
    assert container._draft_mutations_terminal is True


@pytest.mark.asyncio
async def test_skip_never_overwrites_an_answer_already_on_file() -> None:
    container = _Container(
        model_catalog={"refresh_consent_recorded": True, "auto_refresh_enabled": True}
    )

    await skip_setup(container)

    [(settings, _delete_keys)] = container.commits
    assert "model_catalog" not in settings, settings


@pytest.mark.asyncio
async def test_a_first_run_skip_lands_on_the_console() -> None:
    container = _Container(model_catalog={})

    await skip_setup(container)

    container._dismiss_screen.assert_called_once_with(
        {"completed": True, "exit_route": TAB_CHAT}
    )


@pytest.mark.asyncio
async def test_a_rerun_skip_stays_where_it_was_opened() -> None:
    container = _Container(model_catalog={}, rerun=True)

    await skip_setup(container)

    container._dismiss_screen.assert_called_once_with(
        {"completed": True, "exit_route": None}
    )


@pytest.mark.asyncio
async def test_skip_commits_what_finishing_commits_plus_the_answer(monkeypatch) -> None:
    """Parity pin: Skip mirrors ``_complete_setup_locked``'s own commit."""
    from tldw_chatbook.UI.Wizards.FirstRunSetupWizard import SetupWizardContainer

    commits: list[tuple[dict, dict]] = []

    async def commit_config(settings, *, delete_keys=None, after_write=None):
        commits.append((settings, delete_keys))
        return True

    finished = SetupWizardContainer(SimpleNamespace(app_config={}))
    finished.commit_config = commit_config
    assert await finished._complete_setup_locked() is True

    skipped = SetupWizardContainer(SimpleNamespace(app_config={}))
    skipped.commit_config = commit_config
    skipped._dismiss_screen = MagicMock()
    monkeypatch.setattr(
        "tldw_chatbook.UI.Wizards.first_run_finish_later.wizard_config_sections",
        lambda _wizard, *names: {name: {} for name in names},
    )
    await skip_setup(skipped)

    (finish_settings, finish_deletes), (skip_settings, skip_deletes) = commits
    assert skip_deletes == finish_deletes
    assert {k: v for k, v in skip_settings.items() if k != "model_catalog"} == (
        finish_settings
    )
    assert skip_settings["model_catalog"] == _DEFAULT_ANSWER
    assert skipped._draft_mutations_terminal is True
