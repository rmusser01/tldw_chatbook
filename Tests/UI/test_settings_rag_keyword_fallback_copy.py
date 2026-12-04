"""Settings ▸ Domain Defaults ▸ RAG says what Automatic retrieval does without
the RAG extras (TASK-34100.35 AC#3, review r1 R1-5 / g13-ev-1).

Without the optional ``embeddings_rag`` extras the Console's automatic search
falls back to the Library's keyword search, and the New Console conversations
card's first line says so. The unit tests pin the helper's copy and that the
screen calls it with no argument; this renders the real card, with the extras
probe answering each way, so the sentence is proven to land in that card and
only when the extras are missing.
"""

from __future__ import annotations

import pytest
from textual.widgets import Static

from Tests.UI.test_destination_shells import (
    DestinationHarness,
    _active_destination_screen,
    _build_test_app,
)
from Tests.UI.test_settings_configuration_hub import (
    _open_settings_category,
    _wire_rag_profile_adapter,
)
from tldw_chatbook.RAG_Search.config_profiles import reset_profile_manager_cache
from tldw_chatbook.UI.Screens.settings_library_rag_defaults import (
    CONSOLE_AUTOMATIC_KEYWORD_COPY,
    CONSOLE_RAG_DEFAULTS_COPY,
)
from tldw_chatbook.Utils import optional_deps

#: The builtin RAG profiles read the user config through the config-participant
#: admission; the per-test sandbox redirect fails that closed
#: (`raw_source_selection_changed`), as for the neighbouring Settings RAG tests.
pytestmark = pytest.mark.bootstrap_profile


@pytest.fixture(autouse=True)
def _reset_profile_manager_cache_after_test():
    yield
    reset_profile_manager_cache()


@pytest.mark.asyncio
@pytest.mark.parametrize("installed", [False, True])
async def test_the_settings_card_shows_the_keyword_sentence_without_the_extras(
    monkeypatch, tmp_path, installed
):
    _wire_rag_profile_adapter(monkeypatch, tmp_path)
    # The card's helper imports the probe lazily from this module.
    monkeypatch.setattr(
        optional_deps, "embeddings_rag_deps_installed", lambda: installed
    )
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(190, 55)) as pilot:
        await _open_settings_category(pilot, "#settings-category-library-rag")
        screen = _active_destination_screen(host)
        card = screen.query_one("#settings-library-rag-console-defaults-card")
        lines = [str(item.renderable) for item in card.query(Static)]

    first = lines[0]
    assert first.startswith(CONSOLE_RAG_DEFAULTS_COPY)
    if installed:
        assert first == CONSOLE_RAG_DEFAULTS_COPY
        assert not any(CONSOLE_AUTOMATIC_KEYWORD_COPY in line for line in lines)
    else:
        assert first == f"{CONSOLE_RAG_DEFAULTS_COPY} {CONSOLE_AUTOMATIC_KEYWORD_COPY}"
        assert "Automatic retrieval uses keyword search" in first
