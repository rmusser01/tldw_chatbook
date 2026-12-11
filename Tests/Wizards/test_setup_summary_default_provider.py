"""The Summary's Provider and Default model rows ask about the default's provider.

TASK-34100.20 review r2 (g08-r2-01, g08vr2-01, Major). ``build_summary_rows``
asked ``has_usable_chat_provider`` whether ANY provider was usable. After a
keyless llama.cpp save, a Model skip, Back, and OpenAI chosen with its key
skipped, ``[chat_defaults]`` still held the template's OpenAI ·
gpt-5.6-terra while only llama.cpp could chat, so the Summary read
'✓ Provider — OpenAI' and '✓ Default model — gpt-5.6-terra' and offered
Start chatting, which opened a Console with no usable model (live:
setup-wizard-ux-qa/evidence/g08v6-vr2-summary-row-1run/). Dev read
'✗ Provider — no credentials or saved endpoint', '– Default model — not
selected' and Review provider setup: the task-2724/TASK-1504 template-honesty
rule. Both rows now ask the one predicate about ``[chat_defaults]``'
provider only; the boot offer keeps the any-provider answer.

A real wizard and the real atomic persistence on the bootstrap profile; only
the provider's model listing is an in-process stand-in returning the real
result types (``Tests/Wizards/model_skip_harness.py``).
"""

from __future__ import annotations

import pytest
from textual.widgets import Button

from Tests.Wizards.model_skip_harness import (
    ENDPOINT,
    defaults,
    provider_table,
    skip,
    skip_wizard,
    to_model_with_a_local_server,
)
from Tests.Wizards.provider_step_harness import (
    SIZE,
    WizardHost,
    current_step,
    pick_provider,
    static_text,
    wait_for_step,
    wait_until,
)
from tldw_chatbook.Chat.provider_setup_persistence import canonical_provider_key
from tldw_chatbook.UI.Wizards.first_run_setup_state import (
    STEP_MODEL,
    STEP_PROTECT,
    STEP_PROVIDER,
    STEP_SUMMARY,
    STEP_VOICE,
)

pytestmark = pytest.mark.bootstrap_profile


@pytest.mark.asyncio
async def test_a_saved_local_server_never_ticks_a_keyless_default_after_back(
    monkeypatch,
):
    """llama.cpp saved with Model skipped, then Back and OpenAI with no key."""
    before = defaults()
    assert canonical_provider_key(before[0]) == "openai", "the shipped default"
    wizard = skip_wizard(monkeypatch)
    app = WizardHost(wizard)
    async with app.run_test(size=SIZE) as pilot:
        await to_model_with_a_local_server(pilot, wizard)
        await skip(pilot, app, wizard)  # saves the address, no default model
        assert provider_table("llama_cpp").get("api_url") == ENDPOINT

        for step_id in (STEP_MODEL, STEP_PROVIDER):
            wizard.query_one("#wizard-back", Button).press()
            await wait_for_step(pilot, wizard, step_id)
        _container, provider = current_step(wizard)
        await pick_provider(pilot, provider, "openai")
        # An empty key: Next skips Provider, and Model has nothing to ask.
        for step_id in (STEP_MODEL, STEP_VOICE, STEP_PROTECT, STEP_SUMMARY):
            wizard.query_one("#wizard-next", Button).press()
            await wait_for_step(pilot, wizard, step_id)
        await wait_until(
            pilot,
            lambda: "Default model" in static_text(wizard, "#setup-summary-rows"),
        )
        rows = static_text(wizard, "#setup-summary-rows")

        assert "✗ Provider — no credentials or saved endpoint" in rows, rows
        assert "– Default model — not selected" in rows, rows
        assert "✓ Provider" not in rows and "✓ Default model" not in rows, rows
        assert str(wizard.query_one("#setup-exit-chat", Button).label) == (
            "Review provider setup"
        )
        _container, summary = current_step(wizard)
        # The primary action is review_provider, never start_chatting.
        assert summary.provider_model_complete is False

    # The config the rows read: llama.cpp saved, the template default kept.
    assert defaults() == before
    assert provider_table("llama_cpp").get("api_url") == ENDPOINT
