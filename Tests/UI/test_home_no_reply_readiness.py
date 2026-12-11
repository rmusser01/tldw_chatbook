"""Home reads a timed-out first reply as Not ready (TASK-34100.5 review r2).

G06-CR2-04, found live in review round r1 (``setup-wizard-ux-qa/evidence/
g06v6-r1rt/18-home-after-no-reply.txt``, ``19-home-details.txt``): after a
timed-out first reply Console's header read "Not ready · no reply" while
Home's Details read "Model: Ready", which is AC#5's "snaps back to Ready" on
one surface. Home now reads that blocker through the same readiness seam as
the Console, says "Not ready" (Home's word for a known failure), and still
offers Start a conversation: 'no reply' never locks the composer.
"""

from __future__ import annotations

import pytest

from Tests.private_profile import private_profile_test

pytestmark = pytest.mark.asyncio

_LLAMA_CONFIG = {
    "api_settings": {"llama_cpp": {"api_url": "http://127.0.0.1:9099"}},
    "chat_defaults": {"provider": "llama_cpp", "model": "model-a"},
}


@private_profile_test
async def test_home_reads_a_timed_out_first_reply_as_not_ready(request, monkeypatch):
    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.test_home_screen import (
        HOME_MOUNT_PAUSE,
        HOME_TEST_SIZE,
        HomeHarness,
        _active_home_screen,
    )
    from tldw_chatbook.Chat.console_session_settings import CONSOLE_SEND_OUTCOMES
    from tldw_chatbook.Home.dashboard_state import HOME_START_CONVERSATION_CONTROL_ID
    from tldw_chatbook.UI.Screens import home_screen as home_screen_module

    app = _build_test_app()
    app.app_config.update(_LLAMA_CONFIG)
    # The snapshot's fresh-config read sees this same config.
    monkeypatch.setattr(home_screen_module, "load_settings", lambda: app.app_config)
    host = HomeHarness(app)
    async with host.run_test(size=HOME_TEST_SIZE) as pilot:
        await pilot.pause(HOME_MOUNT_PAUSE)
        home = _active_home_screen(host)
        await home._refresh_home_content_snapshot().wait()
        await pilot.pause()
        before = str(home.query_one("#home-header-line").render())

        # The Console's first-token stall records this (console_streaming_request).
        CONSOLE_SEND_OUTCOMES.record_no_reply("llama_cpp", "model-a")
        await home._refresh_home_content_snapshot().wait()
        await pilot.pause()
        header = str(home.query_one("#home-header-line").render())
        details = home._current_dashboard.sections[0].lines[0]
        next_action = home._current_dashboard.next_action
        controls = {control.control_id for control in home._current_canvas_controls}

    assert before == "Home | Ready · Local"  # the precondition
    assert header == "Home | Not ready · Local"
    assert details.startswith("Model: Not ready |"), details
    # It explains a slow model; it is not a setup or a reconnect, and Console
    # still sends.
    assert next_action.action_id != "fix_model_setup", next_action
    assert HOME_START_CONVERSATION_CONTROL_ID in controls, controls
