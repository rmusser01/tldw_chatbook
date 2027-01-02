"""TASK-72960: Retry on a send's card adds no "already running" note.

A held send keeps its own run state, so the double-send guard refuses the
resumed send too. The guard wrote its SYSTEM row, and the refusal was then
ignored because the send was a resumed one: the reply came in under a note that
was not true.
"""

from __future__ import annotations

import pytest

from Tests.Chat.test_console_turn_resend import REPLY, _console, _path
from Tests.Chat.test_console_turn_resend import databases  # noqa: F401 - fixture

pytestmark = pytest.mark.bootstrap_profile


async def test_retry_after_a_failed_save_adds_only_the_question_and_its_reply(
    tmp_path,
    databases,  # noqa: F811
    monkeypatch,
) -> None:
    console = _console(tmp_path, databases)
    controller, store = console.controller, console.store
    for text in ("one", "two"):
        assert (await controller.submit_draft(text)).accepted

    def locked(*_args, **_kwargs):
        raise RuntimeError("database is locked")

    with monkeypatch.context() as patch:
        patch.setattr(store, "commit_durable_turn", locked)
        assert not (await controller.submit_draft("three")).accepted
    held = store.preparation_for_session(console.session_id)
    # Otherwise the double-send guard has nothing to refuse, and to note.
    assert not controller.run_state_for(console.session_id).is_send_allowed

    result = await controller.retry_library_preparation(held.preparation_id)

    assert result.accepted, result.visible_copy
    assert [row.content for row in _path(console)] == [
        "one", REPLY, "two", REPLY, "three", REPLY
    ]  # fmt: skip
