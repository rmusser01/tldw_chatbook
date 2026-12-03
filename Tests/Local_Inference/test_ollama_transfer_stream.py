"""Ollama transfer completion through each public management call."""
from unittest.mock import Mock

import pytest
import requests

from tldw_chatbook.Local_Inference import ollama_model_mgmt as management


@pytest.mark.parametrize("action", ["pull", "create", "push"])
@pytest.mark.parametrize("lines,category", [
    ([], "incomplete_stream"),
    ([b'{"status":"pulling"}'], "incomplete_stream"),
    ([b'not json'], "invalid_stream"),
    ([b'[]'], "invalid_stream"),
    ([b'{"status":"success"}', b'invalid'], "invalid_stream"),
    ([b'{"error":"interrupted"}'], "stream_error"),
    ([b'{"status":"progress"}', b'{"status":"success"}'], None),
])
def test_transfer_requires_terminal_success(action, lines, category, monkeypatch):
    response = Mock(status_code=200)
    response.iter_lines.return_value = iter(lines)
    session = Mock()
    session.request.return_value = response
    from contextlib import nullcontext
    monkeypatch.setattr(requests, "Session", lambda: nullcontext(session))
    messages = []
    args = ("model", "Modelfile") if action == "create" else ("model",)
    record, error = getattr(management, f"ollama_{action}_model")(
        "http://localhost:11434", *args, stream_log_callback=messages.append,
    )
    if category is None:
        assert record == {"status": "success"} and error is None
        assert messages
    else:
        assert category in error
    response.close.assert_called_once_with()


def test_delete_with_stream_callback_accepts_empty_ok_response(monkeypatch):
    response = Mock(status_code=200)
    response.iter_lines.return_value = iter([])
    session = Mock()
    session.request.return_value = response
    from contextlib import nullcontext

    monkeypatch.setattr(requests, "Session", lambda: nullcontext(session))
    messages = []
    record, error = management.ollama_delete_model(
        "http://localhost:11434", "model", stream_log_callback=messages.append
    )
    assert record is None and error is None
    response.close.assert_called_once_with()
