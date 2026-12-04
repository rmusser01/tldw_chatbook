# test_chat_functions.py
#
# Imports
import pytest
import base64
import io
import json
import tomllib
from pathlib import Path
from unittest.mock import patch, MagicMock

#
# 3rd-party Libraries
import requests
from PIL import Image

#
# Local Imports
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.config import CONFIG_TOML_CONTENT, RuntimeConfigSnapshot
import tldw_chatbook.Chat.Chat_Functions as chat_functions_module
import tldw_chatbook.LLM_Calls.LLM_API_Calls as llm_api_calls_module
from tldw_chatbook.Chat.Chat_Functions import (
    API_CALL_HANDLERS,
    EPHEMERAL_GROUPING_ENDPOINTS,
    chat_api_call,
    chat,
    parse_user_dict_markdown_file,
    process_user_input,
    ChatDictionary,
)
from tldw_chatbook.Chat.console_project_instructions import EPHEMERAL_ORIGIN_KEY
from tldw_chatbook.Provider_Contract import ChatAuthenticationError, ChatAPIError
#
#######################################################################################################################
#
# --- Standalone Fixtures (No conftest.py) ---


@pytest.fixture
def client_id():
    """Provides a consistent client ID for tests."""
    return "test_chat_func_client"


@pytest.fixture
def db_path(tmp_path):
    """Provides a temporary path for the database file for each test."""
    return tmp_path / "test_chat_func_db.sqlite"


@pytest.fixture(scope="function")
def db_instance(db_path, client_id):
    """Creates a DB instance for each test, ensuring a fresh database."""
    db = CharactersRAGDB(db_path, client_id)
    yield db
    db.close_connection()


# --- Helper Functions ---

DUMMY_OPENAI_API_KEY = "DUMMY_OPENAI_API_KEY"
DUMMY_ANTHROPIC_API_KEY = "DUMMY_ANTHROPIC_API_KEY"
DUMMY_HUGGINGFACE_API_KEY = "DUMMY_HUGGINGFACE_API_KEY"
DUMMY_HUGGINGFACE_SECRET_VALUE = "DUMMY_HUGGINGFACE_SECRET_VALUE"


@pytest.mark.parametrize("endpoint", sorted(API_CALL_HANDLERS))
def test_chat_api_handler_matrix_strips_or_preserves_ephemeral_marker(
    monkeypatch, endpoint
):
    captured = {}

    def handler(**kwargs):
        captured.update(kwargs)
        return "ok"

    monkeypatch.setitem(chat_functions_module.API_CALL_HANDLERS, endpoint, handler)
    messages = [
        {
            "role": "user",
            "content": "context",
            EPHEMERAL_ORIGIN_KEY: "project_instructions",
        }
    ]
    chat_functions_module.chat_api_call(endpoint, messages_payload=messages)

    sent = captured[
        chat_functions_module.PROVIDER_PARAM_MAP[endpoint]["messages_payload"]
    ]
    if endpoint in EPHEMERAL_GROUPING_ENDPOINTS:
        assert sent[0][EPHEMERAL_ORIGIN_KEY] == "project_instructions"
    else:
        assert EPHEMERAL_ORIGIN_KEY not in sent[0]
    assert messages[0][EPHEMERAL_ORIGIN_KEY] == "project_instructions"


@pytest.mark.parametrize("endpoint", sorted(API_CALL_HANDLERS))
def test_handler_projection_matches_actual_dispatch_for_every_registered_endpoint(
    monkeypatch, endpoint
):
    captured = {}

    def handler(**kwargs):
        captured.update(kwargs)
        return "ok"

    monkeypatch.setitem(chat_functions_module.API_CALL_HANDLERS, endpoint, handler)
    generic = {
        "messages_payload": [
            {
                "role": "user",
                "content": "context",
                EPHEMERAL_ORIGIN_KEY: "project_instructions",
            }
        ],
        "model": "model",
        "streaming": False,
        "api_base_url": "https://example.invalid/v1",
    }

    projected = chat_functions_module.project_chat_handler_kwargs(endpoint, generic)
    chat_functions_module.chat_api_call(api_endpoint=endpoint, **generic)

    assert projected == captured


def test_huggingface_chat_api_call_passes_max_tokens_to_adapter(monkeypatch):
    captured_kwargs = {}

    def fake_huggingface_handler(**kwargs):
        captured_kwargs.update(kwargs)
        return "OK"

    monkeypatch.setitem(
        chat_functions_module.API_CALL_HANDLERS,
        "huggingface",
        fake_huggingface_handler,
    )

    chat_functions_module.chat_api_call(
        api_endpoint="huggingface",
        api_key=DUMMY_HUGGINGFACE_API_KEY,
        messages_payload=[{"role": "user", "content": "hello"}],
        model="org/model",
        max_tokens=12,
    )

    assert captured_kwargs["max_tokens"] == 12
    assert "max_new_tokens" not in captured_kwargs


def test_huggingface_router_chat_url_rejects_missing_or_non_string_base():
    assert llm_api_calls_module._huggingface_router_chat_url(None) is None
    assert llm_api_calls_module._huggingface_router_chat_url(443) is None


def test_groq_chat_api_call_passes_max_tokens_to_adapter(monkeypatch):
    captured_kwargs = {}

    def fake_groq_handler(**kwargs):
        captured_kwargs.update(kwargs)
        return "OK"

    monkeypatch.setitem(
        chat_functions_module.API_CALL_HANDLERS,
        "groq",
        fake_groq_handler,
    )

    chat_functions_module.chat_api_call(
        api_endpoint="groq",
        api_key=DUMMY_OPENAI_API_KEY,
        messages_payload=[{"role": "user", "content": "hello"}],
        model="llama-3.1-8b-instant",
        max_tokens=12,
    )

    assert captured_kwargs["max_tokens"] == 12


def test_chat_api_call_does_not_log_api_key_fragments(monkeypatch):
    captured_logs = []
    sink_id = chat_functions_module.logger.add(
        lambda message: captured_logs.append(str(message)),
        level="DEBUG",
    )

    def fake_openai_handler(**_kwargs):
        return "OK"

    monkeypatch.setitem(
        chat_functions_module.API_CALL_HANDLERS,
        "openai",
        fake_openai_handler,
    )

    secret = "prefix-secret-middle-secret-suffix"
    try:
        chat_functions_module.chat_api_call(
            api_endpoint="openai",
            api_key=secret,
            messages_payload=[{"role": "user", "content": "hello"}],
            model="gpt-test",
        )
    finally:
        chat_functions_module.logger.remove(sink_id)

    rendered_logs = "".join(captured_logs)
    assert secret not in rendered_logs
    assert secret[:6] not in rendered_logs
    assert secret[-6:] not in rendered_logs


def test_chat_provider_adapters_do_not_log_api_key_fragments():
    modules = [
        chat_functions_module,
        llm_api_calls_module,
    ]
    suspicious_lines = []
    for module in modules:
        source_path = Path(module.__file__)
        for line_number, line in enumerate(
            source_path.read_text().splitlines(), start=1
        ):
            if "API Key" not in line:
                continue
            if "..." in line or "[:" in line or "log_key" in line:
                suspicious_lines.append(
                    f"{source_path.name}:{line_number}: {line.strip()}"
                )

    assert suspicious_lines == []


def test_llama_cpp_default_endpoint_is_server_root():
    cfg = tomllib.loads(CONFIG_TOML_CONTENT)
    api_url = cfg["api_settings"]["llama_cpp"]["api_url"]
    assert api_url == "http://localhost:8080"
    assert "/completion" not in api_url


@pytest.mark.parametrize(
    "configured_url",
    [
        "http://localhost:8080/completion",
        "http://localhost:8080/v1",
        "http://localhost:8080",
    ],
)
def test_chat_with_llama_posts_to_v1_chat_completions_regardless_of_suffix(
    monkeypatch, configured_url
):
    from tldw_chatbook.LLM_Calls import LLM_API_Calls_Local

    captured = {}
    response_data = {"choices": [{"message": {"content": "ok"}}]}
    monkeypatch.setattr(
        LLM_API_Calls_Local,
        "get_runtime_config_snapshot",
        lambda: RuntimeConfigSnapshot(
            generation=0,
            values={
                "api_settings": {
                    "llama_cpp": {
                        "api_url": configured_url,
                        "model": "test-model",
                    }
                }
            },
        ),
    )
    monkeypatch.setattr(LLM_API_Calls_Local, "create_default_session", lambda *a, **k: _CapturedSession(captured, response_data), raising=False)
    monkeypatch.setattr(LLM_API_Calls_Local, "create_pooled_default_session", lambda *a, **k: _CapturedSession(captured, response_data), raising=False)

    LLM_API_Calls_Local.chat_with_llama(
        input_data=[{"role": "user", "content": "hi"}],
        api_key="",
        temp=0.7,
        streaming=False,
    )

    assert captured["url"] == "http://localhost:8080/v1/chat/completions"


def create_base64_image():
    """Creates a dummy 1x1 png and returns its base64 string."""
    img_bytes = io.BytesIO()
    Image.new("RGB", (1, 1)).save(img_bytes, format="PNG")
    return base64.b64encode(img_bytes.getvalue()).decode("utf-8")


class _CapturedSession:
    """Small requests.Session stand-in that records the outbound JSON payload."""

    def __init__(self, captured, response_data):
        self._captured = captured
        self._response_data = response_data
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *_exc_info):
        self.close()
        return False

    def mount(self, *_args, **_kwargs):
        return None

    def close(self):
        self.closed = True
        return None

    def post(
        self,
        url,
        *,
        headers=None,
        json=None,
        stream=False,
        timeout=None,
        allow_redirects=None,
    ):
        self._captured.update(
            {
                "url": url,
                "headers": headers,
                "json": json,
                "stream": stream,
                "timeout": timeout,
            }
        )
        return _FakeProviderResponse(self._response_data, session=self)


class _FakeProviderResponse:
    status_code = 200
    text = "{}"

    def __init__(self, response_data, session=None):
        self._response_data = response_data
        self._session = session

    def raise_for_status(self):
        return None

    def json(self):
        return self._response_data

    def iter_lines(self, decode_unicode=False):
        if self._session is not None and self._session.closed:
            raise requests.exceptions.ConnectionError(
                "session closed before stream consumption"
            )
        lines = self._response_data if isinstance(self._response_data, list) else []
        for line in lines:
            yield line if decode_unicode else line.encode("utf-8")

    def close(self):
        return None


# --- Test Classes ---


@patch("tldw_chatbook.Chat.Chat_Functions.API_CALL_HANDLERS")
@pytest.mark.unit
class TestChatApiCall:
    def test_routes_to_correct_handler(self, mock_handlers, mocker):
        mock_openai_handler = mocker.MagicMock(return_value="OpenAI response")
        mock_openai_handler.__name__ = "mock_openai_handler"
        mock_handlers.get.return_value = mock_openai_handler

        response = chat_api_call(
            api_endpoint="openai",
            messages_payload=[{"role": "user", "content": "test"}],
            model="gpt-4",
        )

        mock_handlers.get.assert_called_with("openai")
        mock_openai_handler.assert_called_once()
        kwargs = mock_openai_handler.call_args.kwargs
        assert (
            kwargs["input_data"][0]["content"] == "test"
        )  # Mapped to 'input_data' for openai
        assert kwargs["model"] == "gpt-4"
        assert response == "OpenAI response"

    def test_openai_generation_reasoning_params_are_mapped(self, mock_handlers, mocker):
        mock_openai_handler = mocker.MagicMock(return_value="OpenAI response")
        mock_openai_handler.__name__ = "mock_openai_handler"
        mock_handlers.get.return_value = mock_openai_handler

        chat_api_call(
            api_endpoint="openai",
            messages_payload=[{"role": "user", "content": "test"}],
            model="o3",
            seed=123,
            presence_penalty=0.2,
            frequency_penalty=0.3,
            reasoning_effort="high",
            reasoning_summary="auto",
            verbosity="medium",
        )

        kwargs = mock_openai_handler.call_args.kwargs
        assert kwargs["model"] == "o3"
        assert kwargs["seed"] == 123
        assert kwargs["presence_penalty"] == 0.2
        assert kwargs["frequency_penalty"] == 0.3
        assert kwargs["reasoning_effort"] == "high"
        assert kwargs["reasoning_summary"] == "auto"
        assert kwargs["verbosity"] == "medium"

    def test_anthropic_thinking_params_are_mapped(self, mock_handlers, mocker):
        mock_anthropic_handler = mocker.MagicMock(return_value="Anthropic response")
        mock_anthropic_handler.__name__ = "mock_anthropic_handler"
        mock_handlers.get.return_value = mock_anthropic_handler

        chat_api_call(
            api_endpoint="anthropic",
            messages_payload=[{"role": "user", "content": "test"}],
            model="claude-sonnet-4-20250514",
            thinking_effort="high",
            thinking_budget_tokens=4096,
        )

        kwargs = mock_anthropic_handler.call_args.kwargs
        assert kwargs["model"] == "claude-sonnet-4-20250514"
        assert kwargs["thinking_effort"] == "high"
        assert kwargs["thinking_budget_tokens"] == 4096

    def test_huggingface_max_tokens_maps_to_supported_handler_kwarg(
        self, mock_handlers, mocker
    ):
        mock_huggingface_handler = mocker.MagicMock(return_value="HuggingFace response")
        mock_huggingface_handler.__name__ = "mock_huggingface_handler"
        mock_handlers.get.return_value = mock_huggingface_handler

        chat_api_call(
            api_endpoint="huggingface",
            messages_payload=[{"role": "user", "content": "test"}],
            model="openai/gpt-oss-120b",
            max_tokens=16,
        )

        kwargs = mock_huggingface_handler.call_args.kwargs
        assert kwargs["model"] == "openai/gpt-oss-120b"
        assert kwargs["max_tokens"] == 16
        assert "max_new_tokens" not in kwargs

    def test_provider_json_error_body_is_not_masked_by_dispatcher_logging(
        self, mock_handlers, mocker
    ):
        class LegacyProviderError(ChatAPIError):
            def __init__(self):
                Exception.__init__(
                    self,
                    'Bad request (404). Detail: {"type":"error","error":{"type":"not_found_error"}}',
                )
                self.provider = "anthropic"
                self.message = str(self)

        provider_error = LegacyProviderError()
        mock_handler = mocker.MagicMock(side_effect=provider_error)
        mock_handler.__name__ = "mock_handler"
        mock_handlers.get.return_value = mock_handler

        with pytest.raises(LegacyProviderError) as exc_info:
            chat_api_call(
                "anthropic",
                messages_payload=[{"role": "user", "content": "test"}],
                api_key=DUMMY_ANTHROPIC_API_KEY,
            )

        assert exc_info.value is provider_error
        assert '{"type":"error"' in exc_info.value.message

    def test_unsupported_endpoint_raises_error(self, mock_handlers):
        """TASK-17165 changed this contract deliberately: an UNRECOGNISED
        endpoint is no longer echoed back, because the sink cannot tell a
        typo from a credential a mis-ordered caller put there (TASK-17065).
        The message names the valid endpoints instead, which serves the typo
        case better than repeating the typo."""
        mock_handlers.get.return_value = None
        with pytest.raises(ValueError, match="Unsupported API endpoint") as excinfo:
            chat_api_call("unsupported", messages_payload=[])

        assert "redacted" in str(excinfo.value)
        assert "unsupported" not in str(excinfo.value).replace(
            "Unsupported API endpoint", ""
        )
        assert "Valid endpoints:" in str(excinfo.value)

    def test_http_error_401_raises_auth_error(self, mock_handlers, mocker):
        mock_response = MagicMock()
        mock_response.status_code = 401
        mock_response.text = "Invalid API key"
        http_error = requests.exceptions.HTTPError(response=mock_response)

        mock_handler = mocker.MagicMock(side_effect=http_error)
        mock_handler.__name__ = "mock_handler"
        mock_handlers.get.return_value = mock_handler

        with pytest.raises(ChatAuthenticationError):
            chat_api_call("openai", messages_payload=[])


@pytest.mark.unit
class TestChatFunction:
    @patch("tldw_chatbook.Chat.Chat_Functions.chat_api_call")
    def test_chat_basic_flow(self, mock_chat_api_call):
        mock_chat_api_call.return_value = "LLM says hi"

        response = chat(
            message="Hello",
            history=[],
            media_content=None,
            selected_parts=[],
            api_endpoint="openai",
            api_key=DUMMY_OPENAI_API_KEY,
            model="gpt-4",
            temperature=0.7,
            custom_prompt="Be brief.",
        )

        assert response == "LLM says hi"
        mock_chat_api_call.assert_called_once()
        kwargs = mock_chat_api_call.call_args.kwargs

        assert kwargs["api_endpoint"] == "openai"
        assert kwargs["model"] == "gpt-4"
        payload = kwargs["messages_payload"]
        assert len(payload) == 1
        assert payload[0]["role"] == "user"
        user_content = payload[0]["content"]
        assert isinstance(user_content, list)
        assert user_content[0]["type"] == "text"
        assert user_content[0]["text"] == "Be brief.\n\nHello"

    @patch("tldw_chatbook.Chat.Chat_Functions.chat_api_call")
    def test_chat_with_image_and_rag(self, mock_chat_api_call):
        b64_img = create_base64_image()

        chat(
            message="Describe this.",
            history=[],
            media_content={"summary": "This is a summary."},
            selected_parts=["summary"],
            api_endpoint="openai",
            api_key=DUMMY_OPENAI_API_KEY,
            model="gpt-4-vision-preview",
            temperature=0.5,
            current_image_input={"base64_data": b64_img, "mime_type": "image/png"},
            custom_prompt=None,
        )

        kwargs = mock_chat_api_call.call_args.kwargs
        payload = kwargs["messages_payload"]
        user_content_parts = payload[0]["content"]

        assert len(user_content_parts) == 2  # RAG text + image

        text_part = next(p for p in user_content_parts if p["type"] == "text")
        image_part = next(p for p in user_content_parts if p["type"] == "image_url")

        assert "Summary: This is a summary." in text_part["text"]
        assert "Describe this." in text_part["text"]
        assert image_part["image_url"]["url"].startswith("data:image/png;base64,")

    @patch("tldw_chatbook.Chat.Chat_Functions.chat_api_call")
    def test_chat_adapts_payload_for_deepseek(self, mock_chat_api_call):
        chat(
            message="Hello",
            history=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Old message"},
                        {"type": "image_url", "image_url": {"url": "data:..."}},
                    ],
                },
                {"role": "assistant", "content": "Old reply"},
            ],
            media_content=None,
            selected_parts=[],
            api_endpoint="deepseek",  # The endpoint that needs adaptation
            api_key=DUMMY_OPENAI_API_KEY,
            model="deepseek-chat",
            temperature=0.7,
            custom_prompt=None,
            image_history_mode="tag_past",
        )

        kwargs = mock_chat_api_call.call_args.kwargs
        adapted_payload = kwargs["messages_payload"]

        # Check that all content fields are strings, not lists of parts
        assert isinstance(adapted_payload[0]["content"], str)
        assert (
            adapted_payload[0]["content"] == "Old message\n<image: prior_history.image>"
        )
        assert isinstance(adapted_payload[1]["content"], str)
        assert adapted_payload[1]["content"] == "Old reply"
        assert isinstance(adapted_payload[2]["content"], str)
        assert adapted_payload[2]["content"] == "Hello"


@pytest.mark.unit
class TestProviderRequestPayloads:
    def test_deepseek_uses_refreshed_handler_fallback_model(self, monkeypatch):
        captured = {}
        monkeypatch.setattr(
            llm_api_calls_module,
            "get_runtime_config_snapshot",
            lambda: RuntimeConfigSnapshot(
                generation=0,
                values={
                    "api_settings": {
                        "deepseek": {
                            "api_key": DUMMY_OPENAI_API_KEY,
                            "api_base_url": "https://api.deepseek.test",
                        }
                    }
                },
            ),
        )
        monkeypatch.setattr(llm_api_calls_module, "create_default_session", lambda *a, **k: _CapturedSession(
                captured, {"choices": [{"message": {"content": "OK"}}]}
            ), raising=False)
        monkeypatch.setattr(llm_api_calls_module, "create_pooled_default_session", lambda *a, **k: _CapturedSession(
                captured, {"choices": [{"message": {"content": "OK"}}]}
            ), raising=False)
        monkeypatch.setattr(llm_api_calls_module, "create_pooled_default_session", lambda *a, **k: _CapturedSession(
                captured, {"choices": [{"message": {"content": "OK"}}]}
            ), raising=False)

        llm_api_calls_module.chat_with_deepseek(
            input_data=[{"role": "user", "content": "test"}],
            model=None,
            streaming=False,
            max_tokens=128,
        )

        assert captured["url"] == "https://api.deepseek.test/chat/completions"
        assert captured["json"]["model"] == "deepseek-v4-flash"
        assert captured["json"]["messages"] == [{"role": "user", "content": "test"}]
        assert captured["json"]["max_tokens"] == 128

    def test_gpt_5_6_defaults_to_chat_completions_with_function_tools(
        self, monkeypatch
    ):
        from tldw_chatbook.LLM_Calls import LLM_API_Calls

        captured = {}
        tool = {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Gets the weather.",
                "parameters": {"type": "object", "properties": {}},
            },
        }
        monkeypatch.setattr(
            LLM_API_Calls,
            "load_settings",
            lambda: {"openai_api": {"api_base_url": "https://api.openai.test/v1"}},
        )
        monkeypatch.setattr(LLM_API_Calls, "create_default_session", lambda *a, **k: _CapturedSession(
                captured, {"choices": [{"message": {"content": "OK"}}]}
            ), raising=False)
        # chat_with_openai builds its session with the owned factory (TASK-41708).
        monkeypatch.setattr(LLM_API_Calls, "create_owned_default_session", lambda *a, **k: _CapturedSession(
                captured, {"choices": [{"message": {"content": "OK"}}]}
            ), raising=False)
        monkeypatch.setattr(LLM_API_Calls, "create_pooled_default_session", lambda *a, **k: _CapturedSession(
                captured, {"choices": [{"message": {"content": "OK"}}]}
            ), raising=False)
        monkeypatch.setattr(LLM_API_Calls, "create_pooled_default_session", lambda *a, **k: _CapturedSession(
                captured, {"choices": [{"message": {"content": "OK"}}]}
            ), raising=False)

        LLM_API_Calls.chat_with_openai(
            input_data=[{"role": "user", "content": "test"}],
            api_key=DUMMY_OPENAI_API_KEY,
            model=None,
            streaming=False,
            max_tokens=512,
            tools=[tool],
        )

        assert captured["url"] == "https://api.openai.test/v1/chat/completions"
        assert captured["json"]["model"] == "gpt-5.6-terra"
        assert captured["json"]["reasoning_effort"] == "none"
        assert captured["json"]["max_completion_tokens"] == 512
        assert "max_tokens" not in captured["json"]
        assert "max_output_tokens" not in captured["json"]
        assert captured["json"]["tools"] == [tool]

    def test_openai_canonical_endpoint_wins_over_legacy_alias(self, monkeypatch):
        from tldw_chatbook.LLM_Calls import LLM_API_Calls

        captured = {}
        monkeypatch.setattr(
            LLM_API_Calls,
            "load_settings",
            lambda: {
                "api_settings": {
                    "openai": {"api_base_url": "https://canonical.test/v1"}
                },
                "openai_api": {"api_base_url": "https://legacy.test/v1"},
            },
        )
        monkeypatch.setattr(LLM_API_Calls, "create_default_session", lambda *a, **k: _CapturedSession(
                captured, {"choices": [{"message": {"content": "OK"}}]}
            ), raising=False)
        # chat_with_openai builds its session with the owned factory (TASK-41708).
        monkeypatch.setattr(LLM_API_Calls, "create_owned_default_session", lambda *a, **k: _CapturedSession(
                captured, {"choices": [{"message": {"content": "OK"}}]}
            ), raising=False)
        monkeypatch.setattr(LLM_API_Calls, "create_pooled_default_session", lambda *a, **k: _CapturedSession(
                captured, {"choices": [{"message": {"content": "OK"}}]}
            ), raising=False)
        monkeypatch.setattr(LLM_API_Calls, "create_pooled_default_session", lambda *a, **k: _CapturedSession(
                captured, {"choices": [{"message": {"content": "OK"}}]}
            ), raising=False)

        LLM_API_Calls.chat_with_openai(
            input_data=[{"role": "user", "content": "test"}],
            api_key=DUMMY_OPENAI_API_KEY,
            model="gpt-4.1",
            streaming=False,
        )

        assert captured["url"] == "https://canonical.test/v1/chat/completions"

    def test_openai_empty_canonical_local_key_keeps_resolved_environment_key(
        self, monkeypatch
    ):
        from tldw_chatbook.LLM_Calls import LLM_API_Calls

        captured = {}
        monkeypatch.setattr(
            LLM_API_Calls,
            "load_settings",
            lambda: {
                "api_settings": {
                    "openai": {
                        "api_key": "",
                        "api_key_env_var": "OPENAI_API_KEY",
                    }
                },
                "openai_api": {
                    "api_key": DUMMY_OPENAI_API_KEY,
                    "api_base_url": "https://api.openai.test/v1",
                },
            },
        )
        monkeypatch.setattr(LLM_API_Calls, "create_default_session", lambda *a, **k: _CapturedSession(
                captured, {"choices": [{"message": {"content": "OK"}}]}
            ), raising=False)
        # chat_with_openai builds its session with the owned factory (TASK-41708).
        monkeypatch.setattr(LLM_API_Calls, "create_owned_default_session", lambda *a, **k: _CapturedSession(
                captured, {"choices": [{"message": {"content": "OK"}}]}
            ), raising=False)
        monkeypatch.setattr(LLM_API_Calls, "create_pooled_default_session", lambda *a, **k: _CapturedSession(
                captured, {"choices": [{"message": {"content": "OK"}}]}
            ), raising=False)
        monkeypatch.setattr(LLM_API_Calls, "create_pooled_default_session", lambda *a, **k: _CapturedSession(
                captured, {"choices": [{"message": {"content": "OK"}}]}
            ), raising=False)

        LLM_API_Calls.chat_with_openai(
            input_data=[{"role": "user", "content": "test"}],
            model="gpt-4.1",
            streaming=False,
        )

        assert captured["headers"]["Authorization"] == (
            f"Bearer {DUMMY_OPENAI_API_KEY}"
        )

    def test_gpt_5_6_none_reasoning_effort_uses_chat_completions(self, monkeypatch):
        from tldw_chatbook.LLM_Calls import LLM_API_Calls

        captured = {}
        monkeypatch.setattr(
            LLM_API_Calls,
            "load_settings",
            lambda: {"openai_api": {"api_base_url": "https://api.openai.test/v1"}},
        )
        monkeypatch.setattr(LLM_API_Calls, "create_default_session", lambda *a, **k: _CapturedSession(
                captured, {"choices": [{"message": {"content": "OK"}}]}
            ), raising=False)
        # chat_with_openai builds its session with the owned factory (TASK-41708).
        monkeypatch.setattr(LLM_API_Calls, "create_owned_default_session", lambda *a, **k: _CapturedSession(
                captured, {"choices": [{"message": {"content": "OK"}}]}
            ), raising=False)
        monkeypatch.setattr(LLM_API_Calls, "create_pooled_default_session", lambda *a, **k: _CapturedSession(
                captured, {"choices": [{"message": {"content": "OK"}}]}
            ), raising=False)
        monkeypatch.setattr(LLM_API_Calls, "create_pooled_default_session", lambda *a, **k: _CapturedSession(
                captured, {"choices": [{"message": {"content": "OK"}}]}
            ), raising=False)

        LLM_API_Calls.chat_with_openai(
            input_data=[{"role": "user", "content": "test"}],
            api_key=DUMMY_OPENAI_API_KEY,
            model="gpt-5.6-terra",
            streaming=False,
            max_tokens=512,
            reasoning_effort="none",
        )

        assert captured["url"] == "https://api.openai.test/v1/chat/completions"
        assert captured["json"]["reasoning_effort"] == "none"
        assert captured["json"]["max_completion_tokens"] == 512
        assert "max_tokens" not in captured["json"]
        assert "max_output_tokens" not in captured["json"]

    def test_gpt_5_6_terra_vision_schema_reaches_chat_completions_payload(
        self, monkeypatch
    ):
        from tldw_chatbook.LLM_Calls import LLM_API_Calls

        captured = {}
        image_part = {
            "type": "image_url",
            "image_url": {"url": "data:image/png;base64,VEVSUkE="},
        }
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": "visual_compaction_evaluation",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {"answer": {"type": "string"}},
                    "required": ["answer"],
                    "additionalProperties": False,
                },
            },
        }
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Evaluate this image."},
                    image_part,
                ],
            }
        ]
        monkeypatch.setattr(
            LLM_API_Calls,
            "load_settings",
            lambda: {"openai_api": {"api_base_url": "https://api.openai.test/v1"}},
        )
        monkeypatch.setattr(LLM_API_Calls, "create_default_session", lambda *a, **k: _CapturedSession(
                captured, {"choices": [{"message": {"content": '{"answer":"ok"}'}}]}
            ), raising=False)
        # chat_with_openai builds its session with the owned factory (TASK-41708).
        monkeypatch.setattr(LLM_API_Calls, "create_owned_default_session", lambda *a, **k: _CapturedSession(
                captured, {"choices": [{"message": {"content": '{"answer":"ok"}'}}]}
            ), raising=False)
        monkeypatch.setattr(LLM_API_Calls, "create_pooled_default_session", lambda *a, **k: _CapturedSession(
                captured, {"choices": [{"message": {"content": '{"answer":"ok"}'}}]}
            ), raising=False)
        monkeypatch.setattr(LLM_API_Calls, "create_pooled_default_session", lambda *a, **k: _CapturedSession(
                captured, {"choices": [{"message": {"content": '{"answer":"ok"}'}}]}
            ), raising=False)

        LLM_API_Calls.chat_with_openai(
            input_data=messages,
            api_key=DUMMY_OPENAI_API_KEY,
            model="gpt-5.6-terra",
            streaming=False,
            max_tokens=4096,
            response_format=response_format,
        )

        assert captured["url"] == "https://api.openai.test/v1/chat/completions"
        assert captured["json"]["messages"] == messages
        assert captured["json"]["messages"][0]["content"][1] == image_part
        assert captured["json"]["response_format"] == response_format
        assert captured["json"]["max_completion_tokens"] == 4096
        assert "input" not in captured["json"]
        assert "text" not in captured["json"]
        assert "max_output_tokens" not in captured["json"]

    @pytest.mark.parametrize("model", ["o3", "openai/gpt-5.6-terra"])
    def test_openai_reasoning_none_for_non_gpt_5_6_uses_responses_api(
        self, monkeypatch, model
    ):
        from tldw_chatbook.LLM_Calls import LLM_API_Calls

        captured = {}
        monkeypatch.setattr(
            LLM_API_Calls,
            "load_settings",
            lambda: {"openai_api": {"api_base_url": "https://api.openai.test/v1"}},
        )
        monkeypatch.setattr(LLM_API_Calls, "create_default_session", lambda *a, **k: _CapturedSession(captured, {"output_text": "OK"}), raising=False)
        # chat_with_openai builds its session with the owned factory (TASK-41708).
        monkeypatch.setattr(LLM_API_Calls, "create_owned_default_session", lambda *a, **k: _CapturedSession(captured, {"output_text": "OK"}), raising=False)
        monkeypatch.setattr(LLM_API_Calls, "create_pooled_default_session", lambda *a, **k: _CapturedSession(captured, {"output_text": "OK"}), raising=False)

        LLM_API_Calls.chat_with_openai(
            input_data=[{"role": "user", "content": "test"}],
            api_key=DUMMY_OPENAI_API_KEY,
            model=model,
            streaming=False,
            max_tokens=512,
            reasoning_effort="none",
        )

        assert captured["url"] == "https://api.openai.test/v1/responses"
        assert captured["json"]["max_output_tokens"] == 512
        assert "max_tokens" not in captured["json"]
        assert "max_completion_tokens" not in captured["json"]

    def test_gpt_5_6_non_none_reasoning_effort_uses_responses_api(self, monkeypatch):
        from tldw_chatbook.LLM_Calls import LLM_API_Calls

        captured = {}
        monkeypatch.setattr(
            LLM_API_Calls,
            "load_settings",
            lambda: {"openai_api": {"api_base_url": "https://api.openai.test/v1"}},
        )
        monkeypatch.setattr(LLM_API_Calls, "create_default_session", lambda *a, **k: _CapturedSession(captured, {"output_text": "OK"}), raising=False)
        # chat_with_openai builds its session with the owned factory (TASK-41708).
        monkeypatch.setattr(LLM_API_Calls, "create_owned_default_session", lambda *a, **k: _CapturedSession(captured, {"output_text": "OK"}), raising=False)
        monkeypatch.setattr(LLM_API_Calls, "create_pooled_default_session", lambda *a, **k: _CapturedSession(captured, {"output_text": "OK"}), raising=False)

        LLM_API_Calls.chat_with_openai(
            input_data=[{"role": "user", "content": "test"}],
            api_key=DUMMY_OPENAI_API_KEY,
            model="gpt-5.6-terra",
            streaming=False,
            max_tokens=512,
            reasoning_effort="high",
        )

        assert captured["url"] == "https://api.openai.test/v1/responses"
        assert captured["json"]["max_output_tokens"] == 512
        assert "max_completion_tokens" not in captured["json"]
        assert captured["json"]["reasoning"] == {"effort": "high"}

    @pytest.mark.parametrize(
        ("reasoning_summary", "verbosity"),
        [("auto", None), (None, "medium")],
    )
    def test_gpt_5_6_none_effort_with_responses_controls_uses_responses_api(
        self, monkeypatch, reasoning_summary, verbosity
    ):
        from tldw_chatbook.LLM_Calls import LLM_API_Calls

        captured = {}
        monkeypatch.setattr(
            LLM_API_Calls,
            "load_settings",
            lambda: {"openai_api": {"api_base_url": "https://api.openai.test/v1"}},
        )
        monkeypatch.setattr(LLM_API_Calls, "create_default_session", lambda *a, **k: _CapturedSession(captured, {"output_text": "OK"}), raising=False)
        # chat_with_openai builds its session with the owned factory (TASK-41708).
        monkeypatch.setattr(LLM_API_Calls, "create_owned_default_session", lambda *a, **k: _CapturedSession(captured, {"output_text": "OK"}), raising=False)
        monkeypatch.setattr(LLM_API_Calls, "create_pooled_default_session", lambda *a, **k: _CapturedSession(captured, {"output_text": "OK"}), raising=False)

        LLM_API_Calls.chat_with_openai(
            input_data=[{"role": "user", "content": "test"}],
            api_key=DUMMY_OPENAI_API_KEY,
            model="gpt-5.6-terra",
            streaming=False,
            max_tokens=512,
            reasoning_effort="none",
            reasoning_summary=reasoning_summary,
            verbosity=verbosity,
        )

        assert captured["url"] == "https://api.openai.test/v1/responses"
        assert captured["json"]["max_output_tokens"] == 512
        assert "max_completion_tokens" not in captured["json"]

    def test_openai_reasoning_uses_responses_api_and_normalizes_output(
        self, monkeypatch
    ):
        from tldw_chatbook.LLM_Calls import LLM_API_Calls

        captured = {}
        response_data = {
            "id": "resp_test",
            "created_at": 123,
            "model": "o3",
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "reasoned answer"}],
                }
            ],
            "usage": {"input_tokens": 5, "output_tokens": 6, "total_tokens": 11},
        }
        monkeypatch.setattr(
            LLM_API_Calls,
            "load_settings",
            lambda: {"openai_api": {"api_base_url": "https://api.openai.test/v1"}},
        )
        monkeypatch.setattr(LLM_API_Calls, "create_default_session", lambda *a, **k: _CapturedSession(captured, response_data), raising=False)
        # chat_with_openai builds its session with the owned factory (TASK-41708).
        monkeypatch.setattr(LLM_API_Calls, "create_owned_default_session", lambda *a, **k: _CapturedSession(captured, response_data), raising=False)
        monkeypatch.setattr(LLM_API_Calls, "create_pooled_default_session", lambda *a, **k: _CapturedSession(captured, response_data), raising=False)

        response = LLM_API_Calls.chat_with_openai(
            input_data=[{"role": "user", "content": "test"}],
            api_key=DUMMY_OPENAI_API_KEY,
            model="o3",
            streaming=False,
            temp=0.3,
            maxp=0.8,
            max_tokens=512,
            reasoning_effort="high",
            reasoning_summary="auto",
            verbosity="medium",
        )

        assert captured["url"] == "https://api.openai.test/v1/responses"
        assert captured["json"]["input"] == [{"role": "user", "content": "test"}]
        assert "messages" not in captured["json"]
        assert captured["json"]["reasoning"] == {"effort": "high", "summary": "auto"}
        assert captured["json"]["text"] == {"verbosity": "medium"}
        assert captured["json"]["max_output_tokens"] == 512
        assert response["choices"][0]["message"]["content"] == "reasoned answer"
        assert response["usage"] == {
            "input_tokens": 5,
            "output_tokens": 6,
            "total_tokens": 11,
        }

    def test_openai_reasoning_stream_normalizes_responses_events(self, monkeypatch):
        from tldw_chatbook.LLM_Calls import LLM_API_Calls

        captured = {}
        response_events = [
            "data: "
            + json.dumps(
                {"type": "response.output_text.delta", "delta": "streamed answer"}
            ),
            "data: " + json.dumps({"type": "response.completed"}),
        ]
        monkeypatch.setattr(
            LLM_API_Calls,
            "load_settings",
            lambda: {"openai_api": {"api_base_url": "https://api.openai.test/v1"}},
        )
        monkeypatch.setattr(LLM_API_Calls, "create_default_session", lambda *a, **k: _CapturedSession(captured, response_events), raising=False)
        # chat_with_openai builds its session with the owned factory (TASK-41708).
        monkeypatch.setattr(LLM_API_Calls, "create_owned_default_session", lambda *a, **k: _CapturedSession(captured, response_events), raising=False)
        monkeypatch.setattr(LLM_API_Calls, "create_pooled_default_session", lambda *a, **k: _CapturedSession(captured, response_events), raising=False)

        stream = LLM_API_Calls.chat_with_openai(
            input_data=[{"role": "user", "content": "test"}],
            api_key=DUMMY_OPENAI_API_KEY,
            model="o3",
            streaming=True,
            reasoning_effort="low",
        )

        chunks = list(stream)
        combined = "".join(chunks)

        assert captured["url"] == "https://api.openai.test/v1/responses"
        assert captured["stream"] is True
        assert "chat.completion.chunk" in combined
        assert "streamed answer" in combined
        assert "response.output_text.delta" not in combined
        assert chunks[-1] == "data: [DONE]\n\n"

    def test_huggingface_v1_base_url_uses_chat_completions_path_once(self, monkeypatch):
        from tldw_chatbook.LLM_Calls import LLM_API_Calls

        captured = {}
        response_data = {
            "id": "hf_test",
            "choices": [{"message": {"content": "OK"}}],
        }
        monkeypatch.setattr(
            LLM_API_Calls,
            "load_settings",
            lambda: {
                "huggingface_api": {
                    "api_base_url": "https://router.huggingface.co/v1",
                    "api_timeout": 30,
                    "api_retries": 0,
                }
            },
        )
        monkeypatch.setattr(LLM_API_Calls, "create_default_session", lambda *a, **k: _CapturedSession(captured, response_data), raising=False)
        monkeypatch.setattr(LLM_API_Calls, "create_pooled_default_session", lambda *a, **k: _CapturedSession(captured, response_data), raising=False)

        response = LLM_API_Calls.chat_with_huggingface(
            input_data=[{"role": "user", "content": "test"}],
            api_key=DUMMY_HUGGINGFACE_API_KEY,
            model="openai/gpt-oss-120b",
            streaming=False,
            max_tokens=8,
        )

        assert captured["url"] == "https://router.huggingface.co/v1/chat/completions"
        assert captured["json"]["model"] == "openai/gpt-oss-120b"
        assert captured["json"]["max_tokens"] == 8
        assert response == response_data

    def test_huggingface_debug_logs_do_not_include_api_key(self, monkeypatch):
        from tldw_chatbook.LLM_Calls import LLM_API_Calls

        captured = {}
        debug_messages = []
        response_data = {
            "id": "hf_test",
            "choices": [{"message": {"content": "OK"}}],
        }
        monkeypatch.setattr(
            LLM_API_Calls,
            "load_settings",
            lambda: {
                "huggingface_api": {
                    "api_base_url": "https://router.huggingface.co/v1",
                    "api_chat_path": "chat/completions",
                    "api_timeout": 30,
                    "api_retries": 0,
                }
            },
        )
        monkeypatch.setattr(LLM_API_Calls, "create_default_session", lambda *a, **k: _CapturedSession(captured, response_data), raising=False)
        monkeypatch.setattr(LLM_API_Calls, "create_pooled_default_session", lambda *a, **k: _CapturedSession(captured, response_data), raising=False)
        monkeypatch.setattr(
            LLM_API_Calls.logger,
            "debug",
            lambda message, *args, **kwargs: debug_messages.append(str(message)),
        )

        LLM_API_Calls.chat_with_huggingface(
            input_data=[{"role": "user", "content": "test"}],
            api_key=DUMMY_HUGGINGFACE_SECRET_VALUE,
            model="openai/gpt-oss-120b",
            streaming=False,
            max_tokens=8,
        )

        combined_debug = "\n".join(debug_messages)
        assert DUMMY_HUGGINGFACE_SECRET_VALUE not in combined_debug
        assert f"Bearer {DUMMY_HUGGINGFACE_SECRET_VALUE}" not in combined_debug

    def test_anthropic_thinking_omits_incompatible_sampling_params(self, monkeypatch):
        from tldw_chatbook.LLM_Calls import LLM_API_Calls

        captured = {}
        monkeypatch.setattr(
            LLM_API_Calls,
            "load_settings",
            lambda: {
                "anthropic_api": {"api_base_url": "https://api.anthropic.test/v1"}
            },
        )
        monkeypatch.setattr(LLM_API_Calls, "create_default_session", lambda *a, **k: _CapturedSession(
                captured,
                {
                    "id": "msg_test",
                    "model": "claude-sonnet-4-20250514",
                    "content": [{"type": "text", "text": "thinking answer"}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 4, "output_tokens": 5},
                },
            ), raising=False)
        monkeypatch.setattr(LLM_API_Calls, "create_pooled_default_session", lambda *a, **k: _CapturedSession(
                captured,
                {
                    "id": "msg_test",
                    "model": "claude-sonnet-4-20250514",
                    "content": [{"type": "text", "text": "thinking answer"}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 4, "output_tokens": 5},
                },
            ), raising=False)
        monkeypatch.setattr(LLM_API_Calls, "create_pooled_default_session", lambda *a, **k: _CapturedSession(
                captured,
                {
                    "id": "msg_test",
                    "model": "claude-sonnet-4-20250514",
                    "content": [{"type": "text", "text": "thinking answer"}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 4, "output_tokens": 5},
                },
            ), raising=False)

        LLM_API_Calls.chat_with_anthropic(
            input_data=[{"role": "user", "content": "test"}],
            api_key=DUMMY_ANTHROPIC_API_KEY,
            model="claude-sonnet-4-20250514",
            streaming=False,
            temp=0.2,
            topp=0.8,
            topk=40,
            max_tokens=4096,
            thinking_budget_tokens=1024,
        )

        assert captured["json"]["thinking"] == {
            "type": "enabled",
            "budget_tokens": 1024,
        }
        assert "temperature" not in captured["json"]
        assert "top_p" not in captured["json"]
        assert "top_k" not in captured["json"]

    def test_anthropic_modern_models_do_not_send_temperature_and_top_p_together(
        self, monkeypatch
    ):
        from tldw_chatbook.LLM_Calls import LLM_API_Calls

        captured = {}
        warnings = []
        monkeypatch.setattr(
            LLM_API_Calls,
            "load_settings",
            lambda: {
                "anthropic_api": {"api_base_url": "https://api.anthropic.test/v1"}
            },
        )
        monkeypatch.setattr(LLM_API_Calls, "create_default_session", lambda *a, **k: _CapturedSession(
                captured,
                {
                    "id": "msg_test",
                    "model": "claude-haiku-4-5-20251001",
                    "content": [{"type": "text", "text": "modern answer"}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 4, "output_tokens": 5},
                },
            ), raising=False)
        monkeypatch.setattr(LLM_API_Calls, "create_pooled_default_session", lambda *a, **k: _CapturedSession(
                captured,
                {
                    "id": "msg_test",
                    "model": "claude-haiku-4-5-20251001",
                    "content": [{"type": "text", "text": "modern answer"}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 4, "output_tokens": 5},
                },
            ), raising=False)
        monkeypatch.setattr(LLM_API_Calls, "create_pooled_default_session", lambda *a, **k: _CapturedSession(
                captured,
                {
                    "id": "msg_test",
                    "model": "claude-haiku-4-5-20251001",
                    "content": [{"type": "text", "text": "modern answer"}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 4, "output_tokens": 5},
                },
            ), raising=False)
        monkeypatch.setattr(
            LLM_API_Calls.logger,
            "warning",
            lambda message, *args, **kwargs: warnings.append(str(message)),
        )

        LLM_API_Calls.chat_with_anthropic(
            input_data=[{"role": "user", "content": "test"}],
            api_key=DUMMY_ANTHROPIC_API_KEY,
            model="claude-haiku-4-5-20251001",
            streaming=False,
            temp=0.6,
            topp=0.95,
            topk=50,
            max_tokens=64,
        )

        assert captured["json"]["temperature"] == 0.6
        assert "top_p" not in captured["json"]
        assert captured["json"]["top_k"] == 50
        assert any(
            "top_p" in warning and "temperature" in warning for warning in warnings
        )

    def test_anthropic_explicit_top_p_omits_default_temperature(self, monkeypatch):
        from tldw_chatbook.LLM_Calls import LLM_API_Calls

        captured = {}
        monkeypatch.setattr(
            LLM_API_Calls,
            "load_settings",
            lambda: {
                "anthropic_api": {
                    "api_base_url": "https://api.anthropic.test/v1",
                    "temperature": 0.7,
                }
            },
        )
        monkeypatch.setattr(LLM_API_Calls, "create_default_session", lambda *a, **k: _CapturedSession(
                captured,
                {
                    "id": "msg_test",
                    "model": "claude-haiku-4-5-20251001",
                    "content": [{"type": "text", "text": "top-p answer"}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 4, "output_tokens": 5},
                },
            ), raising=False)
        monkeypatch.setattr(LLM_API_Calls, "create_pooled_default_session", lambda *a, **k: _CapturedSession(
                captured,
                {
                    "id": "msg_test",
                    "model": "claude-haiku-4-5-20251001",
                    "content": [{"type": "text", "text": "top-p answer"}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 4, "output_tokens": 5},
                },
            ), raising=False)
        monkeypatch.setattr(LLM_API_Calls, "create_pooled_default_session", lambda *a, **k: _CapturedSession(
                captured,
                {
                    "id": "msg_test",
                    "model": "claude-haiku-4-5-20251001",
                    "content": [{"type": "text", "text": "top-p answer"}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 4, "output_tokens": 5},
                },
            ), raising=False)

        LLM_API_Calls.chat_with_anthropic(
            input_data=[{"role": "user", "content": "test"}],
            api_key=DUMMY_ANTHROPIC_API_KEY,
            model="claude-haiku-4-5-20251001",
            streaming=False,
            topp=0.91,
            max_tokens=64,
        )

        assert captured["json"]["top_p"] == 0.91
        assert "temperature" not in captured["json"]

    def test_anthropic_thinking_effort_maps_to_budget_tokens(self, monkeypatch):
        from tldw_chatbook.LLM_Calls import LLM_API_Calls

        captured = {}
        monkeypatch.setattr(
            LLM_API_Calls,
            "load_settings",
            lambda: {
                "anthropic_api": {"api_base_url": "https://api.anthropic.test/v1"}
            },
        )
        monkeypatch.setattr(LLM_API_Calls, "create_default_session", lambda *a, **k: _CapturedSession(
                captured,
                {
                    "id": "msg_test",
                    "model": "claude-sonnet-4-20250514",
                    "content": [{"type": "text", "text": "thinking answer"}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 4, "output_tokens": 5},
                },
            ), raising=False)
        monkeypatch.setattr(LLM_API_Calls, "create_pooled_default_session", lambda *a, **k: _CapturedSession(
                captured,
                {
                    "id": "msg_test",
                    "model": "claude-sonnet-4-20250514",
                    "content": [{"type": "text", "text": "thinking answer"}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 4, "output_tokens": 5},
                },
            ), raising=False)
        monkeypatch.setattr(LLM_API_Calls, "create_pooled_default_session", lambda *a, **k: _CapturedSession(
                captured,
                {
                    "id": "msg_test",
                    "model": "claude-sonnet-4-20250514",
                    "content": [{"type": "text", "text": "thinking answer"}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 4, "output_tokens": 5},
                },
            ), raising=False)

        response = LLM_API_Calls.chat_with_anthropic(
            input_data=[{"role": "user", "content": "test"}],
            api_key=DUMMY_ANTHROPIC_API_KEY,
            model="claude-sonnet-4-20250514",
            streaming=False,
            max_tokens=12000,
            thinking_effort="high",
        )

        assert captured["url"] == "https://api.anthropic.test/v1/messages"
        assert captured["json"]["thinking"] == {
            "type": "enabled",
            "budget_tokens": 8192,
        }
        assert captured["json"]["max_tokens"] == 12000
        assert response["choices"][0]["message"]["content"] == "thinking answer"

    def test_anthropic_latest_opus_uses_adaptive_thinking_effort(self, monkeypatch):
        from tldw_chatbook.LLM_Calls import LLM_API_Calls

        captured = {}
        monkeypatch.setattr(
            LLM_API_Calls,
            "load_settings",
            lambda: {
                "anthropic_api": {"api_base_url": "https://api.anthropic.test/v1"}
            },
        )
        monkeypatch.setattr(LLM_API_Calls, "create_default_session", lambda *a, **k: _CapturedSession(
                captured,
                {
                    "id": "msg_test",
                    "model": "claude-opus-4-7",
                    "content": [{"type": "text", "text": "adaptive answer"}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 4, "output_tokens": 5},
                },
            ), raising=False)
        monkeypatch.setattr(LLM_API_Calls, "create_pooled_default_session", lambda *a, **k: _CapturedSession(
                captured,
                {
                    "id": "msg_test",
                    "model": "claude-opus-4-7",
                    "content": [{"type": "text", "text": "adaptive answer"}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 4, "output_tokens": 5},
                },
            ), raising=False)
        monkeypatch.setattr(LLM_API_Calls, "create_pooled_default_session", lambda *a, **k: _CapturedSession(
                captured,
                {
                    "id": "msg_test",
                    "model": "claude-opus-4-7",
                    "content": [{"type": "text", "text": "adaptive answer"}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 4, "output_tokens": 5},
                },
            ), raising=False)

        LLM_API_Calls.chat_with_anthropic(
            input_data=[{"role": "user", "content": "test"}],
            api_key=DUMMY_ANTHROPIC_API_KEY,
            model="claude-opus-4-7",
            streaming=False,
            max_tokens=12000,
            thinking_effort="xhigh",
            thinking_budget_tokens=4096,
        )

        assert captured["json"]["thinking"] == {"type": "adaptive"}
        assert captured["json"]["output_config"] == {"effort": "xhigh"}

    def test_anthropic_current_opus_uses_adaptive_thinking_effort(self, monkeypatch):
        from tldw_chatbook.LLM_Calls import LLM_API_Calls

        captured = {}
        monkeypatch.setattr(
            LLM_API_Calls,
            "load_settings",
            lambda: {
                "anthropic_api": {"api_base_url": "https://api.anthropic.test/v1"}
            },
        )
        monkeypatch.setattr(LLM_API_Calls, "create_default_session", lambda *a, **k: _CapturedSession(
                captured,
                {
                    "id": "msg_test",
                    "model": "claude-opus-4-8",
                    "content": [{"type": "text", "text": "adaptive answer"}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 4, "output_tokens": 5},
                },
            ), raising=False)
        monkeypatch.setattr(LLM_API_Calls, "create_pooled_default_session", lambda *a, **k: _CapturedSession(
                captured,
                {
                    "id": "msg_test",
                    "model": "claude-opus-4-8",
                    "content": [{"type": "text", "text": "adaptive answer"}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 4, "output_tokens": 5},
                },
            ), raising=False)
        monkeypatch.setattr(LLM_API_Calls, "create_pooled_default_session", lambda *a, **k: _CapturedSession(
                captured,
                {
                    "id": "msg_test",
                    "model": "claude-opus-4-8",
                    "content": [{"type": "text", "text": "adaptive answer"}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 4, "output_tokens": 5},
                },
            ), raising=False)

        LLM_API_Calls.chat_with_anthropic(
            input_data=[{"role": "user", "content": "test"}],
            api_key=DUMMY_ANTHROPIC_API_KEY,
            model="claude-opus-4-8",
            streaming=False,
            max_tokens=12000,
            thinking_effort="high",
        )

        assert captured["json"]["thinking"] == {"type": "adaptive"}
        assert captured["json"]["output_config"] == {"effort": "high"}

    def test_anthropic_sonnet_5_default_omits_thinking_effort_and_sampling(
        self, monkeypatch
    ):
        from tldw_chatbook.LLM_Calls import LLM_API_Calls

        captured = {}
        warnings = []
        monkeypatch.setattr(
            LLM_API_Calls.logger,
            "warning",
            lambda message, *args, **kwargs: warnings.append(str(message).format(*args)),
        )
        monkeypatch.setattr(
            LLM_API_Calls,
            "load_settings",
            lambda: {
                "anthropic_api": {
                    "api_base_url": "https://api.anthropic.test/v1",
                    "temperature": 0.7,
                    "top_p": 0.9,
                    "top_k": 40,
                }
            },
        )
        monkeypatch.setattr(LLM_API_Calls, "create_default_session", lambda *a, **k: _CapturedSession(
                captured,
                {
                    "id": "msg_test",
                    "model": "claude-sonnet-5",
                    "content": [{"type": "text", "text": "Sonnet 5 answer"}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 4, "output_tokens": 5},
                },
            ), raising=False)
        monkeypatch.setattr(LLM_API_Calls, "create_pooled_default_session", lambda *a, **k: _CapturedSession(
                captured,
                {
                    "id": "msg_test",
                    "model": "claude-sonnet-5",
                    "content": [{"type": "text", "text": "Sonnet 5 answer"}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 4, "output_tokens": 5},
                },
            ), raising=False)
        monkeypatch.setattr(LLM_API_Calls, "create_pooled_default_session", lambda *a, **k: _CapturedSession(
                captured,
                {
                    "id": "msg_test",
                    "model": "claude-sonnet-5",
                    "content": [{"type": "text", "text": "Sonnet 5 answer"}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 4, "output_tokens": 5},
                },
            ), raising=False)

        LLM_API_Calls.chat_with_anthropic(
            input_data=[{"role": "user", "content": "test"}],
            api_key=DUMMY_ANTHROPIC_API_KEY,
            streaming=False,
            temp=0.2,
            topp=0.8,
            topk=20,
        )

        payload = captured["json"]
        assert payload["model"] == "claude-sonnet-5"
        assert "thinking" not in payload
        assert "output_config" not in payload
        assert "temperature" not in payload
        assert "top_p" not in payload
        assert "top_k" not in payload
        # TASK-18414: the suppression is no longer a Sonnet-5 name check, so the
        # warning names the model that rejects the parameters instead.
        assert warnings == [
            "Anthropic: omitting temperature/top_p/top_k because model "
            "claude-sonnet-5 rejects sampling parameters."
        ]

    @pytest.mark.parametrize("effort", ["low", "medium", "high", "xhigh", "max"])
    def test_anthropic_sonnet_5_effort_uses_output_config_without_sampling(
        self, monkeypatch, effort
    ):
        from tldw_chatbook.LLM_Calls import LLM_API_Calls

        captured = {}
        monkeypatch.setattr(
            LLM_API_Calls,
            "load_settings",
            lambda: {
                "anthropic_api": {"api_base_url": "https://api.anthropic.test/v1"}
            },
        )
        monkeypatch.setattr(LLM_API_Calls, "create_default_session", lambda *a, **k: _CapturedSession(
                captured,
                {
                    "id": "msg_test",
                    "model": "claude-sonnet-5",
                    "content": [{"type": "text", "text": "Sonnet 5 answer"}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 4, "output_tokens": 5},
                },
            ), raising=False)
        monkeypatch.setattr(LLM_API_Calls, "create_pooled_default_session", lambda *a, **k: _CapturedSession(
                captured,
                {
                    "id": "msg_test",
                    "model": "claude-sonnet-5",
                    "content": [{"type": "text", "text": "Sonnet 5 answer"}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 4, "output_tokens": 5},
                },
            ), raising=False)
        monkeypatch.setattr(LLM_API_Calls, "create_pooled_default_session", lambda *a, **k: _CapturedSession(
                captured,
                {
                    "id": "msg_test",
                    "model": "claude-sonnet-5",
                    "content": [{"type": "text", "text": "Sonnet 5 answer"}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 4, "output_tokens": 5},
                },
            ), raising=False)

        LLM_API_Calls.chat_with_anthropic(
            input_data=[{"role": "user", "content": "test"}],
            api_key=DUMMY_ANTHROPIC_API_KEY,
            model="claude-sonnet-5",
            streaming=False,
            temp=0.2,
            topp=0.8,
            topk=20,
            thinking_effort=effort,
            thinking_budget_tokens=4096,
        )

        payload = captured["json"]
        assert payload["output_config"] == {"effort": effort}
        assert "thinking" not in payload
        assert "budget_tokens" not in json.dumps(payload)
        assert "temperature" not in payload
        assert "top_p" not in payload
        assert "top_k" not in payload

    def test_anthropic_sonnet_5_off_disables_thinking_without_sampling(
        self, monkeypatch
    ):
        from tldw_chatbook.LLM_Calls import LLM_API_Calls

        captured = {}
        monkeypatch.setattr(
            LLM_API_Calls,
            "load_settings",
            lambda: {
                "anthropic_api": {"api_base_url": "https://api.anthropic.test/v1"}
            },
        )
        monkeypatch.setattr(LLM_API_Calls, "create_default_session", lambda *a, **k: _CapturedSession(
                captured,
                {
                    "id": "msg_test",
                    "model": "claude-sonnet-5",
                    "content": [{"type": "text", "text": "Sonnet 5 answer"}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 4, "output_tokens": 5},
                },
            ), raising=False)
        monkeypatch.setattr(LLM_API_Calls, "create_pooled_default_session", lambda *a, **k: _CapturedSession(
                captured,
                {
                    "id": "msg_test",
                    "model": "claude-sonnet-5",
                    "content": [{"type": "text", "text": "Sonnet 5 answer"}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 4, "output_tokens": 5},
                },
            ), raising=False)
        monkeypatch.setattr(LLM_API_Calls, "create_pooled_default_session", lambda *a, **k: _CapturedSession(
                captured,
                {
                    "id": "msg_test",
                    "model": "claude-sonnet-5",
                    "content": [{"type": "text", "text": "Sonnet 5 answer"}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 4, "output_tokens": 5},
                },
            ), raising=False)

        LLM_API_Calls.chat_with_anthropic(
            input_data=[{"role": "user", "content": "test"}],
            api_key=DUMMY_ANTHROPIC_API_KEY,
            model="claude-sonnet-5",
            streaming=False,
            temp=0.2,
            topp=0.8,
            topk=20,
            thinking_effort="off",
        )

        payload = captured["json"]
        assert payload["thinking"] == {"type": "disabled"}
        assert "output_config" not in payload
        assert "temperature" not in payload
        assert "top_p" not in payload
        assert "top_k" not in payload

    def test_anthropic_adaptive_model_effort_uses_split_thinking_config(
        self, monkeypatch
    ):
        from tldw_chatbook.LLM_Calls import LLM_API_Calls

        captured = {}
        monkeypatch.setattr(
            LLM_API_Calls,
            "load_settings",
            lambda: {
                "anthropic_api": {"api_base_url": "https://api.anthropic.test/v1"}
            },
        )
        monkeypatch.setattr(LLM_API_Calls, "create_default_session", lambda *a, **k: _CapturedSession(
                captured,
                {
                    "id": "msg_test",
                    "model": "claude-opus-4-8",
                    "content": [{"type": "text", "text": "adaptive answer"}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 4, "output_tokens": 5},
                },
            ), raising=False)
        monkeypatch.setattr(LLM_API_Calls, "create_pooled_default_session", lambda *a, **k: _CapturedSession(
                captured,
                {
                    "id": "msg_test",
                    "model": "claude-opus-4-8",
                    "content": [{"type": "text", "text": "adaptive answer"}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 4, "output_tokens": 5},
                },
            ), raising=False)
        monkeypatch.setattr(LLM_API_Calls, "create_pooled_default_session", lambda *a, **k: _CapturedSession(
                captured,
                {
                    "id": "msg_test",
                    "model": "claude-opus-4-8",
                    "content": [{"type": "text", "text": "adaptive answer"}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 4, "output_tokens": 5},
                },
            ), raising=False)

        LLM_API_Calls.chat_with_anthropic(
            input_data=[{"role": "user", "content": "test"}],
            api_key=DUMMY_ANTHROPIC_API_KEY,
            model="claude-opus-4-8",
            streaming=False,
            thinking_effort="high",
        )

        payload = captured["json"]
        assert payload["thinking"] == {"type": "adaptive"}
        assert payload["output_config"] == {"effort": "high"}
        assert "effort" not in payload["thinking"]

    def test_huggingface_legacy_router_base_uses_openai_compatible_router_url(
        self, monkeypatch
    ):
        from tldw_chatbook.LLM_Calls import LLM_API_Calls

        captured = {}
        monkeypatch.setattr(
            LLM_API_Calls,
            "load_settings",
            lambda: {
                "huggingface_api": {
                    "api_base_url": "https://router.huggingface.co/hf-inference/models",
                    "streaming": False,
                }
            },
        )
        monkeypatch.setattr(LLM_API_Calls, "create_default_session", lambda *a, **k: _CapturedSession(
                captured,
                {
                    "id": "hf-test",
                    "model": "openai/gpt-oss-120b",
                    "choices": [
                        {"message": {"content": "OK"}, "finish_reason": "stop"}
                    ],
                },
            ), raising=False)
        monkeypatch.setattr(LLM_API_Calls, "create_pooled_default_session", lambda *a, **k: _CapturedSession(
                captured,
                {
                    "id": "hf-test",
                    "model": "openai/gpt-oss-120b",
                    "choices": [
                        {"message": {"content": "OK"}, "finish_reason": "stop"}
                    ],
                },
            ), raising=False)
        monkeypatch.setattr(LLM_API_Calls, "create_pooled_default_session", lambda *a, **k: _CapturedSession(
                captured,
                {
                    "id": "hf-test",
                    "model": "openai/gpt-oss-120b",
                    "choices": [
                        {"message": {"content": "OK"}, "finish_reason": "stop"}
                    ],
                },
            ), raising=False)

        response = LLM_API_Calls.chat_with_huggingface(
            input_data=[{"role": "user", "content": "test"}],
            api_key="hf_test",
            model="/openai/gpt-oss-120b",
            streaming=False,
            max_tokens=64,
        )

        assert captured["url"] == "https://router.huggingface.co/v1/chat/completions"
        assert captured["json"]["max_tokens"] == 64
        assert response["choices"][0]["message"]["content"] == "OK"

    def test_huggingface_router_base_with_case_and_port_normalizes(self, monkeypatch):
        from tldw_chatbook.LLM_Calls import LLM_API_Calls

        captured = {}
        monkeypatch.setattr(
            LLM_API_Calls,
            "load_settings",
            lambda: {
                "huggingface_api": {
                    "api_base_url": "https://ROUTER.HUGGINGFACE.CO:443/hf-inference/models",
                    "streaming": False,
                }
            },
        )
        monkeypatch.setattr(LLM_API_Calls, "create_default_session", lambda *a, **k: _CapturedSession(
                captured,
                {
                    "id": "hf-test",
                    "model": "openai/gpt-oss-120b",
                    "choices": [
                        {"message": {"content": "OK"}, "finish_reason": "stop"}
                    ],
                },
            ), raising=False)
        monkeypatch.setattr(LLM_API_Calls, "create_pooled_default_session", lambda *a, **k: _CapturedSession(
                captured,
                {
                    "id": "hf-test",
                    "model": "openai/gpt-oss-120b",
                    "choices": [
                        {"message": {"content": "OK"}, "finish_reason": "stop"}
                    ],
                },
            ), raising=False)
        monkeypatch.setattr(LLM_API_Calls, "create_pooled_default_session", lambda *a, **k: _CapturedSession(
                captured,
                {
                    "id": "hf-test",
                    "model": "openai/gpt-oss-120b",
                    "choices": [
                        {"message": {"content": "OK"}, "finish_reason": "stop"}
                    ],
                },
            ), raising=False)

        LLM_API_Calls.chat_with_huggingface(
            input_data=[{"role": "user", "content": "test"}],
            api_key="hf_test",
            model="openai/gpt-oss-120b",
            streaming=False,
            max_tokens=64,
        )

        assert (
            captured["url"] == "https://ROUTER.HUGGINGFACE.CO:443/v1/chat/completions"
        )

    def test_huggingface_none_router_base_uses_safe_default(self, monkeypatch):
        from tldw_chatbook.LLM_Calls import LLM_API_Calls

        captured = {}
        monkeypatch.setattr(
            LLM_API_Calls,
            "load_settings",
            lambda: {
                "huggingface_api": {
                    "use_router_url_format": True,
                    "router_base_url": None,
                    "streaming": False,
                }
            },
        )
        monkeypatch.setattr(LLM_API_Calls, "create_default_session", lambda *a, **k: _CapturedSession(
                captured,
                {
                    "id": "hf-test",
                    "model": "openai/gpt-oss-120b",
                    "choices": [
                        {"message": {"content": "OK"}, "finish_reason": "stop"}
                    ],
                },
            ), raising=False)
        monkeypatch.setattr(LLM_API_Calls, "create_pooled_default_session", lambda *a, **k: _CapturedSession(
                captured,
                {
                    "id": "hf-test",
                    "model": "openai/gpt-oss-120b",
                    "choices": [
                        {"message": {"content": "OK"}, "finish_reason": "stop"}
                    ],
                },
            ), raising=False)
        monkeypatch.setattr(LLM_API_Calls, "create_pooled_default_session", lambda *a, **k: _CapturedSession(
                captured,
                {
                    "id": "hf-test",
                    "model": "openai/gpt-oss-120b",
                    "choices": [
                        {"message": {"content": "OK"}, "finish_reason": "stop"}
                    ],
                },
            ), raising=False)

        LLM_API_Calls.chat_with_huggingface(
            input_data=[{"role": "user", "content": "test"}],
            api_key="hf_test",
            model="openai/gpt-oss-120b",
            streaming=False,
            max_tokens=64,
        )

        assert captured["url"] == "https://router.huggingface.co/v1/chat/completions"


@pytest.mark.integration
class TestChatDictionary:
    @patch("tldw_chatbook.Character_Chat.Chat_Dictionary_Lib.validate_path")
    def test_parse_user_dict_markdown_file(
        self, mock_validate_path, monkeypatch, tmp_path
    ):
        # Mock validate_path to return the validated path
        dict_file = tmp_path / "test_dict.md"
        config_path = tmp_path / "selected-profile" / "config.toml"
        monkeypatch.setenv("TLDW_CONFIG_PATH", str(config_path))
        mock_validate_path.return_value = str(dict_file)

        dict_content = """key1: value1
key2: |
  This is a
  multiline value.
---@@@---
/key3/i: value3
"""
        dict_file.write_text(dict_content)

        parsed = parse_user_dict_markdown_file(str(dict_file))
        assert mock_validate_path.call_args.args[1] == config_path.parent
        assert parsed["key1"] == "value1"
        assert parsed["key2"] == "This is a\n  multiline value."
        assert parsed["/key3/i"] == "value3"

    @patch("tldw_chatbook.Character_Chat.Chat_Dictionary_Lib.validate_path")
    def test_parse_user_dict_markdown_file_preserves_explicit_base_directory(
        self, mock_validate_path, tmp_path
    ):
        """Dictionary imports retain a caller-selected validation base directory."""
        dict_file = tmp_path / "test_dict.md"
        selected_base_directory = str(tmp_path / "caller-selected")
        mock_validate_path.return_value = str(dict_file)
        dict_file.write_text("key: value\n")

        parsed = parse_user_dict_markdown_file(
            str(dict_file), base_directory=selected_base_directory
        )

        assert mock_validate_path.call_args.args[1] == selected_base_directory
        assert parsed == {"key": "value"}

    def test_process_user_input_simple_replacement(self):
        entries = [ChatDictionary(key="hello", content="GREETING")]
        user_input = "I said hello to the world."
        result = process_user_input(user_input, entries)
        assert result == "I said GREETING to the world."

    def test_process_user_input_regex_replacement(self):
        entries = [ChatDictionary(key=r"/h[aeiou]llo/i", content="GREETING")]
        user_input = "I said hallo and heLlo."
        # It replaces only the first match
        result = process_user_input(user_input, entries)
        assert result == "I said GREETING and heLlo."

    def test_process_user_input_token_budget(self):
        # Content is 4 tokens, budget is 3. Should not replace.
        entries = [ChatDictionary(key="long", content="this is too long")]
        user_input = "This is a long test."
        result = process_user_input(user_input, entries, max_tokens=3)
        assert result == "This is a long test."

        # Content is 3 tokens, budget is 3. Should replace.
        entries = [ChatDictionary(key="short", content="this is fine")]
        user_input = "This is a short test."
        result = process_user_input(user_input, entries, max_tokens=3)
        assert result == "This is a this is fine test."

    def test_null_metadata_active_dictionaries_read_guard_does_not_raise(
        self, db_instance
    ):
        """Regression for chat_events.py:986 (Roleplay P1e final-review #1).

        The `conversations` table grew a `metadata` column for dictionary
        attachment; `get_conversation_by_id()` does `SELECT *`, so any
        conversation that never had a dictionary attached comes back with
        `metadata` present in the dict but set to SQL NULL -> Python `None`.
        `dict.get('metadata', '{}')` does NOT fall back to the default in
        that case (the key IS present), so `json.loads(None)` used to raise
        `TypeError` on every message send for such a conversation (silently
        swallowed by the caller's broad `except Exception`). The fix reads
        `conv_details.get('metadata') or '{}'` instead.
        """
        conv_id = db_instance.add_conversation({"title": "no dict"})
        conv_details = db_instance.get_conversation_by_id(conv_id)
        assert conv_details["metadata"] is None

        # The fixed reader statement from chat_events.py must not raise and
        # must yield an empty active-dictionaries list for this conversation.
        active_dict_ids = json.loads(conv_details.get("metadata") or "{}").get(
            "active_dictionaries", []
        )
        assert active_dict_ids == []


#
# End of test_chat_functions.py
########################################################################################################################
