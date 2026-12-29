"""`enc:` ciphertext is never sent as a credential by these non-chat services.

TASK-34100.4 AC #10 (part 2 residue). Part 1 screened ciphertext out of
provider-key resolution, readiness and every LLM chat handler. Five services
outside the chat layer still read their key straight from config, so a value
left `enc:` (encryption off with a stranded value, or a session that never
unlocked) went out as the key, token or bearer:

* the TTS backend manager's OpenAI and ElevenLabs keys,
* remote Whisper transcription,
* the image/video generation secret resolver,
* the SwarmUI client,
* the tldw server API client.

Each test records what reaches the request or the client. A still-encrypted
value reads as absent, so the next source (an environment variable, the
keyring, a legacy table) is used, or nothing is sent.

TTS is defence in depth (review round 1, R1-F8/TE-3): the OpenAI and
ElevenLabs backends already ran their key through `resolve_provider_api_key`,
so on the pre-fix code the ciphertext was *held* in the manager's backend
config, not put on the wire. Those tests pin what the manager (and the
legacy bridge that feeds it in production) passes to the backend.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tldw_chatbook.Utils.config_encryption import ConfigEncryption

PASSWORD = "stranded-master-pw"


def _enc(value: str) -> str:
    return ConfigEncryption().encrypt_value(value, PASSWORD)


# --- TTS -------------------------------------------------------------------


def _tts_config(app_config: dict) -> dict:
    from tldw_chatbook.TTS.TTS_Backends import TTSBackendManager

    return TTSBackendManager(app_config)._prepare_backend_config("openai_official_tts")


def test_tts_openai_key_still_encrypted_is_not_passed_to_the_backend():
    config = _tts_config({"api_settings.openai": {"api_key": _enc("sk-tts-real")}})

    assert "OPENAI_API_KEY" not in config


def test_tts_openai_encrypted_key_falls_through_to_the_next_config_source():
    config = _tts_config(
        {
            "api_settings.openai": {"api_key": _enc("sk-tts-real")},
            "openai_api": {"api_key": "sk-legacy-plain"},
        }
    )

    assert config["OPENAI_API_KEY"] == "sk-legacy-plain"


def test_tts_openai_plain_key_is_still_passed():
    config = _tts_config({"api_settings.openai": {"api_key": "sk-plain"}})

    assert config["OPENAI_API_KEY"] == "sk-plain"


def test_tts_elevenlabs_key_still_encrypted_is_not_passed_to_the_backend():
    from tldw_chatbook.TTS.TTS_Backends import TTSBackendManager

    manager = TTSBackendManager({"API": {"elevenlabs_api_key": _enc("el-real")}})
    config = manager._prepare_backend_config("elevenlabs")

    assert "ELEVENLABS_API_KEY" not in config


def test_tts_elevenlabs_encrypted_key_falls_through_to_the_normalized_table():
    from tldw_chatbook.TTS.TTS_Backends import TTSBackendManager

    manager = TTSBackendManager(
        {
            "API": {"elevenlabs_api_key": _enc("el-real")},
            "elevenlabs_api": {"api_key": "el-plain"},
        }
    )
    config = manager._prepare_backend_config("elevenlabs")

    assert config["ELEVENLABS_API_KEY"] == "el-plain"


def test_tts_openai_legacy_slot_still_encrypted_is_not_passed_to_the_backend():
    # TE-3: `openai_api` is the slot the production bridge fills.
    config = _tts_config({"openai_api": {"api_key": _enc("sk-tts-real")}})

    assert "OPENAI_API_KEY" not in config


def test_tts_elevenlabs_normalized_slot_still_encrypted_is_not_passed():
    from tldw_chatbook.TTS.TTS_Backends import TTSBackendManager

    manager = TTSBackendManager({"elevenlabs_api": {"api_key": _enc("el-real")}})

    assert "ELEVENLABS_API_KEY" not in manager._prepare_backend_config("elevenlabs")


def _bridged_backend_config(provider_id: str, backend_id: str, app_config: dict):
    """The production path: legacy bridge projection -> manager -> backend."""
    from tldw_chatbook.TTS.legacy_bridge import legacy_provider_config
    from tldw_chatbook.TTS.TTS_Backends import TTSBackendManager

    projected = legacy_provider_config(provider_id, app_config)["app_config"]
    return TTSBackendManager(projected)._prepare_backend_config(backend_id)


@pytest.mark.parametrize(
    ("provider_id", "backend_id", "table", "env_var", "config_key"),
    [
        ("openai", "openai_official_tts", "openai", "OPENAI_API_KEY", "OPENAI_API_KEY"),
        (
            "elevenlabs",
            "elevenlabs",
            "elevenlabs",
            "ELEVENLABS_API_KEY",
            "ELEVENLABS_API_KEY",
        ),
    ],
    ids=["openai", "elevenlabs"],
)
def test_tts_bridge_skips_a_still_encrypted_stored_key_for_the_env_var(
    monkeypatch, provider_id, backend_id, table, env_var, config_key
):
    # TE-3: the bridge took the first truthy stored value, so ciphertext
    # short-circuited the environment variable that should come next.
    monkeypatch.setenv(env_var, "env-plain-key")
    config = _bridged_backend_config(
        provider_id,
        backend_id,
        {"api_settings": {table: {"api_key": _enc("stored-real")}}},
    )

    assert config.get(config_key) == "env-plain-key"


def test_tts_bridge_never_projects_a_still_encrypted_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    config = _bridged_backend_config(
        "openai",
        "openai_official_tts",
        {"api_settings": {"openai": {"api_key": _enc("stored-real")}}},
    )

    assert "OPENAI_API_KEY" not in config


# --- Remote Whisper --------------------------------------------------------


class _RequestSent(Exception):
    pass


def _remote_whisper_headers(monkeypatch, tmp_path, remote_config, environ):
    import tldw_chatbook.config as config_module
    from tldw_chatbook.Local_Ingestion import transcription_service
    from tldw_chatbook.Utils import egress, tls_trust

    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"RIFF0000WAVE")
    for name, value in environ.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(
        config_module,
        "get_cli_setting",
        lambda key, default=None: (
            remote_config if key == "transcription.remote_whisper" else default
        ),
    )
    monkeypatch.setattr(egress, "get_cli_setting", lambda _s, _k=None, d=None: d)
    monkeypatch.setattr(tls_trust, "get_cli_setting", lambda _s, _k=None, d=None: d)
    captured: dict = {}
    posted: list[str] = []

    def _post(url, **kwargs):
        posted.append(url)
        captured.update(kwargs.get("headers") or {})
        raise _RequestSent()

    monkeypatch.setattr(transcription_service.requests, "post", _post)
    with pytest.raises(Exception):
        transcription_service._LegacyTranscriptionBackend._transcribe_with_remote_whisper(
            SimpleNamespace(), str(audio)
        )
    # TE-7: the request was really attempted, so "no Authorization header"
    # is a statement about what was sent, not about an early exit.
    assert posted == [remote_config["api_endpoint"]]
    return captured


def test_remote_whisper_encrypted_key_is_never_sent(monkeypatch, tmp_path):
    monkeypatch.delenv("REMOTE_WHISPER_API_KEY", raising=False)
    headers = _remote_whisper_headers(
        monkeypatch,
        tmp_path,
        {
            "enabled": True,
            "api_endpoint": "http://127.0.0.1:9/v1/audio/transcriptions",
            "api_key": _enc("whisper-real"),
        },
        {},
    )

    assert "Authorization" not in headers


def test_remote_whisper_encrypted_key_falls_back_to_its_env_var(monkeypatch, tmp_path):
    headers = _remote_whisper_headers(
        monkeypatch,
        tmp_path,
        {
            "enabled": True,
            "api_endpoint": "http://127.0.0.1:9/v1/audio/transcriptions",
            "api_key": _enc("whisper-real"),
            "api_key_env_var": "REMOTE_WHISPER_API_KEY",
        },
        {"REMOTE_WHISPER_API_KEY": "whisper-env-key"},
    )

    assert headers.get("Authorization") == "Bearer whisper-env-key"


# --- Image / video generation secrets ---------------------------------------


def _tables():
    from tldw_chatbook.Media_Generation.config_machinery import (
        ModalityConfigTables,
        SecretSpec,
    )

    return ModalityConfigTables(
        section_name="image_generation",
        keyring_namespace="tldw-test-imagegen",
        global_keys=(),
        secrets={
            "swarmui": SecretSpec(
                flat_field="swarmui_token",
                env_vars=("TLDW_TEST_SWARM_TOKEN",),
                keyring_id="swarmui",
                config_key="swarm_token",
            )
        },
    )


@pytest.mark.parametrize("toml_key", ["swarm_token", "api_key"])
def test_generation_secret_still_encrypted_falls_through_to_the_keyring(
    monkeypatch, toml_key
):
    from tldw_chatbook.Media_Generation.config_machinery import resolve_secret

    monkeypatch.delenv("TLDW_TEST_SWARM_TOKEN", raising=False)
    field, value, source = resolve_secret(
        "swarmui",
        {toml_key: _enc("swarm-real")},
        _tables(),
        keyring_lookup=lambda _id: "keyring-token",
    )

    assert (field, value, source) == ("swarmui_token", "keyring-token", "keyring")


def test_generation_secret_still_encrypted_with_no_other_source_is_missing(
    monkeypatch,
):
    from tldw_chatbook.Media_Generation.config_machinery import resolve_secret

    monkeypatch.delenv("TLDW_TEST_SWARM_TOKEN", raising=False)
    _field, value, source = resolve_secret(
        "swarmui",
        {"swarm_token": _enc("swarm-real")},
        _tables(),
        keyring_lookup=lambda _id: None,
    )

    assert (value, source) == (None, "missing")


# --- SwarmUI client ----------------------------------------------------------


def _swarm_client(monkeypatch, settings, **kwargs):
    from tldw_chatbook.Media_Creation import swarmui_client

    monkeypatch.setattr(swarmui_client, "load_settings", lambda: settings)
    return swarmui_client.SwarmUIClient(**kwargs)


def test_swarmui_client_never_holds_an_encrypted_config_key(monkeypatch):
    client = _swarm_client(
        monkeypatch,
        {"media_creation": {"swarmui": {"api_key": _enc("swarm-real")}}},
    )

    assert client.api_key == ""


def test_swarmui_client_never_holds_an_encrypted_explicit_key(monkeypatch):
    client = _swarm_client(
        monkeypatch,
        {"media_creation": {"swarmui": {"api_key": "swarm-plain"}}},
        api_key=_enc("swarm-real"),
    )

    assert client.api_key == "swarm-plain"


# --- tldw server client -------------------------------------------------------


def _server_client(monkeypatch, api_config: dict):
    from tldw_chatbook.runtime_policy import bootstrap

    # TLS trust reads the profile's [network] table; the credential choice
    # under test does not depend on it.
    monkeypatch.setattr(bootstrap, "httpx_verify", lambda: True)
    return bootstrap.build_runtime_api_client(
        app_config={"tldw_api": {"base_url": "http://127.0.0.1:9", **api_config}}
    )


def test_server_client_never_sends_an_encrypted_token(monkeypatch):
    client = _server_client(monkeypatch, {"auth_token": _enc("server-real")})

    assert client.token is None
    assert client.bearer_token is None


def test_server_client_skips_an_encrypted_token_for_the_next_plain_one(monkeypatch):
    client = _server_client(
        monkeypatch, {"auth_token": _enc("server-real"), "api_key": "server-plain"}
    )

    assert client.token == "server-plain"


def test_server_client_never_sends_an_encrypted_bearer_token(monkeypatch):
    client = _server_client(
        monkeypatch, {"auth_mode": "bearer", "bearer_token": _enc("server-bearer")}
    )

    assert client.bearer_token is None


def test_server_client_never_sends_an_encrypted_explicit_token(monkeypatch):
    # TE-4: server_context.build_client and the unified-MCP factory pass
    # auth_token= explicitly; that path had no pin.
    from tldw_chatbook.runtime_policy import bootstrap

    monkeypatch.setattr(bootstrap, "httpx_verify", lambda: True)
    client = bootstrap.build_runtime_api_client(
        endpoint_url="http://127.0.0.1:9",
        auth_token=_enc("server-explicit"),
        app_config={"tldw_api": {"base_url": "http://127.0.0.1:9"}},
    )

    assert client.token is None
    assert client.bearer_token is None


def test_a_stranded_api_key_does_not_change_how_the_auth_token_is_sent(monkeypatch):
    # Review v5r1 (R1-7): auth_mode unset, a plain auth_token, a stranded
    # `enc:` api_key and a plain bearer_token. The auth_token always went as
    # the API key (the api_key's presence picks api-key mode); screening the
    # api_key flipped the inferred mode to bearer, so the same valid token
    # went out as a Bearer header instead -- a working server could 401.
    client = _server_client(
        monkeypatch,
        {
            "auth_token": "server-plain",
            "api_key": _enc("server-real"),
            "bearer_token": "server-bearer",
        },
    )

    assert client.token == "server-plain"
    assert client.bearer_token is None


def test_a_bearer_token_used_in_place_of_a_stranded_key_is_sent_as_bearer(
    monkeypatch,
):
    # When the bearer token is the credential actually chosen, it must go as
    # a Bearer header, never in the API-key header.
    client = _server_client(
        monkeypatch, {"api_key": _enc("server-real"), "bearer_token": "server-bearer"}
    )

    assert client.bearer_token == "server-bearer"
    assert client.token is None


@pytest.mark.parametrize(
    ("api_config", "token", "bearer"),
    [
        ({"auth_token": "t", "bearer_token": "b"}, None, "t"),
        ({"api_key": "k", "bearer_token": "b"}, "k", None),
        ({"bearer_token": "b"}, None, "b"),
        ({"auth_token": "t", "api_key": "k"}, "t", None),
    ],
    ids=["token+bearer", "key+bearer", "bearer-only", "token+key"],
)
def test_server_client_auth_mode_is_unchanged_without_ciphertext(
    monkeypatch, api_config, token, bearer
):
    # Guard: with no `enc:` value the inferred mode is exactly the old rule
    # ("bearer" iff a bearer_token and no api_key).
    client = _server_client(monkeypatch, api_config)

    assert (client.token, client.bearer_token) == (token, bearer)


def test_server_client_still_sends_a_plain_token(monkeypatch):
    client = _server_client(monkeypatch, {"auth_token": "server-plain"})

    assert client.token == "server-plain"


# --- Web search (TASK-34100.4.1) ----------------------------------------------
#
# Every engine read its key through `WebSearch_APIs.initialize_config()`, which
# merged the raw `[SearchEngines]` table and the `load_settings` projections
# with no screening, so an `enc:` value went out as `X-API-KEY`, `Bearer`, a
# `key=` query parameter, ... The recorder below stands in for the transport
# (`requests.get`/`post` and Bing's `Session`) and keeps only a redacted view of
# each request, so a failure message never quotes a ciphertext value.


def _search_ciphertext_free(value: object) -> object:
    return "<ciphertext>" if "enc:" in str(value) else value


def _search_request_recorder(monkeypatch, saved: dict) -> list[dict]:
    """Serve ``saved`` as the profile's search settings and record each request."""
    import tldw_chatbook.config as config_module
    from tldw_chatbook.Web_Scraping import WebSearch_APIs as api
    from tldw_chatbook.Web_Scraping.search_backend_settings import BACKENDS

    for spec in BACKENDS.values():
        for field in spec.fields:
            monkeypatch.delenv(field.env_var, raising=False)
    raw = {"SearchEngines": dict(saved)}
    monkeypatch.setattr(
        config_module, "load_cli_config_and_ensure_existence", lambda *a, **k: raw
    )
    # load_settings projects the same raw values (config.py's
    # `search_engines_keys`), so the stranded value is there too.
    projected = {
        "search_engine_specific_settings": {
            "bing_search_api_url": "https://bing.invalid/v7.0/search",
            "google_search_api_url": "https://google.invalid/customsearch/v1",
            "google_simp_trad_chinese": None,
            "limit_google_search_to_country": False,
            "google_search_country": "",
            "google_safe_search": "",
        },
        "search_engines_keys": dict(saved),
    }
    monkeypatch.setattr(api, "load_settings", lambda *a, **k: projected)
    sent: list[dict] = []

    def _transport(method: str):
        def send(url, **kwargs):
            sent.append(
                {
                    "method": method,
                    "url": url,
                    "headers": {
                        k: _search_ciphertext_free(v)
                        for k, v in (kwargs.get("headers") or {}).items()
                    },
                    "params": {
                        k: _search_ciphertext_free(v)
                        for k, v in (kwargs.get("params") or {}).items()
                    },
                }
            )
            raise _RequestSent()

        return send

    class _Session:
        verify = True

        def mount(self, *_args, **_kwargs):
            return None

        get = staticmethod(_transport("get"))
        post = staticmethod(_transport("post"))

    monkeypatch.setattr(api.requests, "get", _transport("get"))
    monkeypatch.setattr(api.requests, "post", _transport("post"))
    monkeypatch.setattr(api.requests, "Session", _Session)
    return sent


def _search_call(engine: str):
    from tldw_chatbook.Web_Scraping import WebSearch_APIs as api

    return {
        "bing": lambda: api.search_web_bing("q"),
        "brave": lambda: api.search_web_brave("q", "US", "en", "en", 1),
        "brave_ai": lambda: api.search_web_brave(
            "q", "US", "en", "en", 1, search_type="ai"
        ),
        "google": lambda: api.search_web_google("q"),
        "kagi": lambda: api.search_web_kagi("q"),
        "serper": lambda: api.search_web_serper("q"),
        "exa": lambda: api.search_web_exa("q"),
        "tavily": lambda: api.search_web_tavily("q"),
        "yandex": lambda: api.search_web_yandex("q"),
    }[engine]


# engine -> (saved key, other required saved fields, where the key travels)
_SEARCH_ENGINES = {
    "bing": ("bing_search_api_key", {}, ("headers", "Ocp-Apim-Subscription-Key")),
    "brave": ("brave_search_api_key", {}, ("headers", "X-Subscription-Token")),
    "brave_ai": ("brave_search_ai_api_key", {}, ("headers", "X-Subscription-Token")),
    "google": (
        "google_search_api_key",
        {"google_search_engine_id": "cx-plain"},
        ("params", "key"),
    ),
    "kagi": ("kagi_search_api_key", {}, ("headers", "Authorization")),
    "serper": ("serper_search_api_key", {}, ("headers", "X-API-KEY")),
    "exa": ("exa_search_api_key", {}, ("headers", "x-api-key")),
    "tavily": ("tavily_search_api_key", {}, ("headers", "Authorization")),
    "yandex": (
        "yandex_search_api_key",
        {"yandex_search_folder_id": "folder-plain"},
        ("headers", "Authorization"),
    ),
}


@pytest.mark.parametrize("engine", list(_SEARCH_ENGINES))
def test_search_engine_plain_saved_key_reaches_the_request(monkeypatch, engine):
    # Control: the recorder sees the request, so an empty recorder below is a
    # statement about what was sent, not about an early exit elsewhere.
    key_name, extra, (part, field) = _SEARCH_ENGINES[engine]
    sent = _search_request_recorder(
        monkeypatch, {key_name: f"plain-{engine}-key", **extra}
    )

    with pytest.raises(_RequestSent):
        _search_call(engine)()

    assert len(sent) == 1
    assert f"plain-{engine}-key" in str(sent[0][part][field])


@pytest.mark.parametrize("engine", list(_SEARCH_ENGINES))
def test_search_engine_never_sends_a_still_encrypted_saved_key(monkeypatch, engine):
    key_name, extra, _where = _SEARCH_ENGINES[engine]
    sent = _search_request_recorder(
        monkeypatch, {key_name: _enc(f"{engine}-real"), **extra}
    )

    with pytest.raises(ValueError) as refused:
        _search_call(engine)()

    assert sent == []
    message_leaks_ciphertext = "enc:" in str(refused.value)
    assert not message_leaks_ciphertext


def test_search_env_key_wins_over_a_still_encrypted_saved_key(monkeypatch):
    # Precedence pin, not a ciphertext guard: the environment variable was read
    # first on the pre-fix code too, so this guards only against over-screening.
    sent = _search_request_recorder(
        monkeypatch, {"serper_search_api_key": _enc("serper-real")}
    )
    monkeypatch.setenv("SERPER_API_KEY", "env-serper-key")

    with pytest.raises(_RequestSent):
        _search_call("serper")()

    assert [request["headers"]["X-API-KEY"] for request in sent] == ["env-serper-key"]


def test_settings_test_search_never_sends_a_still_encrypted_saved_key(monkeypatch):
    # The Settings "Test search" path (`probe_saved_backend`) checks the
    # saved setup first, so it refuses with the still-encrypted copy.
    from tldw_chatbook.Web_Scraping.search_backend_settings import (
        probe_saved_backend,
    )

    sent = _search_request_recorder(
        monkeypatch, {"serper_search_api_key": _enc("serper-real")}
    )

    result = probe_saved_backend("serper")

    assert sent == []
    assert result.ok is False
    assert result.message == (
        "Saved API key for Serper is still encrypted — re-enter or clear it."
    )


# --- Embeddings factory (TASK-34100.4.1) ---------------------------------------
#
# `OpenAICfg.api_key` is sent as `Authorization: Bearer` by the factory's
# OpenAI embedder. Any reader that hands `[embedding_config].models.*.api_key`
# to the factory must not send it while it is still `enc:`; the validator
# reads it as absent, so `OPENAI_API_KEY` (or nothing) is used instead.


def _openai_embedder_headers(monkeypatch, **cfg) -> dict:
    from tldw_chatbook.Embeddings import Embeddings_Lib

    sent: list[dict] = []

    class _Session:
        def __init__(self):
            self.headers: dict = {}

        def post(self, url, **kwargs):
            sent.append(
                {k: _search_ciphertext_free(v) for k, v in self.headers.items()}
            )
            raise _RequestSent()

        def close(self):
            return None

    monkeypatch.setattr(Embeddings_Lib.requests, "Session", _Session)
    embed, _close = Embeddings_Lib._openai_embedder(Embeddings_Lib.OpenAICfg(**cfg))
    with pytest.raises(_RequestSent):
        embed(["x"])
    assert len(sent) == 1
    return sent[0]


def test_embeddings_factory_never_sends_a_still_encrypted_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    headers = _openai_embedder_headers(
        monkeypatch, api_key=_enc("embed-real"), base_url="http://127.0.0.1:9/v1"
    )

    assert "Authorization" not in headers


def test_embeddings_factory_uses_the_env_key_over_a_still_encrypted_one(
    monkeypatch,
):
    monkeypatch.setenv("OPENAI_API_KEY", "env-embed-key")

    headers = _openai_embedder_headers(monkeypatch, api_key=_enc("embed-real"))

    assert headers["Authorization"] == "Bearer env-embed-key"


def test_embeddings_factory_refuses_a_still_encrypted_key_without_an_endpoint(
    monkeypatch,
):
    from tldw_chatbook.Embeddings import Embeddings_Lib

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    cfg = Embeddings_Lib.OpenAICfg(api_key=_enc("embed-real"))

    with pytest.raises(ValueError, match="embedding_provider_setup_required"):
        Embeddings_Lib._openai_embedder(cfg)


def test_embeddings_factory_still_sends_a_plain_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    headers = _openai_embedder_headers(monkeypatch, api_key="plain-embed-key")

    assert headers["Authorization"] == "Bearer plain-embed-key"


# --- OCR docext, OpenAI mode (TASK-34100.4.1) ----------------------------------
#
# Not config.toml-sourced in production: `OCRManager._register_backends` builds
# every backend with no config, so `openai_api_key` is never read from the
# profile. Defence in depth for a caller that does pass a config: a
# still-encrypted key falls back to the backend's own local placeholder.


def _docext_client_key(monkeypatch, api_key) -> str:
    import sys
    import types

    from tldw_chatbook.Local_Ingestion import OCR_Backends

    built: list[str] = []

    class _Client:
        def __init__(self, *, api_key, base_url, http_client):
            built.append(str(_search_ciphertext_free(api_key)))

    # The client constructor is the boundary; `openai` is an optional extra,
    # so a stand-in module records what the backend hands it.
    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=_Client))
    monkeypatch.setattr(OCR_Backends, "OPENAI_AVAILABLE", True)
    monkeypatch.setattr(OCR_Backends, "build_httpx_client", lambda **_k: None)
    backend = OCR_Backends.DocextOCRBackend(
        config={"mode": "openai", "openai_api_key": api_key}
    )
    backend.initialize()
    assert len(built) == 1
    return built[0]


def test_docext_openai_client_never_holds_a_still_encrypted_key(monkeypatch):
    assert _docext_client_key(monkeypatch, _enc("docext-real")) == "123"


def test_docext_openai_client_still_holds_a_plain_key(monkeypatch):
    assert _docext_client_key(monkeypatch, "plain-docext-key") == "plain-docext-key"


# --- GitHub API, Semantic Scholar, HuggingFace artifacts (TASK-34100.4.1 r1) ---
#
# Review round 1 (F1): three more config.toml secrets the first survey missed.
# Each is read through `get_cli_setting`, which does no screening, and was sent
# as `Authorization: token` (Skills install from a GitHub URL), `x-api-key`
# (Research search) or `Authorization: Bearer` (model-artifact downloads).


def _cli_settings(values: dict):
    """A `get_cli_setting` stand-in serving ``{(section, key): value}``."""

    def get_cli_setting(section, key=None, default=None):
        return values.get((section, key), default)

    return get_cli_setting


def _github_client(monkeypatch, saved_token: str, env_token: str | None = None):
    from tldw_chatbook.Utils import github_api_client

    monkeypatch.delenv("GITHUB_API_TOKEN", raising=False)
    if env_token is not None:
        monkeypatch.setenv("GITHUB_API_TOKEN", env_token)
    monkeypatch.setattr(
        github_api_client,
        "get_cli_setting",
        _cli_settings({("github", "api_token"): saved_token}),
    )
    built: list[dict] = []

    class _AsyncClient:
        def __init__(self, *, headers, timeout):
            built.append({k: _search_ciphertext_free(v) for k, v in headers.items()})

    monkeypatch.setattr(github_api_client.httpx, "AsyncClient", _AsyncClient)
    api = github_api_client.GitHubAPIClient()
    api._build_client()
    assert len(built) == 1
    # `api.token` is also what the Skills installer hands `fetch_zip_bytes`.
    return _search_ciphertext_free(api.token), built[0]


def test_github_client_never_sends_a_still_encrypted_saved_token(monkeypatch):
    token, headers = _github_client(monkeypatch, _enc("gh-real"))

    assert not token
    assert "Authorization" not in headers


def test_github_client_env_token_wins_over_a_still_encrypted_saved_one(monkeypatch):
    # Precedence pin, not a ciphertext guard: the env var is read first, so
    # this passes on the pre-fix code too.
    token, headers = _github_client(monkeypatch, _enc("gh-real"), env_token="gh-env")

    assert token == "gh-env"
    assert headers["Authorization"] == "token gh-env"


def test_github_client_still_sends_a_plain_saved_token(monkeypatch):
    token, headers = _github_client(monkeypatch, "gh-plain")

    assert token == "gh-plain"
    assert headers["Authorization"] == "token gh-plain"


def _semantic_scholar_headers(monkeypatch, saved_key: str) -> dict:
    from tldw_chatbook.Research_Interop import academic_providers
    from tldw_chatbook.Research_Interop.local_research_search_service import (
        LocalResearchSearchService,
    )

    monkeypatch.delenv("SEMANTIC_SCHOLAR_API_KEY", raising=False)
    monkeypatch.setattr(
        academic_providers,
        "get_cli_setting",
        _cli_settings({("API", "semantic_scholar_api_key"): saved_key}),
    )
    sent: list[dict] = []

    class _Client:
        def request(self, method, url, **kwargs):
            sent.append(
                {
                    k: _search_ciphertext_free(v)
                    for k, v in (kwargs.get("headers") or {}).items()
                }
            )
            raise _RequestSent()

        def close(self):
            return None

    monkeypatch.setattr(
        academic_providers, "build_httpx_client", lambda **_kwargs: _Client()
    )
    with pytest.raises(_RequestSent):
        # The production default runner (Research window, Console research).
        LocalResearchSearchService._default_semantic_scholar_runner(query="q")
    assert len(sent) == 1
    return sent[0]


def test_semantic_scholar_never_sends_a_still_encrypted_saved_key(monkeypatch):
    headers = _semantic_scholar_headers(monkeypatch, _enc("s2-real"))

    assert "x-api-key" not in headers


def test_semantic_scholar_still_sends_a_plain_saved_key(monkeypatch):
    headers = _semantic_scholar_headers(monkeypatch, "s2-plain")

    assert headers["x-api-key"] == "s2-plain"


def _huggingface_auth_headers(monkeypatch, saved_token: str):
    from tldw_chatbook.Model_Artifacts import acquisition

    for name in ("HUGGINGFACE_API_KEY", "HF_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(
        acquisition,
        "get_cli_setting",
        _cli_settings({("API", "huggingface_api_key"): saved_token}),
    )
    service = acquisition.ArtifactAcquisitionService(
        SimpleNamespace(),
        credential_resolver=acquisition.EnvConfigCredentialResolver(),
    )
    # `_auth_headers` is the one seam both the gating probe and the per-file
    # fetch take their `Authorization` header from.
    headers = service._auth_headers(
        "org/model",
        url="https://huggingface.co/org/model/resolve/main/model.bin",
        source_url="https://huggingface.co/org/model",
    )
    return (
        None
        if headers is None
        else {k: _search_ciphertext_free(v) for k, v in headers.items()}
    )


def test_huggingface_downloads_never_send_a_still_encrypted_saved_token(
    monkeypatch,
):
    stranded = _enc("hf-real")

    headers = _huggingface_auth_headers(monkeypatch, stranded)

    assert headers is None


def test_huggingface_downloads_still_send_a_plain_saved_token(monkeypatch):
    assert _huggingface_auth_headers(monkeypatch, "hf-plain") == {
        "Authorization": "Bearer hf-plain"
    }
