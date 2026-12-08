"""TASK-34100.2 review round 1 (C10, F9): the live model-id smoke, offline.

``Helper_Scripts/smoke_shipped_model_ids.py`` (AC#6) is run by hand against
real providers. Its own logic -- parsing the shipped template file,
mapping a 404 to 'retired' and failing the run, stopping a provider on a
refused key, telling a transient 5xx from a rejected id -- broke silently
until someone ran it live. ``urlopen`` is replaced here; nothing touches a
network or the app's profile.
"""

from __future__ import annotations

import http.client
import importlib.util
import io
import json
import sys
import urllib.error
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[2] / "Helper_Scripts" / "smoke_shipped_model_ids.py"


@pytest.fixture(scope="module")
def smoke():
    name = "smoke_shipped_model_ids"
    spec = importlib.util.spec_from_file_location(name, _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses resolve their module by name
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.modules.pop(name, None)


@pytest.fixture(autouse=True)
def pauses(smoke, monkeypatch) -> list[float]:
    """Code review item 5: a public-list retry pauses first. Every test
    records the pauses instead of sleeping (``raising=False`` so the hook
    can be absent)."""
    recorded: list[float] = []
    monkeypatch.setattr(smoke, "_sleep", recorded.append, raising=False)
    return recorded


def _http_error(code: int, message: str = "") -> urllib.error.HTTPError:
    body = f'{{"error": {{"message": "{message}"}}}}'.encode()
    return urllib.error.HTTPError("https://example.test", code, "x", {}, io.BytesIO(body))


def _http_error_with_unreadable_body(
    code: int, failure: Exception
) -> urllib.error.HTTPError:
    """An HTTP error answer whose body read fails with ``failure``."""

    class _Body:
        def read(self, *_args):
            raise failure

        def close(self) -> None:
            pass

    return urllib.error.HTTPError("https://example.test", code, "x", {}, _Body())


#: Ways reading an error answer's body fails mid-stream (review round r2, N2).
_BODY_READ_FAILURES = pytest.mark.parametrize(
    "failure",
    [http.client.IncompleteRead(b"partial"), ConnectionResetError("reset by peer")],
    ids=("incomplete-read", "connection-reset"),
)


class _Answer:
    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


def _route(monkeypatch, smoke, answers: dict[str, object]) -> list[str]:
    asked: list[str] = []

    def urlopen(request, timeout):
        url = request.full_url
        body = (request.data or b"").decode()
        model = next(
            (model for model in answers if model in url or f'"{model}"' in body), None
        )
        asked.append(model)
        answer = answers.get(model, "ok")
        if isinstance(answer, Exception):
            raise answer
        return _Answer()

    monkeypatch.setattr(smoke.urllib.request, "urlopen", urlopen)
    return asked


def test_the_template_parse_lists_the_google_default_and_catalog(smoke) -> None:
    from tldw_chatbook.config import DEFAULT_CONFIG_FROM_TOML

    ids = smoke.shipped_ids(smoke.shipped_template(), "google")

    assert ids[0] == DEFAULT_CONFIG_FROM_TOML["api_settings"]["google"]["model"]
    assert set(DEFAULT_CONFIG_FROM_TOML["providers"]["Google"]) <= set(ids)


@pytest.mark.parametrize(
    ("error", "verdict"),
    [
        (_http_error(404, "no longer available"), "retired"),
        (_http_error(429, "quota"), "quota"),
        (_http_error(400, "bad id"), "rejected"),
        # F9: Google's 503 'high demand' is transient, not a bad id.
        (_http_error(503, "This model is currently experiencing high demand"), "unavailable"),
        (_http_error(500, "internal"), "unavailable"),
        (_http_error(401, "bad key"), "key"),
        # Review round 2 (F11): no HTTP answer at all -- documented now.
        (TimeoutError("timed out"), "unreachable"),
        (urllib.error.URLError("no route"), "unreachable"),
    ],
)
def test_each_answer_maps_to_one_verdict(smoke, monkeypatch, error, verdict) -> None:
    _route(monkeypatch, smoke, {"gemini-x": error})

    assert smoke.probe("google", "gemini-x", "AIza-test").verdict == verdict


#: The connection dropping while the answer's status line is awaited:
#: ``RemoteDisconnected`` is both an ``OSError`` and an ``HTTPException``;
#: ``BadStatusLine`` is an ``HTTPException`` only (code review item 6).
_CONNECTION_LOST = pytest.mark.parametrize(
    "failure",
    [
        http.client.RemoteDisconnected("Remote end closed connection without response"),
        ConnectionResetError("reset by peer"),
        http.client.BadStatusLine("garbage"),
    ],
    ids=("remote-disconnected", "connection-reset", "bad-status-line"),
)


@_CONNECTION_LOST
def test_a_probe_that_loses_the_connection_is_unreachable(smoke, monkeypatch, failure) -> None:
    """Code review item 6: ``probe`` caught only ``URLError`` and
    ``TimeoutError``, so a dropped connection escaped as a traceback. No
    HTTP answer arrived, so it is ``unreachable``, like ``fetch_listed_ids``."""
    _route(monkeypatch, smoke, {"gemini-x": failure})

    outcome = smoke.probe("google", "gemini-x", "AIza-test")

    assert (outcome.verdict, outcome.detail) == ("unreachable", type(failure).__name__)


@_CONNECTION_LOST
def test_a_lost_connection_on_a_catalog_id_does_not_stop_the_run(
    smoke, monkeypatch, capsys, failure
) -> None:
    """The run goes on to the next id, names the lost one as retry-later, and
    never prints the key. Nothing leaves the machine: ``urlopen`` is fake."""
    template = {
        "api_settings": {"google": {"model": "gemini-live"}},
        "providers": {"Google": ["gemini-dropped", "gemini-after"]},
    }
    monkeypatch.setattr(smoke, "shipped_template", lambda: template)
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-test-smoke-not-a-key")
    asked = _route(
        monkeypatch,
        smoke,
        {"gemini-live": "ok", "gemini-dropped": failure, "gemini-after": "ok"},
    )

    status = smoke.main(["--providers", "google"])

    out = capsys.readouterr().out
    assert status == 0
    assert "gemini-after" in asked
    assert (
        "Unavailable or unreachable (retry later): google/gemini-dropped (unreachable)"
    ) in out
    assert "AIza-test-smoke-not-a-key" not in out


@_BODY_READ_FAILURES
def test_a_probe_error_whose_body_cannot_be_read_keeps_its_status_verdict(
    smoke, monkeypatch, failure
) -> None:
    """Review round r2 (N2): the status alone decides the verdict; a body
    that breaks off while the provider's message is read must not escape
    the handler and stop the run."""
    _route(monkeypatch, smoke, {"gemini-x": _http_error_with_unreadable_body(404, failure)})

    outcome = smoke.probe("google", "gemini-x", "AIza-test")

    assert (outcome.verdict, outcome.detail) == ("retired", "HTTP 404")


def test_a_retired_id_fails_the_run_and_a_refused_key_stops_its_provider(
    smoke, monkeypatch, capsys
) -> None:
    template = {
        "api_settings": {
            "google": {"model": "gemini-live"},
            "openai": {"model": "gpt-a"},
        },
        "providers": {"Google": ["gemini-gone"], "OpenAI": ["gpt-b"]},
    }
    monkeypatch.setattr(smoke, "shipped_template", lambda: template)
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-test-smoke")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-smoke")
    asked = _route(
        monkeypatch,
        smoke,
        {
            "gemini-live": "ok",
            "gemini-gone": _http_error(404, "gone"),
            "gpt-a": _http_error(401, "bad key"),
            "gpt-b": "ok",
        },
    )

    status = smoke.main(["--providers", "google,openai"])

    out = capsys.readouterr().out
    assert status == 1
    assert "RETIRED shipped ids: google/gemini-gone" in out
    assert "gpt-b" not in asked  # the refused key stopped OpenAI's remaining ids
    assert "AIza-test-smoke" not in out and "sk-test-smoke" not in out


def test_a_catalog_ids_transient_outage_never_fails_the_run(
    smoke, monkeypatch, capsys
) -> None:
    """F9: a 503 'high demand' on a catalog id is transient. It is named in
    the summary (review v5r2 G2C-R3-1: never hidden) but does not fail the
    run; only the default is held to answering (below). Review v5r4: the
    summary says what came back (``unavailable``: a 5xx), not that the id
    "did not answer" -- Google did answer, with a 503."""
    template = {
        "api_settings": {"google": {"model": "gemini-live"}},
        "providers": {"Google": ["gemini-busy"]},
    }
    monkeypatch.setattr(smoke, "shipped_template", lambda: template)
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-test-smoke")
    _route(monkeypatch, smoke, {"gemini-busy": _http_error(503, "high demand")})

    assert smoke.main(["--providers", "google"]) == 0
    assert (
        "Unavailable or unreachable (retry later): google/gemini-busy (unavailable)"
        in capsys.readouterr().out
    )


def test_an_unreachable_catalog_id_never_fails_the_run_and_is_documented(
    smoke, monkeypatch
) -> None:
    template = {
        "api_settings": {"google": {"model": "gemini-live"}},
        "providers": {"Google": ["gemini-slow"]},
    }
    monkeypatch.setattr(smoke, "shipped_template", lambda: template)
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-test-smoke")
    _route(monkeypatch, smoke, {"gemini-slow": TimeoutError("timed out")})

    assert smoke.main(["--providers", "google"]) == 0
    assert "``unreachable``" in smoke.__doc__


def _flaky(monkeypatch, smoke, model: str, answers: list[object]) -> list[str]:
    """``model`` answers each of ``answers`` in turn (the last repeats)."""
    asked: list[str] = []

    def urlopen(request, timeout):
        asked.append(request.full_url)
        answer = answers[min(len(asked), len(answers)) - 1]
        if isinstance(answer, Exception):
            raise answer
        return _Answer()

    monkeypatch.setattr(smoke.urllib.request, "urlopen", urlopen)
    return asked


@pytest.mark.parametrize(
    ("outage", "verdict"),
    [
        (_http_error(503, "high demand"), "unavailable"),
        (TimeoutError("timed out"), "unreachable"),
    ],
    ids=("503", "timeout"),
)
def test_a_shipped_default_down_on_every_try_fails_the_run(
    smoke, monkeypatch, capsys, outage, verdict
) -> None:
    """Review v5r2 G2C-R3-1: every smoke run from 2026-10-29 to 2026-11-05
    recorded a 503 'high demand' or a timeout for the shipped Google default
    (gemini-flash-latest), and the script exited 0 each time
    ('unreachable'/'unavailable' never fail a run). The default is what a
    first chat sends to, so one that is unavailable or unreachable on all
    three attempts fails the run and is named with what came back."""
    template = {"api_settings": {"google": {"model": "gemini-default"}}, "providers": {}}
    monkeypatch.setattr(smoke, "shipped_template", lambda: template)
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-test-smoke")
    asked = _flaky(monkeypatch, smoke, "gemini-default", [outage])

    status = smoke.main(["--providers", "google"])

    out = capsys.readouterr().out
    assert status == 1
    assert len(asked) == smoke.DEFAULT_ATTEMPTS == 3
    assert (
        "Shipped default unavailable or unreachable on all 3 tries: "
        f"google/gemini-default ({verdict})"
    ) in out
    assert "AIza-test-smoke" not in out


def test_a_shipped_default_that_answers_on_a_retry_passes(smoke, monkeypatch) -> None:
    template = {"api_settings": {"google": {"model": "gemini-default"}}, "providers": {}}
    monkeypatch.setattr(smoke, "shipped_template", lambda: template)
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-test-smoke")
    asked = _flaky(
        monkeypatch, smoke, "gemini-default", [_http_error(503, "high demand"), "ok"]
    )

    assert smoke.main(["--providers", "google"]) == 0
    assert len(asked) == 2


# --- TASK-34100.2.2 AC#2: OpenRouter is checked against its public list ---
#
# OpenRouter's ``GET /api/v1/models`` needs no key, so the smoke checks the
# shipped OpenRouter ids by exact match against it, and never sends a key. A
# network failure is never a missing id.

_OPENROUTER_TEMPLATE = {
    "api_settings": {"openrouter": {"model": "meta-llama/llama-3.1-8b-instruct"}},
    "providers": {"OpenRouter": ["openai/gpt-4.1", "mistralai/mistral-nemo"]},
}


class _Listing:
    """A public ``/models`` answer listing ``ids``."""

    def __init__(self, ids: list[str]) -> None:
        self._body = json.dumps({"data": [{"id": model} for model in ids]}).encode()

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False

    def read(self) -> bytes:
        return self._body


class _RawListing(_Listing):
    """A 200 answer whose body is ``body`` as is, or whose read raises it."""

    def __init__(self, body: bytes | Exception) -> None:
        self._raw = body

    def read(self) -> bytes:
        if isinstance(self._raw, Exception):
            raise self._raw
        return self._raw


def _serve_listing(monkeypatch, smoke, answers: list[object]) -> list[object]:
    """``urlopen`` answers each of ``answers`` in turn (the last repeats)."""
    asked: list[object] = []

    def urlopen(request, timeout):
        asked.append(request)
        answer = answers[min(len(asked), len(answers)) - 1]
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(smoke.urllib.request, "urlopen", urlopen)
    return asked


def test_the_template_parse_lists_the_openrouter_default_and_catalog(smoke) -> None:
    from tldw_chatbook.config import DEFAULT_CONFIG_FROM_TOML

    ids = smoke.shipped_ids(smoke.shipped_template(), "openrouter")

    assert ids[0] == DEFAULT_CONFIG_FROM_TOML["api_settings"]["openrouter"]["model"]
    assert set(DEFAULT_CONFIG_FROM_TOML["providers"]["OpenRouter"]) <= set(ids)


def test_the_template_parse_lists_the_openrouter_image_generation_default(smoke) -> None:
    """Review round r2 (N1): ``[image_generation.openrouter] default_model``
    is a shipped OpenRouter id too -- every image generation that names no
    model sends it -- and it has gone stale before (task-620:
    ``openai/gpt-image-1`` 404'd). The smoke checks it against the
    ``?output_modalities=all`` list (code review item 1), not the plain one."""
    from tldw_chatbook.config import DEFAULT_CONFIG_FROM_TOML

    extras = smoke.shipped_extra_ids(smoke.shipped_template(), "openrouter")

    image_default = DEFAULT_CONFIG_FROM_TOML["image_generation"]["openrouter"][
        "default_model"
    ]
    assert extras == [
        (
            "image-generation default",
            image_default,
            "https://openrouter.ai/api/v1/models?output_modalities=all",
        )
    ]
    assert image_default not in smoke.shipped_ids(smoke.shipped_template(), "openrouter")


@pytest.mark.parametrize(
    ("image_default", "status", "line"),
    [
        (
            "google/gemini-2.5-flash-image",
            0,
            "  ok          google/gemini-2.5-flash-image",
        ),
        (
            "openai/gpt-image-1",
            1,
            "MISSING shipped ids: openrouter/openai/gpt-image-1",
        ),
    ],
    ids=("listed", "retired"),
)
def test_the_openrouter_image_generation_default_is_checked_against_the_list(
    smoke, monkeypatch, capsys, image_default, status, line
) -> None:
    """Review round r2 (N1): a retired image default fails the run and is
    named, exactly like a retired catalog id."""
    template = {
        **_OPENROUTER_TEMPLATE,
        "image_generation": {"openrouter": {"default_model": image_default}},
    }
    monkeypatch.setattr(smoke, "shipped_template", lambda: template)
    _serve_listing(
        monkeypatch,
        smoke,
        [
            _Listing(
                [
                    "meta-llama/llama-3.1-8b-instruct",
                    "openai/gpt-4.1",
                    "mistralai/mistral-nemo",
                    "google/gemini-2.5-flash-image",
                ]
            )
        ],
    )

    assert smoke.main(["--providers", "openrouter"]) == status
    assert line in capsys.readouterr().out


# Code review item 1: the plain ``GET /api/v1/models`` leaves out image-only
# models (on 2026-12-03, 58 ids appeared only with ``?output_modalities=image``
# or ``=all``, which listed 739). The image default is checked against the
# ``=all`` listing, still with no key; the chat ids stay on the plain list.

_OPENROUTER_PLAIN_URL = "https://openrouter.ai/api/v1/models"
_OPENROUTER_ALL_URL = "https://openrouter.ai/api/v1/models?output_modalities=all"
_CHAT_IDS = ["meta-llama/llama-3.1-8b-instruct", "openai/gpt-4.1", "mistralai/mistral-nemo"]


def _serve_by_url(monkeypatch, smoke, answers: dict[str, list[object]]) -> list[object]:
    """``urlopen`` answers by URL, each URL's answers in turn (the last repeats)."""
    asked: list[object] = []

    def urlopen(request, timeout):
        asked.append(request)
        queue = answers[request.full_url]
        tries = sum(1 for seen in asked if seen.full_url == request.full_url)
        answer = queue[min(tries, len(queue)) - 1]
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(smoke.urllib.request, "urlopen", urlopen)
    return asked


def _template_with_image_default(model: str) -> dict:
    return {
        **_OPENROUTER_TEMPLATE,
        "image_generation": {"openrouter": {"default_model": model}},
    }


def test_an_image_only_image_default_is_checked_against_the_all_modalities_listing(
    smoke, monkeypatch, capsys
) -> None:
    """An image-only model is absent from the plain list, so checking the
    image default there would call a served id MISSING for the wrong reason.
    No key is sent to either listing, even with ``OPENROUTER_API_KEY`` set."""
    monkeypatch.setattr(
        smoke, "shipped_template", lambda: _template_with_image_default("example/image-only")
    )
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-smoke-secret")
    asked = _serve_by_url(
        monkeypatch,
        smoke,
        {
            _OPENROUTER_PLAIN_URL: [_Listing(_CHAT_IDS)],
            _OPENROUTER_ALL_URL: [_Listing([*_CHAT_IDS, "example/image-only"])],
        },
    )

    status = smoke.main(["--providers", "openrouter"])

    out = capsys.readouterr().out
    assert status == 0
    assert "  ok          example/image-only" in out
    assert "MISSING" not in out
    assert sorted(request.full_url for request in asked) == sorted(
        [_OPENROUTER_PLAIN_URL, _OPENROUTER_ALL_URL]
    )
    for request in asked:
        headers = {name.lower(): value for name, value in request.header_items()}
        assert "authorization" not in headers
        assert not any("sk-or-test-smoke-secret" in value for value in headers.values())
    assert "sk-or-test-smoke-secret" not in out


def test_a_catalog_id_listed_only_with_all_modalities_is_still_missing(
    smoke, monkeypatch, capsys
) -> None:
    """The chat catalog stays on the plain list: an id served only as an
    image (or other non-text) model is no chat model to ship."""
    monkeypatch.setattr(
        smoke,
        "shipped_template",
        lambda: _template_with_image_default("google/gemini-2.5-flash-image"),
    )
    _serve_by_url(
        monkeypatch,
        smoke,
        {
            _OPENROUTER_PLAIN_URL: [_Listing(_CHAT_IDS[:2])],
            _OPENROUTER_ALL_URL: [
                _Listing([*_CHAT_IDS, "google/gemini-2.5-flash-image"])
            ],
        },
    )

    assert smoke.main(["--providers", "openrouter"]) == 1
    assert "MISSING shipped ids: openrouter/mistralai/mistral-nemo" in capsys.readouterr().out


def test_an_unusable_all_modalities_listing_fails_the_run_and_names_no_missing_id(
    smoke, monkeypatch, capsys
) -> None:
    """The ``=all`` listing is held to the same rule as the plain one: tried
    ``DEFAULT_ATTEMPTS`` times, then the run fails and names it, and the
    image default is never reported as missing."""
    monkeypatch.setattr(
        smoke,
        "shipped_template",
        lambda: _template_with_image_default("google/gemini-2.5-flash-image"),
    )
    asked = _serve_by_url(
        monkeypatch,
        smoke,
        {
            _OPENROUTER_PLAIN_URL: [_Listing(_CHAT_IDS)],
            _OPENROUTER_ALL_URL: [_http_error(503, "overloaded")],
        },
    )

    status = smoke.main(["--providers", "openrouter"])

    out = capsys.readouterr().out
    assert status == 1
    assert [request.full_url for request in asked].count(_OPENROUTER_ALL_URL) == 3
    assert "MISSING" not in out
    assert (
        "No usable public model list on all 3 tries (shipped default unchecked): "
        "openrouter image-generation default (unavailable)"
    ) in out
    assert "No checked id is retired or missing." not in out


def test_openrouter_ids_all_listed_pass(smoke, monkeypatch, capsys) -> None:
    monkeypatch.setattr(smoke, "shipped_template", lambda: _OPENROUTER_TEMPLATE)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    asked = _serve_listing(
        monkeypatch,
        smoke,
        [
            _Listing(
                [
                    "meta-llama/llama-3.1-8b-instruct",
                    "openai/gpt-4.1",
                    "mistralai/mistral-nemo",
                    "some/other-model",
                ]
            )
        ],
    )

    status = smoke.main(["--providers", "openrouter"])

    out = capsys.readouterr().out
    assert status == 0
    assert len(asked) == 1  # one GET of the public list, not one call per id
    assert asked[0].full_url == "https://openrouter.ai/api/v1/models"
    assert asked[0].get_method() == "GET"
    assert "MISSING" not in out


def test_an_openrouter_id_the_list_lacks_fails_the_run_and_is_named(
    smoke, monkeypatch, capsys
) -> None:
    monkeypatch.setattr(smoke, "shipped_template", lambda: _OPENROUTER_TEMPLATE)
    _serve_listing(
        monkeypatch,
        smoke,
        [_Listing(["meta-llama/llama-3.1-8b-instruct", "openai/gpt-4.1"])],
    )

    status = smoke.main(["--providers", "openrouter"])

    out = capsys.readouterr().out
    assert status == 1
    assert "MISSING shipped ids: openrouter/mistralai/mistral-nemo" in out
    assert "openrouter/openai/gpt-4.1" not in out


def test_an_openrouter_id_listed_only_in_other_casing_is_missing(
    smoke, monkeypatch, capsys
) -> None:
    """The shipped default was ``meta-llama/Llama-3.1-8B-Instruct``; the
    public list has only ``meta-llama/llama-3.1-8b-instruct``. Ids match
    exactly, so it is missing, and the report names the listed form."""
    template = {
        "api_settings": {"openrouter": {"model": "meta-llama/Llama-3.1-8B-Instruct"}},
        "providers": {"OpenRouter": ["openai/gpt-4.1"]},
    }
    monkeypatch.setattr(smoke, "shipped_template", lambda: template)
    _serve_listing(
        monkeypatch,
        smoke,
        [_Listing(["meta-llama/llama-3.1-8b-instruct", "openai/gpt-4.1"])],
    )

    status = smoke.main(["--providers", "openrouter"])

    out = capsys.readouterr().out
    assert status == 1
    assert (
        "MISSING shipped ids: openrouter/meta-llama/Llama-3.1-8B-Instruct "
        "(listed only as meta-llama/llama-3.1-8b-instruct)"
    ) in out


def test_the_openrouter_check_never_sends_a_key(smoke, monkeypatch, capsys) -> None:
    """The list is public, so a key would leave the machine for no reason
    (on 2026-12-03 it answered 200 with the repo's invalid key and with
    none, so a live run cannot show the header's absence; this test does).
    Nothing is sent even when ``OPENROUTER_API_KEY`` is set."""
    monkeypatch.setattr(smoke, "shipped_template", lambda: _OPENROUTER_TEMPLATE)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-smoke-secret")
    asked = _serve_listing(
        monkeypatch,
        smoke,
        [
            _Listing(
                [
                    "meta-llama/llama-3.1-8b-instruct",
                    "openai/gpt-4.1",
                    "mistralai/mistral-nemo",
                ]
            )
        ],
    )

    assert smoke.main(["--providers", "openrouter"]) == 0

    (request,) = asked
    headers = {name.lower(): value for name, value in request.header_items()}
    assert "authorization" not in headers
    assert not any("sk-or-test-smoke-secret" in value for value in headers.values())
    assert "sk-or-test-smoke-secret" not in request.full_url
    assert request.data is None
    assert "sk-or-test-smoke-secret" not in capsys.readouterr().out


@pytest.mark.parametrize(
    ("outage", "verdict"),
    [
        (TimeoutError("timed out"), "unreachable"),
        (urllib.error.URLError("no route"), "unreachable"),
        (_http_error(503, "overloaded"), "unavailable"),
        # Review round r1 (F4, tev-1): an answer that is not a usable list is
        # no answer about any id either.
        (_http_error(429, "rate limited"), "rejected"),
        (_RawListing(b'{"data": []}'), "unreadable"),
        (_RawListing(b"<html>captcha</html>"), "unreadable"),
        (_RawListing(b'{"models": []}'), "unreadable"),
        (_RawListing(http.client.IncompleteRead(b"")), "unreachable"),
    ],
    ids=(
        "timeout",
        "no-route",
        "503",
        "429",
        "empty-list",
        "html-body",
        "no-data-key",
        "cut-off-body",
    ),
)
def test_an_openrouter_list_with_no_usable_answer_fails_the_run_and_names_no_missing_id(
    smoke, monkeypatch, capsys, outage, verdict
) -> None:
    """Like a shipped default that never answers: the list is tried
    ``DEFAULT_ATTEMPTS`` times; if no try returns a usable list, the run
    fails, because the default went unchecked. A network failure, an error
    status or an unusable body is never a missing id, and the run never ends
    on the all-clear line (review round r1, N1)."""
    monkeypatch.setattr(smoke, "shipped_template", lambda: _OPENROUTER_TEMPLATE)
    asked = _serve_listing(monkeypatch, smoke, [outage])

    status = smoke.main(["--providers", "openrouter"])

    out = capsys.readouterr().out
    assert status == 1
    assert len(asked) == smoke.DEFAULT_ATTEMPTS == 3
    assert "MISSING" not in out
    assert (
        "No usable public model list on all 3 tries "
        f"(shipped default unchecked): openrouter ({verdict})"
    ) in out
    assert "No checked id is retired or missing." not in out


@_BODY_READ_FAILURES
def test_an_openrouter_error_answer_whose_body_cannot_be_read_is_no_usable_list(
    smoke, monkeypatch, capsys, failure
) -> None:
    """Review round r2 (N2): ``fetch_listed_ids`` read the error body inside
    its ``HTTPError`` handler, so a body that broke off (``IncompleteRead``,
    ``ConnectionResetError``) escaped as a traceback. It is the same "no
    usable list" as any other error answer, keeps its status verdict, and is
    never a missing id."""
    monkeypatch.setattr(smoke, "shipped_template", lambda: _OPENROUTER_TEMPLATE)
    asked = _serve_listing(
        monkeypatch, smoke, [_http_error_with_unreadable_body(503, failure)]
    )

    status = smoke.main(["--providers", "openrouter"])

    out = capsys.readouterr().out
    assert status == 1
    assert len(asked) == smoke.DEFAULT_ATTEMPTS == 3
    assert "MISSING" not in out
    assert (
        "No usable public model list on all 3 tries "
        "(shipped default unchecked): openrouter (unavailable)"
    ) in out
    assert "openrouter: no usable public model list on all 3 tries (unavailable HTTP 503)" in out


def test_a_bare_run_checks_openrouter_too(smoke, monkeypatch, capsys) -> None:
    """Review round r1 (tev-2): ``openrouter`` is in the default
    ``--providers``, so a bare run checks it even with no key set at all."""
    monkeypatch.setattr(smoke, "shipped_template", lambda: _OPENROUTER_TEMPLATE)
    for name in (
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "OPENROUTER_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    asked = _serve_listing(
        monkeypatch,
        smoke,
        [
            _Listing(
                [
                    "meta-llama/llama-3.1-8b-instruct",
                    "openai/gpt-4.1",
                    "mistralai/mistral-nemo",
                ]
            )
        ],
    )

    assert smoke.main([]) == 0
    assert [request.full_url for request in asked] == [
        "https://openrouter.ai/api/v1/models"
    ]
    assert "No checked id is retired or missing." in capsys.readouterr().out


def test_an_openrouter_list_that_answers_on_a_retry_is_checked(
    smoke, monkeypatch
) -> None:
    monkeypatch.setattr(smoke, "shipped_template", lambda: _OPENROUTER_TEMPLATE)
    asked = _serve_listing(
        monkeypatch,
        smoke,
        [
            TimeoutError("timed out"),
            _Listing(["meta-llama/llama-3.1-8b-instruct", "openai/gpt-4.1"]),
        ],
    )

    assert smoke.main(["--providers", "openrouter"]) == 1  # mistral-nemo missing
    assert len(asked) == 2


def test_a_public_list_retry_waits_longer_each_time(smoke, monkeypatch, pauses) -> None:
    """Code review item 5: three back-to-back GETs would likely all meet the
    same 429, so each retry waits first, longer each time, and the last try
    is not followed by a pause."""
    monkeypatch.setattr(smoke, "shipped_template", lambda: _OPENROUTER_TEMPLATE)
    events: list[object] = []

    def pause(seconds: float) -> None:
        events.append(("pause", seconds))
        pauses.append(seconds)

    monkeypatch.setattr(smoke, "_sleep", pause, raising=False)

    def urlopen(request, timeout):
        events.append("GET")
        raise _http_error(429, "rate limited")

    monkeypatch.setattr(smoke.urllib.request, "urlopen", urlopen)

    assert smoke.main(["--providers", "openrouter"]) == 1
    assert events == ["GET", ("pause", 2.0), "GET", ("pause", 5.0), "GET"]
    assert len(pauses) == smoke.DEFAULT_ATTEMPTS - 1
    assert all(
        0 < earlier < later
        for earlier, later in zip(pauses, pauses[1:], strict=False)
    )


def test_a_public_list_that_answers_at_once_or_on_a_retry_pauses_only_before_retries(
    smoke, monkeypatch, pauses
) -> None:
    monkeypatch.setattr(smoke, "shipped_template", lambda: _OPENROUTER_TEMPLATE)
    listing = _Listing(_CHAT_IDS)

    _serve_listing(monkeypatch, smoke, [listing])
    assert smoke.main(["--providers", "openrouter"]) == 0
    assert pauses == []

    _serve_listing(monkeypatch, smoke, [_http_error(503, "overloaded"), listing])
    assert smoke.main(["--providers", "openrouter"]) == 0
    assert pauses == [2.0]


def test_the_docstring_says_openrouter_needs_no_key(smoke) -> None:
    assert "OpenRouter: no key" in smoke.__doc__
