"""TASK-64963: Library audio and video through OpenAI or the user's own server.

Only ``requests.post`` is faked. The fake encodes the request as ``requests``
would, so the assertions read the form that goes on the wire.
"""

import pickle
import re
import wave
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
import requests

from tldw_chatbook.Library import transcription_readiness as readiness
from tldw_chatbook.Library.library_ingest_jobs import LibraryIngestJobRegistry
from tldw_chatbook.Library.library_ingest_state import _transcription_summary_line
from tldw_chatbook.Local_Ingestion import openai_transcription as openai
from tldw_chatbook.Local_Ingestion.ingest_parse_worker import run_parse_job
from tldw_chatbook.Local_Ingestion.stt_batch_routing import (
    BatchSTTRoutingError,
    resolve_batch_stt_route,
    whisper_model_or_base,
)

pytestmark = pytest.mark.bootstrap_profile

OPENAI = "https://api.openai.com/v1/audio/transcriptions"
CUSTOM = "http://whisper.lan:8000/v1/audio/transcriptions"
KEY = "sk-test-provider-key"
ENDING = (
    "whisper-1",
    "gpt-4o-transcribe",
    "gpt-4o-mini-transcribe",
    "gpt-4o-transcribe-diarize",
)


def _config(
    tmp_path,
    monkeypatch,
    *,
    endpoint=OPENAI,
    model="gpt-transcribe",
    key=KEY,
    enabled=True,
    extra="",
):
    from Tests.Backup_Recovery.config_test_support import select_config_source
    from tldw_chatbook import app_ingest_queue
    from tldw_chatbook.Local_Ingestion import (
        audio_processing,
        local_file_ingestion,
        transcription_service,
    )

    for name in ("OPENAI_API_KEY", "REMOTE_WHISPER_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    path = tmp_path / "config.toml"
    path.write_text(
        f'[api_settings.openai]\napi_key = "{key}"\n'
        '[transcription]\ndefault_provider = "remote-whisper"\n'
        f'default_model = "{model}"\n'
        "[transcription.remote_whisper]\n"
        f"enabled = {str(enabled).lower()}\n"
        f'api_endpoint = "{endpoint}"\nmodel = "{model}"\napi_key_env_var = ""\n'
        + extra,
        encoding="utf-8",
    )
    fresh = select_config_source(
        monkeypatch,
        path,
        vars(app_ingest_queue),
        vars(audio_processing),
        vars(local_file_ingestion),
        vars(transcription_service),
    )
    # Its reader is a default argument, bound to the config module before this one.
    monkeypatch.setattr(transcription_service, "ParakeetSourceService", SimpleNamespace)
    fresh.load_cli_config_and_ensure_existence(force_reload=True)
    fresh.load_settings(force_reload=True)
    return path


def _wav(path, seconds=1.0, rate=16000, pauses=()):
    import numpy as np

    samples = np.full(int(seconds * rate), 3000, dtype="<i2")
    for second in pauses:
        samples[second * rate : (second + 1) * rate] = 0
    with wave.open(str(path), "wb") as target:
        target.setparams((1, 2, rate, 0, "NONE", ""))
        target.writeframes(samples.tobytes())
    return path


def _server(monkeypatch, *answers):
    """Answer each upload in turn, the last answer again after that."""
    from tldw_chatbook.Local_Ingestion import transcription_service

    calls = []

    def post(url, *, files, data, headers, timeout):
        body = (
            requests.Request("POST", url, files=files, data=data, headers=headers)
            .prepare()
            .body
        )
        fields = {
            name.decode(): value.decode()
            for name, value in re.findall(
                rb'name="([^"]+)"\r\n\r\n(.*?)\r\n--', body, re.S
            )
        }
        calls.append(
            SimpleNamespace(
                url=url,
                fields=fields,
                headers=headers,
                size=len(files["file"][1].read() or body),
            )
        )
        status, answer = answers[min(len(calls), len(answers)) - 1]
        response = requests.Response()
        response.status_code = status
        response._content = (
            answer
            if isinstance(answer, bytes)
            else requests.compat.json.dumps(answer).encode()
        )
        return response

    monkeypatch.setattr(transcription_service.requests, "post", post)
    return calls


def _today(monkeypatch, year, month, day):
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(year, month, day, 12, tzinfo=timezone.utc)

    monkeypatch.setattr(openai, "datetime", Clock)


def _import(audio, audio_video=None):
    """Run one import as the queue does: options in the app, work in the pool."""
    from tldw_chatbook.app_ingest_queue import LibraryIngestQueueMixin

    registry = LibraryIngestJobRegistry()
    job = registry.submit(
        source_path=str(audio),
        detected_type="audio",
        chunk_enabled=False,
        perform_analysis=False,
        ingest_options={
            "audio_video": {"transcription_provider": "default", **(audio_video or {})}
        },
    )
    options = LibraryIngestQueueMixin._ingest_job_options(
        SimpleNamespace(media_db=None), job
    )
    assert KEY not in repr(options), "a log of the options would show the key"
    assert KEY not in repr(registry.get_job(job.job_id))
    return options, lambda: run_parse_job(
        str(audio), pickle.loads(pickle.dumps(options))
    )


def _line(options=None):
    return _transcription_summary_line(
        options or {},
        "base",
        gguf_configured=False,
        auto=readiness.configured_auto_transcription(),
    )


# -- the whole import ----------------------------------------------------------


def test_an_auto_import_goes_to_openai_with_the_fields_of_gpt_transcribe(
    tmp_path, monkeypatch
):
    _config(tmp_path, monkeypatch)
    calls = _server(
        monkeypatch, (200, {"text": "Bonjour.", "languages": [{"code": "fr"}]})
    )
    options, run = _import(_wav(tmp_path / "clip.wav"), {"language": "fr"})
    # The import process has no config password: it must not need the config's key.
    monkeypatch.setattr(openai, "remote_whisper_key", lambda remote: "")

    result = run()

    assert result["ok"], result
    assert result["payload"]["content"] == "Bonjour."
    assert [call.url for call in calls] == [OPENAI]
    assert calls[0].fields == {
        "model": "gpt-transcribe",
        "response_format": "json",
        "languages[]": "fr",
    }
    assert calls[0].headers == {"Authorization": f"Bearer {KEY}"}
    assert options["transcription_provider"] == "remote-whisper"


@pytest.mark.parametrize("language", ["en", "auto"])
def test_another_server_gets_the_request_it_always_got(tmp_path, monkeypatch, language):
    _config(
        tmp_path,
        monkeypatch,
        endpoint=CUSTOM,
        model="whisper-1",
        extra='response_format = "verbose_json"\n',
    )
    calls = _server(
        monkeypatch,
        (200, {"text": "hi", "segments": [{"start": 0.5, "end": 1.0, "text": "hi"}]}),
    )
    result = _import(_wav(tmp_path / "clip.wav"), {"language": language})[1]()

    assert result["ok"], result
    assert calls[0].url == CUSTOM
    assert calls[0].fields == {
        "model": "whisper-1",
        "response_format": "verbose_json",
        "language": language,
    }
    assert calls[0].headers == {}, "the OpenAI key belongs to OpenAI"


def test_a_key_is_not_sent_to_a_server_that_replaced_its_own(tmp_path, monkeypatch):
    """The setting can change between queueing and the start of the upload."""
    _config(tmp_path, monkeypatch)
    calls = _server(monkeypatch, (200, {"text": "hi"}))
    _, run = _import(_wav(tmp_path / "clip.wav"))
    _config(tmp_path, monkeypatch, endpoint=CUSTOM)

    run()

    assert calls[0].url == CUSTOM
    assert calls[0].headers == {}


def test_a_turned_off_server_leaves_auto_on_this_computer(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, enabled=False)
    options, _ = _import(_wav(tmp_path / "clip.wav"))
    assert options["transcription_provider"] == "faster-whisper"
    assert options["transcription_model"] == "base"
    assert "Faster Whisper · base (Auto)" in _line()


def test_a_failed_cloud_import_offers_both_retries(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch)
    _server(monkeypatch, (500, {"error": {"message": "The server\nhad an error"}}))
    result = _import(_wav(tmp_path / "clip.wav"))[1]()
    assert not result["ok"]
    assert result["error"] == "OpenAI answered 500: The server had an error"
    assert result["error_detail"]["actions"] == ["retry", "retry_faster_whisper"]


def test_a_refused_key_is_named_without_showing_it(tmp_path, monkeypatch):
    from loguru import logger

    logged = []
    sink = logger.add(logged.append, level="DEBUG")
    _config(tmp_path, monkeypatch)
    _server(
        monkeypatch, (401, {"error": {"message": f"Incorrect API key provided: {KEY}"}})
    )
    result = _import(_wav(tmp_path / "clip.wav"))[1]()
    logger.remove(sink)
    assert "Settings ▸ Providers & Models" in result["error"]
    assert KEY not in repr(result)
    assert logged and not any("Incorrect API key" in str(line) for line in logged)


@pytest.mark.parametrize("endpoint", [OPENAI, CUSTOM])
def test_a_key_with_a_line_ending_is_cleaned_not_quoted_in_an_error(
    tmp_path, monkeypatch, endpoint
):
    """``requests`` refuses such a header with an error that shows the key."""
    _config(
        tmp_path, monkeypatch, endpoint=endpoint, extra='api_key = "sk-own\\r\\n"\n'
    )
    calls = _server(monkeypatch, (200, {"text": "hi"}))
    assert _import(_wav(tmp_path / "clip.wav"))[1]()["ok"]
    assert calls[0].headers == {"Authorization": "Bearer sk-own"}


@pytest.mark.parametrize("own", ["<API_KEY_HERE>", " "])
def test_a_placeholder_key_is_no_key_for_openai(tmp_path, monkeypatch, own):
    _config(tmp_path, monkeypatch, extra=f'api_key = "{own}"\n')
    assert readiness.remote_whisper_job()[1][1].get_secret_value() == KEY
    _config(tmp_path, monkeypatch, key="", extra=f'api_key = "{own}"\n')
    with pytest.raises(readiness.TranscriptionReadinessError, match="no OpenAI key"):
        readiness.check_remote_whisper()


# -- routing -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("options", "why"),
    [
        ({"translate_to_english": True}, "translation runs on this computer"),
        ({"vad_filter": True}, "OpenAI has no VAD filter"),
        ({"diarization": True}, "OpenAI gives no times to tell speakers apart"),
    ],
)
def test_work_a_server_cannot_do_stays_here_and_says_why(
    tmp_path, monkeypatch, options, why
):
    _config(tmp_path, monkeypatch)
    frozen, _ = _import(_wav(tmp_path / "clip.wav"), options)
    assert frozen["transcription_provider"] == "faster-whisper"
    assert frozen["transcription_model"] == "base"
    assert _line(options) == f"Transcription: Faster Whisper · base (Auto; {why})"


def test_a_server_refuses_translation_when_named_directly():
    with pytest.raises(BatchSTTRoutingError, match="faster-whisper"):
        resolve_batch_stt_route(
            provider="remote-whisper", language="de", target_language="en"
        )


@pytest.mark.parametrize("model", [*ENDING, "gpt-transcribe"])
def test_faster_whisper_never_gets_an_openai_model(monkeypatch, tmp_path, model):
    assert whisper_model_or_base(model) == "base"
    _config(tmp_path, monkeypatch, model=model)
    retry = readiness.faster_whisper_retry_options(
        {"transcription_provider": "remote-whisper"}
    )
    assert retry["model"] == "base"


def test_a_job_that_failed_with_an_openai_model_can_be_retried(tmp_path, monkeypatch):
    """Before TASK-64963 the form saved ``whisper-1`` for faster-whisper."""
    _config(tmp_path, monkeypatch)
    old = {"transcription_provider": "faster-whisper", "model": "whisper-1"}
    options, _ = _import(_wav(tmp_path / "clip.wav"), old)
    assert options["transcription_model"] == "base"


def test_a_hand_written_form_value_is_still_refused():
    from tldw_chatbook.Library.ingest_capabilities import get_capabilities
    from tldw_chatbook.Library.library_ingest_state import validate_ingest_option_value

    field = next(
        field
        for field in get_capabilities("audio_video").fields
        if field.name == "transcription_provider"
    )
    assert validate_ingest_option_value(field, "remote-whisper")


@pytest.mark.parametrize("model", ["whisper-large", "org/whisper-1000h", "large-v3"])
def test_other_whisper_names_are_kept(model):
    assert whisper_model_or_base(model) == model


# -- before anything is queued -------------------------------------------------


def test_the_line_beside_start_says_where_the_audio_goes(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch)
    assert _line() == (
        "Transcription: OpenAI · gpt-transcribe (Auto; the audio is sent to OpenAI)"
    )
    _config(tmp_path, monkeypatch, endpoint=CUSTOM, model="whisper-1")
    assert _line() == (
        "Transcription: Whisper server at whisper.lan · whisper-1 "
        "(Auto; the audio is sent there)"
    )


def test_start_explains_a_missing_openai_key(tmp_path, monkeypatch):
    frozen = {"transcription_provider": "remote-whisper"}
    _config(tmp_path, monkeypatch, key="")
    with pytest.raises(readiness.TranscriptionReadinessError, match="no OpenAI key"):
        readiness.check_transcription_readiness(frozen)
    _config(tmp_path, monkeypatch, key="", endpoint=CUSTOM)
    readiness.check_transcription_readiness(frozen)
    _config(tmp_path, monkeypatch, enabled=False)
    with pytest.raises(readiness.TranscriptionReadinessError, match="turned off"):
        readiness.check_transcription_readiness(frozen)


def test_a_server_import_needs_no_local_engine():
    from tldw_chatbook.Library.ingest_capabilities import selected_stt_warnings

    local = [{"feature": "faster_whisper"}, {"feature": "parakeet_mlx"}]
    ffmpeg = {"feature": "ffmpeg"}
    assert selected_stt_warnings([*local, ffmpeg], "remote-whisper") == [ffmpeg]


# -- models that OpenAI ends ---------------------------------------------------


@pytest.mark.parametrize("model", ENDING)
def test_an_ending_model_is_announced_and_still_sent(tmp_path, monkeypatch, model):
    path = _config(tmp_path, monkeypatch, model=model)
    before = path.read_bytes()
    _today(monkeypatch, 2027, 2, 25)
    calls = _server(monkeypatch, (400, {"error": {"message": "Bad audio"}}))

    line = _line()
    result = _import(_wav(tmp_path / "clip.wav"))[1]()

    assert f"OpenAI will end {model} on 26 February 2027" in line
    assert "use gpt-transcribe instead" in line
    assert calls[0].fields["model"] == model
    assert result["error"] == "OpenAI answered 400: Bad audio"
    assert path.read_bytes() == before


def test_after_the_date_a_refusal_starts_with_the_reason(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, model="whisper-1")
    _today(monkeypatch, 2027, 2, 26)
    calls = _server(monkeypatch, (404, {"error": {"message": "No such model"}}))
    result = _import(_wav(tmp_path / "clip.wav"))[1]()
    assert calls[0].fields["model"] == "whisper-1"
    assert result["error"].startswith(
        "OpenAI ended whisper-1 on 26 February 2027: use gpt-transcribe instead. "
        "Choose Cloud in Full setup, or change model under [transcription.remote_whisper]"
    )
    assert "No such model" in result["error"]


def test_a_full_quota_after_the_date_is_not_blamed_on_the_model(monkeypatch):
    _today(monkeypatch, 2027, 3, 1)
    message = openai.refusal_message(
        429, '{"error": {"message": "Quota"}}', "whisper-1"
    )
    assert message == "OpenAI answered 429: Quota"


@pytest.mark.parametrize("model", ["whisper-1", "gpt-transcribe"])
def test_another_servers_models_have_no_end_date(tmp_path, monkeypatch, model):
    _today(monkeypatch, 2027, 3, 1)
    _config(tmp_path, monkeypatch, endpoint=CUSTOM, model=model)
    _server(monkeypatch, (404, b"no such route"))
    assert "OpenAI" not in _line()
    result = _import(_wav(tmp_path / "clip.wav"))[1]()
    assert result["error"] == (
        "Remote whisper transcription failed: Remote whisper API returned 404: "
        "no such route"
    )


# -- request fields ------------------------------------------------------------


def test_fields_openai_refuses_are_changed_only_for_the_model_that_refuses_them():
    common = {"response_format": "srt", "prompt": "p", "temperature": "0.2"}
    assert openai.request_fields(
        {"model": "gpt-transcribe", "language": "auto", **common}
    ) == {"model": "gpt-transcribe", **common, "response_format": "json"}
    assert openai.request_fields(
        {"model": "whisper-1", "language": "de", **common}
    ) == {
        "model": "whisper-1",
        "language": "de",
        **common,
    }
    subtitles = {"model": "whisper-1", "response_format": "srt"}
    assert (
        openai.request_fields(subtitles, part=True)["response_format"] == "verbose_json"
    )
    own = {"model": "gpt-transcribe", "language": "de", "languages[]": ["de", "fr"]}
    assert openai.request_fields(own)["languages[]"] == ["de", "fr"]
    assert "language" not in openai.request_fields(own)


# -- recordings over the upload limit ------------------------------------------


def test_a_long_recording_is_sent_in_parts_and_joined(tmp_path, monkeypatch):
    import shutil

    from tldw_chatbook.Local_Ingestion import transcription_service

    _config(tmp_path, monkeypatch)
    monkeypatch.setattr(openai, "PART_SECONDS", 60)
    monkeypatch.setattr(openai, "MAX_UPLOAD_BYTES", 90 * 32000)
    monkeypatch.setattr(
        transcription_service._LegacyTranscriptionBackend,
        "_convert_to_wav",
        lambda self, source, target: shutil.copy(source, target) and None,
    )
    calls = _server(
        monkeypatch,
        (200, {"text": "One.", "languages": []}),
        (200, {"text": "Two.", "languages": [{"code": "en"}]}),
        (200, {"text": "Three.", "languages": []}),
    )
    seen = []
    backend = transcription_service._LegacyTranscriptionBackend()
    result = backend.transcribe(
        str(_wav(tmp_path / "long.wav", 185, pauses=(55, 112))),
        provider="remote-whisper",
        model="gpt-transcribe",
        language="en",
        batch_route_resolved=True,
        progress_callback=lambda percent, message, data=None: seen.append(percent),
    )

    assert result["text"] == "One. Two. Three."
    assert result["language"] == "en"
    assert len(calls) == 3
    times = [(part["start"], part["end"]) for part in result["segments"]]
    assert times[0][0] == 0
    assert times[-1][1] == pytest.approx(185)
    assert [end for _, end in times[:-1]] == [start for start, _ in times[1:]]
    assert seen == sorted(seen) and seen[-1] == 100


def test_another_server_gets_a_long_recording_whole(tmp_path, monkeypatch):
    from tldw_chatbook.Local_Ingestion import transcription_service

    _config(tmp_path, monkeypatch, endpoint=CUSTOM, model="whisper-1")
    monkeypatch.setattr(openai, "MAX_UPLOAD_BYTES", 1000)
    calls = _server(monkeypatch, (200, {"text": "all"}))
    transcription_service._LegacyTranscriptionBackend()._transcribe_with_remote_whisper(
        str(_wav(tmp_path / "long.wav", 2)), "whisper-1", "en"
    )
    assert len(calls) == 1


def test_parts_lose_nothing_and_end_in_the_pause(tmp_path):
    import numpy as np

    rate, seconds = 8000, 1300
    samples = np.full(seconds * rate, 5000, dtype="<i2")
    samples[590 * rate : 592 * rate] = 0  # a pause ten seconds before the limit
    source = tmp_path / "speech.wav"
    with wave.open(str(source), "wb") as target:
        target.setparams((1, 2, rate, 0, "NONE", ""))
        target.writeframes(samples.tobytes())

    joined, starts = b"", []
    for start, length, part in openai.split_wav(str(source), str(tmp_path)):
        with wave.open(part, "rb") as opened:
            joined += opened.readframes(opened.getnframes())
            assert opened.getnframes() == round(length * rate)
        starts.append(start)

    assert joined == samples.tobytes()
    assert 590 <= starts[1] <= 592
    # The rest after the second cut is never a sliver.
    assert seconds - starts[-1] > openai._CUT_SEARCH_SECONDS


def test_a_part_always_fits_under_the_limit():
    longest = openai.PART_SECONDS + openai._CUT_SEARCH_SECONDS
    assert longest * 16000 * 2 + 44 < openai.MAX_UPLOAD_BYTES < 25_000_000


def test_cancelling_between_parts_stops_the_uploads(tmp_path):
    import shutil

    sent = []

    def stop(percent, message, data=None):
        if sent:
            raise RuntimeError("cancelled by user")

    source = _wav(tmp_path / "long.wav", 1300, rate=100)
    with pytest.raises(RuntimeError, match="cancelled"):
        openai.transcribe_in_parts(
            str(source),
            convert=shutil.copy,
            transcribe=lambda part: sent.append(part) or {"text": "x", "segments": []},
            progress_callback=stop,
        )
    assert len(sent) == 1
