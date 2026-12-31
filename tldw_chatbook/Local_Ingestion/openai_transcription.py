"""What OpenAI's own transcription endpoint needs, and other servers must not get.

``[transcription.remote_whisper]`` can name OpenAI or any server with the same
API. Everything here applies only when the endpoint is OpenAI's over https.
Facts are from https://developers.openai.com/api/docs, read on 2026-12-29.
"""

from __future__ import annotations

import json
import os
import tempfile
import wave
from collections.abc import Callable, Iterator, Mapping
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_MODEL = "gpt-transcribe"
DEFAULT_ENDPOINT = "http://localhost:8000/v1/audio/transcriptions"
#: OpenAI takes 25 MB per file; the margin covers the request's own fields.
MAX_UPLOAD_BYTES = 24_000_000
#: Ten minutes of 16 kHz mono 16-bit WAV is 19.2 MB.
PART_SECONDS = 600
#: A part may end this much earlier, at the quietest moment, not inside a word.
_CUT_SEARCH_SECONDS = 20

CHANGE_MODEL_ADVICE = (
    "Choose Cloud in Full setup, or change model under [transcription.remote_whisper] in "
    "config.toml."
)

_FEBRUARY_END = date(2027, 2, 26)
_ENDING_MODELS: Mapping[str, date] = {
    "whisper-1": _FEBRUARY_END,
    "gpt-4o-transcribe": _FEBRUARY_END,
    "gpt-4o-transcribe-diarize": _FEBRUARY_END,
    "gpt-4o-mini-transcribe": _FEBRUARY_END,
    "gpt-4o-mini-transcribe-2025-12-15": _FEBRUARY_END,
    "gpt-4o-mini-transcribe-2025-03-20": date(2027, 1, 20),
}


def model_end_notice(model: object, *, ended_only: bool = False) -> str:
    """Say when OpenAI ends a transcription model and what to use instead.

    Args:
        model: The saved model name.
        ended_only: Return nothing before the end date.

    Returns:
        One sentence, or "" for a model without an end date.
    """
    name = str(model or "").strip()
    end = _ENDING_MODELS.get(name)
    if end is None:
        return ""
    ended = datetime.now(timezone.utc).date() >= end
    if ended_only and not ended:
        return ""
    verb = "ended" if ended else "will end"
    return (
        f"OpenAI {verb} {name} on {end.day} {end:%B %Y}: use {DEFAULT_MODEL} instead."
    )


def remote_whisper_key(remote: Mapping[str, Any]) -> str:
    """Return the key for a ``[transcription.remote_whisper]`` table's own server.

    Args:
        remote: The table.

    Returns:
        The table's ``api_key``, else the variable it names, else the OpenAI
        provider's key when the endpoint is OpenAI's; "" when none resolves.
    """
    from ..Chat.console_provider_endpoints import is_openai_https_url
    from ..config import resolve_provider_api_key, without_ciphertext

    endpoint = remote.get("api_endpoint", DEFAULT_ENDPOINT)

    def usable(value: object) -> str:
        # A line ending in a header is refused with an error that quotes the key.
        key = str(value or "").strip()
        if is_openai_https_url(endpoint):
            return resolve_provider_api_key(key) or ""  # Not a placeholder.
        return key

    # TASK-34100.4 AC #10: a key still `enc:` reads as absent, so the env var
    # below is used and ciphertext is never sent as the bearer.
    key = usable(without_ciphertext(remote.get("api_key", ""), ""))
    env_var = remote.get("api_key_env_var", "REMOTE_WHISPER_API_KEY")
    if env_var and not key:
        key = usable(os.environ.get(env_var, ""))
    # TASK-34100.13: setup's Cloud choice points the table at OpenAI without
    # copying the key; reuse the OpenAI provider's key.
    return key or openai_key_for_endpoint(endpoint)


def openai_key_for_endpoint(api_endpoint: str) -> str:
    """The OpenAI provider's key, for a remote-whisper endpoint at https://api.openai.com.

    TASK-34100.13: setup's cloud dictation choice reuses the key the user
    already gave the OpenAI provider instead of storing a second copy under
    ``[transcription.remote_whisper]``. The key is the one Console's own
    readiness resolves (``provider_readiness.resolve_provider_credential``
    over the loaded ``[api_settings.openai]``, which carries a legacy ``[API]
    openai_api_key`` already), so a ``credential_source`` or a named
    ``api_key_env_var`` decides here too (review R2). Any other endpoint gets
    nothing, and neither does plain http (review F6); nor does any endpoint
    when the OpenAI provider itself points at another host (its
    ``api_base_url`` or an alias; pre-merge review 2026-11-12), because its key
    was then issued for that host. A key is never sent to a host it was not
    issued for, or in clear text.

    Args:
        api_endpoint: The configured remote-whisper URL.

    Returns:
        The key, or "" when the endpoint is not OpenAI's over https, the
        OpenAI provider's own endpoint is not OpenAI's, or no key resolves.
    """
    from ..Chat.console_provider_endpoints import (
        is_openai_https_url,
        openai_settings_send_to_openai,
    )
    from ..Chat.provider_readiness import resolve_provider_credential
    from ..config import ProviderSettingsError, load_settings, provider_settings_for_key

    if not is_openai_https_url(api_endpoint):
        return ""
    try:
        table = provider_settings_for_key(load_settings().get("api_settings"), "openai")
    except ProviderSettingsError:
        return ""
    if not openai_settings_send_to_openai(table):
        return ""
    return resolve_provider_credential("openai", table, environ=os.environ)[0] or ""


def request_fields(data: Mapping[str, Any], *, part: bool = False) -> dict[str, Any]:
    """Turn the common form fields into the ones OpenAI accepts for the model.

    Args:
        data: The fields as any Whisper-compatible server gets them.
        part: Whether the file is one part of a longer recording. Its subtitles
            would count from zero again, so times are asked for as data.

    Returns:
        A copy without the language ``auto``, which OpenAI refuses. For
        ``gpt-transcribe`` the hint is ``languages[]``, never ``language``, and
        the answer is always ``json``: the model has no other format.
    """
    fields = dict(data)
    if str(fields.get("language") or "auto").strip().lower() == "auto":
        fields.pop("language", None)
    if part and fields.get("response_format") in {"srt", "vtt"}:
        fields["response_format"] = (
            "json"
            if str(fields.get("model") or "").startswith("gpt-4o-")
            else "verbose_json"
        )
    if str(fields.get("model") or "").startswith(DEFAULT_MODEL):
        fields["response_format"] = "json"
        language = fields.pop("language", None)
        if language and "languages" not in fields:
            fields.setdefault("languages[]", language)
    return fields


def detected_language(answer: Mapping[str, Any]) -> str | None:
    """Return the first language of a ``gpt-transcribe`` answer, if it names one."""
    languages = answer.get("languages")
    first = languages[0] if isinstance(languages, list) and languages else None
    code = first.get("code") if isinstance(first, Mapping) else first
    return code if isinstance(code, str) and code else None


def refusal_message(status: int, body: str, model: str) -> str:
    """Explain a request that OpenAI refused.

    Args:
        status: The HTTP status.
        body: The answer's text, normally OpenAI's JSON error.
        model: The model the request named.

    Returns:
        One line. It starts with the model's end date when that has passed
        and the status can mean a model that no longer exists.
    """
    if status == 401:
        return (
            "OpenAI refused the API key (401). Check it in Settings ▸ Providers & "
            "Models, or under [transcription.remote_whisper] in config.toml."
        )
    try:
        detail = json.loads(body)["error"]["message"]
    except (ValueError, KeyError, TypeError):
        detail = body
    text = " ".join(str(detail).split())
    if len(text) > 400:
        text = text[:399] + "…"
    answer = f"OpenAI answered {status}: {text}"
    if status not in {400, 403, 404, 410}:
        return answer
    notice = model_end_notice(model, ended_only=True)
    return f"{notice} {CHANGE_MODEL_ADVICE} ({answer})" if notice else answer


def split_wav(path: str, folder: str) -> Iterator[tuple[float, float, str]]:
    """Cut a 16-bit mono WAV into parts that end at a quiet moment.

    Args:
        path: The WAV file.
        folder: Where the parts are written.

    Yields:
        The part's start and length in seconds, and its path.
    """
    import numpy as np

    with wave.open(path, "rb") as source:
        rate, total = source.getframerate(), source.getnframes()
        start = number = 0
        while start < total:
            count = total - start
            # A little longer rather than a last part of a second or two, which
            # leaves nothing to recognise.
            if count > (PART_SECONDS + _CUT_SEARCH_SECONDS) * rate:
                count = PART_SECONDS * rate
                window = max(rate // 4, 1)
                source.setpos(start + count - _CUT_SEARCH_SECONDS * rate)
                tail = np.frombuffer(
                    source.readframes(_CUT_SEARCH_SECONDS * rate), dtype="<i2"
                ).astype(np.float32)
                tail = tail[: len(tail) // window * window].reshape(-1, window)
                quietest = int(np.abs(tail).mean(axis=1).argmin())
                count -= _CUT_SEARCH_SECONDS * rate - quietest * window - window // 2
            source.setpos(start)
            number += 1
            part = os.path.join(folder, f"part-{number}.wav")
            with wave.open(part, "wb") as target:
                target.setparams(source.getparams())
                target.writeframes(source.readframes(count))
            yield start / rate, count / rate, part
            start += count


def transcribe_in_parts(
    audio_path: str,
    *,
    convert: Callable[[str, str], None],
    transcribe: Callable[[str], dict[str, Any]],
    progress_callback: Callable[[float, str, dict | None], None] | None = None,
) -> dict[str, Any]:
    """Transcribe a recording that is over OpenAI's upload limit.

    Args:
        audio_path: The recording.
        convert: Writes its first argument as 16 kHz mono 16-bit WAV to its second.
        transcribe: Transcribes one part.
        progress_callback: Told about each part; raising in it stops the work.

    Returns:
        The last part's result, with the text and segments of all parts and
        times counted from the start of the recording.
    """
    texts: list[str] = []
    segments: list[dict[str, Any]] = []
    result: dict[str, Any] = {}
    languages: list[str] = []
    with tempfile.TemporaryDirectory(prefix="tldw-openai-") as folder:
        mono = ""
        try:
            with wave.open(audio_path, "rb") as probe:
                if (
                    probe.getnchannels() == 1
                    and probe.getsampwidth() == 2
                    and probe.getframerate() == 16000
                    and probe.getcomptype() == "NONE"
                ):
                    mono = audio_path
        except (wave.Error, OSError, EOFError):
            mono = ""
        if not mono:
            mono = str(Path(folder) / "recording.wav")
            convert(audio_path, mono)
        with wave.open(mono, "rb") as source:
            length = source.getnframes() / source.getframerate()
        for number, (start, seconds, part) in enumerate(split_wav(mono, folder), 1):
            if progress_callback:
                progress_callback(
                    100 * start / length,
                    f"Sending part {number} to OpenAI, from minute {int(start // 60)} "
                    f"of {int(length // 60)}",
                    {"stage": "uploading", "provider": "remote-whisper"},
                )
            result = transcribe(part)
            os.unlink(part)
            if result.get("language") not in (None, "", "unknown"):
                languages.append(result["language"])
            if result["text"].strip():
                texts.append(result["text"].strip())
            for segment in result["segments"]:
                begin, end = segment["start"] + start, segment["end"] + start
                if (
                    not segment["start"]
                    and not segment["end"]
                    and len(result["segments"]) == 1
                ):  # Untimed text: the whole part.
                    begin, end = start, start + seconds
                segments.append(
                    {
                        **segment,
                        "start": begin,
                        "end": end,
                        "Time_Start": begin,
                        "Time_End": end,
                    }
                )
    if progress_callback:
        progress_callback(
            100, f"Transcription complete: {len(segments)} segments", None
        )
    return {
        **result,
        "text": " ".join(texts),
        "segments": segments,
        "language": languages[0] if languages else result.get("language", "unknown"),
    }
