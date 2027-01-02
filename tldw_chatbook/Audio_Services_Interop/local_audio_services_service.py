"""Local Chatbook-owned audio adapter."""

from __future__ import annotations

import asyncio
import base64
import inspect
import json
import os
import threading
import time
from collections.abc import Callable
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import portalocker

from tldw_chatbook.Backup_Recovery.storage_admission import acquire_storage

_history_lock = threading.RLock()
_history_closed = False
_history_calls: set[tuple] = set()


def _maintenance_close_admission() -> None:
    """Stop new history mutations while accepted generations finish normally."""
    global _history_closed
    with _history_lock:
        _history_closed = True


async def _maintenance_drain(deadline: float) -> bool:
    """Wait for actual generation/publication scopes without cancelling them."""
    while True:
        with _history_lock:
            if not _history_calls:
                return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        await asyncio.sleep(min(0.01, remaining))


def _maintenance_resume() -> None:
    """Reopen history mutations after storage admission has resumed."""
    global _history_closed
    with _history_lock:
        _history_closed = False


class LocalAudioHistoryUnreadable(RuntimeError):
    """The history file exists but could not be read, so nothing is known missing."""


def _without_audio(raw: str) -> str:
    """Drop the stored audio before parsing. It is most of the file.

    Base64 has no quotes, and a quote inside any other JSON string is escaped,
    so the key can only match the real field.
    """
    key = '"content_base64": "'
    kept = []
    position = 0
    while (start := raw.find(key, position)) != -1:
        start += len(key)
        end = raw.find('"', start)
        if end == -1:
            break
        kept.append(raw[position:start])
        position = end
    return "".join((*kept, raw[position:]))


class LocalAudioServicesService:
    """Expose local audio availability and immediate TTS generation."""

    def __init__(
        self,
        *,
        tts_provider_loader: Callable[[], dict[str, Any]] | None = None,
        stt_provider_loader: Callable[[], dict[str, Any]] | None = None,
        voice_catalog_loader: Callable[[], dict[str, Any]] | None = None,
        tts_audio_generator: Callable[..., Any] | None = None,
        history_store_path: str | Path | None = None,
        policy_enforcer: Any | None = None,
    ) -> None:
        self.tts_provider_loader = tts_provider_loader or (lambda: {})
        self.stt_provider_loader = stt_provider_loader or (lambda: {})
        self.voice_catalog_loader = voice_catalog_loader or (lambda: {})
        self.tts_audio_generator = tts_audio_generator
        self.history_store_path = (
            Path(history_store_path).expanduser() if history_store_path else None
        )
        self.policy_enforcer = policy_enforcer
        self._history_records: list[dict[str, Any]] = []

    @contextmanager
    def _history_write(self):
        """Retain this caller's source lease through generation and publication."""
        try:
            task = asyncio.current_task()
        except RuntimeError:
            task = None
        selected = (
            self.history_store_path.expanduser().absolute()
            if self.history_store_path is not None
            else None
        )
        call = (self, threading.get_ident(), task, selected)
        with _history_lock:
            nested = call in _history_calls
            if not nested:
                if _history_closed:
                    raise RuntimeError("audio_history_paused_for_maintenance")
                lease = acquire_storage(selected)
                _history_calls.add(call)
        if nested:
            # Only synchronous persistence on this same owner/thread/task/path
            # reuses the accepted generation's admission during a pause.
            yield
            return
        try:
            yield
        finally:
            lease.close()
            with _history_lock:
                _history_calls.remove(call)

    def _maintenance_close_admission(self) -> None:
        _maintenance_close_admission()

    async def _maintenance_drain(self, deadline: float) -> bool:
        return await _maintenance_drain(deadline)

    def _maintenance_resume(self) -> None:
        _maintenance_resume()

    def _enforce(self, action_id: str) -> None:
        if self.policy_enforcer is None:
            return
        require_allowed = getattr(self.policy_enforcer, "require_allowed", None)
        if callable(require_allowed):
            require_allowed(action_id=action_id)

    @staticmethod
    def _safe_mapping(loader: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        try:
            payload = loader()
        except Exception:
            return {}
        return dict(payload or {}) if isinstance(payload, dict) else {}

    @staticmethod
    async def _maybe_await(value: Any) -> Any:
        if inspect.isawaitable(value):
            return await value
        return value

    @staticmethod
    def _dump_request(request_data: Any) -> dict[str, Any]:
        if hasattr(request_data, "model_dump"):
            return request_data.model_dump(mode="python", exclude_none=True)
        if hasattr(request_data, "dict"):
            return request_data.dict(exclude_none=True)
        if isinstance(request_data, dict):
            return dict(request_data)
        raise TypeError("local_tts_request_must_be_mapping")

    def _read_history(self, *, audio: bool = True) -> list[dict[str, Any]]:
        if self.history_store_path is None:
            with _history_lock:
                return [dict(item) for item in self._history_records]
        try:
            raw = self.history_store_path.read_text(encoding="utf-8")
            payload = json.loads(raw if audio else _without_audio(raw))
            records = payload.get("items") if isinstance(payload, dict) else payload
            if not isinstance(records, list):
                raise ValueError("invalid_local_audio_history")
            return [item for item in records if isinstance(item, dict)]
        except FileNotFoundError:
            return []

    async def _load_history(self, *, audio: bool) -> list[dict[str, Any]]:
        """Read the history off the event loop for a caller that will not change it."""
        try:
            return await asyncio.to_thread(self._read_history, audio=audio)
        except (OSError, ValueError) as exc:
            raise LocalAudioHistoryUnreadable(
                "The Local speech history could not be read"
            ) from exc

    @asynccontextmanager
    async def _edit_history(self):
        """Lock the current file generation only while applying and publishing an edit."""
        path = self.history_store_path
        if path is None:
            with _history_lock:
                yield self._history_records
            return

        path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = path.with_name(path.name + ".lock")
        flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
        with os.fdopen(os.open(lock_path, flags, 0o600), "r+b") as handle:
            deadline = time.monotonic() + 10.0
            while True:
                try:
                    portalocker.lock(handle, portalocker.LOCK_EX | portalocker.LOCK_NB)
                    break
                except portalocker.exceptions.AlreadyLocked:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("local_audio_history_lock_timeout")
                    await asyncio.sleep(0.01)
            try:
                records = self._read_history()
                yield records
                self._persist_history(records)
            finally:
                portalocker.unlock(handle)

    def _persist_history(self, records: list[dict[str, Any]]) -> None:
        with self._history_write():
            if self.history_store_path is None:
                return
            from tldw_chatbook.Utils.atomic_file_ops import atomic_write_text

            atomic_write_text(
                self.history_store_path,
                json.dumps({"items": records}, indent=2, sort_keys=True),
                private=True,
                privacy_safe_log=True,
            )
            self._history_records = records

    @staticmethod
    def _normalize_response_format(value: Any) -> str:
        response_format = str(value or "mp3").strip().lower()
        valid_formats = {"mp3", "opus", "aac", "flac", "wav", "pcm"}
        if response_format not in valid_formats:
            raise ValueError(f"local_tts_response_format_unsupported:{response_format}")
        return response_format

    @staticmethod
    def _history_summary(record: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": record["id"],
            "created_at": record["created_at"],
            "provider": record["provider"],
            "model": record["model"],
            "voice": record["voice"],
            "response_format": record["response_format"],
            "filename": record["filename"],
            "content_type": record["content_type"],
            "size_bytes": record["size_bytes"],
            "input_characters": record["input_characters"],
            "text_preview": record["text_preview"],
            "favorite": bool(record.get("favorite", False)),
            "has_text": bool(record.get("text")),
        }

    @staticmethod
    def _find_history_record(
        records: list[dict[str, Any]], history_id: int
    ) -> dict[str, Any]:
        for record in records:
            if int(record.get("id", 0) or 0) == int(history_id) and not record.get(
                "deleted"
            ):
                return record
        raise ValueError(f"local_tts_history_not_found:{history_id}")

    async def _exact_local_speech(
        self, *, provider, text, model, voice, response_format, speed,
    ) -> bytes:
        from tldw_chatbook.TTS import get_tts_service
        from tldw_chatbook.TTS.adapter_types import TTSRequest

        if provider != "audio_cpp":
            raise ValueError("Choose the on-device audio.cpp speech runtime")
        service = await get_tts_service()
        request = TTSRequest(provider, model, text, voice, response_format, speed)
        response, selection = await service.synthesize_exact(request)
        try:
            if selection.voice_id != voice or (response.provider_id, response.model_id, response.audio_format) != (
                provider, model, response_format,
            ):
                raise ValueError("Local speech returned a different provider, model, voice, or format")
            chunks = [bytes(chunk) async for chunk in response.byte_stream]
            audio = b"".join(chunks)
            if not audio:
                raise ValueError("The speech runtime returned no audio")
            return audio
        finally:
            await response.aclose()
    def get_tts_health(self) -> dict[str, Any]:
        self._enforce("audio.health.observe.local")
        providers = self._safe_mapping(self.tts_provider_loader)
        return {
            "status": "available",
            "service": "local_tts",
            "providers": providers,
            "provider_count": len(providers),
        }

    def get_stt_health(
        self, *, model: str | None = None, warm: bool = False
    ) -> dict[str, Any]:
        del warm
        self._enforce("audio.health.observe.local")
        providers = self._safe_mapping(self.stt_provider_loader)
        return {
            "status": "available",
            "service": "local_stt",
            "model": model,
            "providers": providers,
            "provider_count": len(providers),
        }

    def list_tts_providers(self) -> dict[str, Any]:
        self._enforce("audio.providers.list.local")
        providers = self._safe_mapping(self.tts_provider_loader)
        voices = self._safe_mapping(self.voice_catalog_loader)
        return {
            "providers": providers,
            "voices": voices,
            "timestamp": None,
        }

    def list_tts_voices(self, *, provider: str | None = None) -> dict[str, Any]:
        self._enforce("audio.voices.list.local")
        voices = self._safe_mapping(self.voice_catalog_loader)
        if provider is None:
            return voices
        return {provider: voices.get(provider, [])}

    async def preview_audio_speech(self, request_data: Any) -> dict[str, Any]:
        """Synthesize an exact speech sample without creating a history entry."""
        self._enforce("audio.speech.launch.local")
        from tldw_chatbook.TTS.local_speech import speech_content_type

        payload = self._dump_request(request_data)
        text = str(payload.get("input") or "").strip()
        if not text:
            raise ValueError("local_tts_input_required")
        model = str(payload.get("model") or "kokoro").strip() or "kokoro"
        voice = str(payload.get("voice") or "af_heart").strip() or "af_heart"
        response_format = self._normalize_response_format(
            payload.get("download_format") or payload.get("response_format")
        )
        speed = float(payload.get("speed", 1.0) or 1.0)
        audio = await self._exact_local_speech(
            provider=payload.get("backend"),
            text=text,
            model=model,
            voice=voice,
            response_format=response_format,
            speed=speed,
        )
        return {"content": audio, "content_type": speech_content_type(response_format)}

    async def create_audio_speech(self, request_data: Any) -> dict[str, Any]:
        with self._history_write():
            self._enforce("audio.speech.launch.local")
            payload = self._dump_request(request_data)
            text = str(payload.get("input") or "").strip()
            if not text:
                raise ValueError("local_tts_input_required")

            model = str(payload.get("model") or "kokoro").strip() or "kokoro"
            voice = str(payload.get("voice") or "af_heart").strip() or "af_heart"
            response_format = self._normalize_response_format(
                payload.get("download_format") or payload.get("response_format")
            )
            stream = bool(payload.get("stream", True))
            speed = float(payload.get("speed", 1.0) or 1.0)

            from tldw_chatbook.TTS.local_speech import (
                generate_local_speech,
                speech_content_type,
                speech_provider_for_model,
            )

            provider = payload.get("backend")
            if provider is not None:
                audio = await self._exact_local_speech(
                    provider=provider, text=text, model=model, voice=voice,
                    response_format=response_format, speed=speed,
                )
            else:
                generator = self.tts_audio_generator or generate_local_speech
                audio = await self._maybe_await(
                    generator(
                        text=text,
                        model=model,
                        voice=voice,
                        response_format=response_format,
                        stream=stream,
                        speed=speed,
                    )
                )
            if not isinstance(audio, bytes | bytearray):
                raise ValueError("local_tts_generator_must_return_bytes")

            audio_bytes = bytes(audio)
            encoded_audio = base64.b64encode(audio_bytes).decode("ascii")
            async with self._edit_history() as records:
                history_id = (
                    max((int(item.get("id", 0) or 0) for item in records), default=0)
                    + 1
                )
                filename = str(
                    payload.get("filename")
                    or f"local_speech_{history_id}.{response_format}"
                )
                content_type = speech_content_type(response_format)
                record = {
                    "id": history_id,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "provider": provider or speech_provider_for_model(model),
                    "model": model,
                    "voice": voice,
                    "response_format": response_format,
                    "filename": filename,
                    "content_type": content_type,
                    "size_bytes": len(audio_bytes),
                    "input_characters": len(text),
                    "text_preview": text[:160],
                    "text": text,
                    "favorite": False,
                    "content_base64": encoded_audio,
                    "deleted": False,
                }
                records.append(record)
            return {
                "content": audio_bytes,
                "content_type": content_type,
                "filename": filename,
                "history_id": history_id,
                "provider": record["provider"],
                "model": model,
                "voice": voice,
                "response_format": response_format,
            }

    async def list_tts_history(self, **kwargs: Any) -> dict[str, Any]:
        self._enforce("audio.history.list.local")
        limit = int(kwargs.get("limit", 50) or 50)
        offset = int(kwargs.get("offset", 0) or 0)
        provider = kwargs.get("provider")
        model = kwargs.get("model")
        voice = kwargs.get("voice")
        records = [
            record
            for record in await self._load_history(audio=False)
            if not record.get("deleted")
        ]
        if provider:
            records = [
                record for record in records if record.get("provider") == provider
            ]
        if model:
            records = [record for record in records if record.get("model") == model]
        if voice:
            records = [record for record in records if record.get("voice") == voice]
        records = sorted(
            records, key=lambda item: int(item.get("id", 0) or 0), reverse=True
        )
        page = records[offset : offset + limit]
        return {
            "items": [self._history_summary(record) for record in page],
            "limit": limit,
            "offset": offset,
            "total": len(records),
        }

    async def get_tts_history_entry(
        self, history_id: int, *, include_content: bool = True,
    ) -> dict[str, Any]:
        self._enforce("audio.history.detail.local")
        record = self._find_history_record(
            await self._load_history(audio=include_content), history_id
        )
        detail = self._history_summary(record)
        if include_content:
            detail["text"] = record.get("text")
            content_base64 = record.get("content_base64")
            detail["content"] = base64.b64decode(content_base64) if content_base64 else b""
        return detail

    async def update_tts_history_favorite(
        self, history_id: int, request_data: Any
    ) -> dict[str, Any]:
        with self._history_write():
            self._enforce("audio.history.update.local")
            payload = self._dump_request(request_data)
            async with self._edit_history() as records:
                record = self._find_history_record(records, history_id)
                record["favorite"] = bool(payload.get("favorite", False))
            detail = self._history_summary(record)
            detail["text"] = record.get("text")
            return detail

    async def delete_tts_history_entry(self, history_id: int) -> dict[str, Any]:
        with self._history_write():
            self._enforce("audio.history.delete.local")
            async with self._edit_history() as records:
                record = self._find_history_record(records, history_id)
                # Keep the ID so it is never reused, but not what was spoken.
                record["deleted"] = True
                for content in ("content_base64", "text", "text_preview"):
                    record.pop(content, None)
            return {"id": int(history_id), "deleted": True}
