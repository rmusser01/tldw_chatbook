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

    def _read_history(self, *, strict: bool = False) -> list[dict[str, Any]]:
        if self.history_store_path is None:
            return self._history_records
        try:
            payload = json.loads(self.history_store_path.read_text(encoding="utf-8"))
            records = payload.get("items") if isinstance(payload, dict) else payload
            if not isinstance(records, list):
                raise ValueError("invalid_local_audio_history")
            return [item for item in records if isinstance(item, dict)]
        except FileNotFoundError:
            return []
        except (OSError, ValueError):
            if strict:
                raise
            return []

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
            while True:
                try:
                    portalocker.lock(handle, portalocker.LOCK_EX | portalocker.LOCK_NB)
                    break
                except portalocker.exceptions.AlreadyLocked:
                    await asyncio.sleep(0.01)
            try:
                records = self._read_history(strict=True)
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
    def _tts_provider_for_model(model: str) -> str:
        normalized = str(model or "").strip().lower()
        if normalized in {"kokoro", "chatterbox", "alltalk", "higgs"}:
            return normalized
        if normalized.startswith("elevenlabs"):
            return "elevenlabs"
        return "openai"

    @staticmethod
    def _tts_internal_model_id(model: str) -> str:
        normalized = str(model or "").strip().lower()
        if normalized in {"tts-1", "tts-1-hd"}:
            return f"openai_official_{normalized}"
        if normalized == "kokoro":
            return "local_kokoro_default_onnx"
        if normalized == "chatterbox":
            return "local_chatterbox_default"
        if normalized == "alltalk":
            return "alltalk_default"
        if normalized == "higgs":
            return "local_higgs_default"
        if normalized.startswith("elevenlabs"):
            return f"elevenlabs_{normalized}"
        return normalized

    @staticmethod
    def _tts_content_type(response_format: str) -> str:
        return {
            "mp3": "audio/mpeg",
            "opus": "audio/opus",
            "aac": "audio/aac",
            "flac": "audio/flac",
            "wav": "audio/wav",
            "pcm": "application/octet-stream",
        }.get(response_format, "application/octet-stream")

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

    async def _default_tts_audio_generator(
        self,
        *,
        text: str,
        model: str,
        voice: str,
        response_format: str,
        stream: bool,
        speed: float | None,
    ) -> bytes:
        from tldw_chatbook.TTS import OpenAISpeechRequest, get_tts_service

        app_config = {
            "app_tts": {
                "default_provider": self._tts_provider_for_model(model),
                "default_voice": voice,
                "default_model": model,
                "default_format": response_format,
                "default_speed": speed or 1.0,
            }
        }
        service = await get_tts_service(app_config)
        request = OpenAISpeechRequest(
            model=model,
            input=text,
            voice=voice,
            response_format=response_format,  # type: ignore[arg-type]
            stream=stream,
            speed=speed or 1.0,
        )
        chunks: list[bytes] = []
        async for chunk in service.generate_audio_stream(
            request, self._tts_internal_model_id(model)
        ):
            chunks.append(bytes(chunk))
        return b"".join(chunks)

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

            generator = self.tts_audio_generator or self._default_tts_audio_generator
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
                content_type = self._tts_content_type(response_format)
                record = {
                    "id": history_id,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "provider": self._tts_provider_for_model(model),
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
            record for record in self._read_history() if not record.get("deleted")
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

    async def get_tts_history_entry(self, history_id: int) -> dict[str, Any]:
        self._enforce("audio.history.detail.local")
        record = self._find_history_record(self._read_history(), history_id)
        detail = self._history_summary(record)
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
                record["deleted"] = True
            return {"id": int(history_id), "deleted": True}
