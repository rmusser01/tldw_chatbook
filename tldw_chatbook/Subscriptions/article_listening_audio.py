"""Source-bound, on-demand preparation of qualified article WAVs."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import ExitStack, asynccontextmanager
from dataclasses import asdict, replace
from hashlib import sha256
from importlib.util import find_spec
from io import BytesIO
import json
from pathlib import Path
import sqlite3
import struct
from threading import Event, Lock
from typing import TYPE_CHECKING
from unicodedata import east_asian_width
import wave

from loguru import logger

from tldw_chatbook.Subscriptions.article_audio_assets import (
    ArticleAudioAssets,
    ArticleAudioError,
)
from tldw_chatbook.Subscriptions.article_listening_lease import ListeningBusy
from tldw_chatbook.Subscriptions.article_listening_models import (
    MAX_ARTICLE_AUDIO_BYTES,
    ArticleAudio,
    FrozenVoice,
    GeneratedArticleAudio,
    ListeningConflict,
    VoiceDependency,
)
from tldw_chatbook.Subscriptions.article_speech import (
    ArticleSpeechError,
    article_chunks,
)
from tldw_chatbook.TTS._async_lifecycle import join_retained_task
from tldw_chatbook.TTS.base_backends import TTSRequestRefused
from tldw_chatbook.TTS.controlled_wav_profile import (
    PADDING_FRAMES,
    RATE,
    controlled_wav_readiness,
)
from tldw_chatbook.TTS.default_profile_request_resolver import resolve_default_profile
from tldw_chatbook.TTS.effective_settings import (
    TTSDefaultProfileSelection,
    TTSSelectionOverrides,
)
from tldw_chatbook.TTS.legacy_catalogs import ELEVENLABS_MODELS
from tldw_chatbook.TTS.legacy_bridge import legacy_provider_outbound_endpoint
from tldw_chatbook.TTS.openai_compatible_config import (
    normalize_openai_compatible_endpoint,
    openai_destination_fingerprint,
)
from tldw_chatbook.TTS.pocket_tts_native import is_pocket_tts_native_url
from tldw_chatbook.TTS.request_admission import TTSProviderStartAuthorization

if TYPE_CHECKING:
    from tldw_chatbook.Subscriptions.article_listening_store import (
        ArticleListeningStore,
    )
    from tldw_chatbook.TTS.profile_service import TTSProfileService
    from tldw_chatbook.TTS.TTS_Generation import TTSService


_WAV_OVERHEAD = 44 + 4 * PADDING_FRAMES
#: Longest article accepted, by estimate, before any paid request. The saved
#: file holds 34.9 minutes, so a voice slower than the estimate still fits.
MAX_ARTICLE_SECONDS = 30 * 60
#: Typical synthetic English pace at speed 1.
SPEECH_CHARACTERS_PER_SECOND = 15
#: One Chinese, Japanese or Korean character takes about as long as three letters.
_WIDE_CHARACTER_COST = 3
#: Text and voice pairs whose paid speech did not fit, until Chatbook restarts.
_PAID_TOO_LONG: set[str] = set()
#: These adapters return a whole WAV the caller cannot bound while it arrives.
_UNBOUNDED_PROVIDERS = frozenset({"audio_cpp"})


def _digest(value) -> str:
    return sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _exact(provider, model, voice, fmt, speed, options):
    return TTSSelectionOverrides(
        provider_id=provider,
        model_mode="exact",
        model_id=model,
        voice_mode="server_default" if voice is None else "exact",
        voice_id=voice,
        response_format=fmt,
        speed=speed,
        provider_options=options,
    )


def _log_failure(error: Exception) -> None:
    logger.warning("Listening voice lookup failed type={}", type(error).__name__)


async def _bound_profile(identifier, service):
    try:
        resolution = await resolve_default_profile(
            text="Listening voice",
            default_profile_id=identifier,
            profile_service=service,
        )
    except Exception as error:
        _log_failure(error)
    else:
        request = resolution.request
        if request is not None and str(resolution.profile_id) == identifier:
            ref = resolution.reference
            selection = _exact(
                request.provider_id,
                request.model_id,
                request.voice,
                request.response_format,
                request.speed,
                request.options,
            )
            profile = TTSDefaultProfileSelection(
                selection=selection,
                repository_generation=resolution.repository_generation,
                profile_id=resolution.profile_id,
                profile_revision=resolution.profile_revision,
                reference=ref,
            )
            revision = str(profile.profile_revision)
            dependencies = []
            ref_binding = None
            if ref is not None:
                recipe = ref.recipe_requirement
                if recipe is None:
                    raise ArticleSpeechError("listening_voice_unbound")
                dependencies.append(
                    VoiceDependency(
                        "reference", str(ref.summary.reference_id), revision, ref.sha256
                    )
                )
                ref_binding = (
                    str(ref.summary.reference_id),
                    ref.sha256,
                    sha256(ref.reference_text.encode()).hexdigest(),
                    asdict(recipe),
                )
            projection = (
                "listening-profile-v1",
                identifier,
                revision,
                request.provider_id,
                request.model_id,
                request.voice,
                request.response_format,
                request.speed,
                dict(request.options),
                ref_binding,
            )
            dependencies.insert(
                0, VoiceDependency("profile", identifier, revision, _digest(projection))
            )
            return profile, tuple(dependencies)
    raise ArticleSpeechError("listening_voice_changed")


def _official_voice(model, voice):
    # These are the identities the official backend passes through verbatim.
    return model in ("tts-1", "tts-1-hd") and voice in (
        "alloy",
        "echo",
        "fable",
        "onyx",
        "nova",
        "shimmer",
    )


def _destination(provider, endpoint) -> VoiceDependency:
    """Identify the server: compatible servers reuse the same model and voice names."""
    parsed = normalize_openai_compatible_endpoint(endpoint)
    return VoiceDependency(
        "destination", provider, "1", openai_destination_fingerprint(provider, parsed)
    )


async def _voice_projection(
    service, provider, model, voice, options, *, reference, freeze
):
    """Limit durable values to exact identities the selected backend can reproduce."""
    destination = ()
    if provider == "audio_cpp":
        if options or (voice is None and reference is None):
            raise ArticleSpeechError("listening_voice_unbound")
    elif provider == "openai":
        config = await service.registry.provider_configuration_snapshot(provider)
        endpoint = legacy_provider_outbound_endpoint(
            provider, config.applied_config.get("app_config", {})
        )
        official = normalize_openai_compatible_endpoint(endpoint).official
        if (
            options
            or is_pocket_tts_native_url(endpoint)
            or official
            and not _official_voice(model, voice)
        ):
            raise ArticleSpeechError("listening_voice_unbound")
        destination = (_destination(provider, endpoint),)
    elif provider == "elevenlabs":
        from tldw_chatbook.TTS.backends.elevenlabs import (
            get_elevenlabs_voice_id,
            voice_settings,
        )

        if not voice or model not in ELEVENLABS_MODELS:
            raise ArticleSpeechError("listening_voice_unbound")
        voice = get_elevenlabs_voice_id(voice)
        if len(voice) < 15:
            raise ArticleSpeechError("listening_voice_unbound")
        if freeze:
            config = await service.registry.provider_configuration_snapshot(provider)
            backend = config.applied_config["app_config"]
            effective = {}
            for section in ("global_tts_settings", "app_tts", "elevenlabs_" + model):
                effective.update(backend.get(section, {}))
            options = {**voice_settings(effective), **options}
        if set(options) != {
            "stability",
            "similarity_boost",
            "style",
            "use_speaker_boost",
        }:
            raise ArticleSpeechError("listening_voice_unbound")
    else:
        # These adapters can silently select a mutable backend default or loose
        # file/profile. They do not expose a reconstructible identity for it.
        raise ArticleSpeechError("listening_voice_unbound")
    return voice, tuple(sorted(options.items())), destination


async def freeze_listening_voice(
    *,
    tts_service: TTSService,
    default_profile_id: str | None = None,
    profile_service: TTSProfileService | None = None,
) -> FrozenVoice:
    """Capture the app-wide selection without persisting live provider identity or secrets."""
    try:
        profile, deps = (
            await _bound_profile(default_profile_id, profile_service)
            if default_profile_id
            else (None, ())
        )
        if profile:
            _require_bounded(profile.selection.provider_id)
        result = await tts_service.resolve_effective_voice(default_profile=profile)
        _require_reconstructible(result.provider_id, result.speed)
        _require_bounded(result.provider_id)
        voice, options, destination = await _voice_projection(
            tts_service,
            result.provider_id,
            result.model_id,
            result.voice_id,
            result.provider_options,
            reference=profile.reference if profile else None,
            freeze=True,
        )
        return FrozenVoice(
            result.provider_id,
            result.model_id,
            voice,
            "pcm" if result.provider_id in {"elevenlabs", "kokoro"} else "wav",
            result.speed,
            (*deps, *destination),
            options,
        )
    except ArticleSpeechError:
        raise
    except Exception as error:
        _log_failure(error)
    raise ArticleSpeechError("listening_voice_unavailable")


async def resolve_listening_voice(
    frozen: FrozenVoice,
    *,
    tts_service: TTSService,
    profile_service: TTSProfileService | None = None,
) -> dict:
    """Reacquire the saved profile's current authorized reference and admission layers."""
    try:
        _require_reconstructible(frozen.provider, frozen.speed)
        # freeze_listening_voice always records the destination for OpenAI voices.
        saved_destination = tuple(
            dep for dep in frozen.dependencies if dep.kind == "destination"
        )
        dependencies = tuple(
            dep for dep in frozen.dependencies if dep.kind != "destination"
        )
        profile = None
        if dependencies:
            if dependencies[0].kind != "profile":
                raise ArticleSpeechError("listening_voice_changed")
            profile, live = await _bound_profile(
                dependencies[0].identifier, profile_service
            )
            if dependencies != live:
                raise ArticleSpeechError("listening_voice_changed")
        if frozen.format != (
            "pcm" if frozen.provider in {"elevenlabs", "kokoro"} else "wav"
        ):
            raise ArticleSpeechError("listening_voice_unbound")
        voice, options, destination = await _voice_projection(
            tts_service,
            frozen.provider,
            frozen.model,
            frozen.voice,
            dict(frozen.options),
            reference=profile.reference if profile else None,
            freeze=False,
        )
        if (voice, options) != (frozen.voice, frozen.options) or (
            saved_destination and saved_destination != destination
        ):
            raise ArticleSpeechError("listening_voice_changed")
        if profile:
            if profile.reference is not None:
                await tts_service.resolve_effective_voice(default_profile=profile)
            selected = profile.selection
            original_voice = selected.voice_id
            if selected.provider_id == "elevenlabs":
                from tldw_chatbook.TTS.backends.elevenlabs import (
                    get_elevenlabs_voice_id,
                )

                original_voice = get_elevenlabs_voice_id(original_voice)
            if (
                selected.provider_id,
                selected.model_id,
                original_voice,
                selected.speed,
            ) != (frozen.provider, frozen.model, frozen.voice, frozen.speed):
                raise ArticleSpeechError("listening_voice_changed")
            return {
                "default_profile": profile,
                "explicit": TTSSelectionOverrides(
                    voice_mode=selected.voice_mode,
                    voice_id=voice,
                    response_format=frozen.format,
                    provider_options=dict(options),
                ),
            }
        return {
            "explicit": _exact(
                frozen.provider,
                frozen.model,
                voice,
                frozen.format,
                frozen.speed,
                dict(options),
            )
        }
    except ArticleSpeechError:
        raise
    except Exception as error:
        _log_failure(error)
    raise ArticleSpeechError("listening_voice_unavailable")


def _speech_length(text: str) -> int:
    """Count the letters of English that would take as long to read aloud."""
    wide = sum(east_asian_width(character) in "WF" for character in text)
    return len(text) + (_WIDE_CHARACTER_COST - 1) * wide


def conversion_available() -> bool:
    """Whether this Python has audioop: stdlib to 3.12, audioop-lts after."""
    return find_spec("audioop") is not None


def _check_length(characters: int, speed: float) -> None:
    """Refuse text that cannot fit one saved file, before any paid request."""
    if characters > MAX_ARTICLE_SECONDS * SPEECH_CHARACTERS_PER_SECOND * speed:
        raise ArticleSpeechError("article_audio_limit")


class ArticleWavAssembly:
    """Accumulate complete normalized PCM chunks that must fit one saved WAV."""

    def __init__(self, *, limit: int = MAX_ARTICLE_AUDIO_BYTES) -> None:
        if type(limit) is not int or not 0 < limit <= MAX_ARTICLE_AUDIO_BYTES:
            raise ValueError("article_audio_limit")
        self.limit = limit
        self.parts: list[bytearray] = []
        self.size = 0

    def _budget(self, additional: int) -> None:
        if self.size + additional > self.limit:
            raise ArticleSpeechError("article_audio_limit")

    async def append(
        self,
        stream: AsyncIterator[bytes],
        *,
        audio_format: str,
        check: Callable[[], None] | None = None,
    ) -> None:
        """Charge retained audio plus this response before copying each piece."""
        with BytesIO() as encoded:
            async for piece in stream:
                if check is not None:
                    check()
                if type(piece) is not bytes:
                    raise ArticleSpeechError("invalid_article_audio")
                if piece:
                    self._budget(encoded.tell() + len(piece))
                    encoded.write(piece)
                del piece
            normalized = await asyncio.to_thread(self._normalize, encoded, audio_format)
        self.parts.append(normalized)
        self.size += len(normalized)

    def check_projection(self, done: int, total: int) -> None:
        """Stop buying chunks once the measured pace shows the rest cannot fit."""
        if self.size * total > (self.limit - _WAV_OVERHEAD) * done:
            raise ArticleSpeechError("article_audio_limit")

    def _normalize(self, encoded: BytesIO, fmt: str) -> bytearray:
        nbytes = encoded.tell()
        if not nbytes:
            raise ArticleSpeechError("invalid_article_audio")
        encoded.seek(0)
        if fmt == "wav":
            try:
                with wave.open(encoded, "rb") as reader:
                    channels, width, rate, _, compression, _ = reader.getparams()
                    if compression != "NONE":
                        raise ArticleSpeechError("invalid_article_audio")
                    # wave locates data past any ancillary chunks. Its reported
                    # frame count rounds down, so use the actual chunk byte count.
                    payload_start = encoded.tell()
                    encoded.seek(payload_start - 4)
                    data_size = int.from_bytes(encoded.read(4), "little")
                    available = nbytes - payload_start
                    if data_size == 0xFFFFFFFF:
                        encoded.seek(4)
                        if encoded.read(4) == b"\xff" * 4:
                            # A streaming writer can leave both RIFF sizes unknown.
                            # append has already consumed the full, bounded response.
                            data_size = available
                    encoded.seek(payload_start)
                    frames, partial = divmod(data_size, channels * width)
                    if data_size > available or partial:
                        raise ArticleSpeechError("invalid_article_audio")
                    return self._convert(
                        reader.readframes, nbytes, frames, width, rate, channels
                    )
            except (wave.Error, EOFError):
                raise ArticleSpeechError("invalid_article_audio") from None
        if fmt == "pcm":
            return self._convert(
                lambda count: encoded.read(count * 2), nbytes, nbytes // 2, 2, 24000, 1
            )
        raise ArticleSpeechError("invalid_article_audio")

    def _convert(self, read, encoded, frames, width, rate, channels) -> bytearray:
        """Normalize one second at a time, so only the result grows with length."""
        if (
            width not in (1, 2, 3, 4)
            or channels not in (1, 2)
            or frames < 1
            or rate < 1
            or frames * channels * width > encoded
        ):
            raise ArticleSpeechError("invalid_article_audio")
        # Refuse before decoding when the finished file could not hold the result.
        self._budget((frames * RATE + rate - 1) // rate * 4 + _WAV_OVERHEAD)
        import audioop

        normalized, state = bytearray(), None
        while frames:
            count = min(frames, rate)
            raw = read(count)
            if len(raw) != count * channels * width:
                raise ArticleSpeechError("invalid_article_audio")
            frames -= count
            if width == 1:
                raw = audioop.bias(raw, 1, -128)
            if width != 2:
                raw = audioop.lin2lin(raw, width, 2)
            if rate != RATE:
                raw, state = audioop.ratecv(raw, 2, channels, rate, RATE, state)
            normalized += raw if channels == 2 else audioop.tostereo(raw, 2, 1, 1)
        return normalized

    def finish(self) -> GeneratedArticleAudio:
        """Join one WAV with the qualified tail; the join briefly holds two copies."""
        if not self.size:
            raise ArticleSpeechError("invalid_article_audio")
        self._budget(_WAV_OVERHEAD)
        padding = 4 * PADDING_FRAMES
        size = self.size + padding
        header = struct.pack(
            "<4sI4s4sIHHIIHH4sI",
            b"RIFF",
            36 + size,
            b"WAVE",
            b"fmt ",
            16,
            1,
            2,
            RATE,
            RATE * 4,
            4,
            16,
            b"data",
            size,
        )
        wav = b"".join((header, *self.parts, bytes(padding)))
        content_frames = self.size // 4
        self.parts.clear()
        self.size = 0
        return GeneratedArticleAudio(wav, sha256(wav).hexdigest(), content_frames)


class _ArticleDecision:
    """Order revocation against this entry's final database attachment decision."""

    def __init__(self):
        self._lock = Lock()
        self._revoked = False
        self._committing = False

    def revoke(self) -> bool:
        with self._lock:
            if self._committing:
                return False
            self._revoked = True
            return True

    def check(self) -> None:
        with self._lock:
            if self._revoked:
                raise ArticleSpeechError("article_audio_retired")

    def commit(self) -> None:
        # The exact claim is validated inside the store's IMMEDIATE transaction.
        # Once selected, its actual commit success or failure is the caller's outcome.
        with self._lock:
            if self._revoked:
                raise ArticleSpeechError("article_audio_retired")
            self._committing = True


def _require_bounded(provider: str) -> None:
    if provider in _UNBOUNDED_PROVIDERS:
        raise ArticleSpeechError("article_native_budget_unavailable")


def _require_reconstructible(provider: str, speed: float) -> None:
    if provider == "kokoro":
        raise ArticleSpeechError("article_kokoro_engine_unbound")
    if provider == "elevenlabs" and speed != 1:
        raise ArticleSpeechError("article_speed_unavailable")


def check_speakable(text: str, voice: FrozenVoice) -> list[str]:
    """Return the pieces to synthesize, or refuse what no request could finish."""
    _require_reconstructible(voice.provider, voice.speed)
    _require_bounded(voice.provider)
    chunks = article_chunks(text)
    _check_length(sum(map(_speech_length, chunks)), voice.speed)
    if _digest([text, asdict(voice)]) in _PAID_TOO_LONG:
        raise ArticleSpeechError("article_audio_limit")
    return chunks


def storage_needed(chunks: list[str], voice: FrozenVoice) -> int:
    """Estimate the bytes one saved WAV of these pieces takes."""
    characters = sum(map(_speech_length, chunks))
    seconds = characters / SPEECH_CHARACTERS_PER_SECOND / voice.speed
    # As much room a second as the slowest voice the file limit allows.
    return int(seconds * MAX_ARTICLE_AUDIO_BYTES / MAX_ARTICLE_SECONDS) + _WAV_OVERHEAD


class ArticleListeningAudio:
    """Prepare one source-owned artifact at a time for this profile; never starts output."""

    def __init__(
        self,
        store: ArticleListeningStore,
        profile_data_root: Path,
        *,
        tts_service: TTSService | None,
        profile_service: TTSProfileService | None = None,
        readiness: Callable[[], Awaitable[str | None]] = controlled_wav_readiness,
        lease=None,
        progress=None,
        speech_services=None,
    ) -> None:
        self.store = store
        self.root = profile_data_root
        self.tts = tts_service
        self.profiles = profile_service
        self.readiness = readiness
        self.lease = lease
        self.progress = progress
        self.speech_services = speech_services
        self._task = None
        self._decision = None
        self._unretired = None
        self.attached_session = None

    def revoke(self) -> bool:
        """Revoke the active observer's permission immediately; workers retain custody."""
        if self._decision is not None:
            return self._decision.revoke()
        return True

    async def settle(self) -> None:
        """Wait for the current response, workers, and reservation cleanup to retire."""
        task = self._task
        if task is not None:
            await asyncio.shield(asyncio.gather(task, return_exceptions=True))
        if self._unretired is not None:
            raise ArticleSpeechError("article_retirement_unconfirmed")

    async def prepare(
        self,
        entry_id: str,
        *,
        expected_revision: int,
        regenerate: bool = False,
        permission=None,
    ) -> ArticleAudio:
        """Verify retained audio first, otherwise synthesize the exact saved entry."""
        if self._unretired is not None:
            raise ArticleSpeechError("article_retirement_unconfirmed")
        if self._task is not None and not self._task.done():
            raise ArticleSpeechError("article_audio_busy")
        decision = _ArticleDecision()
        self.attached_session = None
        self._decision = decision
        task = asyncio.create_task(
            self._prepare(entry_id, expected_revision, regenerate, decision, permission)
        )
        self._task = task
        # An abandoned observer must never leave an unobserved exception.
        task.add_done_callback(self._settled)
        while True:
            try:
                return await asyncio.shield(task)
            except asyncio.CancelledError:
                if task.cancelled() or decision.revoke():
                    raise
                # Attachment already won. Deliver its real database result even
                # if the observer was cancelled while SQLite was committing.

    def _settled(self, task):
        if not task.cancelled():
            task.exception()
        if self._task is task:
            self._task = None

    async def _prepare(self, entry_id, revision, regenerate, decision, permission=None):
        store = self.store
        authority = store._authority()

        def check():
            decision.check()
            if permission is not None and not permission():
                raise ArticleSpeechError("article_audio_retired")
            store._authority(authority)

        def current():
            check()
            return store.current_entry(
                entry_id, expected_revision=revision, authority=authority
            )

        def destination_allowed(provider, endpoint):
            check()
            if provider != entry.voice.provider:
                return False
            if provider == "openai":
                if is_pocket_tts_native_url(endpoint):
                    return False
                saved = [d for d in entry.voice.dependencies if d.kind == "destination"]
                if saved and saved != [_destination(provider, endpoint)]:
                    return False
                if normalize_openai_compatible_endpoint(endpoint).official:
                    return _official_voice(entry.voice.model, entry.voice.voice)
            return True

        async def authorize(provider, endpoint):
            check()
            await asyncio.to_thread(store.verify_pending_audio, claim)
            return destination_allowed(provider, endpoint)

        @asynccontextmanager
        async def hold_start(provider, endpoint):
            loop = asyncio.get_running_loop()
            ready = asyncio.Event()
            release = Event()

            def hold_source():
                # Source deletion shares this nonblocking native lease. Enter and
                # retire it on one worker through the provider's lazy first read.
                custody = ExitStack()
                custody.enter_context(
                    store.mutation_lease()
                    if self.lease is None
                    else self.lease.borrow(store.database, profile=authority.profile)
                )
                try:
                    store.verify_pending_audio(claim)
                    loop.call_soon_threadsafe(ready.set)
                    release.wait()
                finally:
                    try:
                        custody.close()
                    except BaseException:
                        self._unretired = claim
                        raise

            worker = asyncio.create_task(asyncio.to_thread(hold_source))
            worker.add_done_callback(lambda _: ready.set())
            try:
                await ready.wait()
                if worker.done():
                    worker.result()
                if not destination_allowed(provider, endpoint):
                    raise ArticleSpeechError("listening_voice_changed")
                yield
            finally:
                release.set()
                await join_retained_task(worker)

        def authorize_commit():
            check()
            if store.db.listening_image != image:
                raise ListeningConflict("listening_database_changed")
            decision.commit()

        # This guard runs again inside the IMMEDIATE attachment transaction,
        # after validating the exact minted claim and before commit.
        assets = ArticleAudioAssets(
            store,
            profile_data_root=self.root,
            authorize_commit=authorize_commit,
            lease=self.lease,
        )
        claim = None
        failure = "article_audio_unavailable"
        try:
            entry, image = await asyncio.to_thread(current)
            if type(regenerate) is not bool:
                raise ArticleSpeechError("invalid_regeneration_intent")
            missing_attachment = False
            if entry.artifact is not None:
                try:
                    artifact = await asyncio.to_thread(
                        assets.read_verified, entry.artifact
                    )
                except ArticleAudioError as error:
                    if str(error) not in {
                        "article_audio_missing",
                        "article_audio_corrupt",
                    }:
                        raise
                    missing_attachment = True
                    if not regenerate:
                        raise
                    if entry.availability == "ready":
                        # Marking a referenced ready generation missing advances
                        # its session once. Accept only that exact transition.
                        revision += 1
                        updated, current_image = await asyncio.to_thread(current)
                        if current_image != image or updated != replace(
                            entry, availability="missing"
                        ):
                            raise ListeningConflict("listening_entry_changed") from None
                        entry = updated
                else:
                    if (entry, image) != await asyncio.to_thread(current):
                        raise ListeningConflict("listening_entry_changed")
                    decision.commit()
                    return artifact
            artifact, revision = await asyncio.to_thread(
                assets.reuse_with_revision,
                entry_id,
                expected_revision=revision,
                replace_missing=missing_attachment,
            )
            if artifact is not None:
                self.attached_session = assets.attached_session
                return artifact
            chunks = await asyncio.to_thread(check_speakable, entry.text, entry.voice)
            check()
            if reason := await self.readiness():
                raise ArticleSpeechError(reason)
            if not conversion_available():
                raise ArticleSpeechError("article_conversion_unavailable")
            await asyncio.to_thread(
                assets.require_storage, storage_needed(chunks, entry.voice)
            )
            check()
            if self.speech_services is not None:
                self.tts, self.profiles = await self.speech_services(entry.voice)
                check()
            if self.tts is None:
                raise ArticleSpeechError("article_audio_unavailable")
            claim = await asyncio.to_thread(
                store.reserve_audio,
                entry_id,
                expected_revision=revision,
                regenerate=regenerate,
                lease=self.lease,
            )
            if claim.image != image:
                raise ListeningConflict("listening_database_changed")
            assembly = ArticleWavAssembly()
            spoken = 0
            characters = sum(map(_speech_length, chunks))
            if self.progress is not None:
                self.progress(0, len(chunks))
            for index, chunk in enumerate(chunks, 1):
                args = await resolve_listening_voice(
                    entry.voice, tts_service=self.tts, profile_service=self.profiles
                )
                if (entry, image) != await asyncio.to_thread(current):
                    raise ListeningConflict("listening_entry_changed")
                check()
                response, selected = await self.tts.synthesize_effective(
                    text=chunk,
                    admission_authorizer=TTSProviderStartAuthorization(
                        authorize, hold_start
                    ),
                    **args,
                )
                try:
                    check()
                    voice = entry.voice
                    if (
                        selected.provider_id,
                        selected.model_id,
                        selected.voice_id,
                        selected.speed,
                        selected.response_format,
                        dict(selected.provider_options),
                    ) != (
                        voice.provider,
                        voice.model,
                        voice.voice,
                        voice.speed,
                        voice.format,
                        dict(voice.options),
                    ) or (
                        response.provider_id,
                        response.model_id,
                        response.audio_format,
                    ) != (voice.provider, voice.model, voice.format):
                        raise ArticleSpeechError("listening_voice_changed")
                    if voice.format == "pcm" and (
                        response.sample_rate != 24000
                        or response.metadata.get("channels") != 1
                        or response.metadata.get("sample_encoding") != "pcm_s16le"
                    ):
                        raise ArticleSpeechError("invalid_article_audio")
                    await assembly.append(
                        response.byte_stream,
                        audio_format=response.audio_format,
                        check=check,
                    )
                    if self.progress is not None:
                        self.progress(index, len(chunks))
                finally:
                    try:
                        await response.aclose()
                    except asyncio.CancelledError:
                        self._unretired = response
                        raise
                    except Exception:
                        self._unretired = response
                    if self._unretired is not None:
                        raise ArticleSpeechError(
                            "article_retirement_unconfirmed"
                        ) from None
                spoken += _speech_length(chunk)
                assembly.check_projection(spoken, characters)
            candidate = await asyncio.to_thread(assembly.finish)
            await resolve_listening_voice(
                entry.voice, tts_service=self.tts, profile_service=self.profiles
            )
            check()
            producer = ArticleAudioAssets(
                store,
                profile_data_root=self.root,
                reservation=claim,
                authorize_commit=authorize_commit,
                lease=self.lease,
            )
            artifact = await asyncio.to_thread(
                producer.publish,
                candidate,
                source_item_id=entry.item_id,
                generation=claim.generation,
            )
            claim = None
            self.attached_session = producer.attached_session
            return artifact
        except (ArticleSpeechError, ListeningConflict, ArticleAudioError) as error:
            if claim is not None and str(error) == "article_audio_limit":
                # Learned from paid speech; asking again would only pay again.
                _PAID_TOO_LONG.add(_digest([entry.text, asdict(entry.voice)]))
            raise
        except ListeningBusy:
            raise ArticleSpeechError("listening_busy") from None
        except Exception as error:
            logger.warning(
                "Article speech preparation failed type={}", type(error).__name__
            )
            if isinstance(error, TTSRequestRefused):
                failure = f"speech_{error.category}"
        finally:
            if claim is not None:
                try:
                    if self.lease is None:
                        await asyncio.to_thread(store.cancel_audio, claim)
                    else:
                        await asyncio.to_thread(
                            store.cancel_held_audio, claim, self.lease
                        )
                except (ListeningConflict, ListeningBusy, sqlite3.OperationalError):
                    # Only an unused pending row is left. The next reservation for
                    # this entry or reconcile() retires it; no file was published.
                    pass
                except asyncio.CancelledError:
                    self._unretired = self._unretired or claim
                    raise
                except Exception:
                    self._unretired = self._unretired or claim
                    raise ArticleSpeechError("article_retirement_unconfirmed") from None
        raise ArticleSpeechError(failure)
