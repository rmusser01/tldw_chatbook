"""Article generation exercises actual TTS admission and source-bound publication."""

import asyncio
from dataclasses import asdict, replace
from hashlib import sha256
from importlib import import_module, util
from io import BytesIO
import json
from types import SimpleNamespace
import wave

import pytest

from Tests.Subscriptions.test_article_audio_assets import (
    listening as listening_fixture,
    native_effects,
    publish,
)  # noqa: F401
from Tests.Subscriptions.test_article_listening_store import records  # noqa: F401
from Tests.TTS.test_tts_request_admission import (
    _CapturingAdapter,
    _native_service,
    _snapshot,
)
from tldw_chatbook.Subscriptions.article_listening_models import (
    FrozenVoice,
    ListeningConflict,
)
from tldw_chatbook.TTS.base_backends import http_status_failure
from tldw_chatbook.TTS.profile_service import LoadedTTSProfile
from Tests.TTS.test_default_profile_request_resolver import (
    _profile,
    _FakeDefaultProfileService,
)


listening = listening_fixture


def api():
    name = "tldw_chatbook.Subscriptions.article_listening_audio"
    assert util.find_spec(name), "missing bounded article synthesis owner"
    return import_module(name)


def mono(frames=800, rate=8000):
    dst = BytesIO()
    with wave.open(dst, "wb") as wav:
        wav.setparams((1, 2, rate, frames, "NONE", ""))
        wav.writeframes(b"\x01\x01" * frames)
    return dst.getvalue()


class Transport(_CapturingAdapter):
    def admitted_outbound_endpoint(self):
        return "https://api.openai.com/v1/audio/speech"


def service(adapter=None, voice="alloy"):
    adapter = adapter or Transport("openai")
    adapter.chunks = (mono(),)
    selection = _snapshot(
        provider_id="openai", model_id="tts-1", voice_mode="exact", voice_id=voice
    )
    return _native_service(adapter, selection)[0], adapter


async def ready():
    return None


@pytest.mark.asyncio
async def test_frozen_saved_uuid_survives_restart_and_revision_change_pauses():
    mod = api()
    svc, _ = service(voice="nova")
    profile = _profile(provider_id="openai", model_id="tts-1", voice_id="alloy")
    profiles = _FakeDefaultProfileService(result=LoadedTTSProfile(2, profile))
    try:
        frozen = await mod.freeze_listening_voice(
            tts_service=svc,
            profile_service=profiles,
            default_profile_id=str(profile.profile_id),
        )
        assert frozen.voice == "alloy"
        assert [
            (dep.kind, dep.identifier, dep.revision) for dep in frozen.dependencies
        ] == [
            ("destination", "openai", "1"),
            ("profile", str(profile.profile_id), str(profile.revision)),
        ]
        reopened = FrozenVoice.from_json(json.dumps(asdict(frozen)))
        later = _FakeDefaultProfileService(result=LoadedTTSProfile(24, profile))
        args = await mod.resolve_listening_voice(
            reopened, tts_service=svc, profile_service=later
        )
        assert args["default_profile"].profile_id == profile.profile_id
        replaced = _FakeDefaultProfileService(
            result=LoadedTTSProfile(24, replace(profile, revision=profile.revision + 1))
        )
        with pytest.raises(ValueError, match="voice_changed"):
            await mod.resolve_listening_voice(
                reopened, tts_service=svc, profile_service=replaced
            )
    finally:
        await svc.close()
        await svc.wait_closed()


def test_nullable_native_voice_and_provider_specific_boolean_roundtrip():
    assert (
        FrozenVoice.from_json(
            json.dumps(asdict(FrozenVoice("audio_cpp", "model", None)))
        ).voice
        is None
    )
    knob = (("use_speaker_boost", False),)
    assert FrozenVoice("elevenlabs", "model", "voice", options=knob).options == knob
    for provider, value in [("openai", True), ("elevenlabs", 1)]:
        with pytest.raises(ValueError):
            FrozenVoice(
                provider, "model", "voice", options=(("use_speaker_boost", value),)
            )


@native_effects
@pytest.mark.asyncio
async def test_verified_audio_spends_no_tts_calls(listening):
    store, session, root = listening
    entry = session.queue[0]
    audio = publish(store, session, root, entry)
    owner = api().ArticleListeningAudio(store, root, tts_service=None, readiness=ready)
    result = await owner.prepare(
        entry.entry_id, expected_revision=store.load_session().revision
    )
    assert result.wav.sha256 == audio.wav.sha256


@native_effects
@pytest.mark.asyncio
async def test_all_saved_words_reach_real_admission_and_single_tail(listening):
    store, session, root = listening
    from Tests.Subscriptions.test_article_listening_store import prepare

    body = "Distinctive phrase. " * 250 + "Final sentence."
    with store.db.transaction() as c:
        c.execute("UPDATE subscription_items SET content=? WHERE id=1", (body,))
    candidate = prepare(store, session.authority, session.voice)
    current = store.replace_session(candidate, expected_revision=session.revision)
    svc, adapter = service(voice="nova")
    try:
        owner = api().ArticleListeningAudio(
            store, root, tts_service=svc, readiness=ready
        )
        audio = await owner.prepare(
            current.foreground.entry_id, expected_revision=current.revision
        )
        requests = [req.options["_legacy_openai_request"] for req in adapter.requests]
        assert len(requests) > 1 and all(req.voice == "alloy" for req in requests)
        assert " ".join(" ".join(req.input for req in requests).split()) == " ".join(
            body.split()
        )
        assert adapter.response_close_calls == len(requests)
        assert sha256(audio.wav.path.read_bytes()).hexdigest() == audio.wav.sha256
        with wave.open(str(audio.wav.path), "rb") as wav:
            assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (
                48000,
                2,
                2,
            )
            assert wav.getnframes() == audio.wav.content_frames + 12000
            wav.setpos(audio.wav.content_frames - 1)
            assert wav.readframes(12001) == b"\x01\x01" * 2 + bytes(48000)
    finally:
        await svc.close()
        await svc.wait_closed()


@native_effects
@pytest.mark.asyncio
@pytest.mark.parametrize("retirement", ["cancel", "source", "epoch"])
async def test_late_response_cannot_attach(listening, retirement):
    store, session, root = listening
    mod = api()
    entered, release = asyncio.Event(), asyncio.Event()

    class HeldAdapter(Transport):
        async def synthesize(self, request, progress_sink=None):
            response = await super().synthesize(request, progress_sink)
            stream = response.byte_stream

            async def delayed():
                entered.set()
                await release.wait()
                async for piece in stream:
                    yield piece

            response.byte_stream = delayed()
            response.add_cleanup(stream.aclose)
            return response

    svc, adapter = service(HeldAdapter("openai"))
    owner = mod.ArticleListeningAudio(store, root, tts_service=svc, readiness=ready)
    entry = session.queue[0]

    async def start():
        return await owner.prepare(entry.entry_id, expected_revision=session.revision)

    task = asyncio.create_task(start())
    try:
        async with asyncio.timeout(5):
            await entered.wait()
        if retirement == "cancel":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            with pytest.raises(ValueError, match="busy"):
                await start()
        elif retirement == "source":
            store.db.delete_article(entry.item_id)
        else:
            original = store._current
            store._current = lambda: replace(original(), policy_epoch=99)
        release.set()
        if retirement != "cancel":
            with pytest.raises(ValueError):
                await task
        await owner.settle()
        assert adapter.response_close_calls == 1
        assert not any(r["status"] == "ready" for r in store.audio_inventory())
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
        await svc.close()
        await svc.wait_closed()


@pytest.mark.asyncio
async def test_accumulator_rejects_expansion_and_final_copy_before_publication():
    mod = api()

    async def pieces(wav):
        yield wav

    assembly = mod.ArticleWavAssembly(limit=110000)
    with pytest.raises(ValueError, match="audio_limit"):
        await assembly.append(pieces(mono(1000, 1)), audio_format="wav")
    # The fixed silent tail alone does not fit, so refuse before converting.
    assembly = mod.ArticleWavAssembly(limit=48000)
    with pytest.raises(ValueError, match="audio_limit"):
        await assembly.append(pieces(mono(20)), audio_format="wav")


@native_effects
@pytest.mark.asyncio
async def test_cancellation_inside_attachment_rolls_back_and_retires(
    listening,
    monkeypatch,
):
    import threading

    store, session, root = listening
    entered, release = threading.Event(), threading.Event()
    original = store._attach

    def hold_after_mutating(*args):
        original(*args)
        entered.set()
        assert release.wait(5)

    monkeypatch.setattr(store, "_attach", hold_after_mutating)
    svc, _ = service()
    owner = api().ArticleListeningAudio(store, root, tts_service=svc, readiness=ready)
    task = asyncio.create_task(
        owner.prepare(session.queue[0].entry_id, expected_revision=session.revision)
    )
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        owner.revoke()
        release.set()
        with pytest.raises(ValueError, match="retired"):
            await task
        assert store.load_session().queue[0].artifact is None
        assert not any(r["status"] == "ready" for r in store.audio_inventory())
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
        await svc.close()
        await svc.wait_closed()


@native_effects
@pytest.mark.asyncio
async def test_failed_physical_cleanup_keeps_admission_closed(listening):
    store, session, root = listening

    class UncertainAdapter(Transport):
        async def synthesize(self, request, progress_sink=None):
            response = await super().synthesize(request, progress_sink)

            async def fail_cleanup():
                raise OSError("private detail")

            response.add_cleanup(fail_cleanup)
            return response

    svc, adapter = service(UncertainAdapter("openai"))
    owner = api().ArticleListeningAudio(store, root, tts_service=svc, readiness=ready)

    async def start():
        return await owner.prepare(
            session.queue[0].entry_id, expected_revision=session.revision
        )

    try:
        with pytest.raises(ValueError, match="retirement_unconfirmed"):
            await start()
        with pytest.raises(ValueError, match="retirement_unconfirmed"):
            await start()
        assert len(adapter.requests) == 1
        assert store.load_session().queue[0].artifact is None
    finally:
        await svc.close()
        await svc.wait_closed()


@native_effects
@pytest.mark.asyncio
@pytest.mark.parametrize("retire", ["observer", "source"])
async def test_retired_before_adapter_submission_spends_zero_requests(
    listening, retire
):
    store, session, root = listening
    entered, release = asyncio.Event(), asyncio.Event()

    class HeldReadiness(Transport):
        async def ensure_ready(self):
            entered.set()
            await release.wait()
            await super().ensure_ready()

    svc, adapter = service(HeldReadiness("openai"))
    owner = api().ArticleListeningAudio(store, root, tts_service=svc, readiness=ready)
    task = asyncio.create_task(
        owner.prepare(session.queue[0].entry_id, expected_revision=session.revision)
    )
    try:
        async with asyncio.timeout(5):
            await entered.wait()
        if retire == "source":
            store.db.delete_article(session.queue[0].item_id)
        else:
            owner.revoke()
        release.set()
        with pytest.raises(ValueError):
            await task
        assert adapter.requests == []
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
        await svc.close()
        await svc.wait_closed()


@native_effects
@pytest.mark.asyncio
async def test_missing_artifact_requires_explicit_regeneration(listening):
    store, session, root = listening
    entry = session.queue[0]
    old = publish(store, session, root, entry)
    old.wav.path.unlink()
    svc, adapter = service()
    owner = api().ArticleListeningAudio(store, root, tts_service=svc, readiness=ready)
    try:
        with pytest.raises(ValueError, match="article_audio_missing"):
            await owner.prepare(
                entry.entry_id, expected_revision=store.load_session().revision
            )
        current = store.load_session()
        assert current.queue[0].artifact == old.generation
        assert not adapter.requests
        fresh = await owner.prepare(
            entry.entry_id, expected_revision=current.revision, regenerate=True
        )
        assert fresh.generation != old.generation
        assert store.load_session().queue[0].bookmark.frame == 0
    finally:
        await svc.close()
        await svc.wait_closed()


@pytest.mark.asyncio
async def test_clone_dependency_digests_and_admission_keep_native_reference(
    tmp_path, monkeypatch
):
    from Tests.TTS.test_tts_request_admission import (
        _CloneCapturingAdapter,
        _clone_reference,
        generation_module,
        TTSCloneReferenceMaterializer,
        TTSCloneRecipeRequirement,
    )

    mod = api()
    # Article admission refuses this provider; the reference binding is checked alone.
    monkeypatch.setattr(mod, "_UNBOUNDED_PROVIDERS", frozenset())
    adapter = _CloneCapturingAdapter()
    svc, _ = _native_service(adapter, _snapshot(model_id="clone-model"))
    recipe = TTSCloneRecipeRequirement("pocket_tts", 1, "clone-model")
    ref = _clone_reference(recipe)
    profile = _profile(
        provider_id="audio_cpp",
        model_id=recipe.model_id,
        voice_id=None,
        reference=ref.summary,
    )
    profiles = _FakeDefaultProfileService(result=LoadedTTSProfile(5, profile))
    profiles.reference_result = ref
    svc._clone_materializer = TTSCloneReferenceMaterializer(tmp_path / "materializer")

    async def facts(requirement):
        return generation_module.AudioCppGuidedDependencySnapshot(
            state="exact",
            provider_configuration_revision=1,
            saved_generation=1,
            applied_generation=1,
            pending_configuration=False,
            saved_requirement=requirement,
            applied_requirement=requirement,
        )

    svc.audio_cpp_guided_dependency_snapshot = facts
    try:
        frozen = await mod.freeze_listening_voice(
            tts_service=svc,
            default_profile_id=str(profile.profile_id),
            profile_service=profiles,
        )
        serialized = json.dumps(asdict(frozen))
        assert ref.reference_text not in serialized and ref.sha256 in serialized
        assert frozen.voice is None and len(frozen.dependencies) == 2
        args = await mod.resolve_listening_voice(
            frozen, tts_service=svc, profile_service=profiles
        )
        from tldw_chatbook.TTS.profile_reference_materialization import _POSIX_SUPPORTED

        if _POSIX_SUPPORTED:
            response, _ = await svc.synthesize_effective(text="synthetic", **args)
            await response.aclose()
            assert len(adapter.clone_requests) == 1
        else:
            from tldw_chatbook.TTS.adapter_types import TTSOperationError

            with pytest.raises(TTSOperationError) as refused:
                await svc.synthesize_effective(text="synthetic", **args)
            assert refused.value.code == "request_invalid"
            assert not adapter.requests and not adapter.clone_requests
        for changed in [
            replace(ref, reference_text="different synthetic transcript"),
            _clone_reference(replace(recipe, recipe_revision=2)),
        ]:
            profiles.reference_result = changed
            profiles.result = LoadedTTSProfile(
                5, replace(profile, reference=changed.summary)
            )
            with pytest.raises(ValueError, match="voice_changed"):
                await mod.resolve_listening_voice(
                    frozen, tts_service=svc, profile_service=profiles
                )
    finally:
        await svc.close()
        await svc.wait_closed()


@pytest.mark.asyncio
async def test_reject_loose_local_reference_and_unbound_native_default():
    mod = api()
    svc, _ = service()
    try:
        for frozen in [
            FrozenVoice("higgs", "higgs-audio-v2", "clip.wav"),
            FrozenVoice("omnivoice", "omnivoice-int8hq", "clip.wav"),
            FrozenVoice("audio_cpp", "opaque", None),
        ]:
            with pytest.raises(ValueError, match="voice_unbound"):
                await mod.resolve_listening_voice(frozen, tts_service=svc)
    finally:
        await svc.close()
        await svc.wait_closed()


@pytest.mark.asyncio
async def test_budget_stops_before_requesting_next_piece():
    assembly = api().ArticleWavAssembly(limit=100000)

    async def stream():
        yield bytes(100001)
        pytest.fail("drained past aggregate refusal")

    with pytest.raises(ValueError, match="audio_limit"):
        await assembly.append(stream(), audio_format="wav")


@pytest.mark.asyncio
async def test_elevenlabs_backend_controls_are_frozen_as_typed_options():
    from tldw_chatbook.TTS.adapter_registry import TTSAdapterRegistry
    from tldw_chatbook.TTS.adapter_types import TTSProviderSpec, TTSProviderDescriptor
    from tldw_chatbook.TTS.TTS_Generation import TTSService

    provider, model, voice = (
        "elevenlabs",
        "eleven_multilingual_v2",
        "21m00Tcm4TlvDq8ikWAM",
    )
    prefs = _snapshot(
        provider_id=provider, model_id=model, voice_mode="exact", voice_id=voice
    )

    def build(style):
        adapter = _CapturingAdapter(provider)
        descriptor = TTSProviderDescriptor(
            provider_id=provider, display_name="Test", native=False
        )
        config = {
            "app_config": {
                "app_tts": {
                    "ELEVENLABS_USE_SPEAKER_BOOST": False,
                    "ELEVENLABS_VOICE_STABILITY": 0.3,
                    "ELEVENLABS_SIMILARITY_BOOST": 0.8,
                    "ELEVENLABS_STYLE": 0.1,
                },
                "elevenlabs_" + model: {"ELEVENLABS_STYLE": style},
            }
        }
        registry = TTSAdapterRegistry(
            specs=(
                TTSProviderSpec(
                    descriptor=descriptor,
                    factory=lambda _: adapter,
                    initial_config=config,
                    exclusive_reconfigure=False,
                ),
            ),
            aliases={},
        )
        return TTSService(registry, preferences_snapshot=prefs), adapter

    original, _ = build(0.7)
    current, transport = build(0.1)
    try:
        frozen = await api().freeze_listening_voice(tts_service=original)
        assert dict(frozen.options) == {
            "use_speaker_boost": False,
            "stability": 0.3,
            "style": 0.7,
            "similarity_boost": 0.8,
        }
        args = await api().resolve_listening_voice(frozen, tts_service=current)
        response, _ = await current.synthesize_effective(text="synthetic", **args)
        await response.aclose()
        request = transport.requests[0].options["_legacy_openai_request"]
        assert request.extra_params == dict(frozen.options)
    finally:
        await original.wait_closed()
        await current.wait_closed()


@pytest.mark.asyncio
async def test_elevenlabs_error_never_renders_or_chains_private_provider_data(
    monkeypatch,
):
    import httpx
    from loguru import logger
    from tldw_chatbook.TTS.audio_schemas import OpenAISpeechRequest
    from tldw_chatbook.TTS.backends import elevenlabs

    monkeypatch.setattr(
        elevenlabs, "get_cli_setting", lambda section, key, default=None: default
    )
    marker = "synthetic-sensitive-example"

    async def body():
        detail = {"status": "voice_not_found", "message": marker}
        yield json.dumps({"detail": detail}).encode()

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(400, content=body(), request=request)
        )
    )
    monkeypatch.setattr(
        "tldw_chatbook.TTS.base_backends.build_httpx_async_client",
        lambda **kwargs: client,
    )
    backend = elevenlabs.ElevenLabsTTSBackend(config={"ELEVENLABS_API_KEY": marker})
    messages = []
    sink = logger.add(messages.append, diagnose=True, backtrace=True)
    try:
        request = OpenAISpeechRequest(
            model="eleven_multilingual_v2",
            voice="21m00Tcm4TlvDq8ikWAM",
            input=marker,
            response_format="pcm",
        )
        with pytest.raises(ValueError) as refused:
            _ = [piece async for piece in backend.generate_speech_stream(request)]
        assert marker not in "".join(messages)
        assert marker not in str(refused.value)
        assert refused.value.__cause__ is None and refused.value.__context__ is None
        assert "HTTP 400, voice_not_found" in str(refused.value)
        assert refused.value.category == "request_rejected"
    finally:
        logger.remove(sink)
        await backend.close()


@native_effects
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure", ["platform", "conversion", "chunks", "length", "disk"]
)
async def test_preflight_refusal_precedes_every_submission(
    listening,
    monkeypatch,
    failure,
):
    store, session, root = listening
    if failure in ("chunks", "length"):
        from Tests.Subscriptions.test_article_listening_store import prepare

        with store.db.transaction() as connection:
            connection.execute(
                "UPDATE subscription_items SET content=? WHERE id=1",
                ("z" * (27001 if failure == "length" else 128 * 1800 + 1),),
            )
        candidate = prepare(store, session.authority, session.voice)
        session = store.replace_session(candidate, expected_revision=session.revision)
        entry = session.foreground
    else:
        entry = session.queue[0]

    async def readiness():
        return "unsupported_platform" if failure == "platform" else None

    svc, transport = service()
    try:
        if failure == "conversion":
            monkeypatch.setattr(api(), "conversion_available", lambda: False)
        if failure == "disk":
            monkeypatch.setattr(
                "tldw_chatbook.Subscriptions.article_audio_assets.shutil.disk_usage",
                lambda path: SimpleNamespace(free=1000),
            )
        owner = api().ArticleListeningAudio(
            store, root, tts_service=svc, readiness=readiness
        )
        with pytest.raises(
            ValueError,
            match={
                "platform": "unsupported_platform",
                "conversion": "conversion_unavailable",
                "chunks": "chunk_limit",
                "length": "article_audio_limit",
                "disk": "article_audio_disk_full",
            }[failure],
        ):
            await owner.prepare(entry.entry_id, expected_revision=session.revision)
        assert not transport.requests
        assert store.load_session().revision == session.revision
    finally:
        await svc.wait_closed()


@pytest.mark.asyncio
@pytest.mark.parametrize("available", [True, False])
async def test_app_speech_is_opened_only_when_new_speech_is_needed(
    listening, monkeypatch, available
):
    """The app has no speech service at start-up; the first article opens it."""
    store, session, root = listening
    monkeypatch.setattr(
        api().ArticleAudioAssets, "require_storage", lambda self, size: None
    )
    svc, transport = service()
    opened = []

    async def speech(voice):
        opened.append(voice)
        return (svc if available else None), None

    def reserve(*_args, **_kwargs):
        raise ListeningConflict("reached_reservation")

    monkeypatch.setattr(store, "reserve_audio", reserve)
    owner = api().ArticleListeningAudio(
        store, root, tts_service=None, readiness=ready, speech_services=speech
    )
    try:
        with pytest.raises(
            ValueError,
            match="reached_reservation" if available else "article_audio_unavailable",
        ):
            await owner.prepare(
                session.queue[0].entry_id, expected_revision=session.revision
            )
        assert opened == [session.queue[0].voice] and not transport.requests
    finally:
        await svc.wait_closed()


@pytest.mark.asyncio
async def test_pocket_native_route_cannot_freeze_a_model_it_ignores():
    from tldw_chatbook.TTS.adapter_registry import TTSAdapterRegistry
    from tldw_chatbook.TTS.adapter_types import TTSProviderSpec, TTSProviderDescriptor
    from tldw_chatbook.TTS.TTS_Generation import TTSService

    adapter = Transport("openai")
    registry = TTSAdapterRegistry(
        specs=(
            TTSProviderSpec(
                descriptor=TTSProviderDescriptor(
                    provider_id="openai", display_name="Pocket", native=False
                ),
                factory=lambda _: adapter,
                initial_config={
                    "app_config": {
                        "app_tts": {"OPENAI_BASE_URL": "http://localhost:8000/tts"}
                    }
                },
                exclusive_reconfigure=False,
            ),
        ),
        aliases={},
    )
    svc = TTSService(
        registry,
        preferences_snapshot=_snapshot(
            provider_id="openai",
            model_id="tts-1",
            voice_mode="exact",
            voice_id="alloy",
        ),
    )
    try:
        with pytest.raises(ValueError, match="voice_unbound"):
            await api().freeze_listening_voice(tts_service=svc)
        assert not adapter.requests
    finally:
        await svc.wait_closed()


@native_effects
@pytest.mark.asyncio
async def test_pocket_route_detected_at_dispatch_never_receives_article(listening):
    store, session, root = listening
    svc, adapter = service()
    adapter.admitted_outbound_endpoint = lambda: "http://localhost:8000/tts"
    owner = api().ArticleListeningAudio(store, root, tts_service=svc, readiness=ready)
    try:
        with pytest.raises(ValueError):
            await owner.prepare(
                session.queue[0].entry_id, expected_revision=session.revision
            )
        assert not adapter.requests and store.load_session().queue[0].artifact is None
    finally:
        await svc.wait_closed()


@native_effects
@pytest.mark.asyncio
@pytest.mark.parametrize("reuse", [False, True])
async def test_retry_verifies_existing_audio_even_with_regeneration(listening, reuse):
    store, session, root = listening
    old = publish(store, session, root, session.foreground)
    row = session.queue[0] if reuse else session.foreground
    owner = api().ArticleListeningAudio(store, root, tts_service=None)
    audio = await owner.prepare(
        row.entry_id, expected_revision=store.load_session().revision, regenerate=True
    )
    assert audio == old


@native_effects
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "voice,code",
    [
        (
            FrozenVoice("audio_cpp", "native", "named"),
            "article_native_budget_unavailable",
        ),
        (
            FrozenVoice("kokoro", "kokoro", "af_heart", format="pcm"),
            "article_kokoro_engine_unbound",
        ),
        (
            FrozenVoice(
                "elevenlabs",
                "eleven_multilingual_v2",
                "21m00Tcm4TlvDq8ikWAM",
                format="pcm",
                speed=1.5,
            ),
            "article_speed_unavailable",
        ),
    ],
)
async def test_generation_requires_a_bounded_exact_producer(listening, voice, code):
    from Tests.Subscriptions.test_article_listening_store import prepare

    store, session, root = listening
    candidate = prepare(store, store._authority(), voice)
    sess = store.replace_session(candidate, expected_revision=session.revision)

    async def premature():
        pytest.fail("unqualified producer reached readiness")

    owner = api().ArticleListeningAudio(
        store, root, tts_service=None, readiness=premature
    )
    with pytest.raises(ValueError, match=code):
        await owner.prepare(sess.foreground.entry_id, expected_revision=sess.revision)


@native_effects
@pytest.mark.asyncio
@pytest.mark.parametrize("reuse", [False, True])
@pytest.mark.parametrize("cancel", [False, True])
async def test_commit_winner_returns_artifact_after_revocation(
    listening, monkeypatch, reuse, cancel
):
    import threading

    store, session, root = listening
    if reuse:
        publish(store, session, root, session.foreground)
    session = store.load_session()
    entry = session.queue[0]
    method = "attach_audio" if reuse else "complete_audio"
    original = getattr(store, method)
    authorized, resume = threading.Event(), threading.Event()

    def at_final_authorization(*args, authorize_commit, **kwargs):
        def pause_before_commit():
            authorize_commit()
            authorized.set()
            assert resume.wait(5)

        return original(*args, authorize_commit=pause_before_commit, **kwargs)

    monkeypatch.setattr(store, method, at_final_authorization)
    svc, _ = service()
    owner = api().ArticleListeningAudio(store, root, tts_service=svc, readiness=ready)
    task = asyncio.create_task(
        owner.prepare(entry.entry_id, expected_revision=session.revision)
    )
    try:
        assert await asyncio.to_thread(authorized.wait, 5)
        if cancel:
            task.cancel()
            await asyncio.sleep(0)
        else:
            owner.revoke()
        resume.set()
        result = await task
        assert store.load_session().queue[0].artifact == result.generation
    finally:
        resume.set()
        await asyncio.gather(task, return_exceptions=True)
        await svc.wait_closed()


@pytest.mark.asyncio
async def test_legacy_host_revalidates_after_operation_lock():
    from tldw_chatbook.TTS.audio_schemas import OpenAISpeechRequest
    from tldw_chatbook.TTS.legacy_bridge import LegacyBackendHost

    calls = []
    host = LegacyBackendHost(
        provider_id="openai",
        app_config={},
        manager_factory=lambda *_: calls.append("startup"),
    )
    lock = host._operation_locks["openai_official_tts-1"] = asyncio.Lock()
    req = OpenAISpeechRequest(
        input="synthetic", model="tts-1", voice="alloy", response_format="wav"
    )

    async def retired():
        raise ValueError("retired")

    try:
        async with lock:
            op = host.generate(
                "openai_official_tts-1", req, None, authorize_start=retired
            )
            started = asyncio.create_task(anext(op))
            await asyncio.sleep(0)
            assert not started.done()
        with pytest.raises(ValueError, match="retired"):
            await started
        assert calls == []
        await op.aclose()
    finally:
        await host.close()


@native_effects
@pytest.mark.asyncio
@pytest.mark.parametrize("alternate", [False, True])
async def test_explicit_retry_repairs_a_newly_discovered_missing_file(
    listening, alternate
):
    store, session, root = listening
    entry = session.foreground
    first = publish(store, session, root, entry)
    latest = (
        publish(store, store.load_session(), root, entry, regenerate=True)
        if alternate
        else first
    )
    latest.wav.path.unlink()
    svc, adapter = service()
    owner = api().ArticleListeningAudio(store, root, tts_service=svc, readiness=ready)
    try:
        result = await owner.prepare(
            entry.entry_id,
            expected_revision=store.load_session().revision,
            regenerate=True,
        )
        assert result.generation != latest.generation
        if alternate:
            assert result == first and not adapter.requests
        else:
            assert len(adapter.requests) == 1
    finally:
        await svc.wait_closed()


@native_effects
@pytest.mark.asyncio
@pytest.mark.parametrize("pause", ["lock", "initialization", "approved", "ordinary"])
async def test_article_real_legacy_host_checks_source_before_backend_work(
    listening, pause
):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from tldw_chatbook.TTS.adapter_registry import TTSAdapterRegistry
    from tldw_chatbook.TTS.adapter_types import TTSProviderSpec, TTSProviderDescriptor
    from tldw_chatbook.TTS.legacy_bridge import (
        LegacyBackendHost,
        LegacyTTSAdapter,
        openai_internal_model_id,
    )
    from tldw_chatbook.TTS.legacy_catalogs import legacy_catalog
    from tldw_chatbook.TTS.TTS_Generation import TTSService

    store, session, root = listening
    arrived, resume = asyncio.Event(), asyncio.Event()
    calls = []

    class ObservedLock(asyncio.Lock):
        async def __aenter__(self):
            arrived.set()
            return await super().__aenter__()

    async def get_backend(_):
        calls.append("initialize")
        arrived.set()
        await resume.wait()

        async def transport(_):
            calls.append("transport")
            yield mono()

        return SimpleNamespace(
            set_progress_callback=lambda _: None, generate_speech_stream=transport
        )

    manager = SimpleNamespace(get_backend=get_backend, close_all_backends=AsyncMock())
    host = LegacyBackendHost(
        provider_id="openai", app_config={}, manager_factory=lambda _: manager
    )
    lock = ObservedLock()
    if pause == "lock":
        host._operation_locks[openai_internal_model_id("tts-1")] = lock
        await lock.acquire()
    adapter = LegacyTTSAdapter("openai", host, legacy_catalog("openai"))
    spec = TTSProviderSpec(
        descriptor=TTSProviderDescriptor(
            provider_id="openai", display_name="Test", native=False
        ),
        factory=lambda _: adapter,
        initial_config={"app_config": {}},
        exclusive_reconfigure=False,
    )
    svc = TTSService(
        TTSAdapterRegistry(specs=(spec,), aliases={}),
        preferences_snapshot=_snapshot(
            provider_id="openai", model_id="tts-1", voice_mode="exact", voice_id="alloy"
        ),
    )
    if pause == "ordinary":
        authorized = []

        def check_destination(provider, endpoint):
            authorized.append((provider, endpoint))
            return True

        resume.set()
        try:
            response = await svc.synthesize_default(
                text="Synthetic.", admission_authorizer=check_destination
            )
            try:
                assert (
                    b"".join([chunk async for chunk in response.byte_stream]) == mono()
                )
            finally:
                await response.aclose()
            assert authorized == [("openai", host.admitted_outbound_endpoint())]
            assert calls == ["initialize", "transport"]
        finally:
            await svc.wait_closed()
        return
    owner = api().ArticleListeningAudio(store, root, tts_service=svc, readiness=ready)
    task = asyncio.create_task(
        owner.prepare(session.queue[0].entry_id, expected_revision=session.revision)
    )
    try:
        await asyncio.wait_for(arrived.wait(), 5)
        if pause == "approved":
            resume.set()
            result = await task
            assert result.wav.content_frames > 0
            assert calls == ["initialize", "transport"]
            return
        owner.revoke()
        resume.set()
        if pause == "lock":
            lock.release()
        with pytest.raises(ValueError):
            await task
        assert calls == ([] if pause == "lock" else ["initialize"])
    finally:
        if lock.locked():
            lock.release()
        resume.set()
        await asyncio.gather(task, return_exceptions=True)
        await svc.wait_closed()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider,engine,speed,code",
    [
        ("kokoro", True, 1, "article_kokoro_engine_unbound"),
        ("kokoro", False, 1, "article_kokoro_engine_unbound"),
        ("elevenlabs", None, 1.5, "article_speed_unavailable"),
    ],
)
async def test_freeze_refuses_unenforceable_settings_before_cold_host(
    provider, engine, speed, code
):
    from tldw_chatbook.TTS.adapter_registry import TTSAdapterRegistry
    from tldw_chatbook.TTS.adapter_types import TTSProviderSpec, TTSProviderDescriptor
    from tldw_chatbook.TTS.legacy_bridge import LegacyBackendHost, LegacyTTSAdapter
    from tldw_chatbook.TTS.legacy_catalogs import legacy_catalog
    from tldw_chatbook.TTS.TTS_Generation import TTSService

    def cold_start(_):
        pytest.fail("unqualified legacy engine started")

    config = {"app_tts": {"KOKORO_USE_ONNX": engine}}
    host = LegacyBackendHost(
        provider_id=provider, app_config=config, manager_factory=cold_start
    )
    adapter = LegacyTTSAdapter(provider, host, legacy_catalog(provider))
    spec = TTSProviderSpec(
        descriptor=TTSProviderDescriptor(
            provider_id=provider, display_name="Synthetic", native=False
        ),
        factory=lambda _: adapter,
        initial_config={"app_config": config},
        exclusive_reconfigure=False,
    )
    model, voice = (
        ("kokoro", "af_heart")
        if provider == "kokoro"
        else ("eleven_multilingual_v2", "21m00Tcm4TlvDq8ikWAM")
    )
    svc = TTSService(
        TTSAdapterRegistry(specs=(spec,), aliases={}),
        preferences_snapshot=_snapshot(
            provider_id=provider,
            model_id=model,
            voice_mode="exact",
            voice_id=voice,
            speed=speed,
        ),
    )
    try:
        with pytest.raises(ValueError, match=code):
            await api().freeze_listening_voice(tts_service=svc)
    finally:
        await svc.wait_closed()


@native_effects
@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["reuse", "generate", "unrelated"])
async def test_retry_accounts_for_sibling_referenced_missing_generation(
    listening, monkeypatch, outcome
):
    store, session, root = listening
    sibling = session.foreground
    target = session.queue[0]
    first = publish(store, session, root, sibling)
    damaged = first
    if outcome != "generate":
        damaged = publish(store, store.load_session(), root, sibling, regenerate=True)
    damaged.wav.path.unlink()
    session = store.load_session()
    if outcome == "unrelated":
        original = store.mark_audio_missing

        from tldw_chatbook.Subscriptions.article_listening_models import (
            ListeningCheckpoint,
        )

        def mark_then_checkpoint(generation, **kwargs):
            result = original(generation, **kwargs)
            update = ListeningCheckpoint(
                store._authority(),
                session.incarnation,
                session.playback_generation,
                session.cursor,
                session.resume_queue,
                "paused",
            )
            store.checkpoint(
                update, expected_revision=session.revision + 1, lease=kwargs["lease"]
            )
            return result

        monkeypatch.setattr(store, "mark_audio_missing", mark_then_checkpoint)
    svc, adapter = service()
    owner = api().ArticleListeningAudio(store, root, tts_service=svc, readiness=ready)
    try:
        if outcome == "unrelated":
            with pytest.raises(ValueError, match="listening_revision_changed"):
                await owner.prepare(
                    target.entry_id, expected_revision=session.revision, regenerate=True
                )
            assert not adapter.requests
            assert store.load_session().queue[0] == target
        else:
            result = await owner.prepare(
                target.entry_id, expected_revision=session.revision, regenerate=True
            )
            if outcome == "reuse":
                assert result == first and not adapter.requests
            else:
                assert (
                    result.generation != damaged.generation
                    and len(adapter.requests) == 1
                )
            assert store.load_session().queue[0].artifact == result.generation
    finally:
        await svc.wait_closed()


@native_effects
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "winner", ["delete", "start", "cancel", "failure", "after_first_piece"]
)
async def test_legacy_provider_start_holds_source_custody(
    listening, monkeypatch, winner
):
    import threading
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from tldw_chatbook.Subscriptions.article_listening_lease import ListeningBusy
    from tldw_chatbook.TTS.adapter_registry import TTSAdapterRegistry
    from tldw_chatbook.TTS.adapter_types import TTSProviderSpec, TTSProviderDescriptor
    from tldw_chatbook.TTS.legacy_bridge import LegacyBackendHost, LegacyTTSAdapter
    from tldw_chatbook.TTS.legacy_catalogs import legacy_catalog
    from tldw_chatbook.TTS.TTS_Generation import TTSService

    store, session, root = listening
    item = session.queue[0]
    initialized, initialize = asyncio.Event(), asyncio.Event()
    starting, produce = asyncio.Event(), asyncio.Event()
    reading_tail, finish = asyncio.Event(), asyncio.Event()
    verified, handoff = threading.Event(), threading.Event()
    calls = []
    original = store.verify_pending_audio

    def verified_claim(claim):
        original(claim)
        if initialized.is_set() and winner == "start":
            verified.set()
            assert handoff.wait(5)

    monkeypatch.setattr(store, "verify_pending_audio", verified_claim)

    async def stream(_):
        calls.append("start")
        starting.set()
        await produce.wait()
        if winner == "failure":
            raise RuntimeError("synthetic failure")
        yield mono()
        if winner == "after_first_piece":
            reading_tail.set()
            await finish.wait()

    async def get_backend(_):
        initialized.set()
        await initialize.wait()
        return SimpleNamespace(
            set_progress_callback=lambda _: None, generate_speech_stream=stream
        )

    manager = SimpleNamespace(get_backend=get_backend, close_all_backends=AsyncMock())
    host = LegacyBackendHost(
        provider_id="openai", app_config={}, manager_factory=lambda _: manager
    )
    adapter = LegacyTTSAdapter("openai", host, legacy_catalog("openai"))
    spec = TTSProviderSpec(
        descriptor=TTSProviderDescriptor(
            provider_id="openai", display_name="Test", native=False
        ),
        factory=lambda _: adapter,
        initial_config={"app_config": {}},
        exclusive_reconfigure=False,
    )
    svc = TTSService(
        TTSAdapterRegistry(specs=(spec,), aliases={}),
        preferences_snapshot=_snapshot(
            provider_id="openai", model_id="tts-1", voice_mode="exact", voice_id="alloy"
        ),
    )
    owner = api().ArticleListeningAudio(store, root, tts_service=svc, readiness=ready)
    task = asyncio.create_task(
        owner.prepare(item.entry_id, expected_revision=session.revision)
    )

    async def delete():
        return await asyncio.to_thread(store.db.delete_article, item.item_id)

    try:
        await asyncio.wait_for(initialized.wait(), 5)
        if winner == "delete":
            assert await delete()
            initialize.set()
            with pytest.raises(ValueError):
                await task
            assert calls == []
            return
        initialize.set()
        if winner == "start":
            assert await asyncio.to_thread(verified.wait, 5)
            with pytest.raises(ListeningBusy):
                await delete()
            handoff.set()
        await asyncio.wait_for(starting.wait(), 5)
        with pytest.raises(ListeningBusy):
            await delete()
        if winner == "cancel":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            with pytest.raises(ListeningBusy):
                await delete()
        produce.set()
        if winner == "after_first_piece":
            await asyncio.wait_for(reading_tail.wait(), 5)
            assert await delete()
            finish.set()
            with pytest.raises(ValueError):
                await task
            assert calls == ["start"]
            return
        if winner == "failure":
            with pytest.raises(ValueError):
                await task
        elif winner == "start":
            assert (await task).wav.content_frames > 0
        await owner.settle()
        assert await delete()
        assert calls == ["start"]
    finally:
        handoff.set()
        initialize.set()
        produce.set()
        finish.set()
        await asyncio.gather(task, return_exceptions=True)
        await owner.settle()
        await svc.wait_closed()


def wav_lengths(wav, *, riff_size, data_size, extra=b""):
    # The synthetic writer emits fmt followed by data. The optional ancillary
    # chunk moves data beyond the common 44-byte header.
    return (
        wav[:4]
        + riff_size.to_bytes(4, "little")
        + wav[8:36]
        + extra
        + wav[36:40]
        + data_size.to_bytes(4, "little")
        + wav[44:]
    )


async def fragmented_wav(wav):
    yield wav[:5]
    yield wav[5:42]
    for pos in range(42, len(wav), 8192):
        yield wav[pos : pos + 8192]


@pytest.mark.asyncio
@pytest.mark.parametrize("extra", [b"", b"JUNK\x02\x00\x00\x00\x00\x00"])
async def test_streaming_wav_unknown_lengths_match_finite_wav(extra):
    wav = mono(52200, 24000)
    finite = wav_lengths(
        wav, riff_size=len(wav) - 8 + len(extra), data_size=104400, extra=extra
    )
    streamed = wav_lengths(wav, riff_size=0xFFFFFFFF, data_size=0xFFFFFFFF, extra=extra)
    assert len(streamed) == 104444 + len(extra)
    results = []
    finite_data = wav_lengths(wav, riff_size=0xFFFFFFFF, data_size=104400, extra=extra)
    for body in (finite, streamed, finite_data):
        assembly = api().ArticleWavAssembly()
        await assembly.append(fragmented_wav(body), audio_format="wav")
        results.append(assembly.finish())
    baseline, result, known_data = results
    assert result.wav_bytes == baseline.wav_bytes == known_data.wav_bytes
    assert result.sha256 == baseline.sha256 == sha256(result.wav_bytes).hexdigest()
    with wave.open(BytesIO(result.wav_bytes), "rb") as reader:
        assert (
            reader.getnchannels(),
            reader.getsampwidth(),
            reader.getframerate(),
        ) == (2, 2, 48000)
        assert result.content_frames == 104399
        assert reader.getnframes() == result.content_frames + 12000
        reader.setpos(result.content_frames)
        assert reader.readframes(12001) == bytes(48000)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "riff,data,payload_bytes",
    [
        (0xFFFFFFFF, 0xFFFFFFFF, 0),
        (0xFFFFFFFF, 0xFFFFFFFF, 7),
        (0xFFFFFFFF, 8, 6),
        (44, 0xFFFFFFFF, 8),
        (44, 8, 6),
        (44, 10, 8),
        (44, 9, 8),
    ],
)
async def test_streaming_wav_rejects_invalid_lengths(riff, data, payload_bytes):
    wav = wav_lengths(mono(4), riff_size=riff, data_size=data)[: 44 + payload_bytes]
    with pytest.raises(ValueError, match="invalid_article_audio"):
        await api().ArticleWavAssembly().append(fragmented_wav(wav), audio_format="wav")


@pytest.mark.asyncio
async def test_streaming_wav_charges_retained_pcm_before_reading_more(monkeypatch):
    wav = mono(1000, 24000)
    # This allowance holds one converted copy and the silent tail, not two.
    assembly = api().ArticleWavAssembly(limit=60000)
    await assembly.append(fragmented_wav(wav), audio_format="wav")
    retained = assembly.size
    assert retained > 0
    streamed = wav_lengths(wav, riff_size=0xFFFFFFFF, data_size=0xFFFFFFFF)

    def unexpected_read(*args):
        pytest.fail("read decoded PCM before reserving aggregate conversion space")

    monkeypatch.setattr(wave.Wave_read, "readframes", unexpected_read)
    with pytest.raises(ValueError, match="article_audio_limit"):
        await assembly.append(fragmented_wav(streamed), audio_format="wav")
    assert assembly.size == retained


@pytest.mark.asyncio
@pytest.mark.parametrize("data", [b"NOT_A_RIFF_WAV_HEADER_DATA", mono()[:30]])
async def test_corrupt_wav_header_raises_invalid_article_audio(data):
    with pytest.raises(ValueError, match="invalid_article_audio"):
        await (
            api().ArticleWavAssembly().append(fragmented_wav(data), audio_format="wav")
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "width,channels,rate", [(2, 1, 24000), (3, 2, 44100), (1, 1, 8000)]
)
async def test_windowed_conversion_matches_one_whole_conversion(width, channels, rate):
    import audioop

    frames = rate * 2 + 37
    raw = bytes((i * 7 + i // 251) % 256 for i in range(frames * channels * width))
    dst = BytesIO()
    with wave.open(dst, "wb") as wav:
        wav.setparams((channels, width, rate, frames, "NONE", ""))
        wav.writeframes(raw)
    whole = audioop.bias(raw, 1, -128) if width == 1 else raw
    if width != 2:
        whole = audioop.lin2lin(whole, width, 2)
    expected, _ = audioop.ratecv(whole, 2, channels, rate, 48000, None)
    if channels == 1:
        expected = audioop.tostereo(expected, 2, 1, 1)
    assembly = api().ArticleWavAssembly()
    await assembly.append(fragmented_wav(dst.getvalue()), audio_format="wav")
    result = assembly.finish()
    assert result.wav_bytes[44 : 44 + result.content_frames * 4] == expected


@pytest.mark.asyncio
async def test_real_speech_lengths_fit_until_the_saved_file_limit():
    """An 1,800-character request is about two minutes of 24 kHz speech."""
    mod = api()
    two_minutes = mono(120 * 24000, 24000)
    assembly = mod.ArticleWavAssembly()
    for _ in range(2):
        await assembly.append(fragmented_wav(two_minutes), audio_format="wav")
    # 15 characters a second is 30 minutes; 13 still fits the file, 12.5 does not.
    assembly.check_projection(3600, 27000)
    assembly.check_projection(240 * 13, 27000)
    with pytest.raises(ValueError, match="article_audio_limit"):
        assembly.check_projection(3000, 27000)
    assert assembly.finish().content_frames == pytest.approx(240 * 48000, abs=4)


def test_overlong_text_is_refused_before_any_request():
    mod = api()
    mod._check_length(27000, 1.0)
    mod._check_length(54000, 2.0)
    for characters, speed in [(27001, 1.0), (13501, 0.5)]:
        with pytest.raises(ValueError, match="article_audio_limit"):
            mod._check_length(characters, speed)
    assert mod._speech_length("ab 漢字。") == 3 + 3 * 3


@pytest.mark.parametrize(
    "free,qualified,code",
    [
        (10**9, True, None),
        (999, True, "article_audio_disk_full"),
        (10**9, False, "article_audio_effects_unqualified"),
    ],
)
def test_storage_is_checked_without_writing(
    tmp_path, monkeypatch, free, qualified, code
):
    from tldw_chatbook.Subscriptions import article_audio_assets as mod

    def effects(parent):
        if not qualified:
            raise OSError("regular_file_effects_unqualified")

    monkeypatch.setattr(mod, "require_regular_file_effects", effects)
    monkeypatch.setattr(
        mod.shutil, "disk_usage", lambda path: SimpleNamespace(free=free)
    )
    root = tmp_path / "profile"
    root.mkdir()
    assets = mod.ArticleAudioAssets(None, profile_data_root=root)
    if code is None:
        assets.require_storage(1000)
    else:
        with pytest.raises(mod.ArticleAudioError, match=code):
            assets.require_storage(1000)
    assert not list(root.iterdir())


@pytest.mark.asyncio
async def test_unusable_storage_is_refused_before_any_reservation(
    tmp_path, monkeypatch
):
    mod = api()
    voice = FrozenVoice("openai", "tts-1", "alloy")
    entry = SimpleNamespace(text="Saved. " * 15, voice=voice, artifact=None)
    store = SimpleNamespace(
        _authority=lambda *_: None,
        current_entry=lambda *_, **__: (entry, "image"),
        reserve_audio=lambda *_, **__: pytest.fail("reserved speech it cannot store"),
    )
    sizes = []

    def full(self, size):
        sizes.append(size)
        raise mod.ArticleAudioError("article_audio_disk_full")

    monkeypatch.setattr(mod.ArticleAudioAssets, "require_storage", full)
    monkeypatch.setattr(
        mod.ArticleAudioAssets, "reuse_with_revision", lambda *_, **__: (None, 1)
    )
    owner = mod.ArticleListeningAudio(
        store, tmp_path, tts_service=object(), readiness=ready
    )
    with pytest.raises(ValueError, match="article_audio_disk_full"):
        await owner.prepare("e", expected_revision=1)
    # A voice as slow as the file limit allows needs 34.9 minutes for 30.
    slowest = mod.MAX_ARTICLE_AUDIO_BYTES / mod.MAX_ARTICLE_SECONDS
    assert sizes == [int(7 * slowest) + mod._WAV_OVERHEAD]


async def rate_limited():
    raise http_status_failure(429)
    yield b""


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "refused, reason, payments",
    [(False, "article_audio_limit", 1), (True, "speech_rate_limited", 2)],
)
async def test_a_slow_voice_is_paid_for_once_but_a_provider_refusal_can_be_retried(
    tmp_path, monkeypatch, refused, reason, payments
):
    mod = api()
    voice = FrozenVoice("openai", "tts-1", "alloy")
    entry = SimpleNamespace(text="Slow words. " * 400, voice=voice, artifact=None)
    cancelled, paid = [], []
    store = SimpleNamespace(
        _authority=lambda *_: None,
        current_entry=lambda *_, **__: (entry, "image"),
        reserve_audio=lambda *_, **__: SimpleNamespace(image="image"),
        cancel_audio=cancelled.append,
    )

    async def synthesize_effective(*, text, **_):
        paid.append(text)

        async def closed():
            pass

        response = SimpleNamespace(
            provider_id="openai",
            model_id="tts-1",
            audio_format="wav",
            byte_stream=rate_limited() if refused else fragmented_wav(mono(4000)),
            aclose=closed,
        )
        return response, SimpleNamespace(
            provider_id="openai",
            model_id="tts-1",
            voice_id="alloy",
            speed=1.0,
            response_format="wav",
            provider_options={},
        )

    async def resolved(*_, **__):
        return {}

    monkeypatch.setattr(mod, "resolve_listening_voice", resolved)
    monkeypatch.setattr(mod.ArticleAudioAssets, "require_storage", lambda *_: None)
    monkeypatch.setattr(
        mod.ArticleAudioAssets, "reuse_with_revision", lambda *_, **__: (None, 1)
    )
    monkeypatch.setattr(mod, "_PAID_TOO_LONG", set())
    # Room for the first piece, not for three more like it.
    monkeypatch.setattr(mod, "MAX_ARTICLE_AUDIO_BYTES", 250_000)
    monkeypatch.setattr(
        mod.ArticleWavAssembly.__init__, "__kwdefaults__", {"limit": 250_000}
    )
    owner = mod.ArticleListeningAudio(
        store,
        tmp_path,
        tts_service=SimpleNamespace(synthesize_effective=synthesize_effective),
        readiness=ready,
    )
    for _ in range(2):
        with pytest.raises(ValueError, match=reason):
            await owner.prepare("e", expected_revision=1)
    assert len(paid) == len(cancelled) == payments


@pytest.mark.asyncio
async def test_a_different_compatible_server_is_a_different_voice():
    mod = api()
    svc, _ = service()
    try:
        frozen = await mod.freeze_listening_voice(tts_service=svc)
        assert [dep.kind for dep in frozen.dependencies] == ["destination"]
        await mod.resolve_listening_voice(frozen, tts_service=svc)
        elsewhere = replace(
            frozen,
            dependencies=(
                mod._destination("openai", "https://speech.example/v1/audio/speech"),
            ),
        )
        with pytest.raises(ValueError, match="listening_voice_changed"):
            await mod.resolve_listening_voice(elsewhere, tts_service=svc)
    finally:
        await svc.close()
        await svc.wait_closed()


@pytest.mark.asyncio
@pytest.mark.parametrize("problem", ["busy", "locked"])
async def test_contended_cleanup_does_not_disable_later_listening(tmp_path, problem):
    """A leftover pending row is replaceable; it is not lost physical custody."""
    import sqlite3
    from types import SimpleNamespace
    from tldw_chatbook.Subscriptions.article_listening_lease import ListeningBusy

    voice = FrozenVoice("openai", "tts-1", "alloy")
    entry = SimpleNamespace(
        entry_id="e", item_id=1, text="Saved.", voice=voice, artifact=None
    )

    def cancel(claim):
        raise (
            ListeningBusy("listening_busy")
            if problem == "busy"
            else sqlite3.OperationalError("database is locked")
        )

    store = SimpleNamespace(
        db=SimpleNamespace(listening_image="image"),
        _authority=lambda *_: None,
        current_entry=lambda *_, **__: (entry, "image"),
        reserve_audio=lambda *_, **__: SimpleNamespace(image="changed"),
        cancel_audio=cancel,
    )
    owner = api().ArticleListeningAudio(
        store, tmp_path, tts_service=object(), readiness=ready
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            api().ArticleAudioAssets, "require_storage", lambda self, size: None
        )
        patch.setattr(
            api().ArticleAudioAssets,
            "reuse_with_revision",
            lambda *_, **__: (None, 1),
        )
        for _ in range(2):
            with pytest.raises(ValueError, match="listening_database_changed"):
                await owner.prepare("e", expected_revision=1)
    await owner.settle()
