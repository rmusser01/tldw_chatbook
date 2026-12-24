"""Resumable listening service contracts using the installed SQLite store."""

from importlib import import_module, util
from dataclasses import replace

import pytest

from Tests.Subscriptions.test_article_listening_store import (
    prepare,
    records as _records_fixture,
    setup_store,
)
from Tests.Subscriptions.test_article_audio_assets import native_effects, publish
from tldw_chatbook.Backup_Recovery.native_files import create_private_directory
from tldw_chatbook.Subscriptions.article_audio_assets import ArticleAudio
from tldw_chatbook.TTS.audio_output_ownership import AudioOutputOwnership
from tldw_chatbook.TTS.controlled_wav_playback import (
    CompletionKind,
    PlaybackCompletion,
    RetainedWav,
)
from tldw_chatbook.TTS.controlled_wav_progress import ProgressObservation
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock
from contextlib import asynccontextmanager
import os
import sqlite3
import subprocess
import sys
import time
from uuid import uuid4

records = _records_fixture


class RowAudio:
    """Attach saved audio rows without the Windows-only file layer."""

    def __init__(self, store, root, *, lease=None, **_):
        self.store, self.root, self.lease = store, root, lease
        self.attached_session = self.progress = None

    def revoke(self):
        return True

    async def settle(self):
        pass

    async def prepare(self, entry_id, *, expected_revision, **_):
        store = self.store
        self.attached_session = None
        entry, _image = store.current_entry(
            entry_id, expected_revision=expected_revision, authority=store._authority()
        )
        generation = entry.artifact
        if generation is None:
            generation = store.find_reusable(entry_id)[0]
            self.attached_session = store.attach_audio(
                entry_id,
                generation,
                expected_revision=expected_revision,
                lease=self.lease,
            )
        (row,) = store.audio_inventory(generation)
        return ArticleAudio(
            generation,
            row["item_id"],
            RetainedWav(
                self.root / row["file_key"],
                row["sha256"],
                row["sample_rate"],
                row["content_frames"],
                row["file_frames"],
            ),
            row["byte_size"],
        )


if os.name != "nt":

    def publish(store, session, root, entry, *, frames=8):
        """Save the rows that publishing a real file would leave."""
        with store.db.transaction() as c:
            generation = c.execute(
                "INSERT INTO article_audio(file_key,item_id,profile,speech_hash,"
                "converter,voice_hash,dependency_hash,status,sha256,sample_rate,"
                "content_frames,file_frames,byte_size,last_used,created_at) "
                "SELECT ?,item_id,?,speech_hash,converter,voice_hash,dependency_hash,"
                "'ready',?,48000,?,?,?,unixepoch(),unixepoch() "
                "FROM listening_entries WHERE entry_id=?",
                (
                    uuid4().hex + ".wav",
                    session.authority.profile,
                    "a" * 64,
                    frames,
                    frames + 12000,
                    (frames + 12000) * 4 + 44,
                    entry.entry_id,
                ),
            ).lastrowid
        store.attach_audio(
            entry.entry_id, generation, expected_revision=session.revision
        )

    @pytest.fixture(autouse=True)
    def row_audio(monkeypatch):
        monkeypatch.setattr(
            "tldw_chatbook.Subscriptions.article_listening_audio.ArticleListeningAudio",
            RowAudio,
        )


class Output:
    def __init__(self):
        self.owner = AudioOutputOwnership()
        self.runs = []
        self.started = asyncio.Queue()

    async def prepare(self, wav, bookmark, *, before_release):
        run = Run(wav, bookmark, before_release, self.started)
        self.runs.append(run)
        return run

    async def acquire(self, ticket, run, current):
        assert current()
        return await self.owner.acquire("watchlists", run.retire, intent=ticket)


class Run:
    def __init__(self, wav, bookmark, before_release, starts):
        self.wav = wav
        self.bookmark = bookmark
        self.before_release = before_release
        self.starts = starts
        self.completion = asyncio.get_running_loop().create_future()
        self.lease = None
        self.already_at_end = bookmark.frame == wav.content_frames

    async def start(self, lease):
        assert lease.authorizes(self.retire)
        self.lease = lease
        self.starts.put_nowait(self)

    def position(self):
        return ProgressObservation(self.bookmark.frame, 1, self.lease.generation)

    async def finish(self, kind):
        result = PlaybackCompletion(
            kind,
            "interrupted" if kind == CompletionKind.STOPPED else "natural",
            self.bookmark,
            self.lease.generation if self.lease else None,
            None,
        )
        await self.before_release(result)
        if self.lease:
            self.lease.release()
        self.completion.set_result(result)
        return True

    def retire(self):
        return self.finish(CompletionKind.STOPPED)


def test_native_predecessor_format_is_strict_and_empty_is_legacy():
    name = "tldw_chatbook.Subscriptions.article_playback_receipt"
    assert util.find_spec(name), "missing private process predecessor format"
    codec = import_module(name)
    record = codec.encode_predecessor(123, 987654321)
    assert codec.decode_predecessor(record) == (123, 987654321)
    assert codec.decode_predecessor(b"") is None
    for invalid in (record[:-1], record + b"x", b"x" + record[1:]):
        with pytest.raises(ValueError):
            codec.decode_predecessor(invalid)


def service_type():
    name = "tldw_chatbook.Subscriptions.article_listening_service"
    assert util.find_spec(name), "missing app-owned resumable listening service"
    return import_module(name).ArticleListeningService


@pytest.mark.asyncio
async def test_restore_is_paused_and_server_cannot_read_local_item(records):
    _, binding, store, voice = setup_store(records)
    old = store.replace_session(
        prepare(store, binding[0], voice, brief=True), expected_revision=None
    )
    speech_calls = []

    async def forbidden_voice():
        speech_calls.append(1)
        raise AssertionError("restoration must not resolve speech")

    service = service_type()(
        store,
        records.db_path.parent,
        freeze_voice=forbidden_voice,
        authorize=lambda: binding[0],
    )
    try:
        await service.restore()
        assert service.snapshot().phase == "paused"
        assert service.snapshot().queue_count == 2
        await service.listen("server:watchlist_item:1", runtime_backend="local")
        await service.listen("local:watchlist_item:1", runtime_backend="server")
        assert not speech_calls
        assert store.load_session() == old
    finally:
        await service.close()


@native_effects
@pytest.mark.asyncio
@pytest.mark.parametrize("late", [False, True])
async def test_pending_article_uses_legacy_tts_admission_and_long_asset_holder(
    records, tmp_path, late
):
    from Tests.Subscriptions.test_article_listening_audio import mono, _snapshot
    from tldw_chatbook.Subscriptions.article_listening_audio import (
        freeze_listening_voice,
    )
    from tldw_chatbook.TTS.adapter_registry import TTSAdapterRegistry
    from tldw_chatbook.TTS.adapter_types import TTSProviderDescriptor, TTSProviderSpec
    from tldw_chatbook.TTS.legacy_bridge import LegacyBackendHost, LegacyTTSAdapter
    from tldw_chatbook.TTS.legacy_catalogs import legacy_catalog
    from tldw_chatbook.TTS.TTS_Generation import TTSService

    _, binding, store, _ = setup_store(records)
    requests = []
    entered, finish = asyncio.Event(), asyncio.Event()

    async def stream(request):
        requests.append(1)
        if late and len(requests) == 1:
            entered.set()
            await finish.wait()
        yield mono()

    backend = SimpleNamespace(
        set_progress_callback=lambda _: None, generate_speech_stream=stream
    )
    manager = SimpleNamespace(
        get_backend=AsyncMock(return_value=backend), close_all_backends=AsyncMock()
    )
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
    tts = TTSService(
        TTSAdapterRegistry(specs=(spec,), aliases={}),
        preferences_snapshot=_snapshot(
            provider_id="openai", model_id="tts-1", voice_mode="exact", voice_id="alloy"
        ),
    )

    async def speech(voice):
        return tts, None

    output = Output()
    root = tmp_path / "private"
    create_private_directory(root)
    service = service_type()(
        store,
        root,
        freeze_voice=lambda: freeze_listening_voice(tts_service=tts),
        speech_services=speech,
        authorize=lambda: binding[0],
        output=output.owner,
        prepare_output=output.prepare,
        acquire_output=output.acquire,
    )

    async def reported_error(expected):
        async with asyncio.timeout(4):
            while service.snapshot().phase == "preparing":
                await asyncio.sleep(0.01)
        assert service.snapshot().error == expected

    try:
        await service.restore()
        await service.listen("local:watchlist_item:1", runtime_backend="local")
        if late:
            await asyncio.wait_for(entered.wait(), 12)
            await asyncio.wait_for(service.stop(), 2)
            await service.resume()
            await asyncio.sleep(0.05)
            assert service.snapshot().phase == "preparing" and requests == [1]
            assert output.started.empty()
            finish.set()
        player = await asyncio.wait_for(output.started.get(), 12)
        assert requests == ([1, 1] if late else [1])
        assert store.load_session().foreground.artifact is not None
        assert service.snapshot().total_chunks == 1
        await service.stop()
        if not late:
            player.wav.path.unlink()
            await service.resume()
            await reported_error("article_audio_missing")
            assert "regenerate" in service.snapshot().actions
            assert requests == [1]
            await service.retry(regenerate=True)
            await asyncio.wait_for(output.started.get(), 12)
            assert requests == [1, 1]
    finally:
        finish.set()
        await service.close()
        await tts.wait_closed()


@pytest.mark.asyncio
async def test_interruption_checkpoints_queue_and_returns_after_natural_completion(
    records, tmp_path
):
    _, binding, store, voice = setup_store(records)
    from tldw_chatbook.Subscriptions.article_speech import CONVERTER, prepare_saved_text

    queue = store.prepare_brief(
        1,
        authority=binding[0],
        voice=voice,
        converter=CONVERTER,
        prepare_text=prepare_saved_text,
    )
    session = store.replace_session(queue, expected_revision=None)
    root = tmp_path / "private"
    create_private_directory(root)
    for entry in session.queue:
        publish(store, store.load_session(), root, entry, frames=480)

    async def freeze():
        return voice

    output = Output()
    service = service_type()(
        store,
        root,
        freeze_voice=freeze,
        authorize=lambda: binding[0],
        output=output.owner,
        prepare_output=output.prepare,
        acquire_output=output.acquire,
    )

    async def next_run():
        return await asyncio.wait_for(output.started.get(), 5)

    try:
        await service.restore()
        await service.resume()
        first = await next_run()
        first.bookmark = replace(first.bookmark, frame=80)
        await service.listen("local:watchlist_item:1", runtime_backend="local")
        second = await next_run()
        assert store.load_session().queue[0].bookmark.frame == 80
        assert store.load_session().resume_queue
        await service.listen("local:watchlist_item:1", runtime_backend="local")
        assert len(output.runs) == 2
        await second.finish(CompletionKind.NATURAL)
        returned = await next_run()
        assert returned.bookmark.frame == 80
        assert store.load_session().foreground is None
        await service.stop()
        assert service.snapshot().phase == "paused"
    finally:
        await service.close()


@asynccontextmanager
async def saved_service(records, root, *, pending=False):
    from tldw_chatbook.Subscriptions.article_speech import CONVERTER, prepare_saved_text

    _, binding, store, voice = setup_store(records)
    queue = store.prepare_brief(
        1,
        authority=binding[0],
        voice=voice,
        converter=CONVERTER,
        prepare_text=prepare_saved_text,
    )
    session = store.replace_session(queue, expected_revision=None)
    create_private_directory(root)
    if not pending:
        for entry in session.queue:
            publish(store, store.load_session(), root, entry, frames=480)
    output = Output()
    service = service_type()(
        store,
        root,
        freeze_voice=AsyncMock(return_value=voice),
        authorize=lambda: binding[0],
        output=output.owner,
        prepare_output=output.prepare,
        acquire_output=output.acquire,
    )
    try:
        await service.restore()
        yield service, store, binding, output
    finally:
        await service.close()


async def started(output):
    return await asyncio.wait_for(output.started.get(), 6)


@pytest.mark.asyncio
@pytest.mark.parametrize("cutover", ["prepared", "denied", "granted"])
async def test_unstarted_retirement_retains_run_holder_and_exact_grant(
    records, tmp_path, cutover
):
    from tldw_chatbook.Subscriptions.article_listening_lease import ListeningBusy
    from tldw_chatbook.TTS.audio_output_ownership import OutputBlocked

    root = tmp_path / "private"
    async with saved_service(records, root) as (service, store, _, output):
        retired = asyncio.Event()
        allow_retirement = False
        attempts = []
        grants = []

        async def retire():
            retired.set()
            return allow_retirement

        async def prepare(*args, **kwargs):
            attempts.append(1)
            if cutover == "prepared":
                output.owner.begin_intent()
            return SimpleNamespace(
                already_at_end=False,
                retire=retire,
                completion=asyncio.get_running_loop().create_future(),
            )

        async def admit(ticket, run, current):
            assert current()
            if cutover == "denied":
                return None
            grant = await output.owner.acquire("watchlists", run.retire, intent=ticket)
            grants.append(grant)
            output.owner.begin_intent()
            return grant

        service._prepare_output, service._acquire_output = prepare, admit
        try:
            await service.resume()
            attempt = service._active
            await asyncio.wait_for(retired.wait(), 5)
            await attempt.task
            assert service.snapshot().phase == "retiring"
            assert service._active is attempt and attempt.run is not None
            assert service.snapshot().error == "player_retirement_unconfirmed"
            if cutover == "granted":
                assert grants == [attempt.lease] and output.owner.blocked
                with pytest.raises(OutputBlocked):
                    await output.owner.acquire("other", AsyncMock(return_value=True))
                assert output.owner.owner == "watchlists"
            await service.retry()
            with pytest.raises(ListeningBusy):
                await service.clear()
            with pytest.raises(ListeningBusy):
                records.delete_article(1)
            assert (
                attempts == [1]
                and store.load_session()
                and records.get_item_status(1) == "new"
            )
        finally:
            allow_retirement = True
        await service.stop()
        assert output.owner.owner is None and service.snapshot().phase == "paused"
        service._prepare_output, service._acquire_output = (
            output.prepare,
            output.acquire,
        )
        await service.retry()
        await started(output)


@pytest.mark.asyncio
async def test_stop_waits_for_inflight_output_preparation_to_return_its_pins(
    records, tmp_path
):
    from tldw_chatbook.Subscriptions.article_listening_lease import ListeningBusy

    async with saved_service(records, tmp_path / "private") as (service, _, _, _):
        entered, finish, settled = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def retire():
            return settled.is_set()

        async def prepare(*args, **kwargs):
            entered.set()
            await finish.wait()
            return SimpleNamespace(
                already_at_end=False,
                retire=retire,
                completion=asyncio.get_running_loop().create_future(),
            )

        service._prepare_output = prepare
        try:
            await service.resume()
            await asyncio.wait_for(entered.wait(), 5)
            stopping = asyncio.create_task(service.stop())
            await asyncio.sleep(0)
            assert not stopping.done() and service._active is not None
            finish.set()
            with pytest.raises(ListeningBusy, match="player_retirement_unconfirmed"):
                await stopping
            assert (
                service.snapshot().phase == "retiring" and service._active is not None
            )
        finally:
            finish.set()
            settled.set()
        await service.stop()
        assert service.snapshot().phase == "paused"


@pytest.mark.asyncio
@pytest.mark.parametrize("playing", [True, False])
async def test_two_foregrounds_keep_original_bookmark_and_return_policy(
    records, tmp_path, playing
):
    async with saved_service(records, tmp_path / "root") as (service, store, _, output):
        await service.resume()
        first = await started(output)
        first.bookmark = replace(first.bookmark, frame=109)
        if not playing:
            await service.pause()
        await service.listen("local:watchlist_item:1", runtime_backend="local")
        second = await started(output)
        second.bookmark = replace(second.bookmark, frame=31)
        await service.listen("local:watchlist_item:2", runtime_backend="local")
        third = await started(output)
        assert third.bookmark.frame == 0 and third.wav.sha256 == first.wav.sha256
        assert store.load_session().queue[0].bookmark.frame == 109
        assert store.load_session().resume_queue is playing
        await service.skip()
        assert store.load_session().foreground is None
        if playing:
            assert (await started(output)).bookmark.frame == 109
        else:
            assert service.snapshot().phase == "paused"
            assert output.started.empty()
        assert records.get_item_status(1) == records.get_item_status(2) == "new"


@pytest.mark.asyncio
async def test_stop_in_padding_exact_end_manual_resume_and_failure_do_not_return(
    records, tmp_path
):
    async with saved_service(records, tmp_path / "root") as (service, store, _, output):
        await service.resume()
        await started(output)
        await service.listen("local:watchlist_item:1", runtime_backend="local")
        fg = await started(output)
        fg.bookmark = replace(fg.bookmark, frame=fg.wav.content_frames)
        await service.stop()
        assert store.load_session().foreground.bookmark.frame == fg.wav.content_frames
        await service.resume()
        await asyncio.wait_for(service._active.task, 5)
        assert service.snapshot().phase == "paused"
        assert service.snapshot().actions == {"stop", "skip", "clear"}
        assert store.load_session().foreground.item_id == 1 and output.started.empty()
        await service.skip()
        back = await started(output)
        await back.finish(CompletionKind.FAILED)
        assert service.snapshot().phase == "paused"
        assert store.load_session().cursor == 0


@pytest.mark.asyncio
async def test_policy_away_and_back_fences_physical_owner_and_adopts_saved_roles(
    records, tmp_path
):
    async with saved_service(records, tmp_path / "root") as (
        service,
        store,
        binding,
        output,
    ):
        await service.resume()
        old = await started(output)
        old.bookmark = replace(old.bookmark, frame=90)
        binding[0] = replace(binding[0], policy_epoch=8)
        service.policy_changed()
        binding[0] = replace(binding[0], policy_epoch=9)
        service.policy_changed()
        await asyncio.wait_for(service._retiring_task, 5)
        assert store.load_session().authority.policy_epoch == 7
        assert store.load_session().queue[0].bookmark.frame == 90
        await service.resume()
        assert (await started(output)).bookmark.frame == 90
        assert store.load_session().authority.policy_epoch == 9


@pytest.mark.asyncio
async def test_foreground_survives_brief_delete_and_second_instance_cannot_mutate(
    records, tmp_path
):
    async with saved_service(records, tmp_path / "root") as (
        service,
        store,
        binding,
        output,
    ):
        await service.resume()
        await started(output)
        await service.listen("local:watchlist_item:1", runtime_backend="local")
        fg = await started(output)
        fg.bookmark = replace(fg.bookmark, frame=123)
        other = service_type()(
            store,
            tmp_path / "root",
            freeze_voice=AsyncMock(),
            authorize=lambda: binding[0],
        )
        await other.restore()
        assert other.snapshot().error == "listening_busy"
        assert other.snapshot().actions == {"retry"}
        await other.retry()
        assert other.snapshot().error == "listening_busy" and other._active is None
        await other.close()
        await service.delete_brief(1)
        assert service.snapshot().phase == "paused"
        assert (
            not store.load_session().queue
            and store.load_session().foreground.bookmark.frame == 123
        )
        await service.delete_article(1)
        assert service.snapshot().current_title is None
        assert store.load_session().foreground.item_id is None


@pytest.mark.asyncio
async def test_foreign_audio_transfer_commits_before_successor_gets_lease(
    records, tmp_path
):
    async with saved_service(records, tmp_path / "root") as (service, store, _, output):
        await service.resume()
        old = await started(output)
        old.bookmark = replace(old.bookmark, frame=55)
        other = await output.owner.acquire("test-other", AsyncMock(return_value=True))
        assert store.load_session().queue[0].bookmark.frame == 55
        assert service.snapshot().phase == "paused"
        other.release()


@pytest.mark.skipif(os.name != "nt", reason="Windows NTFS process witness")
def test_live_predecessor_refuses_and_dead_predecessor_waits_device_settle(records):
    import _winapi
    from tldw_chatbook.TTS._controlled_wav_windows import _creation_time
    from tldw_chatbook.Subscriptions.article_listening_lease import ListeningBusy

    _, _, store, _ = setup_store(records)
    with store.session_lease(records.db_path.parent) as lease:
        child = subprocess.Popen(
            [sys.executable, "-B", "-c", "import sys; sys.stdin.read()"],
            stdin=subprocess.PIPE,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        try:
            lease.seal_predecessor(child.pid, _creation_time(int(child._handle)))
            with pytest.raises(ListeningBusy, match="previous_player_unconfirmed"):
                lease.recover_predecessor()
            child.stdin.close()
            assert child.wait(10) == 0
            assert (
                _winapi.WaitForSingleObject(int(child._handle), 0)
                == _winapi.WAIT_OBJECT_0
            )
            after_death = time.monotonic()
            lease.recover_predecessor()
            assert time.monotonic() - after_death >= 0.250
            assert lease._read_predecessor() is None
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(10)


@pytest.mark.asyncio
async def test_stopping_during_slow_admission_preserves_previous_queue(
    records, tmp_path
):
    async with saved_service(records, tmp_path / "root") as (service, store, _, output):
        old = store.load_session()
        waiting, finish = asyncio.Event(), asyncio.Event()

        async def delayed_voice():
            waiting.set()
            await finish.wait()
            return old.voice

        service._freeze_voice = delayed_voice
        pending = asyncio.create_task(
            service.listen("local:watchlist_item:1", runtime_backend="local")
        )
        await asyncio.wait_for(waiting.wait(), 2)
        try:
            await asyncio.wait_for(service.stop(), 1)
        finally:
            finish.set()
            await pending
        assert store.load_session() == old
        assert not output.runs


@pytest.mark.asyncio
async def test_revision_targets_exact_service_even_for_equal_reopened_sqlite_revision(
    records, tmp_path
):
    async with saved_service(records, tmp_path / "root") as (first, store, binding, _):
        stale = first.snapshot().revision
        await first.close()
        other = service_type()(
            store,
            tmp_path / "root",
            freeze_voice=AsyncMock(),
            authorize=lambda: binding[0],
        )
        try:
            await other.restore()
            current = other.snapshot().revision
            assert current.revision == stale.revision and current != stale
            await other.clear(expected_revision=stale)
            assert store.load_session() is not None
            await other.clear(expected_revision=current)
            assert store.load_session() is None
        finally:
            await other.close()


@pytest.mark.asyncio
async def test_clock_coalescing_and_exact_terminal_flush(records, tmp_path):
    async with saved_service(records, tmp_path / "root") as (service, store, _, output):
        await service.resume()
        rendered = service.snapshot().revision
        player = await started(output)
        a = service._active
        due = a.next_checkpoint
        player.bookmark = replace(player.bookmark, frame=100)
        await service._save_progress(a, due - 0.1)
        assert store.load_session().queue[0].bookmark.frame == 0
        await service._save_progress(a, due)
        assert store.load_session().queue[0].bookmark.frame == 100
        player.bookmark = replace(player.bookmark, frame=150)
        await service._save_progress(a, due + 0.9)
        assert store.load_session().queue[0].bookmark.frame == 100
        await service.stop(expected_revision=rendered)
        assert store.load_session().queue[0].bookmark.frame == 150
        await service._save_progress(a, due + 2)
        assert store.load_session().queue[0].bookmark.frame == 150


@pytest.mark.asyncio
async def test_rendered_skip_cannot_advance_the_next_entry_but_session_stop_can(
    records, tmp_path
):
    async with saved_service(records, tmp_path / "root") as (service, store, _, output):
        await service.resume()
        first = await started(output)
        rendered = service.snapshot().revision
        await first.finish(CompletionKind.NATURAL)
        second = await started(output)
        await service.skip(expected_revision=rendered)
        assert not second.completion.done() and store.load_session().cursor == 1
        await service.stop(expected_revision=rendered)
        assert second.completion.done() and service.snapshot().phase == "paused"


@pytest.mark.asyncio
async def test_large_selection_validates_replacement_and_replay_resets_bookmarks(
    records, tmp_path
):
    from tldw_chatbook.Subscriptions.article_speech import CONVERTER, prepare_saved_text

    m, binding, store, voice = setup_store(records)
    with records.transaction() as c:
        c.executemany(
            "INSERT INTO subscription_items(id,subscription_id,url,title,content) VALUES (?,1,?,'title','saved')",
            [(i, str(i)) for i in range(4, 65)],
        )
        c.executemany(
            "INSERT INTO briefing_items(briefing_id,item_id,live_item_id,source_id,cited,citation_position,provenance_version) VALUES(1,?,?,1,1,?,2)",
            [(i, i, i - 2) for i in range(4, 65)],
        )
        c.execute(
            "INSERT INTO briefings(id,watchlist_id,status,body_markdown) VALUES (2,1,'complete','[item 3]')"
        )
    candidate = store.prepare_brief(
        1,
        authority=binding[0],
        voice=voice,
        converter=CONVERTER,
        prepare_text=prepare_saved_text,
    )
    session = store.replace_session(candidate, expected_revision=None)
    assert len(session.queue) == 63 and session.queue[-1].item_id == 64
    root = tmp_path / "root"
    create_private_directory(root)
    for e in session.queue[:3]:
        publish(store, store.load_session(), root, e, frames=480)
    session = store.load_session()
    for e in session.queue[:3]:
        session = store.checkpoint(
            m.ListeningCheckpoint(
                session.authority,
                session.incarnation,
                session.playback_generation,
                62,
                False,
                "completed",
                ((e.entry_id, replace(e.bookmark, frame=140)),),
            ),
            expected_revision=session.revision,
        )
    output = Output()
    service = service_type()(
        store,
        root,
        freeze_voice=AsyncMock(return_value=voice),
        authorize=lambda: binding[0],
        output=output.owner,
        prepare_output=output.prepare,
        acquire_output=output.acquire,
    )
    try:
        await service.restore()
        assert service.snapshot().phase == "completed"
        assert (
            await service.preview_brief(1, runtime_backend="local")
        ).playable_count == 63
        with pytest.raises(m.ListeningConflict, match="no_playable_articles"):
            await service.play_brief(2, runtime_backend="local", replace=True)
        assert store.load_session() == session
        await service.resume()
        assert not output.runs
        await service.play_again()
        await started(output)
        restored = store.load_session()
        assert restored.cursor == 0 and [
            e.bookmark.frame for e in restored.queue[:3]
        ] == [0, 0, 0]
    finally:
        await service.close()


@pytest.mark.asyncio
async def test_policy_revoked_during_foreground_transfer_still_flushes_original_owner(
    records, tmp_path
):
    async with saved_service(records, tmp_path / "root") as (
        service,
        store,
        binding,
        output,
    ):
        await service.resume()
        original = await started(output)
        original.bookmark = replace(original.bookmark, frame=99)
        before = original.before_release
        refused_terminal = []

        async def switch_at_retirement(result):
            original.before_release = before
            binding[0] = replace(binding[0], policy_epoch=binding[0].policy_epoch + 1)
            service.policy_changed()
            try:
                await before(result)
            except Exception:
                refused_terminal.append(True)
                raise

        original.before_release = switch_at_retirement
        await service.listen("local:watchlist_item:1", runtime_backend="local")
        await asyncio.wait_for(service._retiring_task, 5)
        assert not refused_terminal, (
            "physically retired output failed to checkpoint after authority changed"
        )
        saved = store.load_session()
        assert saved.foreground is None and saved.queue[0].bookmark.frame == 99
        assert saved.authority.policy_epoch == 7 and not saved.resume_queue
        assert output.started.empty()


@pytest.mark.skipif(os.name != "nt", reason="Windows exact process identity")
def test_fresh_destructive_delete_and_prune_refuse_a_live_predecessor(
    records, tmp_path
):
    import _winapi
    from tldw_chatbook.Subscriptions.article_audio_assets import ArticleAudioAssets
    from tldw_chatbook.Subscriptions.article_listening_lease import ListeningBusy
    from tldw_chatbook.TTS._controlled_wav_windows import _creation_time

    _, binding, store, voice = setup_store(records)
    # Deletes take the listening lease only when something is saved.
    store.replace_session(prepare(store, binding[0], voice), expected_revision=None)
    root = tmp_path / "private-audio"
    create_private_directory(root)
    child = subprocess.Popen(
        [sys.executable, "-B", "-c", "import sys; sys.stdin.read()"],
        stdin=subprocess.PIPE,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    try:
        with store.session_lease(root) as owner:
            owner.seal_predecessor(child.pid, _creation_time(int(child._handle)))
        # The old native DB/profile owner is gone, while the exact recorded child lives.
        with pytest.raises(ListeningBusy, match="previous_player_unconfirmed"):
            records.delete_article(1)
        with pytest.raises(ListeningBusy, match="previous_player_unconfirmed"):
            ArticleAudioAssets(store, profile_data_root=root).prune(int(time.time()))
        assert records.get_item_status(1) == "new"
        child.stdin.close()
        assert child.wait(10) == 0
        assert (
            _winapi.WaitForSingleObject(int(child._handle), 0) == _winapi.WAIT_OBJECT_0
        )
        observed = time.monotonic()
        assert records.delete_article(1)
        assert time.monotonic() - observed >= 0.250
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(10)


@pytest.mark.asyncio
@pytest.mark.parametrize("command", ["stop", "clear"])
async def test_selected_command_outlives_cancelled_observer(
    records, tmp_path, monkeypatch, command
):
    from threading import Event

    async with saved_service(records, tmp_path / "root") as (service, store, _, output):
        entered, finish = asyncio.Event(), Event()
        loop = asyncio.get_running_loop()
        if command == "stop":
            await service.resume()
            run = await started(output)
            run.bookmark = replace(run.bookmark, frame=93)
            original = run.before_release

            async def delayed(result):
                entered.set()
                await asyncio.to_thread(finish.wait, 5)
                await original(result)

            run.before_release = delayed
        else:
            original = store.clear

            def delayed(*args, **kwargs):
                loop.call_soon_threadsafe(entered.set)
                assert finish.wait(5)
                return original(*args, **kwargs)

            monkeypatch.setattr(store, "clear", delayed)
        task = asyncio.create_task(getattr(service, command)())
        try:
            await asyncio.wait_for(entered.wait(), 5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            finish.set()
        if command == "stop":
            await service.resume()
            next_run = await asyncio.wait_for(output.started.get(), 3)
            assert next_run.bookmark.frame == 93
        else:
            await service.stop()
            assert service.snapshot().phase == "empty" and store.load_session() is None


@pytest.mark.asyncio
async def test_cancelled_tentative_replacement_preserves_old_and_newer_intents(
    records, tmp_path
):
    with records.transaction() as c:
        c.execute(
            "INSERT INTO briefings(id,watchlist_id,status,body_markdown) VALUES(2,1,'complete','[item 1]')"
        )
        c.execute(
            "INSERT INTO briefing_items(briefing_id,item_id,live_item_id,source_id,cited,citation_position,provenance_version) VALUES(2,1,1,1,1,0,2)"
        )
    async with saved_service(records, tmp_path / "root") as (service, store, _, output):
        initial = store.load_session()
        entered, release = asyncio.Event(), asyncio.Event()

        async def delayed():
            entered.set()
            await release.wait()
            return initial.voice

        service._freeze_voice = delayed
        task = asyncio.create_task(
            service.play_brief(2, runtime_backend="local", replace=True)
        )
        await asyncio.wait_for(entered.wait(), 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        release.set()
        await asyncio.gather(*tuple(service._tasks))
        assert store.load_session() == initial and output.started.empty()
        await service.resume()
        await started(output)


@pytest.mark.asyncio
async def test_delete_cannot_reauthorize_after_away_and_back_during_retirement(
    records, tmp_path
):
    from tldw_chatbook.Subscriptions.article_listening_models import ListeningConflict

    async with saved_service(records, tmp_path / "root") as (
        service,
        store,
        binding,
        output,
    ):
        await service.resume()
        run = await started(output)
        run.bookmark = replace(run.bookmark, frame=77)
        before = run.before_release
        authorize = service._authorize

        async def switch(result):
            run.before_release = before

            def server():
                raise ListeningConflict("local_listening_authority_required")

            service._authorize = server
            service.policy_changed()
            binding[0] = replace(binding[0], policy_epoch=binding[0].policy_epoch + 2)
            service._authorize = authorize
            service.policy_changed()
            await before(result)

        run.before_release = switch
        with pytest.raises(ListeningConflict):
            await service.delete_source(1)
        await service._retiring_task
        assert store.load_session().queue[0].bookmark.frame == 77
        assert records.get_item_status(2) == "new"


@pytest.mark.asyncio
async def test_paused_skip_completes_suffix_and_restored_brief_guidance(
    records, tmp_path
):
    with records.transaction() as c:
        c.execute("UPDATE subscription_items SET content='' WHERE id=1")
        c.execute(
            "INSERT INTO briefings(id,watchlist_id,status,body_markdown) VALUES(2,1,'complete','[item 2]')"
        )
    root = tmp_path / "root"
    _, binding, store, voice = setup_store(records)
    from tldw_chatbook.Subscriptions.article_speech import CONVERTER, prepare_saved_text

    cand = store.prepare_brief(
        1,
        authority=binding[0],
        voice=voice,
        converter=CONVERTER,
        prepare_text=prepare_saved_text,
    )
    saved = store.replace_session(cand, expected_revision=None)
    assert saved.queue[-1].unavailable_reason
    create_private_directory(root)
    publish(store, saved, root, saved.queue[0], frames=480)

    async def unavailable():
        raise ValueError("listening_voice_unavailable")

    def instance():
        return service_type()(
            store, root, freeze_voice=unavailable, authorize=lambda: binding[0]
        )

    service = instance()
    try:
        await service.restore()
        await service.skip()
        assert service.snapshot().phase == "completed"
        assert (
            store.load_session().queue[-1].unavailable_reason
            == saved.queue[-1].unavailable_reason
        )
    finally:
        await service.close()
    service = instance()
    try:
        await service.restore()
        assert service.snapshot().phase == "completed"
        assert (
            await service.preview_brief(1, runtime_backend="local")
        ).action == "play_again"
        assert (
            await service.preview_brief(2, runtime_backend="local")
        ).action == "replace"
        await service.play_brief(1, runtime_backend="local")
        assert service.snapshot().error is None
    finally:
        await service.close()


@pytest.mark.asyncio
async def test_restored_brief_guidance_preserves_resume_and_foreground(
    records, tmp_path
):
    async with saved_service(records, tmp_path / "root") as (service, store, _, output):

        async def unavailable():
            raise ValueError("listening_voice_unavailable")

        freeze = service._freeze_voice
        service._freeze_voice = unavailable
        assert (
            await service.preview_brief(1, runtime_backend="local")
        ).action == "resume"
        await service.play_brief(1, runtime_backend="local")
        assert (
            service.snapshot().error is None and "resume" in service.snapshot().actions
        )
        service._freeze_voice = freeze
        await service.listen("local:watchlist_item:1", runtime_backend="local")
        await started(output)
        await service.stop()
        await service.close()
        restored = service_type()(
            store, service.root, freeze_voice=unavailable, authorize=service._authorize
        )
        try:
            await restored.restore()
            assert (
                await restored.preview_brief(1, runtime_backend="local")
            ).action == "resume_foreground"
            assert (
                restored.snapshot().current_title
                and restored.snapshot().suspended_title
            )
        finally:
            await restored.close()


def _probe_uncertain_preparation(channel, db_path, root, failure):
    """The synthetic ambiguous owner lives until the parent terminates this process."""
    from contextlib import closing
    from unittest.mock import patch
    from tldw_chatbook.DB.Subscriptions_DB import SubscriptionsDB
    from tldw_chatbook.Subscriptions.article_listening_lease import ListeningBusy
    from tldw_chatbook.TTS import controlled_wav_profile as profile
    from tldw_chatbook.TTS import _controlled_wav_windows as windows

    class UncertainPin:
        def close(self):
            return False

    async def probe():
        with closing(SubscriptionsDB(db_path)) as db:
            _, binding, store, _ = setup_store(db)
            output = Output()
            service = service_type()(
                store,
                root,
                freeze_voice=AsyncMock(),
                authorize=lambda: binding[0],
                output=output.owner,
                acquire_output=output.acquire,
                speech_services=AsyncMock(side_effect=AssertionError),
            )
            validation = (
                profile.ControlledWavError("invalid_retained_wave")
                if failure == "validation"
                else None
            )
            with (
                patch.object(
                    profile,
                    "_pin_executable",
                    return_value=(root / "synthetic.exe", UncertainPin()),
                ),
                patch.object(profile, "WindowsReadPin", UncertainPin),
                patch.object(profile, "_validate", side_effect=validation),
                patch.object(windows, "check_contained_version"),
            ):
                await service.restore()
                await service.resume()
                await asyncio.wait_for(service._active.task, 7)
                blocked = service.snapshot().phase == "retiring"
                for operation in (service.clear, service.stop):
                    try:
                        await operation()
                    except ListeningBusy:
                        pass
                    else:
                        blocked = False
                await service.retry()
                try:
                    db.delete_article(1)
                except ListeningBusy:
                    pass
                else:
                    blocked = False
                channel.send(
                    (
                        "checked",
                        blocked
                        and output.started.empty()
                        and store.load_session() is not None,
                    )
                )
                await asyncio.Event().wait()

    try:
        asyncio.run(probe())
    except BaseException as exc:
        channel.send(("error", type(exc).__name__))


@pytest.mark.skipif(os.name != "nt", reason="qualified Windows preparation boundary")
@pytest.mark.parametrize("failure", ["validation", "eof", "readiness"])
def test_actual_preparation_refusal_retains_private_owner(records, tmp_path, failure):
    import multiprocessing
    from tldw_chatbook.Subscriptions.article_listening_models import ListeningCheckpoint

    _, binding, store, voice = setup_store(records)
    from tldw_chatbook.Subscriptions.article_speech import CONVERTER, prepare_saved_text

    candidate = store.prepare_brief(
        1,
        authority=binding[0],
        voice=voice,
        converter=CONVERTER,
        prepare_text=prepare_saved_text,
    )
    session = store.replace_session(candidate, expected_revision=None)
    root = tmp_path / "private"
    create_private_directory(root)
    if failure != "readiness":
        publish(store, session, root, session.queue[0], frames=480)
        if failure == "eof":
            s = store.load_session()
            point = replace(s.queue[0].bookmark, frame=480)
            store.checkpoint(
                ListeningCheckpoint(
                    s.authority,
                    s.incarnation,
                    s.playback_generation,
                    0,
                    False,
                    "paused",
                    ((s.queue[0].entry_id, point),),
                ),
                expected_revision=s.revision,
            )
    context = multiprocessing.get_context("spawn")
    receive, send = context.Pipe(duplex=False)
    child = context.Process(
        target=_probe_uncertain_preparation, args=(send, records.db_path, root, failure)
    )
    child.start()
    send.close()
    try:
        assert receive.poll(24)
        assert receive.recv() == ("checked", True)
    finally:
        if child.is_alive():
            child.terminate()
        child.join(8)
        receive.close()
        assert not child.is_alive()
        child.close()


@pytest.mark.asyncio
async def test_abandoned_old_admission_cannot_report_failure_on_newer_selection(
    records, tmp_path
):
    with records.transaction() as c:
        for brief in (2, 3):
            c.execute(
                "INSERT INTO briefings(id,watchlist_id,status,body_markdown) VALUES(?,1,'complete','[item 1]')",
                (brief,),
            )
            c.execute(
                "INSERT INTO briefing_items(briefing_id,item_id,live_item_id,source_id,cited,citation_position,provenance_version) VALUES(?,1,1,1,1,0,2)",
                (brief,),
            )
    async with saved_service(records, tmp_path / "root") as (service, store, _, output):
        voice = store.load_session().voice
        entered, newer_entered, finish, newer_finish = (
            asyncio.Event() for _ in range(4)
        )

        async def delayed():
            if not entered.is_set():
                entered.set()
                await finish.wait()
                raise ValueError("listening_voice_unavailable")
            newer_entered.set()
            await newer_finish.wait()
            return voice

        service._freeze_voice = delayed
        first = asyncio.create_task(
            service.play_brief(2, runtime_backend="local", replace=True)
        )
        await asyncio.wait_for(entered.wait(), 5)
        (original_admission,) = tuple(service._tasks)
        second = asyncio.create_task(
            service.play_brief(3, runtime_backend="local", replace=True)
        )
        await asyncio.wait_for(newer_entered.wait(), 5)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        newer_finish.set()
        await second
        await started(output)
        finish.set()
        await asyncio.wait_for(asyncio.shield(original_admission), 5)
        assert store.load_session().brief_id == 3
        assert (
            service.snapshot().error is None and service.snapshot().phase == "playing"
        )


@pytest.mark.asyncio
async def test_cancellation_after_selection_publishes_replacement_and_serializes_stop(
    records, tmp_path, monkeypatch
):
    from threading import Event

    with records.transaction() as c:
        c.execute(
            "INSERT INTO briefings(id,watchlist_id,status,body_markdown) VALUES(2,1,'complete','[item 2]')"
        )
        c.execute(
            "INSERT INTO briefing_items(briefing_id,item_id,live_item_id,source_id,cited,citation_position,provenance_version) VALUES(2,2,2,1,1,0,2)"
        )
    async with saved_service(records, tmp_path / "root") as (service, store, _, output):
        entered, finish = asyncio.Event(), Event()
        loop = asyncio.get_running_loop()
        original = store.replace_session

        def checked(*args, **kwargs):
            loop.call_soon_threadsafe(entered.set)
            assert finish.wait(5)
            return original(*args, **kwargs)

        monkeypatch.setattr(store, "replace_session", checked)
        task = asyncio.create_task(
            service.play_brief(2, runtime_backend="local", replace=True)
        )
        try:
            await asyncio.wait_for(entered.wait(), 5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            stopping = asyncio.create_task(service.stop())
            await asyncio.sleep(0)
            assert not stopping.done()
        finally:
            finish.set()
        await stopping
        assert store.load_session().brief_id == 2
        assert service.snapshot().phase == "paused"
        await service.resume()
        await started(output)


@pytest.mark.asyncio
async def test_delete_observes_original_authority_inside_sqlite_commit(
    records, tmp_path, monkeypatch
):
    from threading import Event
    from tldw_chatbook.Subscriptions.article_listening_models import ListeningConflict

    async with saved_service(records, tmp_path / "root") as (service, _, binding, _):
        entered, finish = asyncio.Event(), Event()
        loop = asyncio.get_running_loop()
        original = records.delete_article

        def selected(*args, **kwargs):
            result = original(*args, **kwargs)
            loop.call_soon_threadsafe(entered.set)
            assert finish.wait(5)
            return result

        monkeypatch.setattr(records, "delete_article", selected)
        deletion = asyncio.create_task(service.delete_article(1))
        try:
            await asyncio.wait_for(entered.wait(), 5)
            binding[0] = replace(binding[0], policy_epoch=binding[0].policy_epoch + 2)
            service.policy_changed()
        finally:
            finish.set()
        with pytest.raises(ListeningConflict, match="listening_authority_changed"):
            await deletion
        await service._retiring_task
        assert records.get_item_status(1) == "new"


@pytest.mark.asyncio
@pytest.mark.parametrize("survivor", ["older", "none", "newer"])
async def test_empty_admission_releases_only_its_own_holder(
    records, tmp_path, monkeypatch, survivor
):
    from threading import Event
    from tldw_chatbook.Subscriptions.article_listening_lease import ListeningBusy
    from tldw_chatbook.Subscriptions.article_speech import CONVERTER, prepare_saved_text

    _, binding, store, voice = setup_store(records)
    root = tmp_path / "audio"
    create_private_directory(root)
    # Leave an unreferenced, reusable WAV alongside a genuinely empty session.
    candidate = store.prepare_item(
        1,
        authority=binding[0],
        voice=voice,
        converter=CONVERTER,
        prepare_text=prepare_saved_text,
    )
    previous = store.replace_session(candidate, expected_revision=None)
    publish(store, previous, root, previous.foreground, frames=480)
    store.clear(expected_revision=store.load_session().revision)
    output = Output()
    entered_voice = [asyncio.Event(), asyncio.Event()]
    finish_voice = [asyncio.Event(), asyncio.Event()]
    voices = []

    async def freeze():
        i = len(voices)
        voices.append(i)
        entered_voice[i].set()
        await finish_voice[i].wait()
        return voice

    service = service_type()(
        store,
        root,
        freeze_voice=freeze,
        authorize=lambda: binding[0],
        output=output.owner,
        prepare_output=output.prepare,
        acquire_output=output.acquire,
    )
    await service.restore()
    assert service.snapshot().phase == "empty"
    entered_read, finish_read = asyncio.Event(), Event()
    loop = asyncio.get_running_loop()
    original = store.load_session
    gate_read = False

    def load_once():
        nonlocal gate_read
        if gate_read:
            gate_read = False
            loop.call_soon_threadsafe(entered_read.set)
            assert finish_read.wait(5)
        return original()

    monkeypatch.setattr(store, "load_session", load_once)
    real_open = store.open_playback
    playback_holders = []

    def open_playback(*args, lease):
        playback_holders.append(lease)
        return real_open(*args, lease=lease)

    monkeypatch.setattr(store, "open_playback", open_playback)

    def listen():
        return asyncio.create_task(
            service.listen("local:watchlist_item:1", runtime_backend="local")
        )

    tasks = []
    try:
        if survivor != "none":
            first = listen()
            tasks.append(first)
            await asyncio.wait_for(entered_voice[0].wait(), 5)
            initial_holder = service._holder
            assert initial_holder is not None
        older = set(service._tasks)
        gate_read = True
        second = listen()
        tasks.append(second)
        await asyncio.wait_for(entered_read.wait(), 5)
        (reading,) = service._tasks - older
        if survivor == "newer":
            finish_read.set()
            await asyncio.wait_for(entered_voice[1].wait(), 5)
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
            finish_voice[0].set()
            await asyncio.wait_for(asyncio.gather(*older), 5)
        else:
            second.cancel()
            with pytest.raises(asyncio.CancelledError):
                await second
            finish_read.set()
            await asyncio.wait_for(reading, 5)

        assert original() is None
        if survivor == "none":
            with store.session_lease(root):
                pass
            assert not voices and output.started.empty()
        else:
            with pytest.raises(ListeningBusy), store.session_lease(root):
                pass
            # An ordinary coordinated removal can borrow the same empty holder.
            # Its completion must leave the pending listening request in custody.
            assert await service.delete_article(3)
            with pytest.raises(ListeningBusy), store.session_lease(root):
                pass
            finish_voice[int(survivor == "newer")].set()
            await asyncio.wait_for(second if survivor == "newer" else first, 5)
            await started(output)
            assert (
                playback_holders == [initial_holder]
                and service._holder is initial_holder
            )
            assert original().foreground.item_id == 1
    finally:
        finish_read.set()
        for gate in finish_voice:
            gate.set()
        await asyncio.gather(*tasks, return_exceptions=True)
        await service.close()


@pytest.mark.asyncio
async def test_delete_clears_audio_when_releasing_empty_holder(records, tmp_path):
    _, binding, store, voice = setup_store(records)
    root = tmp_path / "profile"
    create_private_directory(root)
    candidate = prepare(store, binding[0], voice, brief=True)
    store.replace_session(candidate, expected_revision=None)

    class FakeAudio:
        def __init__(self):
            self.settled = 0

        def revoke(self):
            return True

        async def settle(self):
            self.settled += 1

    service = service_type()(
        store,
        root,
        freeze_voice=AsyncMock(return_value=voice),
        authorize=lambda: binding[0],
    )
    try:
        await service.restore()
        assert service._holder is not None
        fake_audio = FakeAudio()
        service._audio = fake_audio
        assert await service.delete_brief(1)
        assert service._session is None
        assert service._holder is None
        assert service._audio is None
        assert fake_audio.settled >= 1
    finally:
        await service.close()


@pytest.mark.asyncio
async def test_delete_releases_holder_on_remove_failure_when_no_session(
    records, tmp_path, monkeypatch
):
    _, binding, store, voice = setup_store(records)
    root = tmp_path / "profile"
    create_private_directory(root)

    def boom(item_id, *, lease=None):
        raise RuntimeError("synthetic delete failure")

    monkeypatch.setattr(records, "delete_article", boom)
    service = service_type()(
        store,
        root,
        freeze_voice=AsyncMock(return_value=voice),
        authorize=lambda: binding[0],
    )
    try:
        with pytest.raises(RuntimeError, match="synthetic delete failure"):
            await service.delete_article(1)
        assert service._holder is None
        with store.session_lease(root):
            pass
    finally:
        await service.close()


@pytest.mark.asyncio
async def test_maintenance_pause_blocks_restore_and_requiesces_mid_settle(
    records, tmp_path, monkeypatch
):
    _, binding, store, voice = setup_store(records)
    root = tmp_path / "profile"
    create_private_directory(root)
    store.replace_session(prepare(store, binding[0], voice), expected_revision=None)
    service = service_type()(
        store,
        root,
        freeze_voice=AsyncMock(return_value=voice),
        authorize=lambda: binding[0],
    )
    try:
        service._maintenance_close_admission()
        await service.restore()
        assert await service._maintenance_drain(time.monotonic() + 5)
        assert service._holder is None

        service._maintenance_resume()
        await service.restore()
        assert service._holder is not None

        original_load = store.load_session
        triggered = False
        loop = asyncio.get_running_loop()

        def load_and_pause():
            nonlocal triggered
            result = original_load()
            if not triggered:
                triggered = True
                loop.call_soon_threadsafe(service._maintenance_close_admission)
            return result

        monkeypatch.setattr(store, "load_session", load_and_pause)
        service.policy_changed()
        assert await service._maintenance_drain(time.monotonic() + 5)
        assert service._holder is None
    finally:
        await service.close()


@pytest.mark.asyncio
async def test_ordinary_delete_needs_no_listening_lock_or_authority(records):
    """With nothing saved, a removal works on shared folders and server source."""

    def refused(*_args, **_kwargs):
        raise AssertionError("an ordinary delete consulted the listening owner")

    service = service_type()(
        refused, records.db_path.parent, freeze_voice=refused, authorize=refused
    )
    service._take_holder = refused
    assert await service.delete_source(1, database=records)
    rows = records.conn.execute("SELECT COUNT(*) FROM subscriptions WHERE id=1")
    assert rows.fetchone()[0] == 0


@asynccontextmanager
async def another_window(service, store, output, binding):
    """A second process on the same profile and saved session."""
    other = service_type()(
        store,
        service.root,
        freeze_voice=service._freeze_voice,
        authorize=lambda: binding[0],
        output=output.owner,
        prepare_output=output.prepare,
        acquire_output=output.acquire,
    )
    try:
        await other.restore()
        yield other
    finally:
        await other.close()


@pytest.mark.asyncio
async def test_window_that_gets_the_lock_later_reloads_the_saved_session(
    records, tmp_path
):
    async with saved_service(records, tmp_path / "root") as (
        service,
        store,
        binding,
        output,
    ):
        async with another_window(service, store, output, binding) as other:
            shown = other.snapshot().revision
            await service.resume()
            await started(output)
            await service.skip()
            await started(output)
            await service.close()
            await other.retry(expected_revision=shown)
            # The first press only shows what the other window left behind.
            assert other.snapshot().error == "listening_revision_changed"
            assert other._active is None
            assert other.snapshot().queue_position == 2
            await other.resume(expected_revision=other.snapshot().revision)
            assert (await started(output)).bookmark.frame == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("after", ["resume", "listen", "close"])
async def test_failed_position_write_frees_the_output_and_ends_the_attempt(
    records, tmp_path, monkeypatch, after
):
    """A full disk must not block all other audio in the app."""

    class LostWriteRun(Run):
        async def finish(self, kind):
            try:
                return await super().finish(kind)
            except OSError:
                # The real player publishes the result and frees its output.
                self.lease.release()
                self.completion.set_result(
                    PlaybackCompletion(
                        kind,
                        "checkpoint_unconfirmed",
                        self.bookmark,
                        self.lease.generation,
                        None,
                    )
                )
                return True

    monkeypatch.setitem(globals(), "Run", LostWriteRun)
    async with saved_service(records, tmp_path / "root") as (service, store, _, output):
        await service.resume()
        await started(output)

        def full(*_args, **_kwargs):
            raise OSError("disk full")

        with monkeypatch.context() as patch:
            patch.setattr(store, "pause_held", full)
            patch.setattr(store, "checkpoint", full)
            if after == "close":
                await service.close()
                assert service._holder_task is None
            elif after == "listen":
                await service.listen("local:watchlist_item:1", runtime_backend="local")
                assert len(output.runs) == 1
            else:
                await service.stop()
        assert service.snapshot().error == "checkpoint_unconfirmed"
        assert service.snapshot().phase == "paused" and service._active is None
        assert output.owner.owner is None and not output.owner.blocked
        if after == "resume":
            await service.retry()
            await started(output)


@pytest.mark.asyncio
async def test_listen_again_on_paused_article_keeps_its_position(records, tmp_path):
    async with saved_service(records, tmp_path / "root") as (service, store, _, output):
        await service.listen("local:watchlist_item:1", runtime_backend="local")
        first = await started(output)
        first.bookmark = replace(first.bookmark, frame=200)
        await service.stop()
        entry = store.load_session().foreground.entry_id
        await service.listen("local:watchlist_item:1", runtime_backend="local")
        assert (await started(output)).bookmark.frame == 200
        assert store.load_session().foreground.entry_id == entry


@pytest.mark.asyncio
async def test_other_audio_during_preparation_keeps_the_paid_speech(
    records, tmp_path, monkeypatch
):
    entered, finish = asyncio.Event(), asyncio.Event()

    class SlowAudio(RowAudio):
        async def prepare(self, entry_id, *, permission, **options):
            entered.set()
            await finish.wait()
            assert permission(), "other audio must not discard bought speech"
            return await super().prepare(entry_id, **options)

    async with saved_service(records, tmp_path / "root") as (service, _, _, output):
        monkeypatch.setattr(
            "tldw_chatbook.Subscriptions.article_listening_audio.ArticleListeningAudio",
            SlowAudio,
        )
        await service.resume()
        await asyncio.wait_for(entered.wait(), 5)
        output.owner.begin_intent()
        task = service._active.task
        finish.set()
        await asyncio.wait_for(task, 5)
        assert service.snapshot().phase == "paused" and output.started.empty()


@pytest.mark.asyncio
async def test_clear_and_delete_clean_up_and_leave_later_deletes_ordinary(
    records, tmp_path
):
    async with saved_service(records, tmp_path / "root") as (service, store, _, output):
        cleaned = []
        original = service._clean_audio
        service._clean_audio = lambda lease=None: (
            cleaned.append(lease is not None),
            original(lease),
        )
        await service.clear()
        assert cleaned == [True] and service._holder is None
        # Audio is kept for reuse, so deletes stay guarded until it is pruned.
        assert records.has_saved_listening()
        records.conn.execute("DELETE FROM article_audio")
        records.conn.commit()
        assert not records.has_saved_listening()


@pytest.mark.asyncio
@pytest.mark.parametrize("playing", [False, True])
async def test_refused_article_leaves_the_saved_one_alone(records, tmp_path, playing):
    """An article that cannot be spoken must not cost the saved position."""
    with records.transaction() as c:
        c.execute(
            "UPDATE subscription_items SET content=? WHERE id=2", ("word " * 6000,)
        )
    async with saved_service(records, tmp_path / "root") as (service, store, _, output):
        await service.clear()
        await service.listen("local:watchlist_item:1", runtime_backend="local")
        run = await started(output)
        run.bookmark = replace(run.bookmark, frame=123)
        if not playing:
            await service.pause()
        with pytest.raises(ValueError, match="article_audio_limit"):
            await service.listen("local:watchlist_item:2", runtime_backend="local")
        assert service.snapshot().phase == ("playing" if playing else "paused")
        assert service.snapshot().error is None and len(output.runs) == 1
        await service.pause()
        saved = store.load_session().foreground
        assert (saved.item_id, saved.bookmark.frame) == (1, 123)


@pytest.mark.asyncio
async def test_full_drive_leaves_the_saved_article_alone(
    records, tmp_path, monkeypatch
):
    from tldw_chatbook.Subscriptions import article_audio_assets
    from tldw_chatbook.TTS import controlled_wav_profile

    def full(_, size):
        assert size > 0
        raise article_audio_assets.ArticleAudioError("article_audio_disk_full")

    async with saved_service(records, tmp_path / "root") as (service, store, _, output):
        queued = next(e for e in store.load_session().queue if e.item_id == 2)
        await service.clear()
        await service.listen("local:watchlist_item:1", runtime_backend="local")
        await started(output)
        await service.pause()
        assert store.has_audio(queued)
        # A recording made with another voice cannot be replayed from a full drive.
        records.conn.execute(
            "UPDATE article_audio SET voice_hash=? WHERE item_id=2", ("b" * 64,)
        )
        records.conn.commit()
        assert not store.has_audio(queued)
        service._prepare_output = None
        monkeypatch.setattr(
            controlled_wav_profile,
            "controlled_wav_readiness",
            AsyncMock(return_value=None),
        )
        monkeypatch.setattr(
            article_audio_assets.ArticleAudioAssets, "require_storage", full
        )
        with pytest.raises(ValueError, match="article_audio_disk_full"):
            await service.listen("local:watchlist_item:2", runtime_backend="local")
        assert store.load_session().foreground.item_id == 1


@pytest.mark.asyncio
async def test_briefing_replaces_a_paused_article_that_has_a_position(
    records, tmp_path
):
    async with saved_service(records, tmp_path / "root") as (service, store, _, output):
        await service.clear()
        await service.listen("local:watchlist_item:1", runtime_backend="local")
        run = await started(output)
        run.bookmark = replace(run.bookmark, frame=123)
        await service.pause()
        await service.play_brief(1, runtime_backend="local", replace=True)
        await started(output)
        saved = store.load_session()
        assert saved.brief_id == 1 and saved.foreground is None


@pytest.mark.asyncio
async def test_real_output_is_checked_before_a_session_is_saved(
    records, tmp_path, monkeypatch
):
    from tldw_chatbook.TTS import controlled_wav_profile

    monkeypatch.setattr(
        controlled_wav_profile,
        "controlled_wav_readiness",
        AsyncMock(return_value="unsupported_platform"),
    )
    _, binding, store, voice = setup_store(records)
    create_private_directory(tmp_path / "root")
    service = service_type()(
        store,
        tmp_path / "root",
        freeze_voice=AsyncMock(return_value=voice),
        authorize=lambda: binding[0],
        output=Output().owner,
    )
    try:
        await service.restore()
        await service.listen("local:watchlist_item:1", runtime_backend="local")
        assert service.snapshot().error == "unsupported_platform"
        assert not records.has_saved_listening() and service._holder is None
    finally:
        await service.close()


@pytest.mark.asyncio
async def test_paused_skip_works_after_the_policy_changed(records, tmp_path):
    async with saved_service(records, tmp_path / "root") as (
        service,
        store,
        binding,
        output,
    ):
        binding[0] = replace(binding[0], policy_epoch=9)
        service.policy_changed()
        await asyncio.wait_for(service._retiring_task, 5)
        await service.skip()
        await started(output)
        assert store.load_session().cursor == 1


@pytest.mark.asyncio
async def test_listen_while_finished_audio_is_being_saved(
    records, tmp_path, monkeypatch
):
    """The save already under way finishes, and the new article still starts."""
    entered, finish = asyncio.Event(), asyncio.Event()

    class Committing(RowAudio):
        def revoke(self):
            finish.set()
            return False

        async def prepare(self, entry_id, **options):
            if not entered.is_set():
                entered.set()
                await finish.wait()
            return await super().prepare(entry_id, **options)

    monkeypatch.setattr(
        "tldw_chatbook.Subscriptions.article_listening_audio.ArticleListeningAudio",
        Committing,
    )
    async with saved_service(records, tmp_path / "root") as (service, store, _, output):
        await service.listen("local:watchlist_item:1", runtime_backend="local")
        await asyncio.wait_for(entered.wait(), 5)
        before = store.load_session().revision
        await service.listen("local:watchlist_item:2", runtime_backend="local")
        assert store.load_session().revision > before
        assert store.load_session().foreground.item_id == 2


@pytest.mark.asyncio
async def test_one_failed_write_keeps_the_exact_stop_frame(
    records, tmp_path, monkeypatch
):
    async with saved_service(records, tmp_path / "root") as (service, store, _, output):
        await service.resume()
        run = await started(output)
        run.bookmark = replace(run.bookmark, frame=321)

        def locked(*_args, **_kwargs):
            raise sqlite3.OperationalError("database is locked")

        monkeypatch.setattr(store, "checkpoint", locked)
        with pytest.raises(ValueError, match="article_audio_database_unavailable"):
            await service.skip()
        assert store.load_session().queue[0].bookmark.frame == 321


@pytest.mark.asyncio
async def test_a_failed_lock_thread_does_not_leave_a_dead_holder(records, tmp_path):
    async with saved_service(records, tmp_path / "root") as (service, _, _, _output):
        real, stop = service._holder_task, service._holder_stop

        async def failed():
            stop.set()
            await real
            raise OSError("unlock failed")

        service._holder_task = asyncio.create_task(failed())
        with pytest.raises(OSError):
            await service._release_holder()
        assert service._holder is None and service._holder_task is None


@pytest.mark.asyncio
async def test_delete_shows_a_session_that_another_window_saved(records, tmp_path):
    with records.transaction() as c:
        c.execute(
            "INSERT INTO subscriptions(id,name,type,source) VALUES (2,'b','rss','local')"
        )
    _, binding, store, voice = setup_store(records)
    create_private_directory(tmp_path / "root")
    service = service_type()(
        store,
        tmp_path / "root",
        freeze_voice=AsyncMock(return_value=voice),
        authorize=lambda: binding[0],
    )
    try:
        await service.restore()
        store.replace_session(
            prepare(store, binding[0], voice, brief=True), expected_revision=None
        )
        assert await service.delete_source(2, database=records)
        assert service.snapshot().phase == "paused"
    finally:
        await service.close()


@pytest.mark.asyncio
async def test_failed_audio_cleanup_never_blocks_listening_or_a_delete(
    records, tmp_path, monkeypatch
):
    def broken(*_args, **_kwargs):
        raise OSError("locked by another program")

    for name in ("reconcile", "prune"):
        monkeypatch.setattr(
            f"tldw_chatbook.Subscriptions.article_audio_assets.ArticleAudioAssets.{name}",
            broken,
        )
    async with saved_service(records, tmp_path / "root") as (service, store, _, output):
        await service.resume()
        await started(output)
        assert await service.delete_source(1, database=records)


@pytest.mark.asyncio
async def test_maintenance_restores_the_saved_session_when_it_ends(records, tmp_path):
    async with saved_service(records, tmp_path / "root") as (service, _, _, _output):
        service._maintenance_close_admission()
        assert await service._maintenance_drain(time.monotonic() + 5)
        service._session, service._phase = None, "empty"
        service._maintenance_resume()
        async with asyncio.timeout(5):
            while service.snapshot().queue_count == 0:
                await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_close_runs_its_own_cleanup_after_an_earlier_failure(records, tmp_path):
    async with saved_service(records, tmp_path / "root") as (service, _, _, _output):

        async def failed():
            raise OSError("an earlier policy change failed")

        service._retiring_task = service._retain(failed())
        await service.close()
        assert service._holder_task is None


def test_quitting_during_startup_never_installs_listening():
    from tldw_chatbook.app_article_listening import start_article_listening

    # Anything past the check would fail on this bare object.
    start_article_listening(SimpleNamespace(exit_started=lambda: True))


@pytest.mark.asyncio
async def test_source_delete_goes_through_listening_only_when_installed(records):
    from functools import partial
    from tldw_chatbook.app_services import delete_source
    from tldw_chatbook.Subscriptions.local_watchlists_service import (
        LocalWatchlistsService,
    )

    listening = SimpleNamespace(delete_source=AsyncMock(return_value=True))
    app = SimpleNamespace(article_listening_service=listening)
    watchlists = LocalWatchlistsService(
        db_factory=lambda: records, delete_source=partial(delete_source, app)
    )
    source = records.conn.execute("SELECT id FROM subscriptions").fetchone()[0]
    assert (await watchlists.delete_source(source))["success"]
    listening.delete_source.assert_awaited_once_with(source, database=records)
    assert records.get_subscription(source)

    app.article_listening_service = None
    assert (await watchlists.delete_source(source))["success"]
    assert not records.get_subscription(source)
