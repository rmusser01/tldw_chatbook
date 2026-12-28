"""Speech presentation never owns work or acknowledgement."""

import asyncio

import pytest

from tldw_chatbook.Persona_Buddy.speech import BuddySpeechItem, BuddySpeechQueue


def item(key, *, question=False, current=lambda: True):
    return BuddySpeechItem(key, "Research chat", key, question, current)


@pytest.mark.asyncio
async def test_named_serial_questions_first_and_duplicates_coalesce():
    spoken = []

    async def play(entry, current):
        assert current()
        spoken.append(entry.named_text)
        await asyncio.sleep(0)
        return True

    queue = BuddySpeechQueue(play)
    queue.pause()
    assert queue.enqueue(item("response"))
    assert not queue.enqueue(item("response"))
    queue.enqueue(item("question", question=True))
    queue.resume()
    await queue.wait_idle()
    assert spoken == ["Research chat. question", "Research chat. response"]
    await queue.aclose()


@pytest.mark.asyncio
async def test_pause_replays_current_skip_drops_only_current_mute_clears():
    entered = asyncio.Queue()
    release = asyncio.Event()
    stopped = []

    async def play(entry, current):
        await entered.put(entry.key)
        try:
            await release.wait()
            return current()
        finally:
            stopped.append(entry.key)

    queue = BuddySpeechQueue(play)
    queue.enqueue(item("one"))
    queue.enqueue(item("two"))
    assert await entered.get() == "one"
    queue.pause()
    await queue.wait_idle()
    assert stopped == ["one"]
    assert queue.state.paused and queue.state.queued == 2
    queue.resume()
    assert await entered.get() == "one"
    queue.skip()
    assert await entered.get() == "two"
    queue.mute()
    await queue.wait_idle()
    assert queue.state.muted and queue.state.queued == 0
    assert stopped == ["one", "one", "two"]
    await queue.aclose()


@pytest.mark.asyncio
async def test_stale_items_and_playback_failures_do_not_stall_queue():
    spoken = []

    async def play(entry, current):
        spoken.append(entry.key)
        if entry.key == "failure":
            raise ValueError("private provider detail")
        return True

    queue = BuddySpeechQueue(play)
    queue.pause()
    valid = [True]
    queue.enqueue(item("stale", current=lambda: valid[0]))
    valid[0] = False
    queue.enqueue(item("failure"))
    queue.enqueue(item("next"))
    queue.resume()
    await queue.wait_idle()
    assert spoken == ["failure", "next"]
    assert queue.state.error == "Speech could not finish."
    await queue.aclose()


@pytest.mark.asyncio
async def test_rebind_waits_for_old_playback_cleanup_before_new_item():
    events = []
    entered, cleanup = asyncio.Event(), asyncio.Event()

    async def play(entry, current):
        events.append(entry.key)
        if entry.key == "old":
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                await cleanup.wait()
                events.append("old stopped")
        return True

    queue = BuddySpeechQueue(play)
    queue.enqueue(item("old"))
    await entered.wait()
    queue.reset()
    queue.enqueue(item("new"))
    await asyncio.sleep(0)
    assert events == ["old"]
    cleanup.set()
    await queue.wait_idle()
    assert events == ["old", "old stopped", "new"]
    await queue.aclose()


@pytest.mark.asyncio
async def test_microphone_hold_waits_for_output_cleanup_and_preserves_manual_pause():
    entered, cleanup = asyncio.Event(), asyncio.Event()
    spoken = []

    async def play(entry, current):
        spoken.append(entry.key)
        if len(spoken) == 1:
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                await cleanup.wait()
        return current()

    queue = BuddySpeechQueue(play)
    queue.enqueue(item("response"))
    await entered.wait()
    queue.set_input_active("mic", True)
    silent = asyncio.create_task(queue.wait_idle())
    await asyncio.sleep(0)
    assert not silent.done()
    cleanup.set()
    await silent
    assert queue.state.input_active and queue.state.queued == 1
    queue.pause()
    queue.set_input_active("mic", False)
    await asyncio.sleep(0)
    assert spoken == ["response"] and queue.state.paused
    queue.resume()
    await queue.wait_idle()
    assert spoken == ["response", "response"]
    await queue.aclose()


@pytest.mark.asyncio
async def test_skip_while_paused_removes_next_question_before_earlier_response():
    spoken = []

    async def play(entry, current):
        spoken.append(entry.key)
        return current()

    queue = BuddySpeechQueue(play)
    queue.pause()
    queue.enqueue(item("response"))
    queue.enqueue(item("question", question=True))
    queue.skip()
    queue.resume()
    await queue.wait_idle()
    assert spoken == ["response"]
    await queue.aclose()


@pytest.mark.asyncio
async def test_restart_repeats_only_what_was_not_finished():
    spoken = []
    failing = {"failed"}
    blocked = asyncio.Event()

    async def play(entry, _current):
        spoken.append(entry.key)
        if entry.key in ("skipped", "interrupted") and not blocked.is_set():
            await asyncio.Event().wait()
        return entry.key not in failing

    queue = BuddySpeechQueue(play)
    for key in ("heard", "failed"):
        queue.enqueue(item(key))
    await queue.wait_idle()
    for key in ("skipped", "interrupted", "waiting"):
        queue.enqueue(item(key))
    while queue.state.current_title == "" or spoken[-1] != "skipped":
        await asyncio.sleep(0)
    queue.skip()
    while spoken[-1] != "interrupted":
        await asyncio.sleep(0)
    queue.reset(keep_finished=True)
    await queue.wait_idle()
    spoken.clear()
    failing.clear()
    blocked.set()
    for key in ("heard", "failed", "skipped", "interrupted", "waiting"):
        queue.enqueue(item(key))
    await queue.wait_idle()
    assert spoken == ["failed", "interrupted", "waiting"]
    queue.enqueue(item("muted"))
    queue.mute()
    queue.unmute()
    queue.reset(keep_finished=True)
    assert not queue.enqueue(item("muted")), "mute discards what was waiting"
    queue.reset()
    assert queue.enqueue(item("heard")), "a new scope starts clean"
    await queue.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("raises", [False, True])
@pytest.mark.parametrize("ends", [False, True])
async def test_only_a_failure_of_a_live_source_is_an_error(raises, ends):
    valid = [True]

    async def play(_entry, _current):
        valid[0] = not ends  # e.g. the user answers while it is being prepared
        if raises:
            raise ValueError("private provider detail")
        return False

    queue = BuddySpeechQueue(play)
    queue.enqueue(item("update", current=lambda: valid[0]))
    await queue.wait_idle()
    assert queue.state.error == ("" if ends else "Speech could not finish.")
    await queue.aclose()


@pytest.mark.asyncio
async def test_muting_finishes_the_update_being_spoken():
    entered = asyncio.Event()

    async def play(_entry, _current):
        entered.set()
        await asyncio.Event().wait()

    queue = BuddySpeechQueue(play)
    queue.enqueue(item("speaking"))
    await entered.wait()
    queue.mute()
    await queue.wait_idle()
    queue.unmute()
    queue.reset(keep_finished=True)
    assert not queue.enqueue(item("speaking"))
    await queue.aclose()


@pytest.mark.asyncio
async def test_a_waiting_update_whose_snapshot_went_stale_can_be_queued_again():
    async def play(_entry, _current):
        return True

    queue = BuddySpeechQueue(play)
    queue.pause()
    valid = [True]
    queue.enqueue(item("reply", current=lambda: valid[0]))
    valid[0] = False
    queue.revalidate()
    assert queue.state.queued == 0
    assert queue.enqueue(item("reply")), "a fresh snapshot of the same reply"
    await queue.aclose()
