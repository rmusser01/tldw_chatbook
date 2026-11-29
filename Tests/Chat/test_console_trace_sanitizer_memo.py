"""TASK-40608: the credential filter remembers results without keeping text.

Every provider request sanitizes the whole conversation and tool list again,
so the filter's cost grew with the conversation. Results are now remembered
by a keyed content digest. These cases pin that the remembered path returns
exactly what the filter computes, that an entry holds no input text and no
known credential, and that sanitizers with different inputs to the
computation never share an entry.
"""

from __future__ import annotations

import pytest

from tldw_chatbook.Chat import console_trace_redaction as redaction
from tldw_chatbook.Chat.console_trace_redaction import CredentialSanitizer

SECRET = "sk-secret98765432109876543210"
CORPUS = [
    "A plain paragraph of prose that is long enough to be remembered by the filter.",
    f"Authorization: Bearer {SECRET} was pasted into this long line by mistake, sorry.",
    "See https://user:hunter2@example.com/path?token=abc#frag for the deployment notes.",
    "-----BEGIN PRIVATE KEY-----\nMIIEvQIBADANBgkqhkiG9w0BAQEFAASC\n-----END PRIVATE KEY-----",
    "api_key=abcdef0123456789abcdef0123456789 appears in the middle of a longer sentence.",
    "héllo — 🚀 mixed scripts and a lone surrogate \ud800 in a string that is long enough.",
    "x" * 5000,
]


@pytest.fixture(autouse=True)
def empty_memo():
    redaction.forget_sanitized_text()
    yield
    redaction.forget_sanitized_text()


def _fresh(sanitizer: CredentialSanitizer, text: str, *, include_known: bool = True) -> str:
    return sanitizer._sanitize_text_now(text, include_known=include_known)


@pytest.mark.parametrize("text", CORPUS)
@pytest.mark.parametrize("include_known", [True, False])
def test_a_remembered_result_is_the_computed_result(text, include_known):
    sanitizer = CredentialSanitizer(known_credentials=(SECRET,))
    expected = _fresh(sanitizer, text, include_known=include_known)
    first = sanitizer._sanitize_text(text, include_known=include_known)
    second = sanitizer._sanitize_text(text, include_known=include_known)
    assert first == second == expected


def test_a_repeated_payload_is_filtered_once(monkeypatch):
    calls = []
    real = redaction._CREDENTIAL_PROJECTIONS[redaction.CREDENTIAL_FILTER_VERSION]

    def counted(text):
        calls.append(len(text))
        return real(text)

    monkeypatch.setitem(
        redaction._CREDENTIAL_PROJECTIONS, redaction.CREDENTIAL_FILTER_VERSION, counted
    )
    payload = {"messages": [{"role": "user", "content": text} for text in CORPUS]}
    sanitizer = CredentialSanitizer(known_credentials=(SECRET,))
    first = sanitizer.sanitize(payload)
    after_first = len(calls)
    second = CredentialSanitizer(known_credentials=(SECRET,)).sanitize(payload)
    assert first == second
    assert after_first, "the control: the first pass ran the filter"
    assert len(calls) == after_first, (
        "the second pass re-filtered strings the first pass had remembered"
    )


SHORT = ["type", "description", "", "fs_read", SECRET, "token=" + SECRET, "sk_" "live_0123456789abcdef"]


def test_an_entry_holds_no_input_text_and_no_known_credential():
    sanitizer = CredentialSanitizer(known_credentials=(SECRET,))
    for text in CORPUS + SHORT:
        sanitizer._sanitize_text(text)
    assert redaction._sanitized_text, "nothing was remembered"
    assert redaction._sanitized_short_text, "no short string was remembered"
    entries = [*redaction._sanitized_text.items(), *redaction._sanitized_short_text.items()]
    for key, (projection, value) in entries:
        assert type(key) is bytes and len(key) == 32
        assert projection is None or callable(projection)
        assert value is None or type(value) is str
        if value is not None:
            assert value not in CORPUS, "an unchanged input was kept as a value"
            assert SECRET not in value and "hunter2" not in value
        for text in CORPUS + [text for text in SHORT if text]:
            assert text.encode("utf-8", "surrogatepass") not in key
        assert SECRET.encode() not in key


def test_sanitizers_with_different_known_values_do_not_share_results():
    text = f"The deployment used the value {SECRET} in its environment file, in the clear."
    without = CredentialSanitizer(version="credentials-v1")
    with_known = CredentialSanitizer(known_credentials=("deployment used",), version="credentials-v1")
    first = without._sanitize_text(text)
    second = with_known._sanitize_text(text)
    assert first == _fresh(without, text)
    assert second == _fresh(with_known, text)
    assert first != second


@pytest.mark.parametrize("version", sorted(redaction.READABLE_CREDENTIAL_FILTER_VERSIONS))
def test_each_filter_version_keeps_its_own_results(version):
    text = "whsec_" "0123456789abcdef0123456789abcdef and sk_" "live_0123456789abcdef0123456789 here"
    sanitizer = CredentialSanitizer(version=version)
    assert sanitizer._sanitize_text(text) == _fresh(sanitizer, text)
    for other in sorted(redaction.READABLE_CREDENTIAL_FILTER_VERSIONS):
        peer = CredentialSanitizer(version=other)
        assert peer._sanitize_text(text) == _fresh(peer, text)


def test_a_replaced_projection_never_serves_another_projections_result(monkeypatch):
    """A result computed under a weaker filter is not reused under the real one.

    ``Tests/Chat/test_console_dispatch_continuation_handoff.py`` replays a
    turn traced before an upgrade by pointing the current version's table
    entry at the v1 filter, then restores it. Keyed by version string alone,
    the memo served v1's "unchanged" for a bare key after the restore, and
    the key reached a capture unmasked.
    """
    from tldw_chatbook.Utils.log_sanitizer import sanitize_trace_credentials_v1

    text = "env STRIPE=" + "sk" + "_live_" + "DONOTUSEEXAMPLEONLY" + "a1B2c3D4e5" * 2
    current = CredentialSanitizer()
    expected = _fresh(current, text)
    assert "sk_live_" not in expected
    with monkeypatch.context() as weaker:
        weaker.setitem(
            redaction._CREDENTIAL_PROJECTIONS,
            redaction.CREDENTIAL_FILTER_VERSION,
            sanitize_trace_credentials_v1,
        )
        assert "sk_live_" in CredentialSanitizer()._sanitize_text(text), (
            "the control: v1 leaves this bare key in place"
        )
    assert CredentialSanitizer()._sanitize_text(text) == expected
    assert current._sanitize_text(text) == expected
    # And the other way round: the real filter's result is not served to v1.
    with monkeypatch.context() as weaker:
        weaker.setitem(
            redaction._CREDENTIAL_PROJECTIONS,
            redaction.CREDENTIAL_FILTER_VERSION,
            sanitize_trace_credentials_v1,
        )
        assert "sk_live_" in CredentialSanitizer()._sanitize_text(text)


@pytest.mark.parametrize("include_known", [True, False])
def test_short_strings_are_remembered_in_their_own_table(include_known):
    sanitizer = CredentialSanitizer(known_credentials=(SECRET,))
    for chunk in SHORT:
        expected = _fresh(sanitizer, chunk, include_known=include_known)
        assert sanitizer._sanitize_text(chunk, include_known=include_known) == expected
        assert sanitizer._sanitize_text(chunk, include_known=include_known) == expected
    assert not redaction._sanitized_text
    assert len(redaction._sanitized_short_text) == len(SHORT)


def test_a_repeated_tool_list_filters_each_short_string_once(monkeypatch):
    """What the journey measured: the same schema words in every request."""
    calls = []
    real = redaction._CREDENTIAL_PROJECTIONS[redaction.CREDENTIAL_FILTER_VERSION]

    def counted(text):
        calls.append(text)
        return real(text)

    monkeypatch.setitem(
        redaction._CREDENTIAL_PROJECTIONS, redaction.CREDENTIAL_FILTER_VERSION, counted
    )
    schema = {
        "type": "function",
        "function": {
            "name": "fs_read",
            "description": "Read a file.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "The file."}},
                "required": ["path"],
            },
        },
    }
    payload = {"model": "m", "tools": [dict(schema) for _ in range(20)]}
    first = CredentialSanitizer().sanitize(payload)
    distinct = len(calls)
    # A word that is both a key and a value ("function") is filtered once as
    # each: keys are filtered without the known values, so they do not share.
    assert max(calls.count(text) for text in set(calls)) <= 2
    assert distinct < 30, "the first pass filtered repeated schema words again"
    second = CredentialSanitizer().sanitize(payload)
    assert first == second and first.value == payload
    assert len(calls) == distinct, "the second request filtered remembered strings again"


def test_one_off_short_strings_never_push_out_a_long_one(monkeypatch):
    monkeypatch.setattr(redaction, "_SANITIZED_SHORT_TEXT_MAX", 8)
    sanitizer = CredentialSanitizer()
    long_text = CORPUS[0]
    sanitizer._sanitize_text(long_text)
    for index in range(40):
        sanitizer._sanitize_text(f"chunk {index}")
    assert len(redaction._sanitized_short_text) == 8
    assert len(redaction._sanitized_text) == 1
    calls = []
    monkeypatch.setattr(
        CredentialSanitizer,
        "_sanitize_text_now",
        lambda self, value, **options: calls.append(value) or value,
    )
    assert sanitizer._sanitize_text(long_text) == long_text
    assert not calls, "the long string was filtered again"


def test_a_short_string_computed_under_a_replaced_projection_is_not_reused(monkeypatch):
    """The projection rule of the long table holds for the short one."""
    from tldw_chatbook.Utils.log_sanitizer import sanitize_trace_credentials_v1

    text = "sk" + "_live_" + "DONOTUSEEXAMPLEONLY" + "a1B2c3D4e5"
    assert len(text) < redaction._SANITIZED_TEXT_MIN_LENGTH
    expected = _fresh(CredentialSanitizer(), text)
    assert "sk_live_" not in expected
    with monkeypatch.context() as weaker:
        weaker.setitem(
            redaction._CREDENTIAL_PROJECTIONS,
            redaction.CREDENTIAL_FILTER_VERSION,
            sanitize_trace_credentials_v1,
        )
        assert "sk_live_" in CredentialSanitizer()._sanitize_text(text), (
            "the control: v1 leaves this bare key in place"
        )
    assert CredentialSanitizer()._sanitize_text(text) == expected


def test_the_memo_is_bounded(monkeypatch):
    monkeypatch.setattr(redaction, "_SANITIZED_TEXT_MAX", 8)
    monkeypatch.setattr(redaction, "_SANITIZED_SHORT_TEXT_MAX", 8)
    sanitizer = CredentialSanitizer()
    for index in range(40):
        sanitizer._sanitize_text(f"{index:04d} " + "filler text that is long enough to remember " * 2)
        sanitizer._sanitize_text(f"short {index:04d}")
    assert len(redaction._sanitized_text) == 8
    assert len(redaction._sanitized_short_text) == 8


@pytest.mark.parametrize(
    "key", ["api_key", "Authorization", "content", "x-api-key", "https://example.com/api_key", "role"]
)
def test_credential_key_answers_match_the_uncached_rule(key):
    expected = "://" not in key and CredentialSanitizer._is_credential_key(key)
    assert CredentialSanitizer._credential_key(key) is expected
    assert CredentialSanitizer._credential_key(key) is expected


def test_mapping_key_answers_never_take_a_long_string_slot():
    """A payload's keys are one-word strings; they belong with the short ones."""
    for key in ("api_key", "Authorization", "content", "role", "x-api-key"):
        CredentialSanitizer._credential_key(key)
    assert not redaction._sanitized_text, "a mapping key took a long-string slot"
    assert len(redaction._sanitized_short_text) == 5
    long_key = "a_mapping_key_that_is_longer_than_the_short_string_limit_of_48"
    CredentialSanitizer._credential_key(long_key)
    assert len(redaction._sanitized_text) == 1


def _changed(index: int, size: int) -> str:
    """A long string the filter changes (a URL with a query), unique per index."""
    text = f"{index:05d} see https://example.com/path?token=abc for the notes. "
    return text + "filler " * ((size - len(text)) // 7 + 1)


def _held_chars() -> int:
    """Code points of the outputs in the long table (a key answer's marker is not one)."""
    return sum(
        len(value)
        for projection, value in redaction._sanitized_text.values()
        if value and projection is not None
    )


def test_remembered_outputs_stay_within_the_size_budget(monkeypatch):
    """The long table is bounded in text held, not only in entries.

    A changed string's entry is the filter's whole output. 8,192 entries of
    file-read size would be hundreds of megabytes of conversation text.
    """
    monkeypatch.setattr(redaction, "_SANITIZED_TEXT_CHARS_MAX", 2000)
    sanitizer = CredentialSanitizer()
    texts = [_changed(index, 300) for index in range(40)]
    for text in texts:
        assert sanitizer._sanitize_text(text) != text, "the control: the filter changes it"
    held = _held_chars()
    assert 0 < held <= 2000
    assert redaction._sanitized_text_chars == held, "the running total drifted"
    assert len(redaction._sanitized_text) < len(texts), "nothing was evicted"
    # The newest is still remembered; the oldest was dropped and is recomputed.
    calls = []
    real = CredentialSanitizer._sanitize_text_now

    def counted(self, value, **options):
        calls.append(value)
        return real(self, value, **options)

    monkeypatch.setattr(CredentialSanitizer, "_sanitize_text_now", counted)
    sanitizer._sanitize_text(texts[-1])
    assert not calls
    sanitizer._sanitize_text(texts[0])
    assert calls == [texts[0]]
    assert redaction._sanitized_text_chars == _held_chars() <= 2000


def test_unchanged_strings_cost_no_budget(monkeypatch):
    """An unchanged string stores ``None``, however long it is."""
    monkeypatch.setattr(redaction, "_SANITIZED_TEXT_CHARS_MAX", 100)
    sanitizer = CredentialSanitizer()
    for index in range(20):
        text = f"{index:05d} " + "plain prose that the filter leaves alone. " * 200
        assert sanitizer._sanitize_text(text) == text
    assert len(redaction._sanitized_text) == 20
    assert redaction._sanitized_text_chars == 0 == _held_chars()


def test_an_output_over_the_single_entry_limit_is_never_kept(monkeypatch):
    """One very large changed string is filtered each time and stored nowhere."""
    monkeypatch.setattr(redaction, "_SANITIZED_RESULT_CHARS_MAX", 500)
    sanitizer = CredentialSanitizer()
    large, small = _changed(1, 5000), _changed(2, 200)
    expected = _fresh(sanitizer, large)
    assert len(expected) > 500
    assert sanitizer._sanitize_text(large) == expected
    assert sanitizer._sanitize_text(large) == expected
    assert not redaction._sanitized_text and redaction._sanitized_text_chars == 0
    sanitizer._sanitize_text(small)
    assert len(redaction._sanitized_text) == 1


def test_replacing_an_entry_keeps_the_running_total_exact(monkeypatch):
    """The same string filtered under another projection replaces its entry."""
    from tldw_chatbook.Utils.log_sanitizer import sanitize_trace_credentials_v1

    text = _changed(7, 400)
    CredentialSanitizer()._sanitize_text(text)
    first = redaction._sanitized_text_chars
    assert first == _held_chars() > 0
    with monkeypatch.context() as other:
        other.setitem(
            redaction._CREDENTIAL_PROJECTIONS,
            redaction.CREDENTIAL_FILTER_VERSION,
            sanitize_trace_credentials_v1,
        )
        CredentialSanitizer()._sanitize_text(text)
    assert len(redaction._sanitized_text) == 1
    assert redaction._sanitized_text_chars == _held_chars()
    redaction.forget_sanitized_text()
    assert redaction._sanitized_text_chars == 0


def test_two_lists_of_known_values_never_spell_the_same_scope():
    """The known values are length-prefixed in the scope, not joined."""
    joined = CredentialSanitizer(known_credentials=("ab\x00cd",))
    split = CredentialSanitizer(known_credentials=("ab", "cd"))
    assert joined._memo_scopes[1] != split._memo_scopes[1]
    assert joined._memo_scopes[0] == split._memo_scopes[0]
    shifted = CredentialSanitizer(known_credentials=("a", "bcd"))
    assert shifted._memo_scopes[1] != split._memo_scopes[1]


def test_a_storage_pause_drops_what_was_remembered():
    """A backup or restore may replace the conversations the outputs came from."""
    from tldw_chatbook.Backup_Recovery import storage_admission

    sanitizer = CredentialSanitizer()
    sanitizer._sanitize_text(_changed(1, 200))
    sanitizer._sanitize_text("short")
    assert redaction._sanitized_text and redaction._sanitized_short_text
    assert storage_admission._pause_listeners.count(redaction.forget_sanitized_text) == 1
    for listener in tuple(storage_admission._pause_listeners):
        if listener == redaction.forget_sanitized_text:
            listener()
    assert not redaction._sanitized_text and not redaction._sanitized_short_text
    sanitizer._sanitize_text(_changed(2, 200))
    assert storage_admission._pause_listeners.count(redaction.forget_sanitized_text) == 1


class _DeletingDb:
    def __init__(self, deleted: bool) -> None:
        self.deleted = deleted

    def soft_delete_conversation(self, conversation_id, expected_version):
        return self.deleted


@pytest.mark.parametrize("deleted", [True, False])
def test_deleting_a_conversation_drops_what_was_remembered(deleted):
    """Remembered outputs are conversation text; they go with the conversation."""
    from tldw_chatbook.Chat.chat_conversation_service import ChatConversationService

    CredentialSanitizer()._sanitize_text(_changed(1, 200))
    assert redaction._sanitized_text
    service = ChatConversationService(_DeletingDb(deleted))
    assert service.delete_conversation("conversation", expected_version=1) is deleted
    assert bool(redaction._sanitized_text) is not deleted


# --- the idle rule and the clear (review of the pull request, pass 2) -------


class _FakeTimer:
    """Stands in for ``threading.Timer``: started and fired by the test."""

    made: list["_FakeTimer"] = []
    refuse_start = False

    def __init__(self, delay, function):
        self.delay = delay
        self.function = function
        self.alive = False
        self.cancelled = False
        self.daemon = False
        self.name = ""
        _FakeTimer.made.append(self)

    def start(self):
        if _FakeTimer.refuse_start:
            raise RuntimeError("can't start new thread")
        self.alive = True

    def is_alive(self):
        return self.alive

    def cancel(self):
        self.cancelled = True
        self.alive = False

    def fire(self):
        self.function()
        self.alive = False


@pytest.fixture
def clock(monkeypatch):
    """A clock the test moves, and timers the test fires."""
    now = [1000.0]
    _FakeTimer.made = []
    _FakeTimer.refuse_start = False
    monkeypatch.setattr(redaction, "_monotonic", lambda: now[0])
    monkeypatch.setattr(redaction, "_Timer", _FakeTimer)
    redaction.forget_sanitized_text()
    yield now
    redaction.forget_sanitized_text()


def _outputs_held() -> int:
    """Entries that hold text: a changed result stored for a projection."""
    return sum(
        entry[1] is not None and entry[0] is not None
        for table in (redaction._sanitized_text, redaction._sanitized_short_text)
        for entry in table.values()
    )


def _key_answers_held() -> int:
    """Entries of ``_credential_key``: a marker stored with no projection."""
    return sum(
        entry[0] is None
        for table in (redaction._sanitized_text, redaction._sanitized_short_text)
        for entry in table.values()
    )


def _unchanged_held() -> int:
    return sum(
        entry[1] is None
        for table in (redaction._sanitized_text, redaction._sanitized_short_text)
        for entry in table.values()
    )


SHORT_CHANGED = "https://example.com/a?token=abc"


def test_outputs_are_dropped_once_the_filter_has_been_idle(clock):
    """No caller has to say that a session was closed or a conversation deleted."""
    sanitizer = CredentialSanitizer()
    assert sanitizer._sanitize_text(_changed(1, 200)) != _changed(1, 200)
    assert sanitizer._sanitize_text(SHORT_CHANGED) != SHORT_CHANGED
    sanitizer._sanitize_text(CORPUS[0])
    sanitizer._sanitize_text("short and plain")
    assert _outputs_held() == 2 and _unchanged_held() == 2
    assert [timer.delay for timer in _FakeTimer.made] == [redaction._SANITIZED_OUTPUT_IDLE_SECONDS]
    first = _FakeTimer.made[0]
    assert first.alive and first.daemon and first.name == "trace-filter-memory"
    assert redaction._output_timer is first

    # Fired early (the outputs were used meanwhile, or the clock was coarse):
    # nothing goes, and a second timer waits out the rest.
    clock[0] += redaction._SANITIZED_OUTPUT_IDLE_SECONDS - 0.25
    first.fire()
    assert _outputs_held() == 2
    assert len(_FakeTimer.made) == 2
    second = _FakeTimer.made[1]
    assert second.delay == pytest.approx(0.25)
    assert redaction._output_timer is second and second.alive

    clock[0] += 0.25
    second.fire()
    assert _outputs_held() == 0, "an output outlived the idle time"
    assert _unchanged_held() == 2, "entries without text are digests and stay"
    assert redaction._sanitized_text_chars == 0
    assert redaction._output_timer is None
    assert len(_FakeTimer.made) == 2, "a timer was started with nothing to drop"

    # The next changed string is filtered again, kept again, and timed again.
    assert sanitizer._sanitize_text(_changed(1, 200)) != _changed(1, 200)
    assert _outputs_held() == 1 and len(_FakeTimer.made) == 3


def test_serving_an_output_keeps_the_outputs_for_another_idle_time(clock):
    sanitizer = CredentialSanitizer()
    sanitizer._sanitize_text(_changed(1, 200))
    clock[0] += 20.0
    sanitizer._sanitize_text(_changed(1, 200))  # served, not computed
    clock[0] += 10.0
    _FakeTimer.made[0].fire()
    assert _outputs_held() == 1
    assert _FakeTimer.made[1].delay == pytest.approx(20.0)


def test_strings_without_text_in_the_memo_do_not_extend_the_idle_time(clock):
    """Only a stored or served output counts as use: an unchanged string holds no text."""
    sanitizer = CredentialSanitizer()
    sanitizer._sanitize_text(_changed(1, 200))
    clock[0] += 20.0
    sanitizer._sanitize_text(CORPUS[0])
    sanitizer._sanitize_text(CORPUS[0])
    sanitizer._sanitize_text("short and plain")
    sanitizer._sanitize_text("short and plain")
    clock[0] += 10.0
    _FakeTimer.made[0].fire()
    assert _outputs_held() == 0
    assert len(_FakeTimer.made) == 1


def test_a_clear_cancels_the_timer_and_a_cancelled_timer_drops_nothing(clock):
    sanitizer = CredentialSanitizer()
    sanitizer._sanitize_text(_changed(1, 200))
    stale = _FakeTimer.made[0]
    redaction.forget_sanitized_text()
    assert stale.cancelled and redaction._output_timer is None
    assert _outputs_held() == 0

    sanitizer._sanitize_text(_changed(2, 200))
    current = _FakeTimer.made[1]
    assert redaction._output_timer is current
    clock[0] += 1000.0
    stale.function()  # it had already fired when the clear cancelled it
    assert _outputs_held() == 1, "a cancelled timer dropped another timer's outputs"
    assert redaction._output_timer is current and len(_FakeTimer.made) == 2
    current.fire()
    assert _outputs_held() == 0


def test_a_timer_that_is_no_longer_alive_is_replaced_at_the_next_output(clock):
    """A timer thread does not survive a fork: the child starts its own."""
    sanitizer = CredentialSanitizer()
    sanitizer._sanitize_text(_changed(1, 200))
    _FakeTimer.made[0].alive = False
    sanitizer._sanitize_text(CORPUS[0])
    assert len(_FakeTimer.made) == 1, "an unchanged string started a timer"
    sanitizer._sanitize_text(_changed(2, 200))
    assert len(_FakeTimer.made) == 2
    assert redaction._output_timer is _FakeTimer.made[1]
    clock[0] += redaction._SANITIZED_OUTPUT_IDLE_SECONDS
    _FakeTimer.made[1].fire()
    assert _outputs_held() == 0


def test_a_timer_that_cannot_start_is_tried_again_at_the_next_output(clock):
    sanitizer = CredentialSanitizer()
    _FakeTimer.refuse_start = True
    assert sanitizer._sanitize_text(_changed(1, 200)) != _changed(1, 200)
    assert redaction._output_timer is None and _outputs_held() == 1
    _FakeTimer.refuse_start = False
    sanitizer._sanitize_text(_changed(2, 200))
    assert redaction._output_timer is _FakeTimer.made[-1] and _FakeTimer.made[-1].alive
    clock[0] += redaction._SANITIZED_OUTPUT_IDLE_SECONDS
    _FakeTimer.made[-1].fire()
    assert _outputs_held() == 0


def test_a_result_computed_before_a_clear_is_not_stored_after_it(clock, monkeypatch):
    """A pause or a delete that lands while a string is being filtered still wins."""
    version = redaction.CREDENTIAL_FILTER_VERSION
    real = redaction._CREDENTIAL_PROJECTIONS[version]
    clearing = [True]

    def cleared_meanwhile(value):
        if clearing[0]:
            redaction.forget_sanitized_text()
        return real(value)

    monkeypatch.setitem(redaction._CREDENTIAL_PROJECTIONS, version, cleared_meanwhile)
    sanitizer = CredentialSanitizer()
    expected = _fresh(sanitizer, _changed(1, 200))
    for text in (_changed(1, 200), SHORT_CHANGED, CORPUS[0]):
        sanitizer._sanitize_text(text)
    assert sanitizer._sanitize_text(_changed(1, 200)) == expected
    assert not redaction._sanitized_text and not redaction._sanitized_short_text
    assert _FakeTimer.made == [], "a timer was started for an output that was not kept"

    clearing[0] = False
    assert sanitizer._sanitize_text(_changed(1, 200)) == expected
    assert _outputs_held() == 1


def test_a_key_answer_computed_before_a_clear_is_not_stored_after_it(clock, monkeypatch):
    real = CredentialSanitizer._is_credential_key

    def cleared_meanwhile(key):
        redaction.forget_sanitized_text()
        return real(key)

    monkeypatch.setattr(CredentialSanitizer, "_is_credential_key", staticmethod(cleared_meanwhile))
    assert real("api_key") is True and real("description") is False
    assert CredentialSanitizer._credential_key("api_key") is True
    assert CredentialSanitizer._credential_key("description") is False
    assert not redaction._sanitized_text and not redaction._sanitized_short_text
    assert _FakeTimer.made == []


def test_the_real_timer_drops_the_outputs_and_ends(monkeypatch):
    """The same rule on a real daemon timer thread."""
    import threading
    import time

    monkeypatch.setattr(redaction, "_SANITIZED_OUTPUT_IDLE_SECONDS", 0.2)
    sanitizer = CredentialSanitizer()
    sanitizer._sanitize_text(_changed(1, 200))
    sanitizer._sanitize_text(CORPUS[0])
    timer = redaction._output_timer
    assert isinstance(timer, threading.Timer) and timer.daemon and timer.is_alive()
    deadline = time.monotonic() + 10.0
    while _outputs_held() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert _outputs_held() == 0
    assert _unchanged_held() == 1
    timer.join(5.0)
    assert not timer.is_alive()
    assert redaction._output_timer is None


def test_a_credential_key_answer_is_not_an_output(clock):
    """Review, pass 3: the marker holds no text, so it neither starts nor extends the idle time."""
    long_key = "api_key_" * 8  # long enough for the long table
    assert len(long_key) >= redaction._SANITIZED_TEXT_MIN_LENGTH
    assert CredentialSanitizer._credential_key("api_key") is True
    assert CredentialSanitizer._credential_key("description") is False
    assert CredentialSanitizer._credential_key(long_key) is True
    assert _key_answers_held() == 3 and _outputs_held() == 0
    assert _FakeTimer.made == [], "a key answer started the timer"

    sanitizer = CredentialSanitizer()
    sanitizer._sanitize_text(_changed(1, 200))
    assert len(_FakeTimer.made) == 1
    clock[0] += 20.0
    # Served key answers, of both tables: not a use of any output.
    assert CredentialSanitizer._credential_key("api_key") is True
    assert CredentialSanitizer._credential_key(long_key) is True
    assert CredentialSanitizer._credential_key("backup_api_key") is True
    clock[0] += 10.0
    _FakeTimer.made[0].fire()
    assert _outputs_held() == 0, "a key answer kept the outputs for another idle time"
    assert len(_FakeTimer.made) == 1
    assert _key_answers_held() == 4, "the idle drop took the key answers"
    assert redaction._output_timer is None


def test_a_key_answer_never_enters_the_running_total(clock, monkeypatch):
    """Review, pass 4: the total is the code points of the outputs held, before and after an idle drop."""
    long_key = "api_key_" * 8  # a key answer in the long table
    assert CredentialSanitizer._credential_key(long_key) is True
    assert _key_answers_held() == 1 and redaction._sanitized_text_chars == 0

    # Stored again (two threads that both missed): still nothing to count.
    digest = next(iter(redaction._sanitized_text))
    redaction._remember(digest, None, "key", began=redaction._memo_generation)
    assert redaction._sanitized_text_chars == 0

    sanitizer = CredentialSanitizer()
    sanitizer._sanitize_text(_changed(1, 200))
    assert redaction._sanitized_text_chars == _held_chars() > 0

    clock[0] += redaction._SANITIZED_OUTPUT_IDLE_SECONDS
    _FakeTimer.made[0].fire()
    assert _key_answers_held() == 1, "the control: the key answer outlives the idle drop"
    assert redaction._sanitized_text_chars == 0 == _held_chars()

    # The key answer leaves by eviction: the total must stay the outputs' own.
    monkeypatch.setattr(redaction, "_SANITIZED_TEXT_MAX", 1)
    sanitizer._sanitize_text(_changed(2, 200))
    assert _key_answers_held() == 0, "the control: the key answer was the entry evicted"
    assert redaction._sanitized_text_chars == _held_chars() > 0
